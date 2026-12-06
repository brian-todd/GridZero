from dataclasses import dataclass, replace

import jax
import numpy as np
import pytest
import torch

from batched_demo import Wager
from gridzero import batched
from gridzero.agents.net import PolicyNet
from gridzero.agents.zero_arrays import ArraySearch
from gridzero.agents.zero_arrays_train import (
    ArrayZero,
    _Buffer,
    _Decided,
    _Ended,
    _Games,
    _scored,
    _valued,
    train,
)
from gridzero.core import LatticeSpace

GAME = Wager(faces=14, waits=2)
QUICK = ArrayZero(
    games=8,
    simulations=4,
    considered=3,
    buffer=1_000,
    every=4,
    steps=2,
    batch_size=16,
    warmup=0,
    rounds=2,
)
"""Settings for generations of a fraction of a second, once compiled."""


@dataclass(frozen=True)
class WagerShape:
    """What a network reads of a game, for `Wager`: one cell, one plane, a verb per action."""

    space = LatticeSpace((1, 1), periodic=False)
    planes = ("ply",)
    n_verbs = 3


def network():
    torch.manual_seed(0)
    return PolicyNet(WagerShape(), channels=4, blocks=1)  # ty: ignore[invalid-argument-type]  # all a network reads of a game


def start(seed):
    """Every game of `Wager` starts alike: its dice are its plies'."""
    return jax.tree.map(np.asarray, GAME.start())


def test_a_generation_plays_keeps_and_trains():
    net = network()
    before = [p.detach().clone() for p in net.parameters()]
    [generation] = list(train(net, GAME, start, QUICK, generations=1))
    steps = QUICK.rounds * QUICK.every
    assert generation.decisions == QUICK.games * steps
    assert 0 < generation.kept < generation.decisions  # a wait while the other gambles is forced
    assert generation.games == sum(generation.wins) + generation.draws > 0
    assert generation.trained == QUICK.rounds * QUICK.steps
    assert generation.buffer == generation.kept
    assert 0 < generation.ready <= generation.buffer
    assert np.isfinite([generation.policy_loss, generation.value_loss]).all()
    assert generation.next_seed == 2 * QUICK.games + generation.games  # a start ahead for each
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters(), strict=True))


@pytest.mark.parametrize("full_share", [1.0, 0.5])
def test_the_same_seed_trains_the_same_network(full_share):
    settings = replace(QUICK, full_share=full_share, fast_simulations=2)

    def trained(seed):
        net = network()
        list(train(net, GAME, start, settings, generations=2, seed=seed))
        return [p.detach() for p in net.parameters()]

    first, again, other = trained(3), trained(3), trained(4)
    assert all(torch.equal(a, b) for a, b in zip(first, again, strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(first, other, strict=True))


def test_steps_not_searched_in_full_move_their_games_but_keep_nothing():
    settings = replace(QUICK, full_share=1e-9, fast_simulations=2)
    [g] = list(train(network(), GAME, start, settings, generations=1))
    assert g.decisions == QUICK.games * QUICK.rounds * QUICK.every
    assert g.full == g.kept == g.buffer == g.trained == 0
    assert g.games > 0


def test_a_share_of_steps_is_searched_in_full_and_only_theirs_kept():
    settings = replace(QUICK, every=8, full_share=0.5, fast_simulations=2)
    [g] = list(train(network(), GAME, start, settings, generations=1))
    assert 0 < g.full < g.decisions
    assert g.full % QUICK.games == 0  # a step's cap is every game's
    assert 0 < g.kept <= g.full
    assert g.buffer == g.kept


def test_steps_not_searched_in_full_search_with_their_own_simulations():
    # With one simulation the action played is the noise's pick; with four the search's values
    # (a gamble 0.7, a draw 0.5) move it, so the games end otherwise.
    def played(fast, full_share=1e-9):
        # no training steps: every run plays on the same network
        settings = replace(QUICK, every=8, steps=0, full_share=full_share, fast_simulations=fast)
        [g] = list(train(network(), GAME, start, settings, generations=1))
        return g.games, g.wins, g.draws, g.plies

    assert played(1) != played(4)
    # At the full budget a fast step plays as a full one: the same noise, from the same keys.
    assert played(QUICK.simulations) == played(QUICK.simulations, full_share=1.0)


def test_the_value_trains_toward_the_share_of_the_search_s_value_set():
    def trained(share):
        net = network()
        settings = ArrayZero(**{**QUICK.__dict__, "root_value": share})
        list(train(net, GAME, start, settings, generations=1))
        return [p.detach() for p in net.parameters()]

    results, roots = trained(0.0), trained(1.0)
    assert any(not torch.equal(a, b) for a, b in zip(results, roots, strict=True))


def test_the_value_trains_on_the_share_of_decisions_set():
    def trained(share):
        net = network()
        settings = ArrayZero(**{**QUICK.__dict__, "value_share": share})
        list(train(net, GAME, start, settings, generations=1))
        return [p.detach() for p in net.parameters()]

    every, half = trained(1.0), trained(0.5)
    assert any(not torch.equal(a, b) for a, b in zip(every, half, strict=True))


def test_fresh_losses_are_scored_before_the_network_trains_on_them():
    # In one round the games play the same whatever the training that follows, so losses taken
    # before it agree with or without training steps.
    def fresh(steps):
        settings = ArrayZero(**{**QUICK.__dict__, "rounds": 1, "every": 12, "steps": steps})
        [g] = list(train(network(), GAME, start, settings, generations=1))
        return g.fresh_policy_loss, g.fresh_value_loss, g.trained

    untrained, trained = fresh(0), fresh(4)
    assert trained[2] == 4
    assert np.isfinite(untrained[:2]).all()
    assert untrained[:2] == trained[:2]


def test_fresh_losses_are_none_while_no_game_has_ended():
    def waiting(seed):  # player 1's first wait: no game ends in one step
        return jax.tree.map(np.asarray, GAME.start(1))

    settings = ArrayZero(**{**QUICK.__dict__, "rounds": 1, "every": 1})
    [g] = list(train(network(), GAME, waiting, settings, generations=1))
    assert g.games == 0
    assert np.isnan([g.fresh_policy_loss, g.fresh_value_loss]).all()


class Even:
    """An evaluator with no opinion: even scores, and every position worth half to its mover."""

    def __call__(self, obs):
        return torch.zeros(obs.shape[0], 3), torch.zeros(obs.shape[0])


def test_the_search_s_value_is_kept_for_its_mover():
    # Player 0 decides at ply 0 and player 1 at ply 3. To each, a draw is worth 0.5 and a
    # gamble 0.7 (14 faces of 20), so a search that tries both values its position above 0.5:
    # above 0 on [-1, 1], for player 1 as for player 0.
    plies = {0: 0, 1: GAME.waits + 1}
    games = _Games(GAME, lambda seed: jax.tree.map(np.asarray, GAME.start(plies[seed % 2])), 2, 0)
    search = ArraySearch(GAME, simulations=8, considered=2)
    decided = games.decide(search, Even(), batched.root(0))
    np.testing.assert_array_equal(decided.mover, [0, 1])
    assert (decided.root > 0).all()
    assert (decided.root < 0.4 + 1e-6).all()  # no more than the gamble's own worth


def test_no_training_before_the_warmup_is_done():
    settings = ArrayZero(**{**QUICK.__dict__, "warmup": 10**6})
    [generation] = list(train(network(), GAME, start, settings, generations=1))
    assert generation.trained == 0
    assert np.isnan([generation.policy_loss, generation.value_loss]).all()


def test_a_time_box_stops_after_the_first_generation():
    generations = list(train(network(), GAME, start, QUICK, generations=3, seconds=0.0))
    assert [g.generation for g in generations] == [1]


def test_a_game_that_ends_is_replaced_by_the_next_start_under_its_seed():
    def start_of(seed):  # even seeds start at player 0's decision, odd ones at player 1's
        return jax.tree.map(np.asarray, GAME.start(0 if seed % 2 == 0 else GAME.waits + 1))

    games = _Games(GAME, start_of, 8, 0)
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(12):
        fresh = games.ply == 0
        wanted = np.where(games.seed % 2 == 0, 0, GAME.waits + 1)
        np.testing.assert_array_equal(np.asarray(games.states.ply)[fresh], wanted[fresh])
        seen |= set(games.seed.tolist())
        legal = np.asarray(jax.vmap(GAME.legal)(games.states))
        action = [rng.choice(np.flatnonzero(m)) for m in legal]
        games.play(jax.numpy.asarray(action, dtype=jax.numpy.int32))
    assert len(seen) > 2 * 8  # games ended, and new seeds came in


def decided(movers, legal, framed=None, policy=None):
    """A step's decisions in ``len(movers)`` games of one plane and one cell."""
    n = len(movers)
    legal = np.array(legal, dtype=bool)
    return _Decided(
        action=None,  # ty: ignore[invalid-argument-type]  # the buffer never reads it
        obs=np.zeros((n, 1, 1), dtype=np.uint8),
        legal=legal,
        framed=np.tile(np.arange(legal.shape[1], dtype=np.int32), (n, 1))
        if framed is None
        else np.array(framed, dtype=np.int32),
        policy=np.full(legal.shape, 0.5, np.float32)
        if policy is None
        else np.array(policy, dtype=np.float32),
        root=np.linspace(-0.5, 0.5, n).astype(np.float32),
        mover=np.array(movers, dtype=np.int32),
        seed=np.arange(n, dtype=np.int64),
        ply=np.zeros(n, dtype=np.int64),
    )


def ended(slots, winners):
    return _Ended(np.array(slots), np.array(winners, dtype=np.int32), np.ones(len(slots), int))


def test_each_decision_gets_its_game_s_outcome_for_its_mover_and_a_draw_none():
    buffer = _Buffer(10)
    buffer.add(decided([0, 1, 0], [[1, 1], [1, 1], [1, 1]]))
    buffer.add(decided([1, 0, 1], [[1, 1], [1, 1], [1, 1]]))
    assert buffer.ready().size == 0
    buffer.end(ended([0, 1], [1, -1]))  # game 0 won by player 1, game 1 drawn; game 2 goes on
    np.testing.assert_array_equal(buffer.ready(), [0, 1, 3, 4])
    np.testing.assert_array_equal(buffer.arrays["outcome"][[0, 3, 1, 4]], [-1.0, 1.0, 0.0, 0.0])


def test_forced_decisions_are_not_kept():
    buffer = _Buffer(10)
    buffer.add(decided([0, 1, 0], [[1, 1], [0, 1], [1, 0]]))
    assert buffer.size == 1
    np.testing.assert_array_equal(buffer.arrays["game"][:1], [0])


def test_a_decision_overwritten_while_its_game_goes_on_gets_no_outcome():
    buffer = _Buffer(2)
    buffer.add(decided([0, 0], [[1, 1], [1, 1]]))  # rows 0 and 1: games 0 and 1
    buffer.add(decided([1, 1], [[0, 1], [1, 1]]))  # game 1's next decision takes row 0
    buffer.end(ended([0], [0]))  # game 0 ends: its decision is gone, row 0 is game 1's
    assert buffer.ready().size == 0
    buffer.end(ended([1], [1]))
    np.testing.assert_array_equal(buffer.ready(), [0, 1])
    np.testing.assert_array_equal(buffer.arrays["outcome"][:2], [1.0, -1.0])  # by mover


def test_fresh_rows_are_those_given_an_outcome_since_the_last_take_and_still_theirs():
    buffer = _Buffer(3)
    buffer.add(decided([0, 1], [[1, 1], [1, 1]]))  # rows 0 and 1: games 0 and 1
    buffer.end(ended([0], [0]))
    np.testing.assert_array_equal(buffer.take_fresh(), [0])
    assert buffer.take_fresh().size == 0  # taken once
    buffer.add(decided([0, 0], [[1, 1], [0, 1]]))  # game 0's next decision takes row 2
    buffer.add(decided([1, 1], [[0, 1], [1, 1]]))  # game 1's next takes row 0
    buffer.end(ended([0, 1], [1, 1]))
    np.testing.assert_array_equal(np.sort(buffer.take_fresh()), [0, 1, 2])


def test_a_fresh_row_overwritten_before_it_is_taken_is_left_out():
    buffer = _Buffer(2)
    buffer.add(decided([0, 1], [[1, 1], [1, 1]]))  # rows 0 and 1: games 0 and 1
    buffer.end(ended([0], [0]))
    buffer.add(decided([1, 1], [[0, 1], [1, 1]]))  # game 1 takes row 0 before the take
    np.testing.assert_array_equal(buffer.take_fresh(), [])


def test_decisions_are_scored_alike_in_any_batch_size():
    buffer = _Buffer(8)
    buffer.add(decided([0, 1, 0, 1, 0], [[1, 1, 1]] * 5))
    buffer.end(ended([0, 1, 2, 3, 4], [0, 0, 1, 1, 0]))
    rows = buffer.take_fresh()
    net, device = network(), torch.device("cpu")
    one = _scored(net, buffer, rows, ArrayZero(batch_size=1), device)
    all_ = _scored(net, buffer, rows, ArrayZero(batch_size=16), device)
    assert one[2] == all_[2] == 5
    np.testing.assert_allclose(one, all_, rtol=1e-6)


def test_only_the_decisions_whose_value_trains_count_in_the_value_loss():
    value = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    assert _valued(value, np.array([True, False, True, False])).item() == 2.0
    assert _valued(value, np.ones(4, bool)).item() == 2.5
    none = _valued(value, np.zeros(4, bool))
    none.backward()
    assert none.item() == 0.0
    assert value.grad is not None
    assert torch.equal(value.grad, torch.zeros(4))


def test_the_buffer_keeps_which_decisions_train_the_value():
    buffer = _Buffer(4)
    buffer.add(decided([0, 1, 0], [[1, 1], [0, 1], [1, 1]]), np.array([False, True, True]))
    np.testing.assert_array_equal(buffer.arrays["valued"][:2], [False, True])  # slots 0 and 2
    buffer.add(decided([1], [[1, 1]]))
    assert buffer.arrays["valued"][2]  # all by default


def test_decisions_become_experience_where_the_network_scores_them():
    buffer = _Buffer(4)
    # Local actions 0 and 2 legal, scored at places 2 and 1 of the network's 3.
    buffer.add(decided([0], [[1, 0, 1]], framed=[[2, 0, 1]], policy=[[0.25, 0.0, 0.75]]))
    experience = buffer.experience(np.array([0]), n_verbs=3)
    board = np.unpackbits(experience.legal, axis=1)[:, :3]
    np.testing.assert_array_equal(board, [[0, 1, 1]])
    np.testing.assert_array_equal(
        experience.policy, np.array([0.75, 0.25], dtype=np.float32)
    )  # in place order
    np.testing.assert_array_equal(experience.start, [0, 2])


def test_two_legal_actions_scored_at_one_place_raise():
    buffer = _Buffer(4)
    buffer.add(decided([0], [[1, 1, 0]], framed=[[1, 1, 0]]))
    with pytest.raises(ValueError, match="one place"):
        buffer.experience(np.array([0]), n_verbs=3)


@pytest.mark.parametrize(
    "name",
    [
        "games",
        "simulations",
        "considered",
        "buffer",
        "every",
        "batch_size",
        "rounds",
        "fast_simulations",
    ],
)
def test_counts_must_be_positive_integers(name, not_an_integer):
    with pytest.raises((TypeError, ValueError), match=name):
        ArrayZero(**{name: not_an_integer})
    with pytest.raises(ValueError, match=name):
        ArrayZero(**{name: 0})


def test_rates_and_shares_must_be_in_range():
    with pytest.raises(ValueError, match="lr"):
        ArrayZero(lr=0.0)
    with pytest.raises(ValueError, match="root_value"):
        ArrayZero(root_value=1.5)
    with pytest.raises(ValueError, match="warmup"):
        ArrayZero(warmup=-1)
    for share in (0.0, 1.5):
        with pytest.raises(ValueError, match="value_share"):
            ArrayZero(value_share=share)
        with pytest.raises(ValueError, match="full_share"):
            ArrayZero(full_share=share)
    with pytest.raises(ValueError, match="fast_simulations"):
        ArrayZero(simulations=8, full_share=0.5, fast_simulations=9)
    ArrayZero(simulations=8, fast_simulations=9)  # unused while every step is searched in full
