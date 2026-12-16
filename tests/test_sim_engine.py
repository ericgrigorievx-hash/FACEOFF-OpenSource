"""Simulator tests: determinism, hockey rules and balance. No Telegram, no database."""

from __future__ import annotations

import random
import statistics

import pytest

from hockey_bot.sim.engine import (
    ENGINE_VERSION,
    REGULATION_SEGMENTS,
    XG_MATRIX,
    replay,
    simulate_segment,
)
from hockey_bot.sim.ratings import chemistry, position_fit, team_ratings
from hockey_bot.sim.sample import flat_lineup, random_lineup
from hockey_bot.sim.types import Lineup, MatchState, Phase, PlayerCard, Side, Tactic

P, B, D = Tactic.PRESSURE, Tactic.BALANCE, Tactic.DEFENSE
TACTICS = list(Tactic)


def _run_many(n, make_lineups, make_tactics, seed=1):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        home, away = make_lineups(rng)
        tactics = [make_tactics(rng) for _ in range(REGULATION_SEGMENTS + 1)]
        out.append(replay(rng.getrandbits(63), home, away, tactics))
    return out


def _home_win_rate(results) -> float:
    return sum(state.winner is Side.HOME for state, _ in results) / len(results)


# --- determinism and replay -------------------------------------------------------------------


def test_same_seed_gives_identical_match():
    rng = random.Random(5)
    home, away = random_lineup(rng), random_lineup(rng)
    tactics = [(P, B), (B, D), (D, P), (B, B), (P, P)]
    s1, r1 = replay(123456789, home, away, tactics)
    s2, r2 = replay(123456789, home, away, tactics)
    assert s1.to_dict() == s2.to_dict()
    assert [e.to_dict() for r in r1 for e in r.events] == [
        e.to_dict() for r in r2 for e in r.events
    ]


def test_different_seeds_change_outcomes():
    home, away = flat_lineup(70, "H"), flat_lineup(70, "A")
    scores = {
        (s.home.score, s.away.score)
        for s, _ in (replay(seed, home, away, [(B, B)] * 5) for seed in range(40))
    }
    assert len(scores) > 5


def test_segment_by_segment_equals_full_replay_and_survives_serialization():
    """The bot plays segment by segment and stores state as JSON between them (restarts)."""
    rng = random.Random(9)
    home, away = random_lineup(rng), random_lineup(rng)
    tactics = [(P, D), (B, B), (D, P), (P, B), (B, D)]
    seed = 987654321
    expected, _ = replay(seed, home, away, tactics)

    state = MatchState()
    home_json, away_json = home.to_list(), away.to_list()
    for home_tactic, away_tactic in tactics:
        if state.finished:
            break
        state = MatchState.from_dict(state.to_dict())  # "restart" between segments
        result = simulate_segment(
            state,
            Lineup.from_list(home_json),
            Lineup.from_list(away_json),
            home_tactic,
            away_tactic,
            seed,
        )
        state = result.state
    assert state.to_dict() == expected.to_dict()


def test_simulate_segment_does_not_mutate_input_state():
    state = MatchState()
    before = state.to_dict()
    simulate_segment(state, flat_lineup(70, "H"), flat_lineup(70, "A"), P, P, 1)
    assert state.to_dict() == before


def test_finished_match_cannot_be_continued():
    state, _ = replay(3, flat_lineup(80, "H"), flat_lineup(60, "A"), [(B, B)] * 5)
    assert state.finished
    with pytest.raises(ValueError):
        simulate_segment(state, flat_lineup(80, "H"), flat_lineup(60, "A"), B, B, 3)


def test_engine_version_is_semver():
    assert ENGINE_VERSION.count(".") == 2


# --- rules ------------------------------------------------------------------------------------


def test_every_match_ends_with_a_winner_and_consistent_score():
    results = _run_many(
        600,
        lambda r: (random_lineup(r), random_lineup(r)),
        lambda r: (r.choice(TACTICS), r.choice(TACTICS)),
    )
    for state, segments in results:
        assert state.phase is Phase.FINISHED
        assert state.winner in (Side.HOME, Side.AWAY)
        assert state.decided_in in ("REG", "OT", "SO")
        winner, loser = state.team(state.winner), state.team(state.winner.other)
        assert winner.score > loser.score
        if state.decided_in == "REG":
            assert len(segments) == REGULATION_SEGMENTS
        else:
            assert len(segments) == REGULATION_SEGMENTS + 1
            assert winner.score - loser.score == 1
        goals = [e for seg in segments for e in seg.events if e.kind == "goal"]
        so_bonus = 1 if state.decided_in == "SO" else 0
        assert len(goals) + so_bonus == state.home.score + state.away.score


def test_overtime_is_sudden_death_and_shootout_happens():
    results = _run_many(
        1500,
        lambda r: (flat_lineup(70, "H"), flat_lineup(70, "A")),
        lambda r: (r.choice(TACTICS), r.choice(TACTICS)),
    )
    decided = [state.decided_in for state, _ in results]
    assert 0.05 < decided.count("OT") / len(decided) < 0.25
    assert 0.03 < decided.count("SO") / len(decided) < 0.2
    for state, segments in results:
        if state.decided_in == "OT":
            ot_goals = [e for e in segments[-1].events if e.kind == "goal"]
            assert len(ot_goals) == 1 and ot_goals[0].strength == "3x3"
        if state.decided_in == "SO":
            assert any(e.kind.startswith("shootout") for e in segments[-1].events)


def test_penalties_power_play_and_shorthanded_play():
    results = _run_many(
        1000,
        lambda r: (random_lineup(r), random_lineup(r)),
        lambda r: (r.choice(TACTICS), r.choice(TACTICS)),
    )
    opportunities = sum(s.home.pp_opportunities + s.away.pp_opportunities for s, _ in results)
    pp_goals = sum(s.home.pp_goals + s.away.pp_goals for s, _ in results)
    assert 1.5 < opportunities / len(results) / 2 < 4.5
    assert 0.08 < pp_goals / opportunities < 0.3
    events = [e for _, segs in results for seg in segs for e in seg.events]
    strengths = {e.strength for e in events if e.kind == "goal"}
    assert {"EV", "PP", "SH"} <= strengths
    assert sum(e.kind == "penalty" for e in events) == opportunities


def test_power_play_raises_scoring():
    """The team on the power play scores more per minute than at even strength."""
    results = _run_many(
        800,
        lambda r: (flat_lineup(70, "H"), flat_lineup(70, "A")),
        lambda r: (B, B),
    )
    pp_goals = sum(s.home.pp_goals + s.away.pp_goals for s, _ in results)
    pp_minutes = sum(s.home.pp_opportunities + s.away.pp_opportunities for s, _ in results) * 2
    total_goals = sum(s.home.score + s.away.score for s, _ in results)
    ev_rate = (total_goals - pp_goals) / (len(results) * 60 * 2)
    assert pp_goals / pp_minutes > 1.5 * ev_rate


def test_empty_net_only_when_trailing_late_and_not_defending():
    results = _run_many(
        1500,
        lambda r: (random_lineup(r), random_lineup(r)),
        lambda r: (r.choice(TACTICS), r.choice(TACTICS)),
    )
    pulled_count = 0
    en_goals = 0
    for _, segments in results:
        for seg in segments:
            for e in seg.events:
                if e.kind == "goalie_pulled":
                    pulled_count += 1
                    assert seg.segment_index == REGULATION_SEGMENTS - 1
                    assert e.minute >= REGULATION_SEGMENTS * 15 - 2
                    tactic = seg.home_tactic if e.side is Side.HOME else seg.away_tactic
                    assert tactic is not Tactic.DEFENSE
                if e.kind == "goal" and e.strength == "EN":
                    en_goals += 1
    assert pulled_count > 0
    assert en_goals > 0


def test_defense_never_pulls_goalie():
    results = _run_many(
        600, lambda r: (flat_lineup(65, "H"), flat_lineup(75, "A")), lambda r: (D, B)
    )
    for _, segments in results:
        for seg in segments:
            assert not any(e.kind == "goalie_pulled" and e.side is Side.HOME for e in seg.events)


def test_fatigue_grows_faster_with_pressure_and_hurts():
    home, away = flat_lineup(70, "H"), flat_lineup(70, "A")
    press = simulate_segment(MatchState(), home, away, P, D, 11).state
    assert press.home.fatigue > press.away.fatigue > 0
    tired = MatchState()
    tired.home.fatigue = 0.6
    results = []
    for seed in range(400):
        r = simulate_segment(tired, home, away, B, B, seed).state
        results.append(r.away.score - r.home.score)
    assert statistics.mean(results) > 0.15  # the fresh team outscores the tired one


# --- strength and balance -------------------------------------------------------------------


def test_realistic_scoring_and_no_home_advantage():
    results = _run_many(
        2000,
        lambda r: (random_lineup(r), random_lineup(r)),
        lambda r: (r.choice(TACTICS), r.choice(TACTICS)),
    )
    goals = statistics.mean(s.home.score + s.away.score for s, _ in results)
    shots = statistics.mean((s.home.shots + s.away.shots) / 2 for s, _ in results)
    assert 4.5 < goals < 7.5
    assert 24 < shots < 38
    assert 0.46 < _home_win_rate(results) < 0.54


@pytest.mark.parametrize(("delta", "low", "high"), [(3, 0.56, 0.75), (5, 0.62, 0.85)])
def test_stronger_line_wins_more_but_not_always(delta, low, high):
    results = _run_many(
        1500,
        lambda r: (flat_lineup(67 + delta, "H"), flat_lineup(67, "A")),
        lambda r: (r.choice(TACTICS), r.choice(TACTICS)),
    )
    assert low < _home_win_rate(results) < high


@pytest.mark.slow
def test_tactics_balance_10000_matches():
    """10 000 matches: every tactic has a counter and none dominates against random play."""
    n = 10_000
    rng = random.Random(2026)
    wins = {t: 0 for t in TACTICS}
    plays = {t: 0 for t in TACTICS}
    for _ in range(n):
        fixed = rng.choice(TACTICS)
        tactics = [(fixed, rng.choice(TACTICS)) for _ in range(5)]
        state, _ = replay(rng.getrandbits(63), flat_lineup(70, "H"), flat_lineup(70, "A"), tactics)
        plays[fixed] += 1
        wins[fixed] += state.winner is Side.HOME
    for tactic in TACTICS:
        assert 0.44 < wins[tactic] / plays[tactic] < 0.56, tactic


@pytest.mark.parametrize(("winner", "loser"), [(P, B), (B, D), (D, P)])
def test_rock_paper_scissors(winner, loser):
    results = _run_many(
        1500,
        lambda r: (flat_lineup(70, "H"), flat_lineup(70, "A")),
        lambda r: (winner, loser),
    )
    assert _home_win_rate(results) > 0.52


def test_xg_matrix_is_a_cycle():
    for a, b in [(P, B), (B, D), (D, P)]:
        assert XG_MATRIX[a][b] / XG_MATRIX[b][a] > 1.05


# --- ratings ----------------------------------------------------------------------------------


def test_position_fit_rules():
    assert position_fit("LW", "LW") == 1.0
    assert position_fit("LD", "D") == position_fit("RD", "D") == 1.0
    assert position_fit("LW", "RW") > position_fit("LW", "C") > position_fit("LW", "LD")
    assert position_fit("G", "C") == 0.0


def test_out_of_position_line_is_weaker():
    base = flat_lineup(70, "H")
    swapped = Lineup(
        tuple(
            PlayerCard(
                p.card_id,
                p.name,
                {"LW": "LD", "LD": "LW"}.get(p.slot, p.position),
                p.slot,
                p.ovr,
                p.stats,
            )
            for p in base.players
        )
    )
    assert team_ratings(swapped).attack < team_ratings(base).attack
    assert team_ratings(swapped).defense < team_ratings(base).defense


def test_goalie_slot_validation():
    base = flat_lineup(70, "H")
    players = list(base.players)
    goalie = players[-1]
    players[-1] = PlayerCard("x", "x", "C", "G", 70, goalie.stats)
    with pytest.raises(ValueError):
        Lineup(tuple(players))


def test_chemistry_rewards_same_club():
    assert chemistry(flat_lineup(70, "H", club="EDMONTON")) > chemistry(flat_lineup(70, "H"))


def test_event_feed_score_is_chronological():
    results = _run_many(
        400,
        lambda r: (random_lineup(r), random_lineup(r)),
        lambda r: (P, P),
    )
    for state, segments in results:
        last = (0, 0)
        for seg in segments:
            for e in seg.events:
                if e.kind == "goal":
                    assert e.score[0] + e.score[1] == last[0] + last[1] + 1
                    assert e.score[0] >= last[0] and e.score[1] >= last[1]
                    last = e.score
        if state.decided_in != "SO":
            assert last == (state.home.score, state.away.score)
