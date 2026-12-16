"""Deterministic segment-based hockey match engine.

A match is 4 regulation segments of 15 game minutes, then (if tied) one 5-minute 3-on-3
sudden-death overtime segment, then (if still tied) an automatic shootout.

Every segment gets its own RNG derived from (ENGINE_VERSION, match seed, segment index),
so a match can be replayed from the seed, both lineups and the list of tactics.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import random
from collections.abc import Collection, Sequence

from hockey_bot.sim.ratings import (
    TeamRatings,
    passer_weight,
    shooter_weight,
    shootout_skill,
    team_ratings,
)
from hockey_bot.sim.types import (
    Lineup,
    MatchState,
    Phase,
    PlayerCard,
    SegmentResult,
    Side,
    SimEvent,
    Tactic,
)

ENGINE_VERSION = "1.0.0"

REGULATION_SEGMENTS = 4
SEGMENT_MINUTES = 15
OT_MINUTES = 5
OT_SEGMENT_INDEX = REGULATION_SEGMENTS

BASE_SHOTS_PER_MIN = 0.48
BASE_GOAL_PROB = 0.074
PENALTY_PER_MIN = 0.042
PENALTY_MINUTES = 2.0
EMPTY_NET_GOAL_PROB = 0.45
FATIGUE_PER_MIN = 0.011
FATIGUE_RECOVERY = 0.25  # share of fatigue recovered between segments
FATIGUE_IMPACT = 0.5

P, B, D = Tactic.PRESSURE, Tactic.BALANCE, Tactic.DEFENSE

# Expected-goals multiplier for a team using tactic [row] against an opponent using [col].
# Rock-paper-scissors: pressure beats balance, balance beats defense, defense beats pressure.
XG_MATRIX: dict[Tactic, dict[Tactic, float]] = {
    P: {P: 1.25, B: 1.28, D: 1.00},
    B: {P: 1.04, B: 1.00, D: 0.93},
    D: {P: 1.08, B: 0.80, D: 0.70},
}
FATIGUE_MULT = {P: 1.25, B: 1.0, D: 0.85}
PENALTY_MULT = {P: 1.05, B: 1.0, D: 1.15}

# Steampunk equipment (event): code -> effect per tier 1..3. A line without gear plays exactly
# as before, so replays of older matches do not change.
GEAR_PP_GOAL = {1: 0.03, 2: 0.05, 3: 0.07}  # steam_shot: own power-play goal chance
GEAR_PK_GOAL = {1: 0.03, 2: 0.05, 3: 0.07}  # brass_pads: opponent power-play goal chance
GEAR_PRESSURE_FATIGUE = {1: 0.15, 2: 0.25, 3: 0.35}  # pressure_valve
GEAR_LATE_SKATING = {1: 2, 2: 3, 3: 4}  # clockwork: skating points in segments 3 and 4
GEAR_OT_GOALIE = {1: 2, 2: 3, 3: 4}  # boiler_mask: goalie rating in overtime and shootout
SKATING_POINT = 0.006  # +1 skating ~ +0.6 % to attack and defense

# HYPER card abilities: the card carries a gear code ("iron_captain:1"); the player switches the
# ability on once per match, for the segment he chooses (simulate_segment `abilities`). Without a
# switch nothing changes, so replays of older matches stay the same.
# Panin «Железный капитан» for that segment: the team tires half as fast and the opponent scores
# 25 % less often on the power play. 10 000 simulated matches of equal lines: +2.5 % wins when
# switched on in the 1st period (about +4 OVR on one card), +1.2 % in the 4th.
IRON_CAPTAIN_PK = 0.25
IRON_CAPTAIN_FATIGUE = 0.5  # share of the usual fatigue growth in that segment
ABILITY_CODES = ("iron_captain",)


def derive_seed(seed: int, *parts: object) -> int:
    raw = ":".join([ENGINE_VERSION, str(seed), *map(str, parts)]).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def segment_rng(seed: int, segment_index: int, salt: str = "segment") -> random.Random:
    return random.Random(derive_seed(seed, salt, segment_index))


def new_match_state() -> MatchState:
    return MatchState()


def segment_label(segment_index: int) -> str:
    if segment_index < REGULATION_SEGMENTS:
        return f"Отрезок {segment_index + 1}/{REGULATION_SEGMENTS}"
    return "Овертайм 3 на 3"


def needs_decision(state: MatchState) -> bool:
    """True when the next step is a segment that requires tactics from both players."""
    return not state.finished


def _poisson(rng: random.Random, lam: float, cap: int = 3) -> int:
    threshold = math.exp(-lam)
    k, prod = 0, rng.random()
    while prod > threshold and k < cap:
        k += 1
        prod *= rng.random()
    return k


def _weighted_choice(rng: random.Random, items: Sequence[PlayerCard], weights: Sequence[float]):
    total = sum(weights)
    pick = rng.random() * total
    acc = 0.0
    for item, weight in zip(items, weights, strict=True):
        acc += weight
        if pick <= acc:
            return item
    return items[-1]


def _display_name(player: PlayerCard) -> str:
    return player.name


class _SegmentSim:
    def __init__(
        self,
        state: MatchState,
        lineups: dict[Side, Lineup],
        tactics: dict[Side, Tactic],
        rng: random.Random,
        abilities: Collection[Side] = (),
    ) -> None:
        self.state = state
        self.lineups = lineups
        self.tactics = tactics
        self.rng = rng
        self.ratings: dict[Side, TeamRatings] = {s: team_ratings(lineups[s]) for s in Side}
        self.events: list[SimEvent] = []
        self.highlight_saves = {Side.HOME: 0, Side.AWAY: 0}
        self.gear = {s: lineups[s].gear for s in Side}
        self.late = False  # segments 3 and 4 (clockwork)
        # «Железный капитан» switched on for this segment by the side that has it
        self.captain = {s: s in abilities and bool(self.gear[s].get("iron_captain")) for s in Side}

    # --- helpers -----------------------------------------------------------------------------
    def score(self) -> tuple[int, int]:
        return (self.state.home.score, self.state.away.score)

    def skaters(self, side: Side, overtime: bool) -> int:
        base = 3 if overtime else 5
        team = self.state.team(side)
        on_ice = base - min(2, len(team.penalties))
        if team.goalie_pulled:
            on_ice += 1
        return max(3, on_ice)

    def eff(self, side: Side, value: float, skating: bool = True) -> float:
        value = value * (1 - FATIGUE_IMPACT * self.state.team(side).fatigue)
        tier = self.gear[side].get("clockwork")
        if skating and self.late and tier:
            value *= 1 + GEAR_LATE_SKATING[tier] * SKATING_POINT
        return value

    def goalie(self, side: Side, overtime: bool) -> float:
        value = self.ratings[side].goalie
        tier = self.gear[side].get("boiler_mask")
        if overtime and tier:
            value += GEAR_OT_GOALIE[tier]
        return value

    # --- main loop ---------------------------------------------------------------------------
    def run_regulation(self, segment_index: int) -> None:
        self.late = segment_index >= 2
        start = segment_index * SEGMENT_MINUTES
        for tick in range(SEGMENT_MINUTES):
            minute = start + tick
            if segment_index == REGULATION_SEGMENTS - 1:
                self.maybe_pull_goalie(minute)
            self.tick(minute, overtime=False)
        self.state.clock = float(start + SEGMENT_MINUTES)

    def run_overtime(self) -> None:
        start = REGULATION_SEGMENTS * SEGMENT_MINUTES
        for side in Side:
            team = self.state.team(side)
            team.goalie_pulled = False
            team.penalties.clear()
        for tick in range(OT_MINUTES):
            self.tick(start + tick, overtime=True)
            if self.state.winner is not None:
                return
        self.state.clock = float(start + OT_MINUTES)

    def tick(self, minute: int, overtime: bool) -> None:
        order = [Side.HOME, Side.AWAY]
        self.rng.shuffle(order)
        if not overtime:
            for side in order:
                self.maybe_penalty(side, minute)
        for side in order:
            self.attack(side, minute, overtime)
            if overtime and self.state.winner is not None:
                return
        self.advance_time(minute, overtime)

    def attack(self, side: Side, minute: int, overtime: bool) -> None:
        opp = side.other
        team, opp_team = self.state.team(side), self.state.team(opp)
        r, opp_r = self.ratings[side], self.ratings[opp]
        att = self.eff(side, r.attack)
        dfn = self.eff(opp, opp_r.defense)
        ratio = att / dfn
        mult = XG_MATRIX[self.tactics[side]][self.tactics[opp]]

        diff = self.skaters(side, overtime) - self.skaters(opp, overtime)
        strength_shots = {-2: 0.35, -1: 0.55, 0: 1.0, 1: 1.6, 2: 2.1}[max(-2, min(2, diff))]
        strength_quality = {-2: 0.6, -1: 0.75, 0: 1.0, 1: 1.4, 2: 1.6}[max(-2, min(2, diff))]
        if overtime:
            strength_shots *= 1.6
            strength_quality *= 1.25

        rate = BASE_SHOTS_PER_MIN * mult**0.6 * ratio**1.1 * strength_shots
        if opp_team.goalie_pulled:
            rate *= 0.8
        shots = _poisson(self.rng, rate)
        for _ in range(shots):
            team.shots += 1
            shooter = _weighted_choice(
                self.rng,
                self.lineups[side].skaters,
                [shooter_weight(p) for p in self.lineups[side].skaters],
            )
            if opp_team.goalie_pulled:
                p_goal = EMPTY_NET_GOAL_PROB
                strength = "EN"
            else:
                goalie = self.eff(opp, self.goalie(opp, overtime), skating=False)
                p_goal = (
                    BASE_GOAL_PROB
                    * mult**0.4
                    * ratio**0.6
                    * (shooter.stats["SHT"] / 75) ** 1.5
                    * (75 / goalie) ** 1.8
                    * strength_quality
                )
                strength = self.strength_label(side, overtime)
                if strength == "PP":
                    p_goal *= 1 + GEAR_PP_GOAL.get(self.gear[side].get("steam_shot", 0), 0)
                    p_goal *= 1 - GEAR_PK_GOAL.get(self.gear[opp].get("brass_pads", 0), 0)
                    if self.captain[opp]:
                        p_goal *= 1 - IRON_CAPTAIN_PK
                p_goal = min(0.45, max(0.01, p_goal))
            roll = self.rng.random()
            if roll < p_goal:
                self.goal(side, shooter, minute, strength, overtime)
                if overtime:
                    return
            elif p_goal > 0.13 and self.highlight_saves[opp] < 1 and roll < p_goal * 1.6:
                self.highlight_saves[opp] += 1
                goalie_card = self.lineups[opp].by_slot("G")
                self.events.append(
                    SimEvent(
                        minute + 0.15 + 0.85 * self.rng.random(),
                        "save",
                        opp,
                        _display_name(goalie_card),
                        score=self.score(),
                    )
                )

    def strength_label(self, side: Side, overtime: bool) -> str:
        if overtime:
            return "3x3"
        diff = self.skaters(side, False) - self.skaters(side.other, False)
        if self.state.team(side).goalie_pulled:
            return "6x5" if diff > 0 else "EV"
        if diff > 0:
            return "PP"
        if diff < 0:
            return "SH"
        return "EV"

    def goal(
        self, side: Side, shooter: PlayerCard, minute: int, strength: str, overtime: bool
    ) -> None:
        team, opp_team = self.state.team(side), self.state.team(side.other)
        team.score += 1
        if opp_team.penalties and strength in {"PP", "6x5"}:
            team.pp_goals += 1
            opp_team.penalties.remove(min(opp_team.penalties))  # power-play goal ends a minor
        others = [p for p in self.lineups[side].skaters if p.card_id != shooter.card_id]
        assists: list[str] = []
        n_assists = 0 if self.rng.random() < 0.08 else (1 if self.rng.random() < 0.3 else 2)
        for _ in range(n_assists):
            if not others:
                break
            helper = _weighted_choice(self.rng, others, [passer_weight(p) for p in others])
            assists.append(_display_name(helper))
            others = [p for p in others if p.card_id != helper.card_id]
        self.events.append(
            SimEvent(
                minute + 0.15 + 0.85 * self.rng.random(),
                "goal",
                side,
                _display_name(shooter),
                tuple(assists),
                strength,
                self.score(),
            )
        )
        if team.goalie_pulled and team.score >= opp_team.score:
            team.goalie_pulled = False
        if overtime:
            self.state.winner = side
            self.state.decided_in = "OT"

    def maybe_penalty(self, side: Side, minute: int) -> None:
        team, opp_team = self.state.team(side), self.state.team(side.other)
        if len(team.penalties) >= 2:
            return
        prob = PENALTY_PER_MIN * PENALTY_MULT[self.tactics[side]]
        if self.rng.random() < prob:
            offender = self.rng.choice(self.lineups[side].skaters)
            start = minute + 0.15 * self.rng.random()
            team.penalties.append(round(start + PENALTY_MINUTES, 4))  # absolute end time
            team.penalties_taken += 1
            opp_team.pp_opportunities += 1
            self.events.append(SimEvent(start, "penalty", side, _display_name(offender)))

    def maybe_pull_goalie(self, minute: int) -> None:
        last_minutes = REGULATION_SEGMENTS * SEGMENT_MINUTES - 2
        if minute < last_minutes:
            return
        for side in Side:
            team, opp_team = self.state.team(side), self.state.team(side.other)
            deficit = opp_team.score - team.score
            if (
                not team.goalie_pulled
                and 1 <= deficit <= 2
                and self.tactics[side] is not Tactic.DEFENSE
                and not team.penalties
            ):
                team.goalie_pulled = True
                goalie = self.lineups[side].by_slot("G")
                self.events.append(
                    SimEvent(float(minute), "goalie_pulled", side, _display_name(goalie))
                )

    def advance_time(self, minute: int, overtime: bool) -> None:
        for side in Side:
            team = self.state.team(side)
            tactic = self.tactics[side]
            fatigue = FATIGUE_PER_MIN * FATIGUE_MULT[tactic] * (1.15 - self.ratings[side].stamina)
            if len(team.penalties) > len(self.state.team(side.other).penalties):
                fatigue *= 1.3  # killing a penalty is exhausting
            if overtime:
                fatigue *= 1.3
            valve = self.gear[side].get("pressure_valve")
            if valve and tactic is Tactic.PRESSURE:
                fatigue *= 1 - GEAR_PRESSURE_FATIGUE[valve]
            if self.captain[side]:
                fatigue *= IRON_CAPTAIN_FATIGUE
            team.fatigue = min(0.95, team.fatigue + fatigue)
            now = minute + 1.0
            for end in [p for p in team.penalties if p <= now]:
                team.penalties.remove(end)
                self.events.append(SimEvent(end, "penalty_end", side))


def simulate_segment(
    state: MatchState,
    home: Lineup,
    away: Lineup,
    home_tactic: Tactic,
    away_tactic: Tactic,
    seed: int,
    abilities: Collection[Side] = (),
) -> SegmentResult:
    """Play the next segment. Returns a NEW state; the input state is not modified.
    `abilities`: sides that switched their HYPER ability on for this segment."""
    if state.finished:
        raise ValueError("Match is already finished")
    new_state = copy.deepcopy(state)
    index = new_state.segment_index
    rng = segment_rng(seed, index)
    sim = _SegmentSim(
        new_state,
        {Side.HOME: home, Side.AWAY: away},
        {Side.HOME: home_tactic, Side.AWAY: away_tactic},
        rng,
        abilities,
    )
    if new_state.phase is Phase.REGULATION:
        sim.run_regulation(index)
        new_state.segment_index += 1
        if new_state.segment_index >= REGULATION_SEGMENTS:
            for side in Side:
                new_state.team(side).goalie_pulled = False
            if new_state.home.score != new_state.away.score:
                _finish(new_state, "REG")
            else:
                new_state.phase = Phase.OVERTIME
    elif new_state.phase is Phase.OVERTIME:
        sim.run_overtime()
        new_state.segment_index += 1
        if new_state.winner is not None:
            new_state.phase = Phase.FINISHED
        else:
            sim.events.extend(_shootout(new_state, home, away, segment_rng(seed, index, "so")))
    for side in Side:
        team = new_state.team(side)
        team.fatigue = round(team.fatigue * (1 - FATIGUE_RECOVERY), 6)
    events = _with_running_score(
        sorted(sim.events, key=lambda e: e.minute), (state.home.score, state.away.score)
    )
    return SegmentResult(index, home_tactic, away_tactic, events, new_state)


def _with_running_score(events: list[SimEvent], start: tuple[int, int]) -> tuple[SimEvent, ...]:
    """Recompute the score shown with each event in chronological order."""
    home, away = start
    out: list[SimEvent] = []
    for e in events:
        if e.kind == "goal":
            home += e.side is Side.HOME
            away += e.side is Side.AWAY
            e = dataclasses.replace(e, score=(home, away))
        elif e.kind == "save":
            e = dataclasses.replace(e, score=(home, away))
        out.append(e)
    return tuple(out)


def _finish(state: MatchState, decided_in: str) -> None:
    state.phase = Phase.FINISHED
    state.decided_in = decided_in
    if state.home.score > state.away.score:
        state.winner = Side.HOME
    elif state.away.score > state.home.score:
        state.winner = Side.AWAY


def _shootout(state: MatchState, home: Lineup, away: Lineup, rng: random.Random) -> list[SimEvent]:
    events: list[SimEvent] = []
    lineups = {Side.HOME: home, Side.AWAY: away}
    shooters = {
        side: sorted(lineups[side].skaters, key=shootout_skill, reverse=True)[:3] for side in Side
    }
    goalies = {
        side: team_ratings(lineups[side]).goalie
        + GEAR_OT_GOALIE.get(lineups[side].gear.get("boiler_mask", 0), 0)
        for side in Side
    }
    order = [Side.HOME, Side.AWAY] if rng.random() < 0.5 else [Side.AWAY, Side.HOME]
    goals = {Side.HOME: 0, Side.AWAY: 0}
    minute = REGULATION_SEGMENTS * SEGMENT_MINUTES + OT_MINUTES
    max_rounds = 30
    decided = False
    for round_no in range(max_rounds):
        for position, side in enumerate(order):
            shooter = shooters[side][round_no % 3]
            p = 0.32 * (shootout_skill(shooter) / 75) ** 2 * (75 / goalies[side.other]) ** 2
            p = min(0.6, max(0.12, p))
            scored = rng.random() < p
            goals[side] += int(scored)
            events.append(
                SimEvent(
                    minute + (round_no * 2 + position + 1) / 100,
                    "shootout_goal" if scored else "shootout_miss",
                    side,
                    _display_name(shooter),
                    score=(goals[Side.HOME], goals[Side.AWAY]),
                )
            )
            if round_no < 3:
                taken = {s: round_no + (1 if order.index(s) <= position else 0) for s in Side}
                left = {s: 3 - taken[s] for s in Side}
                if (
                    goals[Side.HOME] > goals[Side.AWAY] + left[Side.AWAY]
                    or goals[Side.AWAY] > goals[Side.HOME] + left[Side.HOME]
                ):
                    decided = True
                    break
        if decided or (round_no >= 2 and goals[Side.HOME] != goals[Side.AWAY]):
            break
    state.home.shootout_goals = goals[Side.HOME]
    state.away.shootout_goals = goals[Side.AWAY]
    if goals[Side.HOME] == goals[Side.AWAY]:  # practically unreachable; keep deterministic
        goals[order[0]] += 1
    winner = Side.HOME if goals[Side.HOME] > goals[Side.AWAY] else Side.AWAY
    state.team(winner).score += 1  # shootout winner gets the deciding goal in the final score
    state.phase = Phase.FINISHED
    state.winner = winner
    state.decided_in = "SO"
    return events


def replay(
    seed: int,
    home: Lineup,
    away: Lineup,
    tactics: Sequence[tuple],
) -> tuple[MatchState, list[SegmentResult]]:
    """Recompute a whole match from its seed, lineups and the tactics of every segment.
    An item is (home tactic, away tactic) or (home, away, sides with the ability on)."""
    state = new_match_state()
    results: list[SegmentResult] = []
    for item in tactics:
        if state.finished:
            break
        home_tactic, away_tactic = item[0], item[1]
        abilities = item[2] if len(item) > 2 else ()
        result = simulate_segment(state, home, away, home_tactic, away_tactic, seed, abilities)
        results.append(result)
        state = result.state
    return state, results
