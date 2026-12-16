"""Plain data types of the match simulator. No Telegram, no database."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

STAT_KEYS: tuple[str, ...] = ("SKT", "SHT", "PAS", "HND", "DEF", "PHY")
SLOTS: tuple[str, ...] = ("LW", "C", "RW", "LD", "RD", "G")
FORWARD_SLOTS = ("LW", "C", "RW")
DEFENSE_SLOTS = ("LD", "RD")


class Tactic(StrEnum):
    PRESSURE = "pressure"
    BALANCE = "balance"
    DEFENSE = "defense"


class Side(StrEnum):
    HOME = "home"
    AWAY = "away"

    @property
    def other(self) -> Side:
        return Side.AWAY if self is Side.HOME else Side.HOME


class Phase(StrEnum):
    REGULATION = "regulation"
    OVERTIME = "overtime"
    FINISHED = "finished"


@dataclass(frozen=True, slots=True)
class PlayerCard:
    """A card placed into a lineup slot, with level bonuses already applied."""

    card_id: str
    name: str
    position: str  # natural position from the card: LW, C, RW, LD, RD, D, G
    slot: str  # slot in the lineup: LW, C, RW, LD, RD, G
    ovr: int
    stats: Mapping[str, int]
    club: str = ""
    league: str = ""
    gear: str = ""  # event equipment "code:tier" (team-wide effect), "" for none
    # the card picture only (the opponent's line before a match); never read by the simulation
    template: str = ""
    level: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["stats"] = dict(self.stats)
        if not self.gear:
            data.pop("gear")  # old matches and gear-free lines keep their stored shape
        if not self.template:
            data.pop("template")
            data.pop("level")
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlayerCard:
        return cls(
            card_id=str(data["card_id"]),
            name=str(data["name"]),
            position=str(data["position"]),
            slot=str(data["slot"]),
            ovr=int(data["ovr"]),
            stats={key: int(data["stats"][key]) for key in STAT_KEYS},
            club=str(data.get("club", "")),
            league=str(data.get("league", "")),
            gear=str(data.get("gear", "")),
            template=str(data.get("template", "")),
            level=int(data.get("level", 0)),
        )


@dataclass(frozen=True, slots=True)
class Lineup:
    """Exactly one player per slot (LW, C, RW, LD, RD, G)."""

    players: tuple[PlayerCard, ...]

    def __post_init__(self) -> None:
        slots = sorted(p.slot for p in self.players)
        if slots != sorted(SLOTS):
            raise ValueError(f"Lineup must fill slots {SLOTS}, got {slots}")
        goalie = self.by_slot("G")
        if goalie.position != "G":
            raise ValueError("Only a goalie can play in the G slot")
        for player in self.players:
            if player.slot != "G" and player.position == "G":
                raise ValueError("A goalie cannot play as a skater")

    def by_slot(self, slot: str) -> PlayerCard:
        for player in self.players:
            if player.slot == slot:
                return player
        raise KeyError(slot)

    @property
    def skaters(self) -> tuple[PlayerCard, ...]:
        return tuple(p for p in self.players if p.slot != "G")

    @property
    def gear(self) -> dict[str, int]:
        """Worn equipment of the line: code -> tier (1..3)."""
        out: dict[str, int] = {}
        for p in self.players:
            if p.gear and ":" in p.gear:
                code, tier = p.gear.split(":", 1)
                out[code] = max(out.get(code, 0), int(tier))
        return out

    @property
    def average_ovr(self) -> float:
        return sum(p.ovr for p in self.players) / len(self.players)

    def to_list(self) -> list[dict[str, Any]]:
        return [p.to_dict() for p in self.players]

    @classmethod
    def from_list(cls, data: list[Mapping[str, Any]]) -> Lineup:
        return cls(tuple(PlayerCard.from_dict(item) for item in data))


@dataclass(slots=True)
class TeamState:
    score: int = 0
    shots: int = 0
    fatigue: float = 0.0
    penalties: list[float] = field(default_factory=list)  # absolute end minute per minor
    penalties_taken: int = 0
    pp_opportunities: int = 0
    pp_goals: int = 0
    goalie_pulled: bool = False
    shootout_goals: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TeamState:
        return cls(
            score=int(data["score"]),
            shots=int(data["shots"]),
            fatigue=float(data["fatigue"]),
            penalties=[float(v) for v in data["penalties"]],
            penalties_taken=int(data["penalties_taken"]),
            pp_opportunities=int(data["pp_opportunities"]),
            pp_goals=int(data["pp_goals"]),
            goalie_pulled=bool(data["goalie_pulled"]),
            shootout_goals=int(data.get("shootout_goals", 0)),
        )


@dataclass(slots=True)
class MatchState:
    """Full serializable state between segments."""

    segment_index: int = 0  # index of the NEXT segment to play
    clock: float = 0.0  # elapsed game minutes
    phase: Phase = Phase.REGULATION
    home: TeamState = field(default_factory=TeamState)
    away: TeamState = field(default_factory=TeamState)
    winner: Side | None = None
    decided_in: str | None = None  # "REG", "OT" or "SO"

    def team(self, side: Side) -> TeamState:
        return self.home if side is Side.HOME else self.away

    @property
    def finished(self) -> bool:
        return self.phase is Phase.FINISHED

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_index": self.segment_index,
            "clock": self.clock,
            "phase": self.phase.value,
            "home": self.home.to_dict(),
            "away": self.away.to_dict(),
            "winner": self.winner.value if self.winner else None,
            "decided_in": self.decided_in,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MatchState:
        return cls(
            segment_index=int(data["segment_index"]),
            clock=float(data["clock"]),
            phase=Phase(data["phase"]),
            home=TeamState.from_dict(data["home"]),
            away=TeamState.from_dict(data["away"]),
            winner=Side(data["winner"]) if data.get("winner") else None,
            decided_in=data.get("decided_in"),
        )


@dataclass(frozen=True, slots=True)
class SimEvent:
    """A visible match event. `minute` is elapsed game time in minutes."""

    minute: float
    kind: str  # goal, penalty, penalty_end, save, goalie_pulled, shootout_goal, shootout_miss
    side: Side | None
    player: str | None = None
    assists: tuple[str, ...] = ()
    strength: str | None = None  # EV, PP, SH, EN, 3x3
    score: tuple[int, int] | None = None  # (home, away) after the event

    def to_dict(self) -> dict[str, Any]:
        return {
            "minute": round(self.minute, 3),
            "kind": self.kind,
            "side": self.side.value if self.side else None,
            "player": self.player,
            "assists": list(self.assists),
            "strength": self.strength,
            "score": list(self.score) if self.score else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SimEvent:
        return cls(
            minute=float(data["minute"]),
            kind=str(data["kind"]),
            side=Side(data["side"]) if data.get("side") else None,
            player=data.get("player"),
            assists=tuple(data.get("assists") or ()),
            strength=data.get("strength"),
            score=tuple(data["score"]) if data.get("score") else None,  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class SegmentResult:
    segment_index: int
    home_tactic: Tactic
    away_tactic: Tactic
    events: tuple[SimEvent, ...]
    state: MatchState
