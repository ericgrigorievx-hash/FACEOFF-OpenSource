"""Team strength derived from cards: position fit, chemistry, attack, defense, goalie."""

from __future__ import annotations

from dataclasses import dataclass

from hockey_bot.sim.types import DEFENSE_SLOTS, FORWARD_SLOTS, Lineup, PlayerCard

_FORWARDS = {"LW", "C", "RW"}
_DEFENSE = {"LD", "RD", "D"}


def position_fit(slot: str, position: str) -> float:
    """Multiplier for a card playing in a lineup slot (1.0 = natural position)."""
    if slot == "G" or position == "G":
        return 1.0 if slot == position else 0.0
    if slot == position or (position == "D" and slot in DEFENSE_SLOTS):
        return 1.0
    if slot in _FORWARDS and position in _FORWARDS:
        return 0.97 if {slot, position} == {"LW", "RW"} else 0.95
    if slot in _DEFENSE and position in _DEFENSE:
        return 0.97
    return 0.85


def chemistry(lineup: Lineup) -> float:
    """Small bonus for players from the same club and for a single-league line."""
    players = lineup.players
    same_club_pairs = sum(
        1 for i, a in enumerate(players) for b in players[i + 1 :] if a.club and a.club == b.club
    )
    bonus = min(0.04, 0.01 * same_club_pairs)
    leagues = {p.league for p in players if p.league}
    if len(leagues) == 1:
        bonus += 0.01
    return 1.0 + bonus


def _eff(player: PlayerCard, key: str) -> float:
    return player.stats[key] * position_fit(player.slot, player.position)


def _avg(values: list[float]) -> float:
    return sum(values) / len(values)


@dataclass(frozen=True, slots=True)
class TeamRatings:
    attack: float
    defense: float
    goalie: float
    stamina: float  # 0..1
    chemistry: float

    @property
    def line_strength(self) -> float:
        """Single number shown to players: overall strength of the line."""
        return round((self.attack + self.defense + self.goalie) / 3, 1)


def team_ratings(lineup: Lineup) -> TeamRatings:
    forwards = [lineup.by_slot(s) for s in FORWARD_SLOTS]
    defense = [lineup.by_slot(s) for s in DEFENSE_SLOTS]
    goalie = lineup.by_slot("G")
    chem = chemistry(lineup)

    f_attack = _avg(
        [
            0.35 * _eff(p, "SHT")
            + 0.25 * _eff(p, "HND")
            + 0.25 * _eff(p, "PAS")
            + 0.15 * _eff(p, "SKT")
            for p in forwards
        ]
    )
    d_attack = _avg(
        [0.4 * _eff(p, "PAS") + 0.3 * _eff(p, "SHT") + 0.3 * _eff(p, "SKT") for p in defense]
    )
    d_defense = _avg(
        [0.45 * _eff(p, "DEF") + 0.3 * _eff(p, "PHY") + 0.25 * _eff(p, "SKT") for p in defense]
    )
    f_defense = _avg([0.6 * _eff(p, "DEF") + 0.4 * _eff(p, "PHY") for p in forwards])
    goalie_rating = 0.45 * goalie.ovr + 0.4 * goalie.stats["DEF"] + 0.15 * goalie.stats["PHY"]
    stamina = _avg([(p.stats["SKT"] + p.stats["PHY"]) / 200 for p in lineup.skaters])

    return TeamRatings(
        attack=(0.8 * f_attack + 0.2 * d_attack) * chem,
        defense=(0.65 * d_defense + 0.35 * f_defense) * chem,
        goalie=goalie_rating * (1 + (chem - 1) / 2),
        stamina=stamina,
        chemistry=chem,
    )


def shooter_weight(player: PlayerCard) -> float:
    base = 1.0 if player.slot in FORWARD_SLOTS else 0.45
    return base * max(1.0, _eff(player, "SHT")) ** 2


def passer_weight(player: PlayerCard) -> float:
    return max(1.0, _eff(player, "PAS")) ** 2


def shootout_skill(player: PlayerCard) -> float:
    return 0.6 * _eff(player, "SHT") + 0.4 * _eff(player, "HND")
