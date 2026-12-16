"""Helpers to build lineups from the card catalog (used by the CLI, tests and balance runs)."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from hockey_bot.sim.types import SLOTS, STAT_KEYS, Lineup, PlayerCard


@lru_cache(maxsize=4)
def load_catalog(path: str | None = None) -> dict[str, Any]:
    return json.loads(Path(path or Path(__file__).with_name("cards.json")).read_text("utf-8"))


def card_to_player(card: Mapping[str, Any], slot: str, level: int = 0) -> PlayerCard:
    cap = 99
    return PlayerCard(
        card_id=str(card["id"]),
        name=str(card["last_name"]).title(),
        position=str(card["position"]),
        slot=slot,
        ovr=min(cap, int(card["base_ovr"]) + level),
        stats={key: min(cap, int(card["stats"][key]) + level) for key in STAT_KEYS},
        club=str(card.get("club", "")),
        league=str(card.get("league", "")),
    )


def random_lineup(
    rng: random.Random,
    collection: str = "default",
    level: int = 0,
    max_ovr: int | None = None,
) -> Lineup:
    cards = [
        c for c in load_catalog()["cards"] if c["collection"] == collection and c["league"] == "NHL"
    ]
    if max_ovr is not None:
        cards = [c for c in cards if c["base_ovr"] <= max_ovr]
    players = []
    for slot in SLOTS:
        pool = [
            c
            for c in cards
            if c["position"] == slot or (slot in ("LD", "RD") and c["position"] == "D")
        ]
        players.append(card_to_player(rng.choice(pool), slot, level))
    return Lineup(tuple(players))


def flat_lineup(ovr: int, name_prefix: str = "P", club: str = "") -> Lineup:
    """Synthetic lineup where every stat equals `ovr` (for controlled experiments)."""
    return Lineup(
        tuple(
            PlayerCard(
                card_id=f"{name_prefix}-{slot}",
                name=f"{name_prefix}{slot}",
                position=slot,
                slot=slot,
                ovr=ovr,
                stats={key: ovr for key in STAT_KEYS},
                club=club,
            )
            for slot in SLOTS
        )
    )
