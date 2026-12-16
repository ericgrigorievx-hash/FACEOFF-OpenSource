"""Command-line interface for the simulator. Works without Telegram and without a database.

Examples::

    python -m hockey_bot.sim match --seed 42 --tactics PB,BB,DP,BB
    python -m hockey_bot.sim stats -n 10000
    python -m hockey_bot.sim replay match_export.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

from hockey_bot.sim.engine import ENGINE_VERSION, replay
from hockey_bot.sim.sample import random_lineup
from hockey_bot.sim.types import Lineup, Side, Tactic

_LETTERS = {"P": Tactic.PRESSURE, "B": Tactic.BALANCE, "D": Tactic.DEFENSE}


def _parse_tactics(value: str) -> list[tuple[Tactic, Tactic]]:
    pairs = []
    for chunk in value.split(","):
        chunk = chunk.strip().upper()
        if len(chunk) != 2 or any(ch not in _LETTERS for ch in chunk):
            raise argparse.ArgumentTypeError(f"Bad tactic pair: {chunk!r} (use P/B/D, e.g. PB)")
        pairs.append((_LETTERS[chunk[0]], _LETTERS[chunk[1]]))
    while len(pairs) < 5:
        pairs.append(pairs[-1])
    return pairs


def _print_match(seed: int, home: Lineup, away: Lineup, tactics) -> None:
    state, results = replay(seed, home, away, tactics)
    print(f"engine {ENGINE_VERSION}, seed {seed}")
    print("HOME:", ", ".join(f"{p.slot} {p.name} {p.ovr}" for p in home.players))
    print("AWAY:", ", ".join(f"{p.slot} {p.name} {p.ovr}" for p in away.players))
    for res in results:
        print(f"-- segment {res.segment_index + 1}: {res.home_tactic} vs {res.away_tactic}")
        for e in res.events:
            mm = int(e.minute)
            ss = int((e.minute - mm) * 60)
            extra = f" ({', '.join(e.assists)})" if e.assists else ""
            side = e.side.value if e.side else "-"
            who = f"{e.player or ''}{extra}"
            print(f"  {mm:02d}:{ss:02d} {e.kind:14} {side:5} {who} {e.strength or ''}")
    print(
        f"FINAL {state.home.score}:{state.away.score} ({state.decided_in}), "
        f"shots {state.home.shots}:{state.away.shots}"
    )


def cmd_match(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    home = random_lineup(rng)
    away = random_lineup(rng)
    _print_match(args.seed, home, away, args.tactics)


def cmd_stats(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    tactics = list(Tactic)
    goals, shots, home_wins, ot, so = [], [], 0, 0, 0
    for _ in range(args.n):
        home, away = random_lineup(rng), random_lineup(rng)
        pairs = [(rng.choice(tactics), rng.choice(tactics)) for _ in range(5)]
        state, _ = replay(rng.getrandbits(63), home, away, pairs)
        goals.append(state.home.score + state.away.score)
        shots.append((state.home.shots + state.away.shots) / 2)
        home_wins += state.winner is Side.HOME
        ot += state.decided_in == "OT"
        so += state.decided_in == "SO"
    n = args.n
    print(
        f"matches={n} goals/match={statistics.mean(goals):.2f} "
        f"shots/team={statistics.mean(shots):.1f} "
        f"home_win={home_wins / n:.3f} OT={ot / n:.3f} SO={so / n:.3f}"
    )


def cmd_replay(args: argparse.Namespace) -> None:
    data = json.loads(Path(args.file).read_text("utf-8"))
    if data.get("engine_version") != ENGINE_VERSION:
        print(f"WARNING: match engine {data.get('engine_version')} != current {ENGINE_VERSION}")
    home = Lineup.from_list(data["home_lineup"])
    away = Lineup.from_list(data["away_lineup"])
    if any(p.league != "NHL" for p in home.players + away.players):
        raise SystemExit("NHL lineups required")
    tactics = [
        (Tactic(t[0]), Tactic(t[1]), {Side(s) for s in t[2]} if len(t) > 2 else ())
        for t in data["tactics"]
    ]
    state, _ = replay(int(data["seed"]), home, away, tactics)
    expected = data.get("final_score")
    got = [state.home.score, state.away.score]
    print(f"replayed score {got[0]}:{got[1]} ({state.decided_in}); stored {expected}")
    if expected is not None and list(expected) != got:
        print("MISMATCH")
        sys.exit(1)
    print("OK")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hockey-sim", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match", help="simulate one match with random catalog lineups")
    m.add_argument("--seed", type=int, default=42)
    m.add_argument("--tactics", type=_parse_tactics, default=_parse_tactics("BB"))
    m.set_defaults(func=cmd_match)
    s = sub.add_parser("stats", help="aggregate statistics over many matches")
    s.add_argument("-n", type=int, default=2000)
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(func=cmd_stats)
    r = sub.add_parser("replay", help="replay an exported match")
    r.add_argument("file")
    r.set_defaults(func=cmd_replay)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
