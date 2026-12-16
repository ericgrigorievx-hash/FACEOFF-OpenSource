"""NHL exhibition match against a computer opponent."""

import random
from dataclasses import dataclass

from hockey_bot.sim.engine import new_match_state, segment_label, simulate_segment
from hockey_bot.sim.sample import random_lineup
from hockey_bot.sim.types import Lineup, MatchState, Side, Tactic

TACTICS = {"p": Tactic.PRESSURE, "b": Tactic.BALANCE, "d": Tactic.DEFENSE}
LABELS = {"p": "Прессинг", "b": "Баланс", "d": "Защита"}


@dataclass(frozen=True)
class Match:
    seed: int
    home: Lineup
    away: Lineup
    state: MatchState
    last: str = ""

    @classmethod
    def start(cls, seed: int):
        rng = random.Random(seed)
        return cls(seed, random_lineup(rng), random_lineup(rng), new_match_state())

    def play(self, step: int, code: str):
        if self.state.finished or step != self.state.segment_index or code not in TACTICS:
            raise ValueError("Недоступный ход")
        bot = random.Random(f"{self.seed}/{step}").choice(tuple(TACTICS))
        segment = simulate_segment(
            self.state, self.home, self.away, TACTICS[code], TACTICS[bot], self.seed
        )
        return Match(
            self.seed,
            self.home,
            self.away,
            segment.state,
            f"Тактика · {LABELS[code]} / {LABELS[bot]}",
        )

    def screen(self):
        s = self.state
        lines = [
            "FACEOFF · НХЛ",
            f"Вы  {s.home.score} : {s.away.score}  Соперник",
            f"Броски  {s.home.shots} : {s.away.shots}",
            "",
        ]
        if self.last:
            lines.extend([self.last, ""])
        if s.finished:
            lines.append("Вы выиграли!" if s.winner == Side.HOME else "Соперник победил")
            lines.append({"REG": "Основное время", "OT": "Овертайм", "SO": "Буллиты"}[s.decided_in])
            lines.append("Новый матч — /start")
        else:
            lines.extend(
                ["Ваше звено", *(f"{p.slot} · {p.name} · {p.ovr}" for p in self.home.players)]
            )
            lines.extend(["", segment_label(s.segment_index), "Выберите тактику"])
        return "\n".join(lines)
