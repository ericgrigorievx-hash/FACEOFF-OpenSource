import pytest

from hockey_bot.match import Match
from hockey_bot.sim.__main__ import main
from hockey_bot.sim.sample import load_catalog


def test_catalog():
    cards = load_catalog()["cards"]
    assert len(cards) == 192
    assert {c["league"] for c in cards} == {"NHL"}
    with pytest.raises(SystemExit) as exc:
        main(["match", "--home-league", "other"])
    assert exc.value.code == 2


def test_match():
    for seed in range(20):
        game = Match.start(seed)
        assert len(game.home.players) == len(game.away.players) == 6
        assert all(p.league == "NHL" for p in game.home.players + game.away.players)
        with pytest.raises(ValueError):
            game.play(0, "side")
        for step in range(5):
            game = game.play(step, "b")
            with pytest.raises(ValueError):
                game.play(step, "b")
            if game.state.finished:
                break
        assert game.state.finished
        assert "/start" in game.screen()
