from itertools import permutations
import pytest
from scheduling.model_core import LexicographicObjective
from scheduling.thesis_selection import RoundArchive, Entry, strictly_better


def option(risk, time):
    return Entry(LexicographicObjective(risk, time), None, (risk, time))


def test_zero_shortfall_excludes_even_tiny_positive_shortfalls():
    for order in permutations([option(0, 100), option(.005, 80), option(1e-13, 25), option(0, 110)]):
        archive = RoundArchive(.01)
        for item in order:
            archive.consider(item)
        assert archive.select().key == (0., 100.)
        assert archive.best.key == (0., 100.)


def test_search_is_strict_and_final_choice_uses_only_round_minimum():
    items = [option(.01, 100), option(.018, 80), option(.026, 50), option(.02, 80)]
    assert strictly_better(items[0].objective, items[1].objective)
    for order in permutations(items):
        a = RoundArchive(.01)
        for item in order:
            a.consider(item)
        assert a.best.key == a.current.key == (.01, 100)
        assert a.select().key == (.018, 80)
        assert len(a.front) == 3
        a.current = items[2]
        assert a.consider(items[1])
        assert a.best.key == (.01, 100)
    with pytest.raises(ValueError):
        RoundArchive(.01).select()
    with pytest.raises(ValueError):
        RoundArchive(float("nan"))
