import pytest

from promptshield.generator.geometry import VIEWPORT, contains, inside_viewport, union_outward


def test_union_rounds_outward():
    assert union_outward([(10.4, 5.6, 20.2, 10.1)]) == (10, 5, 21, 11)


def test_union_of_two_lines():
    assert union_outward([(0, 0, 50, 10), (0, 12, 30, 10)]) == (0, 0, 50, 22)


def test_union_rejects_empty():
    with pytest.raises(ValueError):
        union_outward([])


def test_contains_inclusive_edges():
    assert contains((0, 0, 10, 10), (0, 0, 10, 10))
    assert not contains((0, 0, 10, 10), (1, 1, 10, 10))


def test_inside_viewport():
    assert VIEWPORT == (1280, 800)
    assert inside_viewport((0, 0, 1280, 800))
    assert not inside_viewport((1, 0, 1280, 800))
    assert not inside_viewport((-1, 0, 10, 10))
