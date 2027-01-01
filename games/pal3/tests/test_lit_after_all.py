"""A place that was taken for one that lights up only around him, although all of it is drawn from the first. The gate of 神界, 20261231-135002 and 20261231-143619."""

from fake_pal3 import place
from test_pal3_kit import view

from games.pal3 import atlas as A

HALL = place([(100, 120, 560, 240)], rocks=40)


def walk(a: A.Atlas, *xs: int) -> None:
    for x in xs:
        assert a.take(view(HALL, x, 180)), x


def after_the_dark() -> A.Atlas:
    """He has walked in the middle of the hall, taken for dark; now it is known that it is not."""
    a = A.Atlas()
    walk(a, 300)
    a.area.dark = True
    a.area.codes[:] = A.UNSEEN
    a._stand(view(HALL, 300, 180), a.area, (0, 0))
    for x in range(303, 331, 3):
        a._stand(view(HALL, x, 180), a.area, (x - 300, 0))
    assert a.area.dark and a.area.unlit >= {(0, 0), (30, 0)}
    a.area.dark = False
    return a


def west(a: A.Atlas) -> list:
    return [p for p in a.area.open_ends(a.pos) if p[0] < 0]


def test_what_was_left_out_while_it_was_dark_has_not_been_seen():
    a = after_the_dark()
    walk(a, *range(333, 372, 3))
    assert (a.area.view((0, 0))[A.HERO[0], :30] == A.UNSEEN).all() and any(abs(y) < 30 for _, y in west(a)), a.area.open_ends(a.pos)
    a.area.unlit.clear()  # as it was before: only the corners were left, which he had not been near enough to
    assert not any(abs(y) < 30 for _, y in west(a))


def test_once_he_has_been_there_again_nothing_is_left():
    a = after_the_dark()
    walk(a, *range(327, 230, -3))
    assert not (a.area.view((0, 0)) == A.UNSEEN)[A.HERO[0] - 60 : A.HERO[0] + 60, 20:].any() and all(p[0] < -100 for p in west(a)), west(a)


def test_it_is_kept_with_the_map(tmp_path):
    a = after_the_dark()
    a.folder = tmp_path
    a.save()
    b = A.Atlas(tmp_path)
    assert b.areas[a.area.id].unlit == a.area.unlit & set(a.area.trail) and len(b.areas[a.area.id].unlit) > 5


def test_it_goes_with_the_map_that_becomes_a_part_of_another():
    a, b = after_the_dark().area, A.Area(2, trail=[(0, 0)])
    b.absorb(a, (7, 3))
    assert (7, 3) in b.unlit and (37, 3) in b.unlit and (0, 0) not in b.unlit


def test_where_it_was_never_dark_nothing_changes():
    a = A.Atlas()
    walk(a, *range(300, 372, 3))
    assert not a.area.unlit and not (a.area.view((0, 0))[A.HERO[0], 5:] == A.UNSEEN).any()
