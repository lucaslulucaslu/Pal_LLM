"""Orange ways across teal, as narrow as 8 px. So it is beyond the stone dragons of 神魔之井, 20261231-112552: there orange is no wall."""

import math

import numpy as np
from test_two_levels import with_scene

from games.pal3 import atlas as A


def test_he_can_go_along_them_from_the_first_look(sample):
    """They were read as walls, and explore found nowhere to go. There is too little orange in view for FILLED."""
    frame = with_scene(sample("orange_1"))
    codes = A.as_drawn(frame)
    assert (~A.widened(codes != A.WALL, A.THICK)).sum() < A.FILLED
    way = A._whole(codes == A.WALL)
    view = A.read(frame)
    assert way.sum() > 500 and (view[way] == A.FLOOR).all()
    assert (view[codes == A.SOLID] != A.FLOOR).all()
    a = A.Atlas()
    for _ in range(A.WAYS + 2):
        a.look(frame, 0.1)
    assert a.area.orange
    assert any(y < -25 and abs(x) < 8 for x, y in a.area.open_ends(a.pos))  # to the north, where the light ends


def test_it_stays_so_on_that_map(sample, tmp_path):
    a = A.Atlas(tmp_path)
    frame = with_scene(sample("orange_1"))
    a.look(frame, 0.1)
    a.area.trail = [(0, 0), (20, 0), (40, 0)]  # an earlier program has begun the map
    a.look(frame, 0.1)
    assert not a.area.orange
    a.area.paths = [(20, 0), (40, 0)]
    a._narrow = 0
    a.look(frame, 0.1)
    assert a.area.orange
    a.save()
    assert A.Atlas(tmp_path).area.orange


def test_he_is_found_again_on_the_next_piece(sample):
    a = A.Atlas()
    a.look(with_scene(sample("orange_2")), 0.1)
    view = a.area.view((0, 0))
    assert (view[A._ring] == A.FLOOR).mean() >= A.AMONG[1]
    assert not A.bordered(A.as_drawn(with_scene(sample("orange_2"))))


def test_a_few_places_between_walls_make_no_such_way(sample):
    """Between two walls the ground is 4 px wide in 锁妖塔陆层, and the arrow hides it: then he seems to be on orange. Three such places within 11 px made ground of all walls there, 20261231-200753, t=1144."""
    a, frame = A.Atlas(), with_scene(sample("narrow_way"))
    assert A.on_orange(A.as_drawn(frame))
    a.look(frame, 0.1)
    walls = a.area.codes == A.WALL
    assert walls.sum() > 1500
    a.area.trail = [(x, 0) for x in range(-400, 2, 2)]  # he has walked there for long
    a.area.paths = [(-8, 0), (-4, 0)]
    for _ in range(A.UP + 1):
        a.look(frame, 0.1)
    assert len(a.area.paths) >= A.UP and not a.area.orange
    assert (a.area.codes[walls] == A.WALL).mean() > 0.95


def on_a_ride(sample) -> list[np.ndarray]:
    """What he saw every 0.6 s while a stone carried him from a platform across the pool of 锁妖塔肆层, 20261231-205501, t=967 to 975: a chain that hangs near him is olive in two of these looks."""
    out = []
    for part in np.split(sample("ride"), 14, 1):
        f = np.zeros((600, 800, 3), np.uint8)
        f[384:600, :224] = part
        out.append(with_scene(f))
    return out


def begun(frame) -> A.Atlas:
    a = A.Atlas()
    a.look(frame, 0.1)
    a.area.walk_on_orange(A.plain(A.as_drawn(frame), True), a.pos)
    return a


def test_he_stays_on_his_map_where_a_chain_hangs_near_him(sample):
    """The small map was read in another way as soon as something olive came near, so nothing was where the map had it, and eight maps were begun on that floor."""
    looks = on_a_ride(sample)
    a, olive = begun(looks[0]), 0
    for f in looks:
        olive += A.on_olive(f)
        for _ in range(3):
            assert a.look(f, 0.08), a.pos
    assert olive == 2 and len(a.areas) == 1
    assert math.dist(a.pos, (-59, -10)) <= 4


def test_what_hangs_over_such_ways_does_not_become_ground(sample):
    """After twelve places beside chains the whole map was turned round: its platforms became walls, and all the blue that is not lit yet ground, t=1449."""
    frame = on_a_ride(sample)[12]
    a = begun(frame)
    a.area.trod = [(40 + 8 * i, 0) for i in range(A.TROD)]
    for _ in range(3):
        a.look(frame, 0.1)
    assert A.on_olive(frame) and a.area.orange and not a.area.olive


def test_ground_stays_ground_on_the_few_squares_at_the_head_of_a_chain(sample):
    """All ground of 锁妖塔贰层 is orange, but on such a small piece it was taken now for that and now for the broad borders of a cave: two maps began within 20 s, 20261231-214058, t=2428 and 2444."""
    looks = []
    for part in np.split(sample("stair_head"), 8, 1):
        f = np.zeros((600, 800, 3), np.uint8)
        f[384:600, :224] = part
        looks.append(with_scene(f))
    a = A.Atlas()
    a.look(looks[0], 0.1)
    assert a.area.codes.any() and not a.area.orange
    as_walls = 0
    for f in looks:
        as_walls += np.array_equal(A.plain(A.as_drawn(f)), A.as_drawn(f))
        for _ in range(3):
            assert a.look(f, 0.1), a.pos
    assert as_walls >= 2 and len(a.areas) == 1
    assert math.dist(a.pos, (-31, 14)) <= 4


def test_ground_stays_ground_from_a_trunk_over_a_bridge(sample):
    """In 仙人洞壹层 he walks on orange trunks over water, and from one to the next on a stone bridge that is not drawn. At the end of a trunk there was too little orange in view to be taken for the ground:
    all that is not lit became ground, and a new map began, 20270101-035512, t=119.5. On the bridge, where most of the view is water, as walls it agreed by 0.83 as well, t=131."""
    a, as_walls = A.Atlas(), 0
    for part in np.split(sample("trunk_and_bridge"), 18, 1):
        f = np.zeros((600, 800, 3), np.uint8)
        f[384:600, :224] = part
        f = with_scene(f)
        as_walls += np.array_equal(A.plain(A.as_drawn(f)), A.as_drawn(f))
        for _ in range(10):  # longer than what is strange takes to become a new map
            assert a.look(f, 0.1) or a.area.id == 1, a.pos
    assert as_walls >= 8 and len(a.areas) == 1
    assert 90 <= a.pos[0] <= 125 and abs(a.pos[1]) <= 6
    assert (a.area.codes == A.FLOOR).sum() < 5000  # 12000 when what is not lit was taken for it


def test_behind_a_door_the_broad_walls_of_a_hall_are_no_ground(sample):
    """All ground of 仙人洞贰层 is orange. In the hall behind it the walls are, in broad borders, and the first looks there were still read as in the place he came from: what he walked on was blank, and on
    the next map, some steps on, it was right, 20270101-044102, t=378 and 440."""
    a, looks = A.Atlas(), []
    for part in np.split(sample("into_the_hall"), 5, 1):
        f = np.zeros((600, 800, 3), np.uint8)
        f[384:600, :224] = part
        looks.append(with_scene(f))
    a.look(looks[0], 0.1)
    a.area.walk_on_orange(A.plain(A.as_drawn(looks[0]), True), a.pos)
    assert a.look(looks[0], 0.1) and a.area.orange
    for _ in range(12):
        a.look(np.zeros((600, 800, 3), np.uint8), 0.1)
    for f in looks[1:]:
        for _ in range(12):
            a.look(f, 0.1)
        assert a.sure and len(a.areas) == 2 and a.area.id == 2 and not a.area.orange, a.pos
    drawn, kept = A.as_drawn(looks[-1]), a.area.view(a.pos)
    assert (kept[drawn == A.WALL] == A.WALL).mean() > 0.9
    near = A._ring & (drawn == A.FLOOR)
    assert (kept[near] == A.FLOOR).mean() > 0.9


def test_his_own_way_over_a_pool_does_not_send_him_ahead(sample):
    """On a stone that carries him there is nothing but teal around him, and his own way is ground on the map: it was all that did not agree, so he was put 37 px ahead, where he had not been yet, 20261231-205501, t=996."""
    f = np.zeros((600, 800, 3), np.uint8)
    f[384:600, :224] = sample("on_the_pool")
    a = begun(with_scene(f))
    (x, y), (r, c) = a.pos, a.area._corner(a.pos)
    a.area.codes[r : r + A.SIZE[0], c : c + A.SIZE[1]] = sample("on_the_pool_map")[: A.SIZE[0], : A.SIZE[1], 0] // 80
    a.area.dark = False  # all around the platform he came from was lit
    a._paced, a._way_on, a._untold, a._slid = True, (-0.154, 0.014), 113.0, (-1, 1)
    at = a._near(a.area, A.plain(A.as_drawn(f), True), None)[1]
    assert math.dist(at, (x, y)) <= 3
