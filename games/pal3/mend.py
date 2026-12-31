"""Puts right, once, what an earlier program has kept wrong in its maps. Maps that are saved from now on are not touched.

- Ground that is orange all over was kept as one big wall.
- Beyond an exit the next place was sometimes taken for more of the one he had left, and drawn onto its map. Since it was on two maps
  then, he was found on neither, and more maps of it were begun.
- Where he turned up in another place because a saved game had been loaded, or because a scene had taken him there, an exit was noted down.
- What lies past the edge of the game's own map was kept as ground.
- What was drawn onto the wrong map made it look as if that place lit up only where he goes.
- Where the other place had been taken off a map, scraps of it and some steps in it were left.
- A dark place was sometimes taken for one that is lit, and all that was still dark in it kept as ground. That fitted no other map of the
  same place, so there were many of it.
- A town was taken for dark where its map was a bit off.
- After a scene in a dark place that was kept as lit another map of it was begun, with an exit to the same spot as the first.
- Broad walls were taken for ground that is orange all over, and the ground between them for blank: more maps of the same place, inside out.
- Where he had been sent elsewhere with the small map on the screen an exit was noted down, though a scene had taken him there.
- In a dark cave the light was taken to reach as far as on the river, and ground was kept all around that was only dark.
- Where he had been sent from one part of a dark place to another, each part was kept on a map of its own.
- A ledge that juts out over nothing was taken for a passage below it, and he for being down there.
- Whenever a room far from him lit up all at once on such ledges, or little was lit around him, another map of them was begun. And where he left them the
  first look at the next place was read as if he were still on them, so it had a map of its own."""

from __future__ import annotations

import math

import numpy as np

from pal_llm.pictures import widened

from .atlas import BEFORE, EDGE, ENOUGH, FAR, FLOOR, HERO, MOST, MUCH, SAME, SAME_EXIT, SIZE, SOLID, STEP, TWINS, UNSEEN, WALL, WALLS, YOUNG, Area, Atlas, Pos, _agree, _far, _lines, _wide, beyond, cut_off, plain

TRIED = 60  # steps that are looked up on the other map, all along his way as far as that one reaches; right at the exit both may have been drawn over each other again
AROUND, UNDER = 30, 4  # px around him that say which of two places a step was in, and in which there is ground to stand on
DARK = 0.75  # of the walls, on a map taken for dark: 0.81 and more on the north bank of 渝州, drawn onto the map of the south bank; 0.65 at most on the south bank itself
BOTH = 90  # px around the exit in which both places lie on top of each other: as far as he sees
COARSE = 4  # px of the grid on which it is told whose steps are nearer
VOTES = 25  # steps next to each other that decide together: a single one may not be told
PASSAGE = 0.3  # of his steps on a map of a lower level have walls right beside them: 0.78 and more on three such maps of 古藤林, 0.08 on the one of 蜀山故道 that was none
CRUMB = 5  # steps at most on a map that was begun because he was lost on his way for a moment
PIECE_OF = 0.7  # of what is marked on a piece of such ledges agrees with the map it is a part of: 0.72 and more on four pieces of 蜀山故道. That was up to 39 px from where the exit says, see SHIFT; the best place of ten other maps on their neighbours lay 183 px and more from it
PART = 0.9  # of his steps: if more of them are in the other place, that one is on the wrong map and not this
THROUGH = 8, 25, 150  # px near and far, degrees: he has walked right across the place, as he cannot where it leads out
PAST = 25, 60, 150  # the same where a scene took him there: he may come in 11 px from where it leads out, so farther off
LOOKS = 3  # places from which a map is looked for on the others
UNLIT = 5000  # px of walls and solid ground that he was never near: a dark place shows hardly any. 1407 at most on nine maps of dark places, 12043 and more on all others, even after 11 steps
ENDS = 0.6  # of his steps show on the map where the light ends: all of them on eight maps of dark places that were kept as lit, 0.28 at most on some 40 that were lit
WHOLE = 0.9  # of what is marked on a map of a dark place is known on the lit map that it is a part of: all of it in eight cases
PIECE = 0.75  # of its walls, and of its solid ground, are the same there, give or take 1 px: 0.87 and more in those eight cases, 0.62 at most in wrong places
FOUND = 0.45  # of its walls lie on the other map beside the same exit, give or take 2 px: 0.58 and more in 大渡口, where some were hard to read. 0.33 and 0.84 for stretches of a river that are not the same, but of those the other map knew only half
SCRAP = 700  # px that hang together, but not with the rest: 416 at most in what was left of another place, 1216 and more in rooms seen across a gap
TURNED = 0.5  # of the ground of a map lies on the walls of its neighbour, and of these walls on that ground: 0.68 and more on two maps that were inside out, 0.22 at most of the ground on 70 others
SHIFT = 48  # px it may lie off from what the exit says: he had walked on while he was lost, 39 px at most
GLIMPSED = 2  # steps at most on a map of a place of which he had but a glimpse, as in the store of 永安当 each time he was caught
RING, ABRUPT = 100, 3  # px of solid ground that end against ground with no wall between, where most do so within BAND px of each other, counted from his steps, and how many times more than in the BAND before: there the light ended.
# 275 to 334 px and 5.3 to 19 times in three caves of 九顶山, #15, #46 and #50, 35 to 37 px from his steps; 1.9 times at most on seven other maps with that light, of a river, towns and other caves
BAND = 4
BARE = 12  # px around a step with nothing drawn: it was in the other place. Wherever he has been there was something within 10


def mend(atlas: Atlas, known: int = 0) -> None:
    """`known`: the MENDED of the program that kept the maps."""
    if known < 7:
        _earlier(atlas, known)
    if known < 8:
        _unsend(atlas)
    if known < 9:
        for area in atlas.areas.values():
            _shorten(area)
    if known < 11:
        for area in [a for a in atlas.areas.values() if a.over in atlas.areas]:
            _lift(atlas, area)
        _read_again(atlas)
        for i in sorted(atlas.areas):  # each may be a piece of what the one before it has become a part of
            if i in atlas.areas:
                _rejoin(atlas, atlas.areas[i])
        _brush(atlas)
    for area in sorted(atlas.areas.values(), key=lambda a: -a.id):
        if area.id in atlas.areas and (part := atlas.part_of(area)):
            atlas.unite(*part)


def _earlier(atlas: Atlas, known: int) -> None:
    """What programs before the 7th have kept wrong. From 4 on only a lit place may have been taken for dark, or a dark one for lit;
    all the rest is right by then and would take most of a minute. From 6 on that is right as well, but broad walls may have been taken for ground."""
    if known >= 6:
        _join_turned(atlas)
        return
    if known >= 4:
        for area in atlas.areas.values():
            area.dark = area.dark and not _all_lit(area, True)
            _dim(area)
        _join_exits(atlas)
        _join_turned(atlas)
        return
    for area in atlas.areas.values():
        area.codes = plain(area.codes)
    for area in list(atlas.areas.values()):
        for p, (i, q) in list(area.exits.items()):
            if i in atlas.areas and (found := _drawn_on(area, p, atlas.areas[i], q)):
                _move(atlas, area, p, atlas.areas[i], *found)
    for area in atlas.areas.values():
        area.dark = area.dark and not _all_lit(area)
        _dim(area)
    for new in [a for a in atlas.areas.values() if a.dark]:  # before one that is lit is made a part of them
        _join_lit(atlas, new)
    for i in sorted(atlas.areas):  # the oldest first: as long as there are two of a place, it is found on neither
        new = atlas.areas[i]
        if new.name:  # the player knows it as a place of its own
            continue
        for p in _some(new):
            if atlas.join(new, p, new.view(p).copy()):
                break
    _join_exits(atlas)
    for area in atlas.areas.values():
        area.dark = area.dark and not _all_lit(area)
        _sweep(area)
    for area in atlas.areas.values():
        _tidy(atlas, area)
        past = _past_edge(area)  # this may make room, so before anything is taken from the map
        area.codes[past] = UNSEEN


def _plus(p: Pos, by: Pos) -> Pos:
    return p[0] + by[0], p[1] + by[1]


def _drawn_on(area: Area, p: Pos, other: Area, q: Pos) -> tuple[Pos, set[Pos], set[Pos]] | None:
    """Is `other`, to which the exit p leads, also drawn onto this map there? (how far it has to be moved, his steps that were in it,
    those of them where this place has been drawn over it again)."""
    moves = []
    ys, xs = np.nonzero(other.codes)
    (x0, y0), (x1, y1) = ((int(f(xs)) - other.origin[0], int(f(ys)) - other.origin[1]) for f in (np.min, np.max))
    by = q[0] - p[0], q[1] - p[1]
    # Of 2237 steps only 80 were on the north bank of 渝州: of 60 all along his way two were there, too few to tell.
    near = [t for t in area.trail if x0 <= t[0] + by[0] <= x1 and y0 <= t[1] + by[1] <= y1]
    for t in near[:: max(1, len(near) // TRIED)]:
        view = area.view(t).copy()
        at, _, n = other.fit(view, _plus(t, by), FAR, False)
        if n >= ENOUGH and _shows(area, view, other.view(at)):
            moves.append((at[0] - t[0], at[1] - t[1]))
    if len(moves) < 3:
        return None
    by = tuple(int(v) for v in np.median(moves, 0))
    part = lambda m, t, r=AROUND: m.view(t)[HERO[0] - r : HERO[0] + r + 1, HERO[1] - r : HERO[1] + r + 1]  # noqa: E731
    told, over = {}, set()
    for t in area.trail:
        a, b = part(area, t), part(other, _plus(t, by))
        if _agree(a, b)[1] >= ENOUGH:
            told[t] = _shows(area, a, b)
            if not told[t]:
                over.add(t)
                told[t] = bool((part(other, _plus(t, by), UNDER) == FLOOR).any() and not (part(area, t, UNDER) == FLOOR).any())
    if not told:
        return None
    known, inside = np.array(list(told)), np.array(list(told.values()))
    steps = {t for t in area.trail if inside[np.hypot(*(known - t).T).argsort()[:VOTES]].mean() > 0.5}
    return (by, steps, over & steps) if 0 < len(steps) < PART * len(set(area.trail)) else None


def _shows(area: Area, view: np.ndarray, there: np.ndarray) -> bool:
    """Is the view from this map the same place as `there`? If the map was taken for dark, no ground was drawn over the teal that was there
    before, so only the walls can tell."""
    if area.dark:
        return _lines(view, there) >= DARK
    return _agree(view, there)[0] >= SAME and _lines(view, there) >= WALLS


def _nearest(p: Pos, places) -> Pos:
    return min(places, key=lambda t: math.dist(t, p))


def _move(atlas: Atlas, area: Area, p: Pos, other: Area, by: Pos, steps: set[Pos], over: set[Pos]) -> None:
    """Take the other place off this map, and add what is new of it to its own."""
    for t in steps:  # make room first: this moves what lies around them
        area.view(t), other.view(_plus(t, by))
    x0, y0 = (np.array(steps_ := list(steps)).min(0) - (HERO[1], HERO[0])).tolist()
    x1, y1 = (np.array(steps_).max(0) - (HERO[1], HERO[0]) + (SIZE[1], SIZE[0])).tolist()
    for m, d in ((area, (0, 0)), (other, by)):
        m._room((x0 + d[0], y0 + d[1]))
        m._room((x1 + d[0], y1 + d[1]))
    past = _past_edge(other)  # this may make room as well
    r, c = y0 + area.origin[1], x0 + area.origin[0]
    here = area.codes[r : r + y1 - y0, c : c + x1 - x0]
    r, c = y0 + by[1] + other.origin[1], x0 + by[0] + other.origin[0]
    there = other.codes[r : r + y1 - y0, c : c + x1 - x0]
    blank = past[r : r + y1 - y0, c : c + x1 - x0]  # what is ground here is not the same as that
    seen, still = np.zeros((2, *here.shape), bool)
    for x, y in steps:
        r, c = y - HERO[0] - y0, x - HERO[1] - x0
        seen[r : r + SIZE[0], c : c + SIZE[1]] = True
        if (x, y) not in over:
            still[r : r + SIZE[0], c : c + SIZE[1]] = True
    seen = widened(seen, 2)  # between two steps he saw a bit more
    alike = np.zeros(here.shape, bool)
    for code in range(FLOOR, SOLID + 1):
        alike |= (here == code) & widened((there == code) & ~blank, 2)
    rows, cols = np.mgrid[y0:y1, x0:x1]
    both = np.hypot(cols - p[0], rows - p[1]) < BOTH
    spots = np.stack([rows[::COARSE, ::COARSE], cols[::COARSE, ::COARSE]], -1).astype(np.float32)
    far = [np.min([np.hypot(*np.moveaxis(spots - (t[1], t[0]), -1, 0)) for t in group], 0, initial=np.inf) for group in (set(area.trail) - steps, steps)]
    ours = np.kron(far[0] < far[1], np.ones((COARSE, COARSE), bool))[: here.shape[0], : here.shape[1]]  # nearer to a step in this place than to one in the other
    new = still & ~both & ~ours & (there == UNSEEN)
    there[new] = here[new]
    here[seen & ~(ours & ~alike)] = UNSEEN  # near his steps in this place what differs from the other one is of this one

    moved = lambda t: _nearest(t, area.trail) in steps  # noqa: E731
    if atlas.area is area and moved(atlas.pos):
        atlas.area, atlas.pos = other, _plus(atlas.pos, by)
    for m in atlas.areas.values():
        if m is not other:
            m.exits = {t: (other.id, _plus(to, by)) if i == area.id and moved(to) else (i, to) for t, (i, to) in m.exits.items()}
    gone = {t for t, (i, _) in area.exits.items() if i != other.id and moved(t)}
    other.exits |= {_plus(t, by): to for t, to in area.exits.items() if t in gone}
    area.exits = {t: to for t, to in area.exits.items() if t not in gone}
    other.marks |= {n: _plus(t, by) for n, t in area.marks.items() if moved(t)}
    area.marks = {n: t for n, t in area.marks.items() if not moved(t)}
    other.doors += [_plus(t, by) for t in area.doors if moved(t)]
    area.doors = [t for t in area.doors if not moved(t)]
    other.trail += [_plus(t, by) for t in area.trail if t in steps]
    area.trail = [t for t in area.trail if t not in steps]


def _all_lit(area: Area, ground: bool = False) -> bool:
    """Is far more drawn on this map than what he has been near? `ground`: ground as well. Walls may be there because a story had lit
    them, as 7900 px in 大渡口, but where it is dark ground far from him is never drawn; the town had 16900 px of it."""
    far = _far_off(area)
    return int((far & (area.codes > FLOOR)).sum()) >= UNLIT and (not ground or int((far & (area.codes == FLOOR)).sum()) >= UNLIT)


def _far_off(area: Area) -> np.ndarray:
    """What he has never been near."""
    for t in area.trail:  # make room first
        area.view(t)
    near = np.zeros(area.codes.shape, bool)
    for t in area.trail:
        r, c = area._corner(t)
        near[r : r + SIZE[0], c : c + SIZE[1]] |= _wide
    return ~near


def _dim(area: Area) -> None:
    """Was a dark place kept as lit? Then there is much ground far from him, 12600 px and more so far, and few walls, as on any map with few
    steps. In the dark there are none at all, or the light ends in what is there, as in `is_dark`."""
    if area.dark or not area.trail or _all_lit(area):
        return
    far = area.codes[_far_off(area)]
    if (far == FLOOR).sum() >= UNLIT and (not (far > FLOOR).any() or np.mean([cut_off(area.view(t)) for t in area.trail]) >= ENDS):
        area.dark = True
        _darken(area)


def _darken(area: Area) -> None:
    """Take away the ground that he was not near: it may just as well be dark. `_all_lit` has made room."""
    lit = np.zeros(area.codes.shape, bool)
    for t in area.trail:
        r, c = area._corner(t)
        lit[r : r + SIZE[0], c : c + SIZE[1]] |= _far <= area.lit
    area.codes[(area.codes == FLOOR) & ~lit] = UNSEEN


def _shorten(area: Area) -> None:
    """Was the light taken to reach farther than it does? Ground was drawn beyond it then, right from where the solid ground ends all around."""
    if not area.dark or area.lit <= MOST or not area.trail:
        return
    for t in area.trail:  # make room first
        area.view(t)
    off = np.full(area.codes.shape, area.lit + 1, np.int32)  # px to his nearest step
    for t in area.trail:
        r, c = area._corner(t)
        part = off[r : r + SIZE[0], c : c + SIZE[1]]
        np.minimum(part, _far, out=part)
    ground = np.pad(area.codes == FLOOR, 1)
    beside = ground[2:, 1:-1] | ground[:-2, 1:-1] | ground[1:-1, 2:] | ground[1:-1, :-2]
    ends = np.bincount(off[(area.codes == SOLID) & beside], minlength=area.lit + 2)[: area.lit + 1]
    rings = np.convolve(ends, np.ones(BAND, int))[: len(ends)]  # how many in the BAND px up to each
    at = MOST + int(rings[MOST:].argmax())
    if rings[at] >= RING and rings[at] >= ABRUPT * rings[at - BAND]:
        area.lit = at - EDGE
        _darken(area)


def _lift(atlas: Atlas, low: Area) -> None:
    """Did he never walk below there? In a real passage most of his steps have walls beside them, see LINING. Then all he did there was above."""
    if not low.trail or np.mean([low.lined(t) for t in low.trail]) >= PASSAGE:
        return
    upper, i = atlas.areas[low.over], low.id
    upper.trail += [t for t in low.trail if t not in upper.trail]
    upper.marks |= low.marks
    upper.exits |= {t: to for t, to in low.exits.items() if to[0] != upper.id}
    upper.links += low.links
    del atlas.areas[i]
    for area in atlas.areas.values():
        area.exits = {t: (upper.id if j == i else j, q) for t, (j, q) in area.exits.items() if not (j == i and area is upper)}
    if atlas.area is low:
        atlas.area = upper
    upper.under = Area(0, over=upper.id, codes=low.codes, origin=low.origin, dark=low.dark, lit=low.lit)  # what is drawn there is kept, as before he goes down


def _beside(atlas: Atlas, i: int) -> set[int]:
    """The maps to which an exit leads from this one, or the other way round."""
    return {j for j, _ in atlas.areas[i].exits.values()} | {a.id for a in atlas.areas.values() if any(j == i for j, _ in a.exits.values())}


def _read_again(atlas: Atlas) -> None:
    """A single look at a place where the ground is orange all over that has all of it as walls. Read as it should be, it is found on the map of that place; so are
    those begun right beside it, which had been found on both."""
    for area in [a for a in atlas.areas.values() if len(a.trail) == 1 and not (a.olive or a.over or a.dark)]:
        if area.id not in atlas.areas or (codes := plain(area.codes)) is area.codes:
            continue
        area.codes = codes
        for i in (area.id, *sorted(_beside(atlas, area.id))):
            new = atlas.areas.get(i)
            if not new or new.name or new.olive or new.dark or new.walked >= YOUNG or not new.trail:
                continue
            p = new.trail[-1]
            if hit := atlas._known(new.view(p).copy(), [a for j in _beside(atlas, i) if j != i and not ((a := atlas.areas[j]).olive or a.dark)]):
                by = hit[1][0] - p[0], hit[1][1] - p[1]
                if _agree(*hit[0]._beside(new, by))[1] >= MUCH and hit[0].alike(new, by) >= TWINS:
                    atlas.unite(hit[0], new, by)


def _rejoin(atlas: Atlas, new: Area) -> bool:
    """Is this a piece of an older map of such ledges, to which an exit leads, or from which the same exit leads to a third place? It has to lie on it about where the exit says."""
    if new.over or not (new.olive or new.dark and not new.passing and len(new.trail) <= CRUMB):
        return False
    for area in [a for a in atlas.areas.values() if a.olive and a.dark and not a.over and a is not new]:
        off = [(p[0] - q[0], p[1] - q[1]) for p, (i, q) in area.exits.items() if i == new.id]
        third = [(p[0] - r[0], p[1] - r[1]) for p, (i, q) in area.exits.items() for r, (j, t) in new.exits.items() if i == j and math.dist(q, t) <= SAME_EXIT]
        if not new.olive:
            if third:  # too little is on it to tell, but only one way leads there
                _add(atlas, area, new, third[0])
                return True
            continue
        if not off + third or area.id > new.id:
            continue
        kept, lit = new.codes, new.lit
        for t in new.trail:  # make room first
            new.view(t)
        new.codes, new.lit = new.codes.copy(), min(lit, area.lit)
        _darken(new)
        hit = atlas._lies(new, np.where(new.codes <= FLOOR, UNSEEN, new.codes), new.origin, [(area, area)], BEFORE, PIECE_OF)
        if hit and any(math.dist(hit[2], by) <= SHIFT for by in off + third):
            new.dark = True
            area._beside(new, hit[2])  # make room first
            new.trail = [t for t in new.trail if not area.is_solid(_plus(t, hit[2]))]  # one of them was bent: by 10 px at the far end
            _add(atlas, area, new, hit[2])
            return True
        new.codes, new.lit = kept, lit
    return False


def _brush(atlas: Atlas) -> None:
    """Take away the maps of a few steps that were begun on the way along such ledges, and those that hung on nothing but them: all of that is on the large one."""
    bare = lambda a: a.passing and a.dark and not (a.over or a.name or a.marks or a.doors or a.links) and a is not atlas.area  # noqa: E731
    ledges = {a.id for a in atlas.areas.values() if a.olive and a.dark}
    chain = {a.id for a in atlas.areas.values() if bare(a) and len(a.trail) <= CRUMB}
    near = {i for i in chain if _beside(atlas, i) & ledges}
    while more := {i for i in chain - near if _beside(atlas, i) & near}:
        near |= more
    hung = {i for j in near for i in _beside(atlas, j) & ledges if bare(atlas.areas[i]) and _beside(atlas, i) <= near}
    for i in near | hung:
        atlas._drop(atlas.areas[i])


def _some(area: Area) -> list[Pos]:
    """Some places on his way there, the last one first."""
    return list(area.trail)[:: -max(1, len(area.trail) // LOOKS)][:LOOKS]


def _join_lit(atlas: Atlas, new: Area) -> None:
    """Is this map of a dark place a part of one that is lit? Then they become one, whichever is older, and what is known there stays.
    So little is seen in the dark that a single view fits nearly as well elsewhere; all of the map together does not."""
    best, kept, new.codes = (PIECE,), new.codes, new.codes.copy()
    _darken(new)
    for area in [a for a in atlas.areas.values() if not a.dark]:
        for p in _some(new):
            if hit := area.find(new.view(p).copy()):
                by = hit[0][0] - p[0], hit[0][1] - p[1]
                known, marks = area._beside(new, by)
                if (known != UNSEEN)[marks > FLOOR].mean() >= WHOLE:
                    best = max(best, (min(_lines(known, marks, code, 1) for code in (WALL, SOLID)), area.id, by))
    if len(best) == 1:
        new.codes = kept
        return
    _add(atlas, atlas.areas[best[1]], new, best[2])


def _add(atlas: Atlas, area: Area, new: Area, by: Pos) -> None:
    """Make both one; what is known on `area` stays."""
    area._beside(new, by)  # make room first
    was = area.codes.copy()
    atlas.unite(area, new, by)
    area.codes[was != UNSEEN] = was[was != UNSEEN]


def _join_exits(atlas: Atlas) -> None:
    """Two maps of dark places that lead to the same spot of a third are one if all of the smaller one lies there on the other too. Of 大渡口
    the first had two steps, too little to be found by its looks alone: some other places fitted as well."""
    for new in sorted((a for a in atlas.areas.values() if a.dark), key=lambda a: len(a.trail)):
        ways = [(area, p, q, i) for area in atlas.areas.values() if area.dark and area is not new and len(area.trail) >= len(new.trail)
                for p, (i, there) in new.exits.items() for q, (j, back) in area.exits.items() if i == j and math.dist(there, back) <= SAME_EXIT]  # fmt: skip
        for area, p, q, i in ways:
            at, same, _ = area.fit(new.view(p).copy(), q, FAR, True)
            by = at[0] - p[0], at[1] - p[1]
            known, marks = area._beside(new, by)
            walls = marks == WALL
            if same >= SAME and (known != UNSEEN)[marks > FLOOR].mean() >= WHOLE and widened(known == WALL, 2)[walls].sum() >= FOUND * walls.sum():
                _add(atlas, area, new, by)
                for m in (area, atlas.areas.get(i)):
                    if m:
                        m.exits = _once(atlas, m)
                break


def _join_turned(atlas: Atlas) -> None:
    """A map on which the walls of an older one are ground is of the same place. Only its solid ground was right, so no more is kept of it."""
    for new in sorted((a for a in atlas.areas.values() if a.grows), key=lambda a: -a.id):
        for p, (i, q) in new.exits.items():
            area = atlas.areas.get(i)
            if area and i < new.id and (by := _turned(area, new, (q[0] - p[0], q[1] - p[1]))):
                new.codes[new.codes != SOLID] = UNSEEN
                new.trail, new.links = [], []
                _add(atlas, area, new, by)
                area.grows = area.wide = False
                break


def _unsend(atlas: Atlas) -> None:
    """No exit leads to a place of which he only had a glimpse if he has walked right across the spot: he was sent there, or from there."""
    glimpsed = lambda a: len(a.trail) <= GLIMPSED  # noqa: E731
    for area in atlas.areas.values():
        for p, (i, q) in list(area.exits.items()):
            if (other := atlas.areas.get(i)) and (glimpsed(other) and _crossed(area, p, THROUGH) or glimpsed(area) and _crossed(other, q, THROUGH)):
                del area.exits[p]


def _turned(area: Area, new: Area, by: Pos) -> Pos | None:
    """How far `new` has to be moved so that its ground lies on the walls of `area`, None if it does not."""
    for d in (-SHIFT, SHIFT):  # make room first
        area._beside(new, (by[0] + d, by[1] + d))

    def share(d: Pos, step: int) -> float:
        known, seen = (m[::step, ::step] for m in area._beside(new, d))
        ground, walls = (seen == FLOOR) & (known != UNSEEN), (known == WALL) & (seen != UNSEEN)
        most = max(ground.sum(), walls.sum())
        return float((ground & walls).sum() / most) if walls.sum() * step * step >= ENOUGH else 0.0

    for around, leap, step in ((SHIFT, 4, 3), (4, 1, 1)):
        by = max(((by[0] + x, by[1] + y) for x in range(-around, around + 1, leap) for y in range(-around, around + 1, leap)), key=lambda d: share(d, step))
    return by if share(by, 1) >= TURNED else None


def _sweep(area: Area) -> None:
    """Take away the scraps that do not hang together with the rest of the map, and the steps with nothing around them. In a dark place
    what he saw when all was lit may lie apart."""
    if area.dark:
        return
    h, w = (n // STEP * STEP for n in area.codes.shape)
    cells = (area.codes[:h, :w].reshape(h // STEP, STEP, w // STEP, STEP) != UNSEEN).any((1, 3))
    left, parts = set(zip(*(v.tolist() for v in np.nonzero(cells)))), []
    while left:
        part = todo = [left.pop()]
        for r, c in todo:  # it grows meanwhile
            for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if n in left:
                    left.remove(n)
                    todo.append(n)
        parts.append(part)
    swept = False
    for part in sorted(parts, key=len)[:-1]:
        if len(part) * STEP * STEP < SCRAP:
            for r, c in part:
                area.codes[r * STEP : (r + 1) * STEP, c * STEP : (c + 1) * STEP] = UNSEEN
            swept = True
    if swept:
        cut = lambda t: area.view(t)[HERO[0] - BARE : HERO[0] + BARE + 1, HERO[1] - BARE : HERO[1] + BARE + 1]  # noqa: E731
        area.trail = [t for t in area.trail if (cut(t) != UNSEEN).any()] or area.trail


def _once(atlas: Atlas, area: Area) -> dict[Pos, tuple[int, Pos]]:
    """The exits of this map, each only once."""
    kept: dict[Pos, tuple[int, Pos]] = {}
    for p, (i, q) in area.exits.items():
        if i != area.id and i in atlas.areas and all(j != i or math.dist(p, t) > SAME_EXIT for t, (j, _) in kept.items()):
            kept[p] = i, q
    return kept


def _tidy(atlas: Atlas, area: Area) -> None:
    """One exit is noted down once, and none where a saved game began: he has walked across that place, and there is another exit, the
    one by which he came to the other place first: its map begins there, at (0, 0). Nor where a scene took him: he has walked far past that
    place on both sides, and both maps were there before, so the newer one does not begin at it."""
    kept = _once(atlas, area)
    for p, (i, q) in list(kept.items()):
        first = any(j == i and math.dist(r, (0, 0)) <= SAME_EXIT for t, (j, r) in kept.items() if t != p)
        loaded = first and min(math.hypot(*p), math.hypot(*q)) > SAME_EXIT and _crossed(area, p, THROUGH)
        if loaded or math.hypot(*(p if area.id > i else q)) > SAME_EXIT and _crossed(area, p, PAST):
            del kept[p]
            back = atlas.areas[i]
            back.exits = {t: to for t, to in back.exits.items() if to[0] != area.id or math.dist(to[1], p) > SAME_EXIT or math.dist(t, q) > SAME_EXIT}
    area.exits = kept


def _past_edge(area: Area) -> np.ndarray:
    """Which ground on this map lies past the edge of the game's own map; `paint` takes it away by now where he comes by again. From some way
    off a court behind a wall looks like that too, so most of his steps that had a spot in view have to say so."""
    for t in area.trail:  # make room first
        area.view(t)
    votes = np.zeros(area.codes.shape, np.int32)
    for t in () if area.dark else area.trail:
        r, c = area._corner(t)
        votes[r : r + SIZE[0], c : c + SIZE[1]] += np.where(beyond(area.view(t)), 1, -1)
    return (votes > 0) & (area.codes == FLOOR)


def _crossed(area: Area, p: Pos, by: tuple[int, int, int]) -> bool:
    near, far, turn = by
    ways = [math.atan2(t[1] - p[1], t[0] - p[0]) for t in area.trail if near < math.dist(t, p) < far]
    return any(abs(math.remainder(a - b, 2 * math.pi)) > math.radians(turn) for a in ways for b in ways)
