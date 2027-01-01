"""What the program can do in 《新仙剑奇侠传》: draw maps of the places the hero has walked through, and walk by them."""

from __future__ import annotations

import contextlib
import dataclasses
import heapq
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pal_llm import kit
from pal_llm.kit import INT, NUM, STR, Report, Tool
from pal_llm.pictures import differing, font, rulers, strips

from . import fight, talk
from .atlas import DOOR, FEET, GRID, STEP, Area, Atlas, H, Pos, W, cell, colours, middle

GREEN, RED, YELLOW, BLUE, WHITE = (96, 230, 110), (255, 70, 70), (255, 225, 0), (110, 200, 255), (255, 255, 255)
ARROWS = {"up", "down", "left", "right"}
LOOK = 0.03  # s between two looks
PACE = 0.035  # s in which he walks a step of 8 px
TICK = 0.09  # s from one look to the next, all in all: a turn that is due before that is made by the clock
AHEAD = 64  # points of the way he looks along, to go as straight as he can
CHART = (1280, 800)  # px of the painting around him, for the recording
LARGEST = (1200, 900)  # of the map for the player
NEAR = 12  # px from the goal at which he has arrived: a step at a slant is 11
STUCK = 5  # steps he should have gone and has not
AT_LEAST = 3  # the same when he has let go the keys again, see `_hindered`: he takes as many steps as they were held for, to one or two
# A key works after 0 to 0.2 s, now and then after 0.6, but he takes as many steps as it was held for, to one or two. So the last ones to
# the goal, up to this many, he takes by the clock; before he looked all the time, ran past and swung round it for 6 s.
BLIND = 12
SLOW = 0.4  # s: if he has not taken any of them by then, he will not
HOLDS = 2.5  # s that a story holds him at most before a box opens or the picture changes: 0.8 in a recording
PAST = 24  # px nearer to the goal than where something was in his way: then he has got round it
STRAY, ODD = 6, 4  # steps from where he can be, looks in a row: until then it is not believed that he is there
SLID, ALONG = 14, 200  # px he goes another way than the key says: from here on it is a slanted wall that he slides along; and so far at most
SPOT, AROUND = 64, 8.0  # px, s: so long without coming to a spot where he has not been on this walk, and he only goes to and fro
# Refused so often, or turned back beside a wall, without coming to such a new spot, he stops before that time is up. Real: behind a bamboo fence he ran
# past the point where he was to turn, the way from there led back, and so on, 18 times in 8 s over the same 16 px. On 270 walks over recorded maps,
# with gaps in the trail, he got there 208 times, not 211, and all of them took 1040 s, not 1290. With 6, on 345, it was 260 times, not 268.
# On the way to an exit he goes on, but for one case: so often refused on all of the walk, more than LONGER gone, and what is left still leads over ground
# where he has not walked. Real, 20270101-071246: a wall between him and some stairs was tried in one place after the other, for a way of 107 px. In that
# place, played over again 7 times, he now stops after 9 s, not 17; on 75 walks past made-up walls he got there 59 times, not 57.
IN_VAIN = 8
BESIDE, TRIES = 48, 3.0  # px, s: the same this near to the goal: it is a thing that he stands beside
# So is it when something is in his way beside the goal, he walks this many px round it, and beside it something is in his way again. One round he
# may take: the goal may lie behind a wall. Real: before a stage and among people he went round for up to 2094 px and 12 s, 5 times in 9.
ROUND_IT = 300
REFUSED = 60  # steps he may be refused in one action before he gives up
# What a point costs where nobody has walked yet, against one where he has, and close beside one where he has; and more for each wall
# beside it, so that he keeps clear of what is likely to go on.
# At 3 he tried a way of 236 steps across a fence and into the bushes and went 785, with his old track beside it: 380, but for some gaps.
UNKNOWN, CLOSE_BY, WALLED = 8.0, 1.15, 10.0
BLACK = 4.0  # times as much where nothing is painted at all: beside the paths of a cave there is no ground, though some steps of it let him in
AGAIN, GOES_ON = 8.0, 10.0  # feeling his way along a wall: to go back near a point; for each point nearer to where he ran into it
# Each time he is refused, ground where nobody has walked costs twice as much, up to 16 times. From the gallery of the inn he tried for
# 36 s to get straight down over the railing, with the stairs he had often taken beside him: these cost 2 times as much.
# `travel_to` keeps to where he has walked if that leads there: from a rock in the lake of blood that way cost 214, one over 6 points of blood
# 145, so he went for the blood; with one point in between 32 times did not keep him off either, 221 against 230. On the maps so far it leads
# all the way for 197 of 408 pairs of exits and marks, by 2600 px at most, some 10 s. For the others it begins with 16 times, so that he
# leaves it only at the gaps: the longest is 5000 px.
DEARER = 4
# Where he only goes by his trail, points two beside it count this much. At 1.15 they led across a wall: his trails on both sides of it were 4
# points apart. On 36 walks over recorded maps, played over again, with 16 he went 10% less, and got everywhere he had got to.
BRIDGE = 16.0
# With walked_only, so many steps beside his trail one after the other, until it leads there. It is torn wherever he was not seen for a while and
# then stood more than JUMP from where he was reckoned to be. Real: in a cave he came back from a chest like that, 74 px off, and the way back
# to the entrance was refused four times; so were 20 of 113 such walks. On 178 maps 145 places are torn with two steps, 84 with three, 65 with four.
TORN = 2, 3, 4
# So much more next to an exit he is not to go out by, and less and less up to so many points from it. He slides along walls and gets off his
# way: of 96 such walks in caves and a temple 10 ended in another place, with 60 up to 4 points 7, with this 3.
SHUN, AWAY = 200.0, 12
# If something is in his way and the rest is so much longer than what he set out for, in all, he stops, unless he has walked there before:
# LONGER times as long and MORE px. Without that he went 5932 px for 539, through other rooms. On 75 such walks one that failed took 11 s, not
# 20; he got there 45 times, not 48.
LONGER, MORE = 2, 300
# Points where he has not walked: with fewer it is a gap in his trail, 5 on the way down some stairs. In the temple it was 49 to 118. If they are the
# last ones to the goal, and more than BESIDE, it is no gap: a chest on some stairs was 10 points below a cliff, his trail to that cliff was
# 3200 px long, and he went all of it from 300 px beside the chest. Another was behind a ditch, 7 points from his trail: 1184 px became 4049, with
# 2500 left where he turned. So then he only goes on if no more is left than what he set out for.
FEW = 12
# What is left by his trail may be so many px longer than what he set out for, about 9 s more, and he goes without a word: over the stairs instead
# of the railing. Walls may have moved since he was there: in a tower 520 px became 5151, with some 3000 left where he turned to his trail, and he
# did not arrive. In the same place 864 became 4320, with 2000 to 2300 left there, and he did.
# The same on the way to an exit, wherever the gap is. Before, he went on there however long it was: 693 px became 6027, and he came out on the wrong side
# of a wall. Of 15 such walks that became 1400 px and more longer, two had more than this left at some time, 2300 and 3200 px over what he set out for, and
# did not arrive; with those that did it was 1750 and 1890 at most.
TRUSTED = 2000
# px by which his old track may be longer than a way that has not been tried, for a walk to any point of the map: some 6 s. To try costs more, if
# it is a wall. Those of a temple are three steps thick where he walks on both sides: 6000 px to and fro before one, for a way of 525. With
# one step beside the track 246 of 368 pairs of exits and marks are connected, by ways that are 1 % longer than with two, half of them; the
# others up to 2.7 times, all in that temple, where the shorter ones went through the walls.
ROUND_BY = 2000
# Refused so often on this walk he keeps to his old track, however long it is. Before, a wall three steps thick with his track on both sides was
# tried in one place after the other: 1453 px became 6183. On 64 walks in that temple he got there 64 times, not 61, and none took over 20 s.
ENOUGH = 4
# Where no way over the maps is on his track from end to end, it is the one with the least of this: so much for each exit, and 1 for each step between
# two pieces of the track. Real: from one tree to another he was hidden among the roots for 14 steps; the way with one exit less led to a branch 65
# steps from the rest, and he stood there. Most gaps, 640 of 1300, are of 4 steps: for these alone no exit more is taken.
HOP = 12.0
NEAR_BY = 300  # px: so short a way with a gap in it he tries before he goes round over other maps
RIM = 8  # points around a map that count as well
LARGE = 60_000  # points looked at for a way, at most
BY_THE_DOOR = 150  # px from an exit: if the place is gone from sight there, he has gone out
LOADS = 4.0  # s for the next place to come up behind an exit
STRANGE = 1.0  # s that something unknown is there: then he takes a few steps
OUT = 0.8  # s he walks on at an exit, for each way he tries; and as long again while he is hidden and still gets on: out of a hall it took 1.0
MISSED = 2  # times in a row that he came to another place by an exit, until it is taken from the map. Once he may have slid into the door beside it
LONGEST = 40.0  # s of walking in one action
DOORS = 4  # exits that do not lead where they should, in one journey
DARK = 6  # of 255: a picture between two places
GONE = 8  # looks in a row without knowing the place: something else is on the screen
# He has just come in at the edge of a place, and is not made out: 0.15 s of steps were too few there, 0.25 s enough. Then the arrows of the
# player helped, 0.6 and 1 s.
SHOWS, TURNED = 0.6, 4  # s that he walks one way to be made out; ways that are tried
FADES = 0.5  # s a scroll is still taken to lie there after it was last known: it fades in 0.3
AWAIT = 4.0  # s without a box before a talk is taken for finished: in the middle of one it was gone for up to 2.8
LONGEST_WAIT = 15.0
TYPED = 4.0  # s without another word before the flower is given up: it came 0.4 after the last one at most. A notice may stand as long
TURNS = 1.0  # s for the flower to go after the key: it takes 0.05
FOREVER = 60.0  # s for one sentence, whatever comes up meanwhile: twice LONGEST_WAIT when the picture is black, and then the sentence itself
UNFOLDS = 0.3  # s for a notice to be there in full
MOST = 24  # sentences in one action: some three sheets, a minute
# A click on somebody beside him, up to some 100 px away, opens the box after 0.2 s. On somebody farther off it only sends him that way for 0.8 s,
# 192 px, however far it is: past him as often as not, and there he stands without a word. So it was 94 times in 407; when the players clicked
# once more on the same one, it worked 23 times in 31. A few times the box opened at the end of that walk, 1.74 s after the click at most.
CLICKS = 3  # on the same one, at most
STANDS = 0.7  # s without a step until it is over: the box came 0.55 after the last one at most
ANSWERS = 2.0  # s for his first step or the box: 0.75 at most, and 1.6 for a box in a room where the view does not move
WALKS = 5.0  # s after a click, whatever still moves: with a change of place in between he stood after 2.2
# Whoever was clicked is looked for where that point has got to: share of the 16 x 24 px around it that look as before, to 30 of 255. Of those 94,
# where he had gone away it was 0.72 at most, and 0.81 for one whose head alone had shown above a roof; where he was still there 0.86 and more 70
# times, less for some who had moved or stood behind another. With 20 x 40 px the two overlapped. Four times it was only so within a second: a
# companion went past, or he was in the middle of a movement.
ALIKE, AROUND_HIM, PASSES = 0.83, (8, 12), 1.0
# Waiting for a fight, see `_wait_fight`. Real: 11 times in one recording a shortcut waited 5 + 10 s by the clock, and then the player 12 or 15 more,
# once all 15 of them on the map already; `wait` and shortcuts, most of them such waiting, took 820 of 1680 s of all actions.
FIGHTS = 60.0  # s at most: the longest that went on by itself took some 40
# s that each must be seen without a break. The buttons go within 0.3 s of the last command, and until then it is not the next one that they wait for
STAYS = 0.6
LEFT = 2.0  # s without the ground of the fight, where the place is not known: in a fight magic hid it for 0.4 at most, and a new one begins with 0.7
# s that nothing at all changes once it is won: then it waits for a key, as with "等级提升", on which the player turned the page after 1.4 to 6. By
# itself it went on after 1.11 at most, in 81 fights
SHEET = 1.6
NO_FIGHT = 10.0  # s in a place that is not known, and no button yet: no fight, as far as can be told. From the black picture they took 0.5 to 1.7
# Walls in the caves slant by 37 degrees and he walks at 45, so along every passage he runs into one and stands: 28 of 322 times that a
# player held the arrows in one recording nothing moved, and 86 were taps of 0.3 s and less, most of them to step aside. In 17 recordings the
# steps aside that helped were 11 to 57 px in 20 of 37 cases, 68 to 124 in 14; at a slant a step is 11 px.
ASIDE = 2, 4, 8  # steps to either side, one after the other
HELD_UP = 0.35  # s without getting on: it is something in his way. While he walks the picture moves every 0.03 to 0.14, in one slow run every 0.31
FREED = 24  # px farther than where he was held up: then he has got past it
KEYS = {0: ("up",), 45: ("up", "right"), 90: ("right",), 135: ("down", "right"), 180: ("down",), 225: ("down", "left"), 270: ("left",), 315: ("up", "left")}
SIDES = ("上", "右上", "右", "右下", "下", "左下", "左", "左上")
WAYS = {h: (round(math.sin(math.radians(h))), -round(math.cos(math.radians(h)))) for h in KEYS}  # on the grid
HEADS = {way: h for h, way in WAYS.items()}


def _legs(a: Pos, b: Pos) -> list[tuple[int, int]]:
    """From one point of the grid to another in two straight lines at most: (which way, how many steps)."""
    x, y = b[0] - a[0], b[1] - a[1]
    n, m = min(abs(x), abs(y)), max(abs(x), abs(y))
    out = [(HEADS[(x > 0) - (x < 0), (y > 0) - (y < 0)], n)] if n else []
    if m > n:
        out.append((HEADS[((x > 0) - (x < 0), 0) if abs(x) > abs(y) else (0, (y > 0) - (y < 0))], m - n))
    return out


def _off(p: Pos, q: Pos, heading: int) -> bool:
    """Has he gone from p to q another way than this?"""
    dx, dy = WAYS[heading]
    x, y = q[0] - p[0], q[1] - p[1]
    return x * dx + y * dy < 0.8 * math.hypot(x, y) * math.hypot(dx, dy)  # 45 degrees and more


def _line(points: list[Pos]) -> list[Pos]:
    """All the points of the grid from the first to the last."""
    out = [cell(points[0])]
    for x, y in map(cell, points[1:]):
        (x0, y0), n = out[-1], max(abs(x - out[-1][0]), abs(y - out[-1][1]))
        out += [(x0 + round((x - x0) * i / n), y0 + round((y - y0) * i / n)) for i in range(1, n + 1)]
    return out


def _length(way: list[Pos]) -> float:
    return sum(math.dist(a, b) for a, b in zip(way, way[1:])) * STEP


def _alike(f: np.ndarray, p: Pos, g: np.ndarray, q: Pos) -> float:
    """How much of what is around p in one picture is around q in the other as well? 0 if too little of it is on both."""
    (w, h), (x, y), (u, v) = AROUND_HIM, p, q
    left, right = min(w, x, u), min(w, W - x, W - u)
    up, down = min(h, y, v), min(h, H - y, H - v)
    if left + right < w or up + down < h:
        return 0.0
    a, b = f[y - up : y + down, x - left : x + right], g[v - up : v + down, u - left : u + right]
    return float((np.abs(a.astype(np.int16) - b).max(2) < 30).mean())


class _Ground:
    """What it costs to walk on a map, as far as it is known now."""

    def __init__(self, area: Area, hits: list[tuple[Pos, int]] = (), felt: set[Pos] = frozenset(), refused: int = 0, walked: int = 0, by_trail: bool = False, goal: Pos | None = None):
        """`hits`: where something has been in his way just now, and which way he went: a wall that goes on to both sides, most likely.
        `felt`: where he has felt his way along it since: he goes on the way he has begun, not to and fro. `refused`: how often he has
        been refused on this walk. `walked`: only where he has walked, or so many steps beside it, see TORN; 0: everywhere.
        `by_trail`: elsewhere only where that leads no further. `goal`: the point he goes to; from exits that are not there he keeps away."""
        dearer, new = 2 ** min(refused, DEARER), UNKNOWN * 2 ** (DEARER if by_trail else min(refused, DEARER))
        self.shut, self.refused = area.blocked, area.refused
        (h, w), (ox, oy) = area.sure.shape, area.origin
        # The points of the grid that lie on the map, and some around it: he may be a little beyond its edge
        self.x0, self.y0 = (math.ceil((-o - g) / STEP) for o, g in zip((ox, oy), GRID))
        px, py = middle((self.x0, self.y0))
        sure = area.sure[py + oy :: STEP, px + ox :: STEP] > 0
        painted = np.zeros(sure.shape, bool)
        for dy in (-4, 0, 4):
            for dx in (-4, 0, 4):
                rows, columns = np.clip(np.arange(sure.shape[0]) * STEP + py + oy + dy, 0, h - 1), np.clip(np.arange(sure.shape[1]) * STEP + px + ox + dx, 0, w - 1)
                painted |= area.canvas[np.ix_(rows, columns)] > 0
        self.x0, self.y0, self.high, self.wide = self.x0 - RIM, self.y0 - RIM, sure.shape[0] + 2 * RIM, sure.shape[1] + 2 * RIM
        cost = np.full((self.high, self.wide), np.inf)
        if not walked:
            cost[RIM:-RIM, RIM:-RIM] = np.where(sure, new * np.where(painted, 1.0, BLACK), np.inf)
        around = [(dx, dy) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)]
        close, next_to, beside, now = np.zeros(cost.shape, bool), np.zeros(cost.shape, bool), np.zeros(cost.shape), np.zeros(cost.shape)
        trail, shut = self._inside(area.trail), self._inside(self.shut)
        for dx, dy in around:
            if max(abs(dx), abs(dy)) <= (walked or 2):
                close[trail[1] + dy, trail[0] + dx] = True
            if max(abs(dx), abs(dy)) < 2:
                next_to[trail[1] + dy, trail[0] + dx] = True
            np.add.at(beside, (shut[1] + dy, shut[0] + dx), WALLED)
        if walked > 2:
            x, y = self._inside(area.trail, walked)
            for dx in range(-walked, walked + 1):
                for dy in range(-walked, walked + 1):
                    close[y + dy, x + dx] = True
        seen = np.zeros(cost.shape, bool)
        seen[RIM:-RIM, RIM:-RIM] = sure
        cost[close & seen] = CLOSE_BY
        if walked or by_trail:
            cost[close & seen & ~next_to] = BRIDGE
        dim, was = self._inside(area.dim), np.zeros(cost.shape, bool)
        for dx, dy in around:
            if max(abs(dx), abs(dy)) < 2:
                was[dim[1] + dy, dim[0] + dx] = True
        cost[was & seen] = np.minimum(cost[was & seen], BRIDGE)  # his track is better, but this leads on
        self.close = close | was
        cost += beside
        cost[trail[1], trail[0]] = 1.0
        for x, y in felt:
            for dx, dy in around:
                self._dear(now, (x + dx, y + dy), AGAIN * dearer)
        for (x, y), way in hits:
            (dx, dy), (sx, sy) = WAYS[way], WAYS[(way + 90) % 360]
            for i in range(-5, 6):
                self._dear(now, (x + dx + i * sx, y + dy + i * sy), GOES_ON * dearer * (6 - abs(i)))
        cost += now
        rows, columns = np.ogrid[: self.high, : self.wide]
        for x, y in area.exits if goal and not walked else ():  # his trail goes past stairs, and only leads across walls otherwise
            if math.dist((x, y), goal) * STEP > DOOR:
                cost += SHUN * np.maximum(0.0, 1 - np.hypot(rows - (y - self.y0), columns - (x - self.x0)) / AWAY)
        cost[shut[1], shut[0]] = np.inf
        self.cost: list[list[float]] = cost.tolist()

    def _inside(self, points, by: int = 2) -> np.ndarray:
        """Those of these points that are among ours, so many steps from the edge at least: rows of x and of y, from ours that is first."""
        p = np.array(list(points), np.int64).reshape(-1, 2) - (self.x0, self.y0)
        return p[(p >= by).all(1) & (p[:, 0] < self.wide - by) & (p[:, 1] < self.high - by)].T

    def _dear(self, now: np.ndarray, c: Pos, by: float) -> None:
        x, y = c[0] - self.x0, c[1] - self.y0
        if 0 <= x < self.wide and 0 <= y < self.high:
            now[y, x] = max(now[y, x], by)

    def unwalked(self, way: list[Pos]) -> int:
        """How many points of it are not close to where he has walked?"""
        return sum(not self.near(c) for c in way)

    def near(self, c: Pos) -> bool:
        """Is this point close to where he has walked?"""
        return bool(self.close[c[1] - self.y0, c[0] - self.x0])

    def step(self, c: Pos, h: int) -> float | None:
        """From this point one step this way; None: he cannot."""
        dx, dy = WAYS[h]
        n = c[0] + dx, c[1] + dy
        x, y = n[0] - self.x0, n[1] - self.y0
        if not (0 <= x < self.wide and 0 <= y < self.high) or (each := self.cost[y][x]) == math.inf or n in self.shut or (c, h) in self.refused:
            return None
        if dx and dy:  # not between two points of a slanted wall
            return None if (n[0], c[1]) in self.shut and (c[0], n[1]) in self.shut else each * 1.41
        return each

    def along(self, c: Pos, legs: list[tuple[int, int]], most: float) -> float | None:
        """All of these lines, one after the other; None: he cannot, or it costs more than that."""
        cost = 0.0
        for h, n in legs:
            for _ in range(n):
                each = self.step(c, h)
                if each is None or (cost := cost + each) > most:
                    return None
                c = c[0] + WAYS[h][0], c[1] + WAYS[h][1]
        return cost

    def last(self, c: Pos, way: list[Pos]) -> list[tuple[int, int]] | None:
        """The last steps to where the way ends, in two lines at most, if they are few enough to be taken by the clock."""
        legs = _legs(c, way[-1])
        if not 0 < sum(n for _, n in legs) <= BLIND:
            return None
        most = 1.2 * sum(self.step(a, HEADS[b[0] - a[0], b[1] - a[1]]) or UNKNOWN for a, b in zip(way, way[1:])) + 1.5 * math.dist(c, way[0]) + 4
        return next((one for one in (legs, legs[::-1]) if self.along(c, one, most) is not None), None)

    def straight(self, c: Pos, way: list[Pos], heading: int | None) -> tuple[int, int, int | None] | None:
        """Which way to go from here to get along the way with as few turns as can be, for how many steps, and which way after that
        (None: that is the goal). None: from here he does not get to it."""
        costs = [0.0]
        for a, b in zip(way[:AHEAD], way[1 : AHEAD + 1]):
            costs.append(costs[-1] + (self.step(a, HEADS[b[0] - a[0], b[1] - a[1]]) or UNKNOWN))
        for j in range(len(costs) - 1, -1, -1):
            legs = _legs(c, way[j])
            if not legs:
                continue
            for one in sorted((legs, legs[::-1]) if len(legs) > 1 else (legs,), key=lambda o: (o[0][0] != heading, -o[0][1])):
                if self.along(c, one, 1.2 * costs[j] + 1.5 * math.dist(c, way[0]) + 4) is not None:
                    then = one[1][0] if len(one) > 1 else HEADS[way[j + 1][0] - way[j][0], way[j + 1][1] - way[j][1]] if j + 1 < len(way) else None
                    return *one[0], then
        return None


def _pieces(area: Area) -> dict[Pos, int]:
    """Point of his track on this map → number of the piece it belongs to. He gets from one to the other as `_Ground` lets him one step beside
    the track, so what a wall parts are two of them, even if he has walked on both sides. Where he went hidden it goes on."""
    left, out, n = area.trail | area.dim, {}, 0
    while left:
        todo = [left.pop()]
        while todo:
            x, y = c = todo.pop()
            out[c] = n
            near = {(x + dx, y + dy) for dx in range(-3, 4) for dy in range(-3, 4)} & left
            left -= near
            todo += near
        n += 1
    return out


class _Watched:
    """The game window; every picture that is taken of it goes to the maps as well, also those in between while time goes by."""

    def __init__(self, win, see):
        self._win, self._see, self.seen = win, see, 0.0  # seen: when the last picture was taken
        self._held: set[str] = set()  # arrow keys that are down

    def __getattr__(self, name):
        return getattr(self._win, name)

    def key_down(self, k: str) -> None:
        self._held |= {k} & ARROWS
        self._win.key_down(k)

    def key_up(self, k: str) -> None:
        self._held.discard(k)
        self._win.key_up(k)

    def click(self, x: float, y: float, button: str = "left", seconds: float = 0) -> None:
        """While the button is held he walks to the cursor, as far as another place: 45 times in the recordings, and where he had gone out
        nobody knew. So these are the steps of `GameWindow.click`, with looks in between; the last bit goes by without one, to let go on time."""
        w = self._win
        if seconds <= 2 * LOOK:
            return w.click(x, y, button, seconds)
        w._ready()
        p = w._own(x, y)
        was = w.hands.reach(*p)
        self.wait(w.hands.settle)
        w.hands.button(button, *p, True)
        try:
            end = w.now() + seconds
            self.sleep(seconds - 2 * LOOK)
            self.wait(end - w.now())
        finally:
            w.hands.button(button, *p, False)
        self.wait(w.hands.brief)
        w.hands.back(was)

    @property
    def way(self) -> int | None:
        """Which way the arrow keys that are down send him."""
        return next((h for h, ks in KEYS.items() if set(ks) == self._held), None)

    def capture(self) -> np.ndarray:
        self.seen = self._win.now()
        f = self._win.capture()
        self._see(f)
        return f

    def wait(self, seconds: float) -> None:
        """Without a look, to be on time."""
        if seconds > 0:
            self._win.sleep(seconds)

    def sleep(self, seconds: float) -> None:
        end = self._win.now() + seconds
        while (left := end - self._win.now()) > 0:
            self._win.sleep(min(LOOK, left))
            self.capture()


class Kit(kit.Kit):
    size = (W, H)  # the game draws no more than this; its window has exactly this size
    crisp = True
    direct = True  # 3.5 ms for a picture. The slower way kept the film waiting while the maps look all the time: 16 pictures a second, not 20
    failed = ("没有走", "没走到", "没有记下")
    waits = ("wait", "wait_fight")

    def __init__(self, win, info=None, state_dir: Path | None = None):
        self.atlas = Atlas(state_dir / "maps" if state_dir else None)
        self._saved = 0
        self._parts: dict[int, tuple[int, dict[Pos, int]]] = {}  # map → how many points its track had, and the pieces of it
        self._gaps: dict[int, tuple[int, list[np.ndarray], np.ndarray]] = {}  # map → the same, the points of each piece, and how far it is from one to the other
        self._shown: tuple[Area, Pos, float] | None = None  # the map the player has seen last: which, where its corner lies, how much smaller
        super().__init__(_Watched(win, self._look), info, state_dir)

    _talking = False  # was the box open in the last picture?
    _dark = False  # was it black?
    _fighting = False  # have the buttons of a fight been there since he was last seen on a map?
    _won = False  # and since the buttons, has it been won?
    _scroll: tuple[tuple[slice, slice], float] | None = None  # where a small scroll was last seen, and when
    _up = False  # was it there in the last picture?
    _notices: list[tuple[int, np.ndarray, bool]] = []  # small scrolls: how much is written on it, what it looks like, has the player got it

    def _look(self, f: np.ndarray) -> None:
        if f.shape == (H, W, 3):
            clean, self._talking, self._dark = None, talk.boxed(f), f[::16, ::16].mean() < DARK
            if self._talking:  # box and portraits are no part of the place
                clean = np.ones((H, W), bool)
                clean[talk.SPEAKER :] = False
            elif spoken := talk.spoken(f):  # nor are words without a box
                clean = np.ones((H, W), bool)
                clean[spoken[0]] = False
            if (there := talk.scroll(f)) is not None:
                self._note(f[there], self._up or self._scroll is not None and self.win.seen - self._scroll[1] <= FADES)
                self._scroll = there, self.win.seen
            self._up = there is not None
            if self._scroll and self.win.seen - self._scroll[1] <= FADES:  # nor is a scroll
                clean = np.ones((H, W), bool) if clean is None else clean
                clean[self._scroll[0]] = False
            if fight.waits(f):
                self.atlas.fight(f)
                self._fighting, self._won = True, False
            elif self.atlas.look(f, clean, self.win.seen, self.win.way):
                self._fighting = self._won = False
            else:
                self._won |= self._fighting and fight.won(f)

    def _note(self, part: np.ndarray, same: bool) -> None:
        """Keep each small scroll as it looks with most on it: it unrolls empty, some are written word by word, and it goes empty again.
        `same`: it was there a moment ago."""
        n, last = talk.written(part), self._notices[-1] if self._notices and same else None
        if last is None:
            self._notices = [*self._notices, (n, part.copy(), False)]
        elif n > last[0]:
            self._notices = [*self._notices[:-1], (n, part.copy(), False)]

    def _news(self) -> list[np.ndarray]:
        """The small scrolls that the player has not got yet."""
        out = [p for n, p, told in self._notices if n and not told]
        self._notices = [(n, p, n > 0) for n, p, _ in self._notices[-1:]]  # it may still be there, with more to come
        return out

    def _with_news(self, do):
        """A tool that also shows the small scrolls that came up meanwhile. Real: "得到还神丹" stood for 1 s, and was gone 0.7 s before the
        action ended: "8% of the picture changed" was all that was told, and the player tried again."""

        def done(a: dict) -> Report:
            rep = do(a)
            rep = Report(rep) if isinstance(rep, str) else rep
            if news := [p for p in self._news() if not (rep.pages and talk.noticed(p) and do in (self._read_dialogue, self._talk_to))]:  # these it shows itself
                rep.pages, rep.acted = [*rep.pages, *news], True
                rep.text += f"途中出现过 {len(news)} 个小提示框，留了图。"
            return rep

        return done

    # --- seeing ---------------------------------------------------------------------------------------------------------------
    def sheet(self, pages: list[np.ndarray]) -> Image.Image:
        """Sentences in full: what stays the same on them, such as the name, matters too."""
        return strips(pages, whole={p.shape for p in pages if len(p) < H})

    def describe(self) -> str:
        a = self.atlas
        if not a.sure:
            return "（大地图认不出现在这个画面：在战斗、菜单、剧情里，或者是新地方，走动几步才记得下来。）"
        near = [n for n, p in a.area.marks.items() if a.pos and math.dist(p, a.pos) <= 40]
        where = f"，位置 {a.pos}" + ("（没看到人，是推算的）" if a._unseen else "") if a.pos else "，没看出人在哪里"
        same = [x.label for x in a.twins(a.area) if x is not a.area]
        which = f"和 {'、'.join(same)} 画面一样，" + ("分不清是哪一处。" if a.doubt else "是按走进来的出口认的。") if same else ""
        (old, now, then), a.otherwise = a.otherwise or (None, None, None), None
        news = f"从 {old.label} 的这个出口出来，这次到了 {now.label}，上次到的是 {then.label}。" if old and now is a.area else ""
        (keep, gone), a.joined = a.joined or (None, ""), None
        news += f"{gone} 和 {keep.label} 是同一处，两张大地图已经并成一张。" if keep else ""
        return f"大地图：{a.area.label}" + where + (f"，就在标记“{near[0]}”旁边" if near else "") + "。" + which + news

    def opening(self) -> str:
        self.win.capture()
        known = [x.label + (f"（标记：{'、'.join(x.marks)}）" if x.marks else "") for x in self.atlas.areas.values()]
        return "\n".join(filter(None, [self.describe(), "已有的大地图：" + "；".join(known) if known else ""]))

    def fresh(self) -> bool:
        return not self.atlas.areas

    def idle(self) -> None:
        with contextlib.suppress(PermissionError):  # it is tried again after the next action
            self.remember()

    def remember(self) -> None:
        if (changed := self.atlas.changed) != self._saved:
            self.atlas.save()
            self._saved = changed

    # --- shortcuts --------------------------------------------------------------------------------------------------------------------
    def same(self, a, b) -> bool:
        """While somebody talks the words come one by one, whatever is pressed: as long as all that was there still is, this step
        has not turned the page. Without this `same` took every new word for the effect of a key, and a short sentence that gave
        way to another, less than SAME of the picture, for nothing."""
        if talk.boxed(a) and talk.boxed(b):
            return not talk.gone(talk.words(a), talk.words(b))
        return super().same(a, b)

    def halt(self, start: str, now: str, step: dict, same: bool, ok: bool) -> str:
        why = super().halt(start, now, step, same, ok)
        return "对话框开着，这一步没有起作用" if why and ok and same and self._talking else why

    # --- for the recording ------------------------------------------------------------------------------------------------------
    def here(self):
        a = self.atlas
        return (a.area.id, a.pos) if a.area and a.pos else None

    def chart(self):
        area, pos = self.atlas.area, self.atlas.pos
        if not area or not pos:
            return None

        def draw() -> tuple[np.ndarray, dict]:
            w, h = CHART
            x0, y0 = pos[0] - w // 2, pos[1] - h // 2
            ox, oy = area.origin
            crop = np.zeros((h, w, 3), np.uint8)
            ch, cw = area.sure.shape
            a, b, c, d = max(0, y0 + oy), min(ch, y0 + oy + h), max(0, x0 + ox), min(cw, x0 + ox + w)
            if a < b and c < d:
                crop[a - y0 - oy : b - y0 - oy, c - x0 - ox : d - x0 - ox] = colours(area.canvas[a:b, c:d])
            at = lambda p: [p[0] - x0, p[1] - y0]  # noqa: E731
            inside = lambda ps: [at(p) for p in ps if 0 <= p[0] - x0 < w and 0 <= p[1] - y0 < h]  # noqa: E731
            names = {i: x.name or x.label for i, x in list(self.atlas.areas.items())}
            info = {
                "walked": inside([middle(c) for c in tuple(area.trail)]),
                "blocked": inside([middle(c) for c in tuple(area.blocked)]),
                "marks": [[at(p), n] for n, p in tuple(area.marks.items())],
                "exits": [[at(middle(c)), i] for c, (i, _) in tuple(area.exits.items())],
            }
            return crop, {"area": area.id, "label": area.name, "pos": pos, "names": names, **info}

        return (area.id, pos, len(area.trail), len(area.blocked), len(area.marks), len(area.exits), area.name), draw

    # --- talking --------------------------------------------------------------------------------------------------------------------
    def _sentence(self, wait: float, pages: list[np.ndarray]) -> str:
        """Wait until a sentence is complete and put it on the pages, and before it the notices that come up meanwhile. "" if one
        is there, else why there is none."""
        w, notice, shown = self.win, None, 0.0  # notice: the picture of the one that is up, since when
        written, typed = None, 0.0  # the words in the box, since when they are the same
        aloud, passed = None, 0  # what is said without a box, as it looked last; sentences that went by themselves
        boxed: tuple[np.ndarray, np.ndarray] | None = None  # the same in the box, and which points were words
        looks: list[np.ndarray] = []  # what looked like words in the box, the last times: rain does for a moment
        begin = gone = last = w.now()  # gone: since when nothing is there, not counting a black picture; last: when something was

        def went_by() -> None:
            """In what somebody remembers the box turns its pages without a key, and there is no flower."""
            nonlocal boxed, passed, begin
            if boxed:
                pages.append(boxed[0])
                boxed, passed, begin = None, passed + 1, now

        while True:
            f, now = w.capture(), w.now()
            open_ = talk.boxed(f)
            if now - begin > FOREVER:  # Real: the words seemed to change without end, and he stood there for 28 minutes
                pages.append(f[talk.BOX] if open_ else f)
                return f"等了 {FOREVER:g} 秒也没有等到一句完整的话，{'对话框还开着' if open_ else '画面留在后面'}"
            spoken = None if open_ else talk.spoken(f)
            if aloud is not None and spoken is None:  # it went by itself, without a flower, as before the fight with 鬼将军
                pages.append(aloud)
                aloud, passed = None, passed + 1
            if passed >= MOST:
                return f"已经有 {passed} 句话没有等按键就自己过去了，后面可能还有"
            if spoken or not open_ and talk.noticed(f):
                went_by()
            if spoken:
                rows, full, said = spoken
                notice, aloud, gone, last = None, f[rows], now, now  # what looked like a notice was the name
                if full:
                    pages.append(aloud)
                    return ""
                if written is None or not np.array_equal(said, written):
                    written, typed = said, now
                if now - typed > TYPED:
                    pages.append(aloud)
                    return f"有一句话直接写在画面上，字不再增加后等了 {TYPED:g} 秒，没有出现黄色小花"
            elif not open_ and talk.noticed(f):
                if notice is None:
                    shown = now
                if notice is None or now - shown <= UNFOLDS:
                    notice = f
                if now - shown > TYPED:
                    pages.append(notice)
                    return f"橙色的提示停在画面上，等了 {TYPED:g} 秒也没有消失"
                gone, last, written = now, now, None
            else:
                if notice is not None:
                    pages.append(notice)
                    notice = None
                if open_:
                    gone = last = now
                    opens, looks = not looks, [*looks[1 - talk.LOOKS :], talk.words(f)]
                    if boxed and ((boxed[1] & ~looks[-1]).sum() > boxed[1].sum() / 2 or opens and not boxed[1].any()):
                        went_by()
                        looks = looks[-1:]
                    if talk.complete(f):
                        pages.append(f[talk.BOX])
                        return ""
                    said = np.logical_and.reduce(looks) & (len(looks) == talk.LOOKS)
                    # Beside a portrait "太好了……" ends before the columns where words are looked for: there is only the name above it
                    boxed = (f[talk.BOX], said) if said.any() or talk.noticed(f) else None
                    if written is None or not np.array_equal(said, written):
                        written, typed = said, now
                    if now - typed > TYPED:
                        pages.append(f[talk.BOX])
                        return f"对话框还开着，字不再增加后等了 {TYPED:g} 秒，没有出现黄色小花"
                else:
                    written, looks = None, []
                    if self._dark and now - last < LONGEST_WAIT:  # a fight begins, or another place: a box opened 4.0 s after the last, 1.5 of them black
                        gone = now
                    if now - gone >= wait:
                        went_by()
                        return f"{wait:g} 秒没有看到对话框" + (f"（在那以前有 {passed} 句话没有等按键就自己消失了，留了图）" if passed else "")
            w.sleep(LOOK)

    def _turn(self) -> bool:
        """Go on from a complete sentence. Did it?"""
        w = self.win

        def waits() -> np.ndarray | None:
            """The words of the sentence that waits for a key; None: none does."""
            f = w.capture()
            if talk.boxed(f):
                return talk.words(f) if talk.complete(f) else None
            spoken = talk.spoken(f)
            return spoken[2] if spoken and spoken[1] else None

        old = waits()
        for _ in range(2):  # a key may get lost
            w.tap("space")
            end = w.now() + TURNS
            while w.now() < end:
                if (now := waits()) is None or old is not None and (talk.gone(old, now) or talk.gone(now, old)):
                    return True
                w.sleep(LOOK)
        return False

    def _read_dialogue(self, a: dict) -> Report:
        wait, most = max(1.0, min(LONGEST_WAIT, a.get("wait", AWAIT))), max(1, min(MOST, int(a.get("most", MOST))))
        pages: list[np.ndarray] = []
        turned, why = 0, self._sentence(wait, pages)
        if why:
            return Report(f"没有按键：{why}。", pages, ok=False)
        asked = None
        while not why:
            # Real: a jug for 5500, a night for 2000, half of the money for a beggar: the key had said yes before the player saw the question
            if asked := talk.asks(self.win.capture()):
                why = f"这一句要选“是”或“否”，光标在“{asked}”上，没有按键，还开着"
            elif turned == most:
                why = f"已经翻了 {most} 句，下一句还开着，没有翻"
            elif not self._turn():
                return Report(f"翻了 {turned} 句。最后一句按了两次空格都没有翻过去，小花还在。", pages, ok=False, acted=turned > 0)
            else:
                turned += 1
                why = self._sentence(wait, pages)
        stop = "" if turned == most and not asked or "没有看到对话框" in why else why # then something is still on the screen
        return Report(f"翻了 {turned} 句。停下来是因为{why}。", pages, stop=stop, acted=True)

    def _answered(self) -> bool:
        """After a click on somebody: does he begin to talk, or something else come up to be read? False: the hero has come to stand."""
        at, w = self.atlas, self.win
        state = lambda: (at.area, at.view, at.pos, at.sure)  # noqa: E731
        begin = since = w.now()
        was, limit = state(), ANSWERS
        while w.now() - since <= limit and w.now() - begin <= WALKS:
            f = w.capture()
            if self._talking or talk.noticed(f) or talk.spoken(f):
                return True
            if self._dark or state() != was:
                was, since, limit = state(), w.now(), STANDS
            w.sleep(LOOK)
        return False

    def _still_stands(self, first: np.ndarray, p: Pos, q: Pos) -> bool:
        """Is what was at p in the first picture at q now, or within PASSES?"""
        end = self.win.now() + PASSES
        while _alike(first, p, self.win.capture(), q) < ALIKE:
            if self.win.now() >= end:
                return False
            self.win.sleep(LOOK)
        return True

    def _talk_to(self, a: dict) -> Report:
        """Click on somebody; if that has only brought the hero nearer, or past him, once more on the same one, where he is now."""
        at, w, x, y = self.atlas, self.win, round(a["x"]), round(a["y"])
        first = w.capture()
        if self._talking:
            return Report("没有点：对话框开着。", ok=False)
        if not self._inside(first, x, y):
            return Report(f"没有点：({x}, {y}) 在画面外。", ok=False)
        sure, area, view, start, now = at.sure, at.area, at.view, at.pos, (x, y)
        for n in range(1, CLICKS + 1):
            stood = at.view, at.pos
            w.click(*now)
            if self._answered():
                rep = self._read_dialogue(a)
                if not rep.acted and rep.pages and all(len(p) == H and talk.noticed(p) for p in rep.pages):  # Real: "黑苗族士兵的尸体", and not a word
                    rep.ok, rep.text = True, f"点了 {n} 次，没有对话，只出现了 {len(rep.pages)} 条橙色提示，留了图。{rep.text}"
                    return rep
                rep.text = f"点了 {n} 次，搭上了。{rep.text}"
                return rep
            if not (sure and at.sure):
                return Report(f"点了 {n} 次，没有打开对话框：认不出现在的画面，看不出人走到了哪里，没有再点。", ok=False)
            if at.area is not area:
                return Report(f"点了 {n} 次，没有打开对话框：换了地方，现在在 {at.area.label}。", ok=False)
            now = x + view[0] - at.view[0], y + view[1] - at.view[1]
            if (at.view, at.pos) == stood:
                why = ("" if n == 1 else f"第 {n} 次点完") + ("人没有动" if at.pos else "画面没有移动，看不出人动了没有")
            elif not self._inside(first, *now):
                why = "点的那一处已经在画面外，没有再点"
            elif not self._still_stands(first, (x, y), now):
                why = "点的那一处和原来不一样了，对方走开了，或者被挡住、换了姿势，没有再点"
            else:
                why = f"对方还在原处，点了 {n} 次都没有搭上"
                continue
            break
        gone = f"人离出发处 {math.dist(start, at.pos):.0f} 点，" if start and at.pos else ""
        where = "停在画面 ({}, {}){}".format(at.pos[0] - at.view[0], at.pos[1] - at.view[1], "（没看到人，是推算的）" if at._unseen else "") if at.pos else "看不出人在画面的哪里"
        moved = f"镜头移了 ({at.view[0] - view[0]}, {at.view[1] - view[1]})，点的那一处现在是画面 ({now[0]}, {now[1]})"
        return Report(f"点了 {n} 次，没有打开对话框：{why}。{gone}{where}；{moved}。", ok=False)

    # --- fights ---------------------------------------------------------------------------------------------------------------------
    def _wait_fight(self, a: dict) -> Report:
        """Press nothing until the fight wants a command or is over."""
        w, begin, limit = self.win, self.win.now(), max(1.0, min(FIGHTS, a.get("seconds", FIGHTS)))
        kind, since, fought, away, won = "", begin, self._fighting, False, None  # kind: what is on the screen, since when; away: has it been anything but a map?
        was = None  # the picture before
        while True:
            f, now = w.capture(), w.now()
            moved, was = was is None or differing(was, f).mean() >= kit.NOTHING, f
            fought |= self._fighting
            if self._talking or talk.spoken(f):
                is_, stays = "talk", STAYS
            elif fight.waits(f):
                is_, stays = "asks", STAYS
            elif self._dark:
                is_, stays = "dark", math.inf
            elif self.atlas.sure:
                is_, stays = "map", STAYS if away else LEFT
            elif self._fighting and self.atlas.fought_here():
                is_, stays = ("sheet", SHEET) if self._won and not moved else ("fight", math.inf)
            else:
                is_, stays = "unknown", LEFT if self._fighting else NO_FIGHT
            away |= is_ != "map"
            if fight.won(f):
                won = f[fight.RESULT]  # as it is at last, with all that is written
            if is_ != kind:
                kind, since = is_, now
            if now - since >= stays or now - begin >= limit:
                break
            w.sleep(LOOK)
        pages, text = [] if won is None else [won], f"等了 {now - begin:.1f} 秒" + ("，看到“战斗胜利”，留了图" if won is not None else "")
        if now - since < stays:
            return Report(f"{text}。时间到了，{'画面还是全黑的' if kind == 'dark' else '没有等到命令按钮，也没有回到大地图'}。", pages, ok=False, acted=away)
        if kind == "asks":
            return Report(f"{text}。战斗的命令按钮出来了。", pages, acted=True)
        if kind == "unknown":
            self._fighting = self._won = False
        why = {
            "talk": "有人说话，对话还开着",
            "sheet": "已经打赢，画面停着不动了，在等按键",
            "map": "回到大地图了" if fought else "现在是大地图，没有看到战斗的命令按钮",
            "unknown": "战斗的画面不在了，现在的画面认不出来，可能是还没记下来的地方，或者有剧情" if fought else f"{NO_FIGHT:g} 秒没有看到战斗的命令按钮，也认不出现在的画面",
        }[kind]
        return Report(f"{text}。{why}。", pages, ok=fought or kind == "talk", stop=why, acted=away)

    # --- the large map --------------------------------------------------------------------------------------------------------------
    def _draw(self, area: Area) -> tuple[Image.Image, str]:
        x0, y0, x1, y1 = area.seen_box()
        by = min(1.0, LARGEST[0] / (x1 - x0), LARGEST[1] / (y1 - y0))
        im = Image.fromarray(colours(area.canvas[area._part((x0, y0), x1 - x0, y1 - y0)]))
        im = im.resize((max(1, round((x1 - x0) * by)), max(1, round((y1 - y0) * by))), Image.Resampling.LANCZOS)
        self._shown = area, (x0, y0), by
        d, f = ImageDraw.Draw(im), font(15)
        on = lambda p: ((p[0] - x0) * by, (p[1] - y0) * by)  # noqa: E731
        name = lambda p: "({:.0f}, {:.0f})".format(*on(p))  # noqa: E731

        def spot(p: Pos, colour, r: float, text: str = "") -> None:
            x, y = on(p)
            d.ellipse((x - r, y - r, x + r, y + r), fill=colour, outline=(0, 0, 0))
            if text:
                d.text((x + r + 2, y - 10), text, font=f, fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))

        for c in area.trail:
            spot(middle(c), GREEN, max(1.2, 2.5 * by))
        for c in area.blocked:
            spot(middle(c), RED, max(1.2, 2.5 * by))
        for c, (i, _) in area.exits.items():
            spot(middle(c), BLUE, 6, "→" + self.atlas.areas[i].label)
        for n, p in area.marks.items():
            spot(p, WHITE, 5, n)
        lines = []
        if area is self.atlas.area and self.atlas.pos:
            spot(self.atlas.pos, YELLOW, 8)
            lines.append(f"你在 {name(self.atlas.pos)}")
        if area.also:
            lines.append(f"并进来的有 {'、'.join('#' + n if n.isdecimal() else n for n in area.also)}")
        lines += [f"和 {x.label} 画面一样" for x in self.atlas.twins(area) if x is not area]
        lines += [f"标记“{n}” {name(p)}" for n, p in area.marks.items()]
        lines += [f"出口 {name(middle(c))} → {self.atlas.areas[i].label}" + ("（从那边来的，回去还没试过）" if c in area.back else "") + ("（上次前往时到了别处）" if c in area.missed else "") for c, (i, _) in area.exits.items()]
        return rulers(im), f"{area.label} 的大地图。" + "；".join(lines) + "。"

    def _find(self, which: str) -> Area | None:
        which = which.strip().strip("#")
        areas = self.atlas.areas.values()
        return next((x for x in areas if which in (str(x.id), x.name, x.label.strip("#"))), None) or next((x for x in areas if which and which in x.also), None)

    def _view(self, a: dict) -> Report:
        which = str(a.get("area", "")).strip()
        area = self._find(which) if which else self.atlas.area
        if area is None:
            self._large = None
            return Report("没有这张大地图。" if which else "现在这个画面不在大地图上。", ok=False)
        self._large, text = self._draw(area)
        return Report(text)

    _large: Image.Image | None = None

    # --- walking by it ----------------------------------------------------------------------------------------------------------------
    _down: tuple[str, ...] = ()

    def _keys(self, keys: tuple[str, ...] = ()) -> None:
        """Hold just these arrow keys down from now on."""
        for k in self._down:
            if k not in keys:
                self.win.key_up(k)
        for k in keys:
            if k not in self._down:
                self.win.key_down(k)
        if keys != self._down:
            self._orders = [*self._orders[-15:], (self.win.now(), next((h for h, ks in KEYS.items() if ks == keys), None))]
        self._down = keys

    def _due(self, seen: float, then: float) -> list[tuple[int, float]]:
        """Which way he should have gone, and how many steps, from a picture taken at one time to one at another. The keys work late:
        one pressed now shows after `atlas.late` seconds."""
        late, out = self.atlas.late, []
        for (t, h), (end, _) in zip(self._orders, [*self._orders[1:], (math.inf, None)]):
            span = min(end + late, then) - max(t + late, seen)
            if h is not None and span > 0:
                out.append((h, span / PACE))
        return out

    def _where(self, area: Area, at: tuple[Pos, float], then: float) -> Pos:
        """Where he is in a picture taken then, if he was seen here (place, when) and has done since what the keys said."""
        c, steps = cell(at[0]), 0.0
        for h, due in self._due(at[1], then):
            steps += due
            for _ in range(round(steps)):
                n = c[0] + WAYS[h][0], c[1] + WAYS[h][1]
                if n in area.blocked or (c, h) in area.refused:
                    break
                c = n
            steps -= round(steps)
        return c

    def _way(self, ground: _Ground, start: Pos, goal: Pos) -> list[Pos] | None:
        """From point to point of the grid: where he has been, wherever that leads there; else over ground that has been seen and has
        not refused him."""
        a, b = cell(start), cell(goal)
        grid, x0, y0, wide, high, refused, shut = ground.cost, ground.x0, ground.y0, ground.wide, ground.high, ground.refused, ground.shut
        ways = [(h, dx, dy, 1.41 if dx and dy else 1.0) for h, (dx, dy) in WAYS.items()]
        cost, back, heap, looked, done = {a: 0.0}, {}, [(0.0, a)], 0, set()
        while heap and looked < LARGE:
            _, c = heapq.heappop(heap)
            if c in done:
                continue
            done.add(c)
            looked += 1
            if c == b:
                way = [b]
                while way[-1] in back:
                    way.append(back[way[-1]])
                return way[::-1]
            (x, y), before = c, cost[c]
            for h, dx, dy, far in ways:  # as in `_Ground.step`; a call for each of a hundred thousand took most of the time
                u, v = x + dx, y + dy
                if not (0 <= u - x0 < wide and 0 <= v - y0 < high):
                    continue
                g = before + grid[v - y0][u - x0] * far
                n = u, v
                if g < cost.get(n, math.inf) and (c, h) not in refused and not (dx and dy and (u, y) in shut and (x, v) in shut):
                    cost[n], back[n] = g, c
                    p, q = abs(u - b[0]), abs(v - b[1])
                    heapq.heappush(heap, (g + (p + 0.41 * q if p > q else q + 0.41 * p), n))
        return None

    def _go(self, goal: Pos, leave: bool = False, walked_only: bool = False, by_trail: bool = False) -> tuple[bool, str]:
        """Walk to a place on this map by the arrow keys, looking all the time where he is. `leave`: it is an exit, so go on from there.
        `walked_only`: not over ground where he has never been. `by_trail`: over that only where nothing else leads on; the same with `leave`."""
        a, w = self.atlas, self.win
        w.capture()
        if self._talking:
            return False, "没有走：对话框开着。"
        if not (a.sure and a.pos):
            return False, "没有走：程序不知道人在哪里。"
        area, start, begin = a.area, a.pos, w.now()
        by_trail, self._torn = by_trail or leave, False

        def look_up(p: Pos, *known) -> tuple[_Ground, list[Pos] | None]:
            """The ground as far as it is known now, and the way over it: his old track, if that leads there and is not much longer, until
            something has been in his way twice; and again after ENOUGH times. He may go one step beside it; two only if it has gaps, since from both sides of a wall that is
            all the way through. Between random points of that temple, with walls that let nobody through, he arrived in 48 of 48 walks to
            exits and 58 of 60 to other points; with two steps from the start in 29 and 30 of 48."""
            track = _Ground(area, *known, walked=1, by_trail=by_trail, goal=cell(goal))
            old = self._way(track, p, goal)
            if old and (by_trail or walked_only):
                return track, old
            for walked in (2, 0) if by_trail else TORN if walked_only else (0,):
                ground = _Ground(area, *known, walked=walked, by_trail=by_trail, goal=cell(goal))
                if way := self._way(ground, p, goal):
                    self._torn = self._torn or walked > 2
                    break
            tried = known[2] if known else 0
            return (track, old) if old and (not way or tried >= ENOUGH or tried < 2 and _length(old) - _length(way) <= ROUND_BY) else (ground, way)

        (stopped, there, before, hits), self._stopped = self._stopped, (None, goal, 0, [])
        if stopped is not area or math.dist(there, goal) > BESIDE:  # else the player has been told, and sends him again
            before, hits = 0, []
        ground, way = look_up(a.pos, hits, set(), before)
        if not way:
            return False, "没有走：" + ("走过的绿点没有连到那里。" if walked_only else "图上找不到路。")
        at, odd = (a.pos, w.seen), 0  # where he was seen last, and when; pictures since in which he seems to be somewhere else
        still, moved, gone, refused, tries, last = a.pos, w.now(), 0, before, 0, a.pos  # tries: how often he has gone the last steps
        been, there, slide = set(), w.now(), [a.pos]  # been: the spots he has come to, since when no new one; slide: where he has been since he goes another way than the key says
        told = lambda: f"离出发处 {math.dist(start, last):.0f} 点，离目标还有 {math.dist(last, goal):.0f} 点{long_way()}"  # noqa: E731
        planned, walked = _length(way), 0.0
        held = None  # what was known when he came to stand; None while he gets on
        heading: int | None = None  # which way he is told to go
        side = ""  # where something was in his way last
        # `hits`: and all of it on this stretch of wall: where he stood, which way he went
        felt: set[Pos] = set()  # where he has been since
        since, presses = self._orders[-1][0] if self._orders else -1.0, 0  # since when: before that it may still be the last key
        out: tuple[Pos, float] | None = None  # where he stood when he set out, and when
        stood: Pos | None = None  # where he stood before he took his last steps by the clock
        in_vain = 0  # how often he has been refused, or has turned back beside a wall, since he came to the last new spot
        met, beside = before, None  # how often he had been refused at the last look; how far he had walked when it was beside the goal first

        def long_way() -> str:
            """Nobody sees him walk but those who read this."""
            return f"（绕了远路：本来约 {planned:.0f} 点，实际走了 {walked:.0f} 点）" if walked > 1.6 * planned + 150 else ""

        def too_far() -> str:
            """Why he does not go on the way that is left. "" if he does."""
            far, new = _length(way), ground.unwalked(way)
            by_the_trail = math.dist(middle(next((c for c in reversed(way) if ground.near(c)), way[0])), goal) <= BESIDE
            in_one_place = leave and new and refused >= IN_VAIN  # it is not that gap in his trail: each time it was another one in the same wall
            if before or not refused or walked + far <= LONGER * planned + MORE or new < FEW and far <= planned + (leave or by_the_trail) * TRUSTED and not in_one_place:
                return ""
            # If he is sent to an exit again he then goes by his trail at once: without the wall he stood swinging to and fro before it for 8 s. Where
            # much of the way is new ground it is better tried afresh: with the wall he went 2550 px for 316 there, and did not arrive.
            self._stopped = area, goal, refused, hits if leave and new < FEW else []
            if in_one_place:
                return f"一共试了 {refused} 次都过不去，剩下的路约 {far:.0f} 点，其中约 {new * STEP} 点没走过"
            return f"别的路还要走约 {far:.0f} 点，{f'其中约 {new * STEP} 点没走过' if new else '都走过'}，没有去绕"

        def no_wall() -> None:
            """It was the game that held him: what has been taken for walls since he stands is taken back."""
            if held:
                area.blocked = {c: t for c, t in area.blocked.items() if c in held[0]}
                area.refused &= held[1]
                area.trail |= held[2]

        def press(h: int | None) -> None:
            nonlocal heading, since, presses, moved, slide, out
            if h == heading:
                return
            if heading is None:
                out = cell(at[0]), w.now()
            if heading is None:
                moved = w.now()
            heading, since, presses, slide = h, w.now(), presses + 1, [at[0]]
            self._keys(KEYS[h] if h is not None else ())

        def shut(c: Pos, h: int) -> None:
            """From here he does not get on this way."""
            nonlocal way, refused, in_vain, side, held
            held = held or (set(area.blocked), set(area.refused), set(area.trail), w.now())
            dx, dy = WAYS[h]
            if (c, h) in area.refused or (c[0] + dx, c[1] + dy) in area.blocked:
                self._close_gap(area, way or [])
            if dx and dy:
                area.refused.add((c, h))
            else:
                area.trail.discard((c[0] + dx, c[1] + dy))  # somebody may stand there now
                area.blocked[(c[0] + dx, c[1] + dy)] = w.now()
            hits.append((c, h))
            way, refused, in_vain, side = None, refused + 1, in_vain + 1, f"{SIDES[h // 45]}边有东西挡着，"

        def anew() -> bool:
            """Look the way up from where he stands."""
            nonlocal ground, way, moved
            ground, way = look_up(at[0], hits, {c for c in felt if math.dist(c, cell(at[0])) >= 4}, refused)
            moved = w.now()
            return bool(way)

        try:
            while w.now() - begin < LONGEST:
                if a.areas.get(area.id) is not area and a.area is not None:
                    return False, f"停下来了：{area.label} 和 {a.area.label} 是同一处，大地图刚并成一张。之前{told()}。"
                if a.area is not None and a.area is not area:
                    return leave, f"{'到了' if leave else '没走到：途中换了地方，现在在'} {a.area.label}{long_way()}。"
                if self._talking:  # before asking where he is: in 8 of 53 recorded talks that was not known
                    no_wall()  # a story may hold him before the box opens: 0.8 s in a recording
                    return False, f"停下来了：对话框打开了。之前{told()}。"
                if a.sure and a.pos and odd < ODD and not self._likely(area, at, a.pos):
                    odd += 1  # somebody else, or he was found in the wrong place: on by the clock, for some looks
                    w.sleep(LOOK)
                    continue
                if not a.sure or a.pos is None:
                    gone += 1
                    if gone >= GONE:
                        was = heading
                        press(None)
                        if leave and math.dist(last, goal) <= BY_THE_DOOR and self._arrives(area, was or 0):
                            continue
                        if a.sure:
                            return False, f"停下来了：还在 {a.area.label}，但看不出人在画面的哪里。之前{told()}。"
                        no_wall()
                        return False, f"停下来了：{self._lost()}。之前{told()}。"
                    w.sleep(LOOK)
                    continue
                if odd >= ODD:
                    slide = [a.pos]
                walked += math.dist(at[0], a.pos)
                gone, odd, last, at = 0, 0, a.pos, (a.pos, w.seen)
                if a.pos != still:
                    if presses == 1 and still == start:  # his first step: so late do keys work
                        steps = max(abs(a.pos[0] - still[0]), abs(a.pos[1] - still[1])) / STEP
                        a.late += 0.3 * (min(max(w.seen - since - (steps - 0.5) * PACE, 0.03), 0.25) - a.late)
                    still, moved, held, stood = a.pos, w.seen, None, None
                rests = heading is None and w.seen - since > (SLOW if a.pos == stood else a.late + PACE) and w.seen - moved > 2 * PACE  # he stands, and this is where
                if heading is None and not rests:
                    w.sleep(LOOK)
                    continue
                soon = self._where(area, at, w.now() + a.late)  # where he will be when a key that is pressed now works
                if math.dist(a.pos if rests else middle(soon), goal) <= NEAR * (1 + min(tries // 2, 2)):
                    if leave:
                        if self._out(area, goal, heading or 0):
                            heading, since = None, w.now()
                            continue
                        return False, f"没走到：到了以前出去的地方，可是没有出去。{told()}。"
                    if rests:
                        return True, f"走到了{long_way()}。"
                    press(None)
                    w.sleep(LOOK)
                    continue
                here = cell(a.pos)
                if rests and out:
                    for h in self._hindered(*out, here):
                        shut(here, h)
                    out = None
                if hits and math.dist(middle(here), goal) < min(math.dist(middle(c), goal) for c, _ in hits) - PAST:
                    hits.clear()
                    felt.clear()
                if hits:
                    felt.add(here)
                if (spot := (a.pos[0] // SPOT, a.pos[1] // SPOT)) not in been:
                    been.add(spot)
                    there, in_vain = w.now(), 0
                elif not leave and not before and in_vain >= IN_VAIN:
                    self._stopped = area, goal, refused, []
                    return False, f"没走到：在这一带试了 {IN_VAIN} 次，找不到过去的路，最后一次是{side.split('边')[0]}边过不去。{told()}。"
                elif not leave and side and w.now() - there > TRIES and math.dist(a.pos, goal) <= BESIDE:
                    return True, f"走到了旁边：离那里还有 {math.dist(a.pos, goal):.0f} 点，再近就有东西挡着{long_way()}。"
                elif w.now() - there > AROUND:
                    return False, f"没走到：在这一带来回走了 {AROUND:g} 秒，找不到过去的路{f'，最后一次是{side.split("边")[0]}边过不去' if side else ''}。{told()}。"
                past = heading is None or w.seen - since < a.late + 2 * PACE
                if past:
                    slide = [a.pos]
                elif a.pos != slide[-1]:
                    past = not _off(slide[-1], a.pos, heading)
                    if not past:
                        slide.append(a.pos)
                slid = math.dist(slide[1], slide[-1]) if len(slide) > 2 else 0.0  # the first step may still be from the key before
                ends = w.now() - moved > TICK + LOOK  # in a corner
                if len(slide) > 1 and not past and slid < ALONG and not ends:
                    w.sleep(LOOK)  # on along the wall, if it is one: so all of it is known at once
                    continue
                if len(slide) == 1 or slid < SLID and not ends:
                    slide = [a.pos]
                else:
                    was, by = heading, slide
                    press(None)  # stands still while the way is looked up
                    dx, dy = WAYS[was]
                    known = len(area.refused) + len(area.blocked)
                    hits.append((cell(by[0]), was))
                    for c in _line(by[1:])[: None if ends else -1]:
                        area.refused.add((c, was))
                        if not (dx and dy) and (c[0] + dx, c[1] + dy) not in area.trail:
                            area.blocked[(c[0] + dx, c[1] + dy)] = w.now()
                    refused, in_vain = refused + 1, in_vain + 1
                    area.refused.add((cell(by[0]), was))
                    if known + 1 >= len(area.refused) + len(area.blocked):  # hardly anything new: a gap that he cannot hit, two points a look
                        self._close_gap(area, way or [])
                    way, side, out = None, f"{SIDES[was // 45]}边有斜着的墙挡着，", None
                    continue
                due = self._due(moved, w.seen)
                if sum(n for _, n in due) > STUCK:
                    was = max(due, key=lambda d: d[1])[0]
                    press(None)
                    if a.covered():
                        no_wall()
                        return False, f"停下来了：有个框盖住了画面，多半是有人说话。之前{told()}。"
                    shut(here, was)
                    out, soon = None, here
                if refused > met:
                    met = refused
                    if not leave and math.dist(a.pos, goal) <= BESIDE:
                        beside = walked if beside is None else beside
                        if walked - beside > ROUND_IT:
                            return True, f"走到了旁边：离那里还有 {math.dist(a.pos, goal):.0f} 点，再近就有东西挡着，绕了一圈，换一边也一样{long_way()}。"
                if refused >= REFUSED:
                    return False, f"没走到：{side}试了 {refused} 次过不去。{told()}。"
                if way is None and (why := too_far() if anew() else f"{'走过的绿点里' if walked_only else '图上'}没有别的路"):
                    if held and w.now() - held[3] < HOLDS:
                        way = None
                        w.sleep(LOOK)  # is it the game that holds him? Then something comes up soon
                        continue
                    return False, f"没走到：{side}{why}。{told()}。"
                if hits and heading is not None and w.seen - since < a.late + 2 * PACE:
                    w.sleep(LOOK)  # by a wall one thing after the other: does he get on this way?
                    continue
                if hits and min(math.dist(c, soon) for c in way) > 1.5:
                    way = self._way(ground, middle(soon), goal) or way  # not back to where he should have turned
                    soon = self._where(area, at, w.now() + a.late)  # on a large map that takes up to 0.4 s
                way = way[min(range(min(len(way), AHEAD)), key=lambda i: (math.dist(way[i], soon), -i)) :]
                line = ground.straight(soon, way, heading)
                if line is None:  # beside the way, and from here it does not go on like that
                    press(None)
                    way = None
                    continue
                turned, steps, then = line
                if heading is not None and abs((turned - heading + 180) % 360 - 180) > 90:
                    press(None)  # back again: from where he stands, or he swings to and fro
                    way, in_vain = None, in_vain + bool(hits)
                    continue
                if rests and not hits and (legs := ground.last(soon, way)):
                    tries, stood = tries + 1, a.pos
                    for h, n in legs:
                        press(h)
                        end = w.now() + max(n, 1.3) * PACE
                        while end - w.now() > 2 * LOOK:
                            w.sleep(LOOK)
                        w.wait(end - w.now())
                    press(None)
                    w.sleep(LOOK)
                    continue
                press(turned)
                if steps * PACE < TICK and not hits:
                    w.wait(max(steps, 1.3) * PACE)
                    press(then)
                w.sleep(LOOK)
            return False, f"没走到：已经走了 {LONGEST:g} 秒，先停一下。{told()}。"
        finally:
            self._keys()

    _torn = False  # did the last way lead over a place where his track is torn?
    # Where he did not go a long way round: the map, the goal, how often he had been refused, and the wall he stood before
    _stopped: tuple[Area | None, Pos, int, list[tuple[Pos, int]]] = None, (0, 0), 0, []

    def _lost(self) -> str:
        """Why the place is not known any more, as far as the picture tells."""
        return "画面全黑了，可能正要开战，或者正在换地方" if self._dark else "认不出现在的画面，可能进了战斗、有剧情，或者到了新地方"

    def _hindered(self, c: Pos, t: float, here: Pos) -> set[int]:
        """He set out from c at this time and stands here now: which ways does he not get on from here, if that can be told?
        Real, 20270101-071246: above a wall he slid a step to the left or right each time, was reckoned to be through it, let go, and set out again, for
        8 s. Nothing of the wall was noted, so each time it was the same way."""
        ends = [*self._orders[1:], (self.win.now(), None)]
        ways = [(h, (end - begin) / PACE) for (begin, h), (end, _) in zip(self._orders, ends) if begin >= t and h is not None]
        if here == c:
            return {h for h, _ in ways}
        for i in (0, 1):  # all the keys sent him up, and he is no higher: he has only slid along a wall
            there = [WAYS[h][i] * n for h, n in ways]
            if (all(n > 0 for n in there) or all(n < 0 for n in there)) and abs(sum(there)) >= AT_LEAST and (here[i] - c[i]) * sum(there) <= 0:
                return {max(ways, key=lambda o: o[1])[0]}
        (h, n), done = ways[0], max(abs(here[0] - c[0]), abs(here[1] - c[1]))
        return {h} if len(ways) == 1 and done < n - 2 and here == (c[0] + done * WAYS[h][0], c[1] + done * WAYS[h][1]) else set()

    _orders: list[tuple[float, int | None]] = []  # when the keys were changed, and which way he has been told to go since

    def _likely(self, area: Area, at: tuple[Pos, float], p: Pos) -> bool:
        """Can he have come here since he was seen there? He may also have been held up on the way."""
        (x, y), (u, v), (i, j) = cell(at[0]), self._where(area, at, self.win.seen), cell(p)
        return min(x, u) - STRAY <= i <= max(x, u) + STRAY and min(y, v) - STRAY <= j <= max(y, v) + STRAY

    def _close_gap(self, area: Area, way: list[Pos]) -> None:
        if fresh := next((c for c in way[1:] if c not in area.trail), None):
            area.blocked[fresh] = self.win.now()

    def _arrives(self, area: Area, heading: int) -> bool:
        """He has gone out of this area: does another one come up? One he has never been to is known only once he has walked in it."""
        now, on = self.win.now, self.win.now() + STRANGE
        end = now() + LOADS
        while now() < end and self.atlas.area in (None, area) and not self._talking:
            if self._dark:
                on = now() + STRANGE
            elif self.atlas.area is None and now() > on:
                self._keys(KEYS[heading])
                self.win.sleep(8 * LOOK)
                self._keys()
                on = end
            self.win.sleep(LOOK)
        return self.atlas.area not in (None, area)

    def _out(self, area: Area, goal: Pos, heading: int) -> bool:
        """He stands where he once went out of this area: on from there, the way he went then, or one near it, each time from where the
        exit is. False: no way leads out. If somebody begins to talk it stops trying, and `_go` tells."""
        a, w = self.atlas, self.win
        first = area.heads.get(cell(goal), heading)
        for h in [(first + turn) % 360 for turn in (0, 45, -45, 90, -90)]:
            if h != first and a.pos and math.dist(a.pos, goal) > NEAR:  # the way before has led him along the wall
                back, _ = self._go(goal)
                if self._talking or a.area is not area:
                    return True
                if not back:
                    return False
            self._keys(KEYS[h])
            moved, was = w.now(), (a.view, a.pos)
            end = moved + OUT
            while (w.now() < end or a._unseen and w.now() < min(end + OUT, moved + HELD_UP)) and a.sure and a.area is area and not self._talking:
                w.sleep(LOOK)
                if (a.view, a.pos) != was:
                    was, moved = (a.view, a.pos), w.now()
            self._keys()
            if self._talking:
                return True
            if (not a.sure or a.area is not area) and self._arrives(area, h):
                return True
        return False

    def _make_out(self) -> str:
        """The place is known, but not where he is in it, as at its edge when he has just come in: a few steps, until he is made out.
        First on the way he came in, then where most of his trail lies from there, and never back to the door, 45 degrees to either side of it. What
        was done, in words; "" if nothing. Real: out of a hole in the rock, going down to the left. The way on was down to the right; he was sent down to
        the left, where he could not go, and then up, back into the hole."""
        a, w = self.atlas, self.win
        if a.pos:
            return ""
        w.capture()
        if self._talking or not a.sure or a.pos:
            return ""
        area, first, (x, y) = a.area, a._left[2] if a._left else None, cell((a.view[0] + FEET[0], a.view[1] + FEET[1]))
        back = None if first is None else (first + 180) % 360
        if door := self._came_by():
            (x, y), back = door, area.heads.get(door, back)
            first = None if back is None else (back + 180) % 360
        ways = [h for h in (180, 0, 90, 270, 135, 225, 45, 315) if back is None or abs((h - back + 180) % 360 - 180) > 45]
        trail = {h: sum((x + dx * i, y + dy * i) in area.trail for i in range(1, 13)) for h, (dx, dy) in WAYS.items()}
        lost = lambda: a.sure and a.area is area and not a.pos and not self._talking  # noqa: E731
        gone = []
        for h in sorted(ways, key=lambda h: (h != first, -trail[h]))[:TURNED]:
            if not lost():
                break
            gone.append(SIDES[h // 45])
            self._keys(KEYS[h])
            end = w.now() + SHOWS
            while w.now() < end and lost():
                w.sleep(LOOK)
            self._keys()
            w.sleep(a.late + 2 * PACE)
        end = w.now() + LOADS
        while not a.sure and not self._talking and w.now() < end:  # has he gone out?
            w.sleep(LOOK)
        if a.sure and a.area is not area:
            return f"为了看出人在哪里，往{'、'.join(gone)}走了几步，却从 {area.label} 走到了 {a.area.label}。"
        return f"先往{'、'.join(gone)}走了几步，{'好看出人在哪里' if a.sure and a.pos else '还是没看出人在哪里'}。"

    def _came_by(self) -> Pos | None:
        """The exit of this place that he has just come in by, if he has not been made out since; it can be seen then."""
        a = self.atlas
        if not a._left or a._left[0] is a.area:
            return None
        old, p = a._left[:2]
        near = [q for c, (to, q) in sorted(old.exits.items(), key=lambda e: math.dist(middle(e[0]), p or (0, 0))) if to == a.area.id]
        doors = [c for c, (to, _) in a.area.exits.items() if to == old.id and 0 <= middle(c)[0] - a.view[0] < W and 0 <= middle(c)[1] - a.view[1] < H]
        return min(doors, key=lambda c: math.dist(middle(c), near[0]) if near else 0, default=None)

    def _place(self, x: float, y: float) -> tuple[Area, Pos] | None:
        """What a point of the map shown last stands for."""
        if not self._shown:
            return None
        area, (x0, y0), by = self._shown
        return area, (round(x / by) + x0, round(y / by) + y0)

    def _walk_on_map(self, a: dict) -> Report:
        found = self._place(a["x"], a["y"])
        if not found:
            return Report("没有走：请先用 view_map 看大地图。", ok=False)
        area, p = found
        shown = self._make_out() if area is self.atlas.area else ""
        if area is not self.atlas.area:
            return Report(f"{shown}没有走：上一次看的是 {area.label} 的大地图，人不在那里。", ok=False)
        if not a.get("walked_only"):
            ok, text = self._go(p)
            return self._told_walk(ok, shown + text)
        goal = middle(min(area.trail, key=lambda c: math.dist(middle(c), p), default=cell(p)))
        if self.atlas.pos and self._round(area, goal, set()):
            return self._journey(area, goal, "", shown + "绿点隔着墙，从别的大地图绕过去。")
        ok, text = self._go(goal, walked_only=True)
        off = math.dist(goal, p)
        text += f"绿点中间有断开的地方（不到 {2 * (TORN[-1] + 1) * STEP} 点），路线从那里照直穿过。" if self._torn else ""
        return self._told_walk(ok, shown + text + (f"这是离选的位置最近的绿点，相差 {off:.0f} 点。" if ok and off > NEAR else ""))

    def _told_walk(self, ok: bool, text: str) -> Report:
        self.settle()
        return Report(text, ok=ok)

    def _gone(self, a: tuple[Pos, Pos | None], heading: int) -> float:
        """How many px he has got on this way since then (view, place). The view tells it also where a wall hides him; only where it
        stands still, at the edge of a map, it takes him."""
        (x, y), (u, v) = a[0], self.atlas.view
        if (x, y) == (u, v) and a[1] and self.atlas.pos:
            (x, y), (u, v) = a[1], self.atlas.pos
        dx, dy = WAYS[heading]
        return ((u - x) * dx + (v - y) * dy) / math.hypot(dx, dy)

    def _walk_along(self, a: dict) -> Report:
        """Hold the arrows; where something holds him up, a little to one side or the other, and on the same way."""
        at, w = self.atlas, self.win
        h = next((h for h, ks in KEYS.items() if set(ks) == {k for one in a["keys"] for k in one.split("+")}), None)
        if h is None:
            return Report("没有走：keys 要填一个方向键，或者相邻的两个。", ok=False)
        w.capture()
        if self._talking or not at.sure:
            return Report("没有走：" + ("对话框开着。" if self._talking else "认不出现在的画面，看不出有没有被挡住。"), ok=False)
        here = lambda: (at.view, at.pos)  # noqa: E731
        area, begin, seconds = at.area, w.now(), max(0.1, min(kit.MAX_HOLD, a["seconds"]))
        up, down = sorted(((h + 90) % 360, (h - 90) % 360), key=lambda s: WAYS[s][1])  # up the screen first: that helped 23 of 26 times, the other way 10 of 18
        far, leg, best, since, gone = 0.0, here(), 0.0, begin, 0  # far: before this leg; best: on it, since when no more
        sets_out = True  # the arrows have just been pressed: it takes a moment until he goes
        left: list[tuple[int, int]] | None = None  # what is still to be tried here; None: nothing in his way
        off, shut, asides, end = 0.0, set(), [], ""  # off: px towards `up` from where he was held up

        def aside(px: float) -> None:
            """So far towards `up`, or the other way if it is less than 0."""
            nonlocal off
            side, n = up if px > 0 else down, abs(px) / (STEP * math.hypot(*WAYS[h]))
            self._keys(KEYS[side])
            w.sleep(max(n, 1.3) * PACE)
            self._keys()
            w.sleep(at.late + 2 * PACE)
            moved = self._gone(leg, up)
            if abs(moved - off) < abs(px) / 2:
                shut.add(side)
            off = moved

        def held_up() -> str:
            """The time is up before he has got past what is in his way. Real: "0 px, the time is up" was all that was told, 10 times in one
            recording, after up to 2 s of steps aside; in one of them he had gone 80 px and more to the side, and that was not told either."""
            side = self._gone(leg, up)
            where = f"，人在被挡住处的{SIDES[(up if side > 0 else down) // 45]}边 {abs(side):.0f} 点" if abs(side) >= STEP else ""
            return f"，那时前面有东西挡着，正在往两旁让开，还没过去，也没试完{where}"

        try:
            self._keys(KEYS[h])
            while not end:
                w.sleep(LOOK)
                gone = 0 if at.sure else gone + 1
                if self._talking:
                    end = "对话框打开了"
                elif at.sure and at.area is not area:
                    end = f"换了地方，现在在 {at.area.label}" if at.areas.get(area.id) is area else f"{area.label} 和 {at.area.label} 是同一处，大地图刚并成一张"
                elif gone >= GONE:
                    end = self._lost()
                if end:
                    break
                if gone:
                    continue
                now = self._gone(leg, h)
                if now > best:
                    best, since, sets_out = now, w.now(), False
                if left is not None and best >= FREED:
                    asides.append(f"往{SIDES[(up if off > 0 else down) // 45]} {abs(off):.0f} 点")
                    left = None
                if w.now() - begin >= seconds:
                    return self._told_along(h, far + best, asides, "时间到了" + (held_up() if left is not None else ""))
                if w.now() - since <= (SLOW if sets_out else HELD_UP):
                    continue
                self._keys()
                if left is None:  # here something is in his way
                    far, leg, best, off = far + best, here(), 0.0, 0.0
                    shut, left = set(), [(s, n) for n in ASIDE for s in (up, down)]
                while left and left[0][0] in shut:
                    left.pop(0)
                if not left:
                    if abs(off) > STEP:
                        aside(-off)
                    return self._told_along(h, far + best, asides, f"前面有东西挡着，往{SIDES[up // 45]}、{SIDES[down // 45]}让开也过不去")
                side, n = left.pop(0)
                aside(n * STEP * math.hypot(*WAYS[h]) * (1 if side == up else -1) - off)
                best, since, sets_out = max(0.0, self._gone(leg, h)), w.now(), True
                if not self._talking:
                    self._keys(KEYS[h])
        finally:
            self._keys()
        return self._told_along(h, far + best, asides, end, stop=end)

    def _told_along(self, h: int, far: float, asides: list[str], end: str, stop: str = "") -> Report:
        self._keys()
        self.settle()
        text = f"朝{SIDES[h // 45]}走了 {far:.0f} 点。" + (f"途中 {len(asides)} 次被挡住，让开后接着走：{'、'.join(asides)}。" if asides else "")
        return Report(f"{text}停下来是因为{end}。", ok=bool(stop) or far >= STEP, stop=stop)

    def _piece(self, area: Area, p: Pos) -> int | None:
        """Which piece of his track on this map this place lies on. None: it is not beside any."""
        if self._parts.get(area.id, (-1,))[0] != (n := len(area.trail) + len(area.dim)):
            self._parts[area.id] = n, _pieces(area)
        x, y = cell(p)
        near = [c for dx in range(-3, 4) for dy in range(-3, 4) if (c := (x + dx, y + dy)) in area.trail]
        return self._parts[area.id][1][min(near, key=lambda c: math.dist(c, (x, y)))] if near else None

    def _round(self, goal: Area, spot: Pos | None, tried: set[tuple[int, Pos]]) -> tuple[Pos, int, int] | None:
        """As `_next`, but to this place in the area, and only by his old tracks: also out of a map and back into it, where a wall is between.
        None: he need not, or cannot. Real: in a temple of three levels each has parts that only the stairs of another one lead to. He went
        3700 px, most of the way to such a place, and then to and fro before the wall."""
        at = self.atlas
        start, end = (at.area.id, self._piece(at.area, at.pos)), spot and self._piece(goal, spot)
        if start[1] is None or spot and end is None or start == (goal.id, end):
            return None
        if at.area is goal and spot and (way := self._way(_Ground(goal, walked=2), at.pos, spot)) and _length(way) < NEAR_BY:
            return None  # more likely a gap in his track than a wall
        line, first = [start], {start: None}
        for one in line:
            i, piece = one
            area = at.areas[i]
            if i == goal.id and (not spot or piece == end):
                return first[one]
            exits = [(c, to, q) for c, (to, q) in area.exits.items() if to in at.areas and (i, c) not in tried and self._piece(area, middle(c)) == piece]
            for c, to, q in sorted(exits, key=lambda e: (area.missed.get(e[0], 0), e[0] in area.back, math.dist(middle(e[0]), at.pos) if one == start else 0)):  # noqa: B023
                there = to, self._piece(at.areas[to], q)
                if there[1] is not None and there not in first:
                    line.append(there)
                    first[there] = (c, to, 1) if one == start else (*first[one][:2], first[one][2] + 1)
        return None

    def _torn_by(self, area: Area, p: Pos, q: Pos) -> float:
        """How many steps of the way between these two places on a map are not on his track, if he goes from piece to piece of it where they are nearest.
        An exit belongs to the piece next to it, however far: he has gone there, behind a wall perhaps."""
        n = len(area.trail) + len(area.dim)
        if self._gaps.get(area.id, (-1,))[0] != n:
            pieces: dict[int, list[Pos]] = {}
            for c, i in _pieces(area).items():
                pieces.setdefault(i, []).append(c)
            points = [np.array(cs) for cs in pieces.values()]
            far = np.array([[float(np.abs(a[:, None] - b[None]).max(2).min()) if i < j else 0.0 for j, b in enumerate(points)] for i, a in enumerate(points)]).reshape(len(points), len(points))
            far += far.T
            for i in range(len(points)):
                far = np.minimum(far, far[:, i, None] + far[None, i])
            self._gaps[area.id] = n, points, far
        _, points, far = self._gaps[area.id]
        i, j = (min(range(len(points)), key=lambda i: np.abs(points[i] - cell(c)).max(1).min(), default=None) for c in (p, q))  # noqa: B023
        return 0.0 if i is None else float(far[i, j])

    def _next(self, goal: int, tried: set[tuple[int, Pos]]) -> tuple[Pos, int, int] | None:
        """The exit to take next on the way to this area, where it leads, and how many exits there are on that way: with as few exits and as little
        ground between them where he has not walked as can be, see HOP. One that has led elsewhere counts as one more for each time. Of two
        alike, one he has gone through before one where he only came in, and a near one before a far one."""
        at, n = self.atlas, 0
        heap, done = [((0.0, 0, 0.0), 0, at.area.id, at.pos, None)] if goal != at.area.id else [], set()
        while heap:
            (cost, back, near), _, i, p, first = heapq.heappop(heap)
            if i == goal:
                return first
            if (i, p) in done:
                continue
            done.add((i, p))
            area = at.areas[i]
            for c, (to, q) in area.exits.items():
                if to not in at.areas or (i, c) in tried or (to, q) in done:
                    continue
                n += 1  # so that no two in the heap are alike
                each = cost + HOP * (1 + area.missed.get(c, 0)) + self._torn_by(area, p, middle(c)), back + (c in area.back), near if first else math.dist(middle(c), p)
                heapq.heappush(heap, (each, n, to, q, (*first[:2], first[2] + 1) if first else (c, to, 1)))
        return None

    def _travel(self, a: dict) -> Report:
        at, name = self.atlas, a["place"].strip()
        self.win.capture()
        if self._talking:
            return Report("没有走：对话框开着。", ok=False)
        if not at.sure:
            return Report("没有走：程序不知道人在哪里。", ok=False)
        goal: Pos | None = None
        area = self._find(name)
        if area is None:
            of = [x for x in at.areas.values() if name in x.marks]
            area = at.area if at.area in of else of[0] if of else None
            goal = area.marks[name] if area else None
        if area is None:
            return Report(f"没有走：没有叫“{name}”的标记或地方。", ok=False)
        said = self._make_out()
        if not (at.sure and at.pos):
            return self._told_walk(False, said + ("停下来了：对话框打开了。" if self._talking else "没有走：程序不知道人在哪里。"))
        return self._journey(area, goal, name, said)

    def _journey(self, area: Area, goal: Pos | None, name: str, said: str) -> Report:
        """To this area, or to a place in it, which `name` stands for: from map to map."""
        at, tried, taken = self.atlas, set(), set()
        shut: tuple[str, int] | None = None  # the place he has not got to from here, and how many exits the way through it had
        while at.area is not area or goal and at.pos and self._round(area, goal, tried):
            if at.areas.get(area.id) is not area:  # it has just turned out to be of the same place as another map
                area = self._find(str(area.id)) or at.area
                if goal and name not in area.marks:
                    return self._told_walk(False, said + "停下来了：两张大地图刚并成一张，请再用 view_map 看一次。")
                goal = area.marks[name] if goal else None
                continue
            here, hop = at.area, self._round(area, goal, tried) or self._next(area.id, tried)
            if hop is None:
                return self._told_walk(False, f"{said}没走到：别的出口也不知道了。" if said else f"没有走：还不知道从 {here.label} 怎么去 {area.label}。")
            c, to, exits = hop
            if (here.id, c) in taken:  # round in a circle: the maps are not as they were thought to be
                tried.add((here.id, c))
                continue
            taken.add((here.id, c))
            if shut and exits > shut[1]:  # the player would find him in places he never asked for: from one beside it he went two back
                return self._told_walk(False, f"{said}停在 {here.label}：去 {shut[0]} 的出口没走通，别的路要多绕几个地方，没有去绕。")
            label = at.areas[to].label
            ok, text = self._go(middle(c), leave=True)
            there = at.area is area
            said += text + self._led(here, c, to)
            if (into := at.area) is not here:
                said += self._make_out()
                if at.sure and into and at.area is not into and at.area is not area:  # his first steps took him out again
                    return self._told_walk(False, f"{said}停在 {at.area.label}，没走到。")
            self.settle()
            if not (at.sure and at.pos and at.area) or self._talking or len(tried) >= DOORS:
                if (there or at.sure and at.area is area) and not (goal and at.sure and at.pos and self._round(area, goal, tried)):  # a story may begin at the door
                    if goal and not (at.sure and at.pos):
                        return self._told_walk(False, said + "停下来了：到了那里，还没走到标记。")
                    break
                why = "停下来了：对话框打开了。" if self._talking else "没走到。" if at.sure else "停下来了：认不出画面，可能开始了剧情或战斗。"
                return self._told_walk(False, said + ("" if "停下来了" in said or "没" in said else why))
            if at.area is here:  # not through this one
                tried.add((here.id, c))
                shut = label, exits
                if "没有出去" in text and any(i == to and q != c for q, (i, _) in here.exits.items()):
                    here.shut(c)
                    at._touch(here)
            else:
                shut = None
                if at.area.id != to:
                    tried.add((here.id, c))
        if goal:
            ok, text = self._go(goal, by_trail=True)
            return self._told_walk(ok, said + text)
        return self._told_walk(True, said or f"已经在 {area.label}。")

    def _led(self, here: Area, c: Pos, to: int) -> str:
        """He was sent out by this exit: did it lead where it should? If not, again and again, it is taken from the map. Real: one had been noted in
        the wrong place, `travel_to` came to another room by it, and it would have gone that way each time. What was done, in words."""
        at = self.atlas
        if not at.sure or at.area in (None, here) or here.exits.get(c, (None,))[0] != to or to not in at.areas:
            return ""  # not out, or `Atlas` has noted already where it leads now
        if any(x is at.area for x in at.twins(at.areas[to])):
            here.missed.pop(c, None)
            return ""
        here.missed[c] = here.missed.get(c, 0) + 1
        at._touch(here)
        if here.missed[c] < MISSED:
            return ""
        here.shut(c)
        return f"从 {here.label} 去 {at.areas[to].label} 的这个出口，连着 {MISSED} 次到了别处，已从图上去掉。"

    def _mark(self, a: dict) -> Report:
        at = self.atlas
        if not at.sure or not at.pos and "x" not in a:
            return Report("没有记下：程序不知道人在哪里。", ok=False)
        at.area.marks[a["name"]] = (round(a["x"]) + at.view[0], round(a["y"]) + at.view[1]) if "x" in a and "y" in a else at.pos
        at._touch(at.area)
        return Report(f"已在 {at.area.label} 标记“{a['name']}”。")

    def _name(self, a: dict) -> Report:
        if not self.atlas.area:
            return Report("没有记下：现在这个画面不在大地图上。", ok=False)
        self.atlas.area.name = a["name"]
        self.atlas._touch(self.atlas.area)
        return Report(f"这里命名为“{a['name']}”。")

    def _other(self, a: dict) -> Report:
        at, name = self.atlas, a["place"].strip()
        if not at.sure or not at.area or not name:
            return Report("没有记下：" + ("要写这一处的名字。" if at.sure and at.area else "现在这个画面不在大地图上。"), ok=False)
        here, there = at.area, self._find(name)
        if there is here:
            return Report(f"没有记下：现在就认作 {here.label}。", ok=False)
        if there and not any(x is there for x in at.twins(here)):
            return Report(f"没有记下：{there.label} 是另一幅画面，和这里不一样。", ok=False)
        doors = [(x, self._find(x)) for x in a.get("exits", []) if x.strip()]
        for x, d in doors:
            if d is None or not any(i == d.id for i, _ in here.exits.values()):
                return Report(f"没有记下：{here.label} 的图上没有通到“{x}”的出口。", ok=False)
        now = at.apart(name, there, [d for _, d in doors])
        to = "、".join(dict.fromkeys(at.areas[i].label for i, _ in now.exits.values() if i in at.areas))
        return Report(f"这里{'改认作' if there else '另开了一张大地图：'} {now.label}，和 {here.label} 分开。" + (f"它的出口通到：{to}。" if to else "它还没有出口。"))

    def tools(self) -> list[Tool]:
        spot = {"x": NUM, "y": NUM}
        tools = [
            *super().tools(),
            Tool("read_dialogue", "读对话", f"把开着的对话一句句读完：每句等字出齐、黄色小花出现，留下画面，再按一次空格。各句和中途出现的橙色提示（如“得到……”）按顺序给你看。不用对话框、直接写在画面上的话（上面橙色人名，下面白色或淡黄色的字）也一样读；没有小花就自己消失的，不按键，留下最后的样子；对话框里不等按键就自己过去的（如整个画面偏黄偏红的回忆，和有些剧情），也每句留一张；划过对话框的雨丝不算字。对话框消失 wait 秒没有再出现（不填是 {AWAIT:g}，最多 {LONGEST_WAIT:g}）就停；中间画面全黑时重新算起，最多为此多等 {LONGEST_WAIT:g} 秒。"
                 f"字不再增加后 {TYPED:g} 秒还没有小花、提示 {TYPED:g} 秒不消失、按了空格翻不过去，或翻满 most 句（不填是 {MOST}，也是上限），也会停下来说明是哪一种。没有小花就不按键。读到要选“是 / 否”的一句，留下画面就停，不按键，说明光标在哪一个上，由你自己选。它不会去搭话：开始时没有对话框，等 wait 秒，等不到就不按键。",
                 {"wait": NUM, "most": INT}, self._read_dialogue, [], move=True),
            Tool("talk_to", "搭话", f"用鼠标点画面 (x, y) 处的人，对话框打开后照 read_dialogue 读完，wait 和 most 的意思也一样；遇到“是 / 否”同样停下，不替你选。点得远时，游戏只让人朝那边走约 0.8 秒就停，不一定搭上话；这时如果点的那一处看上去和原来一样，就按镜头移动算出它现在的位置，再点一次，最多点 {CLICKS} 次。"
                 "点了以后只出现橙色提示、没有对话时，留下提示的图，报告“没有对话，只出现了 n 条橙色提示”，算办成了。还是没有对话框就停下来，说明原因：人没有动、点的那一处变了样（对方走开了或被挡住）、到了画面外、换了地方，还是点满了次数；并报告人停在画面哪里、镜头移了多少、点的那一处现在在画面哪里。对话框开着时不点。",
                 {**spot, "wait": NUM, "most": INT}, self._talk_to, ["x", "y"], move=True),
            Tool("wait_fight", "等战斗", f"不按键，让战斗自己走，走到这几种情形之一就停：战斗的命令按钮出来并停住；回到大地图；对话打开；打赢以后画面停着等按键（如“等级提升”的单子）；战斗的画面不在了，又认不出现在的地方。最多等 seconds 秒（不填是 {FIGHTS:g}，也是上限）。"
                 "报告等了几秒、停下来是哪一种；看到“战斗胜利”时，把写着经验和钱的牌子留给你看。开始时命令按钮已经在，就马上停。用在快捷动作里时，命令按钮出来才接着做后面的步骤，别的情形都停。",
                 {"seconds": NUM}, self._wait_fight, [], move=True),
            Tool("view_map", "看地图", "看走过的地方拼成的大地图，和画面上看到的一样，只是缩小了。绿点是走过的地方，红点是走不过去的地方，黄点是现在的位置，蓝点是出口。不填 area 就看现在这里的，也可以写别处的名字或编号。",
                 {"area": STR}, self._view, [], picture=lambda: self._large),
            Tool("walk_on_map", "按地图走", f"走到上一张 view_map 大地图上的某个位置。优先沿走过的地方走，没走过的地方直接朝那边走，被挡住会绕，挡得越多越只走走过的地方。被挡住后，剩下的路加上已经走的比原来远两倍多、又要经过没走过的地方，就停下来，说明还要走多远、有多少没走过。没走过的不到 {FEW * STEP} 点时当作绿点断开，剩下的路比原来的长出 {TRUSTED} 点以上才停，全走过的路也一样；但断在最后、离要去的地方超过 {BESIDE} 点时，剩下的比原来的长就停。紧接着再去同一处就不这样停，会去绕、一直试。绕不过去，在同一带试了 {IN_VAIN} 次（被挡住，或在墙边又掉头），或者来回走了 {AROUND:g} 秒都没走到新的地方，就停下来，说明哪一边过不去；前一种，紧接着再去同一处会接着试。会离别的出口远一点，除非要去的就在出口旁边。开始时看不出人在哪里，就先朝几个方向各走几步认人（不朝刚进来的出口走），并说明。对话框打开、看不出人在哪里、认不出画面（如进了战斗）或换了地方也会停，并说明是哪一种；被对话框或认不出的画面打断时，人停住那一阵记下的红点会撤掉。对话框开着时不走。"
                 "walked_only 填 true 就只沿绿点走，不试没走过的地方：走到离所选位置最近的绿点，报告相差多少；绿点断开不到 80 点时照直穿过去，断得更远就不走。",
                 {**spot, "walked_only": {"type": "boolean"}}, self._walk_on_map, ["x", "y"], move=True),
            Tool("walk_along", "沿路走", f"按住方向键朝一个方向走，最多 seconds 秒（上限 {kit.MAX_HOLD:g}），keys 和 hold_keys 一样填。和 hold_keys 不同的是：被墙或别的东西挡住时，它往两旁让开一点（先试画面上靠上的一边，约 {ASIDE[0] * 11}、{ASIDE[1] * 11}、{ASIDE[2] * 11} 点），再接着朝原方向走。"
                 "两旁都试过还过不去就停，回到被挡住的地方附近。它只认这一个方向，不会自己拐弯；让开时可能走进旁边的岔口。对话框打开、换了地方、认不出画面（如进了战斗）也会停。报告走了多远、在哪一边让开过几次、为什么停。让开也算在 seconds 里：时间到时还没绕过去，会说明前面有东西挡着、没试完，人离被挡住处偏了多少。",
                 {"keys": {"type": "array", "items": {**STR, "enum": ["up", "down", "left", "right"]}}, "seconds": NUM}, self._walk_along, move=True),
            Tool("travel_to", "前往", f"前往一个标记，或者一个已经起了名字的地方，沿走过的路和出口走，可以隔着好几个地方。有绿点连过去就沿绿点走，绕远也不抄没走过的近路；绿点断开或被挡住的地方，才试没走过的。绿点不能从头连到尾时，选出口少、各片绿点之间断得短的路。一个出口走不通时，只换不用多绕地方的出口；从一个出口出去却到了别处，下次先用别的出口，连着两次就从图上去掉，并说明；没有就停在那里，说明是去哪里的出口没走通。看不出人在哪里时（如刚进来站在边上），先走几步认人，不朝刚进来的出口走；要是还是走到了别处，就停下说明。中途停下的情形和 walk_on_map 一样。去出口的路上被挡住，剩下的路比原来打算走的长出 {TRUSTED} 点以上、总共又远两倍多时，也停下说明还要走多远；一共被挡了 {IN_VAIN} 次以上，总共又远两倍多，剩下的路还要经过没走过的地方时，也停下说明。紧接着再去同一处就不这样停。", {"place": STR}, self._travel, move=True),
            Tool("mark_place", "做标记", "给大地图上的一个位置起名记住：人所在的地方，或当前画面里的 (x, y)。", {"name": STR, **spot}, self._mark, ["name"], picture=False),
            Tool("name_area", "给地方命名", "给现在这张大地图起名。", {"name": STR}, self._name, picture=False),
            Tool("other_place", "另一处", "告诉程序：人现在所在的地方不是它报的那一处，只是画面一样。place 写这一处的名字：已经有一处画面一样的叫这个名字（或编号），就改认作它；没有就另开一张大地图，绿点和红点照抄，标记不抄。刚才走进来的那个出口改成通到这一处。"
                 "exits 写原来那张图上还有哪些出口其实属于这一处，填它们通到的地方的名字或编号，会移过来，对面回来的出口也跟着改；不填就不移。",
                 {"place": STR, "exits": {"type": "array", "items": STR}}, self._other, ["place"], picture=False),
        ]  # fmt: skip
        return [dataclasses.replace(t, do=self._with_news(t.do)) if t.move else t for t in tools]
