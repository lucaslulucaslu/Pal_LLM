"""The maps of the places the hero has been to, put together from the small map the game itself shows.

A click on the compass (司南) in the lower left corner opens a small map around the hero: walls orange, ground that cannot be
walked teal, everything else can be walked. It is always drawn with north at the top and the hero in its middle, so it slides
along as he walks, whatever the view does. In the wild only what he has been near is drawn: a square around him lights up as he
goes, and what is still dark looks just like ground that can be walked. After a saved game has been loaded all of it is lit. In some
places, such as a cave, there are no lines: the ground itself is orange all over, and `read` turns it into what we have elsewhere. In others
the walls are only broader, see `bordered`, or he walks on ways of olive across teal, see `raised`. Laid side by side these pictures give the map of the whole place, and how far it has
slid says where he is. It is not there indoors, in menus and in fights.

Positions are (x, y) in pixels of the small map, x to the east and y to the south, counted from where the hero first stood."""

from __future__ import annotations

import heapq
import json
import math
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from pal_llm.pictures import widened

Pos = tuple[int, int]
UNSEEN, FLOOR, WALL, SOLID = range(4)
# --- the small map on the screen of 800 x 600 -------------------------------------------------------------------------------
LEFT, TOP, SIZE = 41, 391, (168, 172)  # what is inside its frame: rows, columns
HERO = (83, 86)  # row, column of the arrow in there
# Bars of half transparent orange lie across it that slide more slowly than the rest and mean nothing on the ground. What is
# below them still shows: the second colour of each.
COLOURS = (  # code, colour, how far each part of it may be off
    (WALL, (177, 105, 38), (16, 16, 17)), (WALL, (211, 116, 20), (17, 14, 22)),
    (SOLID, (10, 116, 121), (26, 22, 26)), (SOLID, (129, 120, 63), (15, 12, 17)),
    (FLOOR, (149, 102, 58), (11, 11, 12)),
)  # fmt: skip
OLIVE, RED = 3, 1  # which of them is teal below such a bar, and a wall below it
BARE = (124, 81, 48), (32, 14, 14)  # such a bar with nothing of the map below it: colour, how far off
BROWN = (132, 88, 47), (30, 16, 15)  # … and as it is read once such ways are known: (146, 96, 46) at the end of the map in 古藤林, darker or lighter with the scene behind it
NORTH = (35, 565)  # the middle of the compass, by 205 turns of the wheel (with 567 it was read 7 degrees off, now 4); its yellow sign 北 is NORTH_AT px from there
NORTH_AT = (10, 25)
TILT = 7  # degrees the sign is read too far to the east, however the view is turned: so far beside it he walked in 84 straight walks (6.9 to 8.4), and jumped in 58 jumps

_y, _x = np.mgrid[: SIZE[0], : SIZE[1]]
_clear = (np.hypot(_y - HERO[0], _x - HERO[1]) > 9) & (np.hypot(_y - (567 - TOP), _x - (35 - LEFT)) > 34)  # neither under the arrow nor under the compass
for _cy, _cx in ((14, 14), (14, SIZE[1] - 15), (SIZE[0] - 15, SIZE[1] - 15)):  # nor beyond the round corners
    _clear &= ~((np.sign(_cy - SIZE[0] / 2) * (_y - _cy) > 0) & (np.sign(_cx - SIZE[1] / 2) * (_x - _cx) > 0) & (np.hypot(_y - _cy, _x - _cx) > 11))
_clear[:2] = _clear[-3:] = _clear[:, :2] = _clear[:, -2:] = False  # nor where the frame blends into it
BLOCKS = 9  # px at the rim: orange ground is drawn in whole blocks of 5 x 5 px, and where the next one does not fit in, it stays blank. 8 of them, with the 2 of the frame, at most on 13 looks in the cave of 璧山
_rim = np.minimum(np.minimum(_y, SIZE[0] - 1 - _y), np.minimum(_x, SIZE[1] - 1 - _x)) < BLOCKS
_behind = _clear & (np.minimum(np.minimum(_y, SIZE[0] - 1 - _y), np.minimum(_x, SIZE[1] - 1 - _x)) > 10)  # not at the rim, where more comes into view
GLOW = 27  # px on each side of him, a bit more than ever lights up there
_wide = (np.abs(_x - HERO[1] + 2) <= GLOW) & (np.abs(_y - HERO[0] + 1) <= GLOW)
_ring = _clear & (np.hypot(_y - HERO[0], _x - HERO[1]) <= 13)  # right around the arrow
_far = np.maximum(np.abs(_x - HERO[1] + 2), np.abs(_y - HERO[0] + 1))  # what lights up around him in the wild is a square
_behind &= ~_wide
# --- where are we ---------------------------------------------------------------------------------------------------------------
NEAR, FAR = 8, 40  # px the map may have slid since the last look: while walking, and after a while without looking
SAME = 0.80  # share of walls and solid ground that agrees, for a view that lies where it should
WALLS = 0.6  # … and of the walls alone, give or take 2 px, when he is looked for farther away: 0.99 and more in 21 cases where he was, 0.17 in the next place, whose solid ground happened to lie alike
LOOSE, LINED = 0.7, 0.87  # … or on a lit map only so much agrees, but so much of the walls: outlines kept 1 or 2 px off cost as much as 0.21 of all in a town full of houses, where 0.92 and more of the walls agreed. In wrong places 0.77 at most did, or 0.81 where all agreed by SAME
BESIDE = 0.9  # … and near by, or he may as well have gone farther than we thought: 0.97 and more in 995 of 1000 looks, 0.77 at most after 1.5 s without one, when solid ground alone looked right 17 px off
GONE = 0.22  # of what our map has beyond the light around him is ground now: it is dark there, not lit. 0.28 and more in 105 such looks, 0.15 at most in 3400 where all was lit
SCANT = 150  # px of walls, on the map and in view together, with less of which they cannot tell: where the light has just reached a wall it is a thin line that is hardly read, 72 and less in 大渡口, of which 0.08 agreed …
SAFE, PLENTY = 0.935, 1500  # … then so much of all has to agree beyond an exit we know, on so many px: 0.958 and more there, on 2500; in wrong places with so few walls 0.912 at most, or on 440 px
KNOWN = 0.65  # … and, times the same for the walls alone, for a place found again without knowing how we came there: 0.78 in the middle
COVERED, BEEN = 0.6, 60  # share of the walls and solid ground in view that a lit map has to know at the place where it is found: 0.96 and more in 30 right ones; 0.41 of 镇江 lay on the map of a river, alike by 0.91, so 镇江 was not found again. On a map of a dark place he has walked within so many px of there: right beside it when all had been lit, 111 px off when that river was taken for 镇江
TWINS, MUCH = 0.85, 5000  # so well two maps have to agree, wherever both know something and on so many px, to be of one place: 0.89 and more in 25 pairs that were, 0.76 at most in all others, though the view alone was found by 1.0 on some of them
SHARED = 1500  # … on fewer px than MUCH a view that is found may do as well, but then they have to agree by TWINS, and on so many. 2080 px and 0.89 with a cave of which one look was kept; 1126 px at 0.84, 2168 at
# 0.68 at most in wrong places. In 20261230-065301, t=2337, the cave of 九顶山 became one with #15, one look at another place, by 928 px at 0.81. The right ones of maps that know more had 5610 px and more
WALLED = 450  # … with so many px of walls among them, and on SCRAP of all that is marked on the smaller one: 590 and more, on 0.8 and more, in 60 pairs of the same place; 312 at most in others, or more on a third
DRAWN = 0.9  # … or so much of the walls alone, give or take 2 px, with as much in common: then they are of one place as well, but are not made one. Walls 2 px wide that are drawn 1 or 2 px off cost 0.10 to 0.30 of all by TWINS: seven pairs of
# the ledges of 蜀山故道贰层, 20261231-001946, agreed by 0.69 to 0.86 so, but by 0.91 to 1.00 of the walls; two other places by 0.86 at most in 87 views on the maps of three recordings
GLIMPSE = 2500  # px of walls and solid ground in view that a map has to know if it was dark and knows less than COVERED: 3960 for a cave that was all lit when he came back; 1340 when one look at rocks in the river was taken for a cave of 九顶山
BEFORE, AGREED = 250, 0.85  # px of walls that a dark map shows far from all his steps there, for them to say of which other map it is a part, and how well all that lies there has to agree with that: 1110 and 0.92 in the forest of 安宁村, 0.59 at the next best place. None at all in five caves that he had just come into
CLEAR, CLEARLY = 600, 0.92  # … or, where one level lies over another, so many px on the lower ones, whose walls are drawn sharply: 1936 px and 0.948 in 古藤林, where he came back to the end of it by another way; 372 px and 0.87 at the next best place. The upper ones agreed by 0.62 only
SCRAP = 0.5  # maps that know less than so much of what the best one knows there do not count against it, if that is COVERED: a beach was not known again because bits of the sea look like it. If it is not, they do count: a rock in the sea was taken for one in the river, by 0.40 of it
BLANK = 0.33  # … nor do maps that know less than so much of the walls in view, times what the best one knows of them, if that one agrees by LINED of the walls: teal lies on teal nearly anywhere. Pushed off a ledge of 蜀山故道贰层, 20261231-001946, t=1386, he was not
# known on #129, by 0.92, for #101 and #93, alike by 0.90 and 0.78, that knew 0.20 and 0.27 of the walls. In 464 looks of 28 recordings five more places were hidden so, by maps that knew 0.03 to 0.21. One that knew 0.38 may have been right to count, and maps of the right place that were not the best knew 0.54 and more
CLOSELY = 0.5  # … nor those that, to the px, agree by less than so much of what the best one does, all times walls. A pearl took him back to the hills behind 蜀山, 20270101-004943, t=1295:
# he was known there by 0.76, 0.93 of all to the px, but a scrap of one step with 0.6 of the view was as good on the grid of 2 px, by 0.74, and 0.58 of it to the px. So another map was begun, and he was not led to his bed.
# However much it knows of the view: flown to the front of 蜀山, 20270101-052653, t=519, he was known there by 0.77, 0.90 and 0.69 of the walls to the px, but #7, with 0.92 of the view, was as good on that grid, and 0.55 and 0.25 to the px. So a second map
# of the place was begun, without its marks. In 34 other looks of 7 recordings that changed one: he was known where he had not been, and rightly
AHEAD = 0.15  # where it was right on 40 pictures of the game, 0.27 elsewhere. By how much it has to be better than the next best: passages look alike
STEADY = 3, 3, 0.5, 0.4  # … or look-ups in a row, AGAIN px apart, that find a new map equally far off on an older one, give or take so many px, each at least so well on COVERED of the view; and how well both have to agree then, see `Area.alike`, on MUCH. Where the map of 蜀山 was
# spoiled west of the square, 20270101-052653, t=552 to 694, he was found there by 0.60 to 0.64 each time, less than KNOWN, though always at the same place to the px, and both maps agreed by 0.51 to 0.65.
# On 17 walks over maps of other places 14 wrong ones were as steady, half of them on COVERED, but agreed by 0.28 at most
YOUNG, AGAIN = 500, 25  # px walked on a new map, over ground new to it, while it may still turn out to be a part of one we have; looked up every AGAIN px. Every look on steps of his own counted as 2, so on the beach of 蓬莱,
# 20261230-052023, t=1029, it was over before he had left the corner in which he went to and fro, and the beach had two maps for good
ENOUGH = 250  # px of walls and solid ground in view; with less there is nothing to go by
REACH = 60  # px at least of two views that are to be compared
SCARCE = 100  # … if one follows right after the other
FADE = 0.9  # what is left of the count below 2 px further on
LIGHTS = 12  # px in the middle of 3 x 3 of ground that have just turned solid as he went on: 2 at most on eleven maps that were lit, 33 and more on four that were not
SHINES = 50  # … and the same farther off than GLOW: 140 and more on five stretches of a river, where the ship lights up more, see ABOARD, and 2 at most right around it; 13 at most on eight maps that were lit, some a bit off
BRIGHT = 2500  # px of walls and solid ground in view that he has never been near: then all of a dark place has been lit. 1419 at most in 九龙坡 while it was dark (he had been there without our knowing), 4407 and more where he came into it lit
FEW, CUT = 4700, 25  # px marked in view, and px of solid ground that end against ground with no wall between: where the light ends. In 62 dark views 3742 at most were marked and 36 and more cut off in 95 of 100; in 1872 lit ones 15 at most, or 5779 and more marked
LEAST, MOST = 14, 24  # px that lights up on each side of him: 17 in one place, 25 in another, so each map finds out for itself
ABOARD = 50  # … but on the river, by ship, 53 to 77: more than it finds out by itself, and there is always something new far behind him. In the cave of 九顶山 it is 37, and with 50 a strip of ground that is only dark was kept
# all around: yellow points behind the walls, and he was not found there again once all was lit, 20261230-065301, t=2646. So it is 50 at most, and EDGE less than where the light was seen to end
EDGE = 3
MEASURED = 5  # looks at something new before it is believed
ASTRAY = 600  # px that may speak against a place on such ground
LITTLE = 6000  # px of the view that are drawn at all where the ground is orange, with less it is not lit yet: 3200 and 4800 when he came into two caves; a quarter of the view, 7200, at a corner of a lit town
OPEN = 400  # px of ground that end at what is blank, with no rock or water between: more is drawn there as he goes on. On the open ground of 九顶山 620 and more were seen at first, 289 at most in the maze of 蓬莱, where that is the edge of the game's map
BROADLY = 0.4  # of the view is ground, and all of it orange: he may be on open ground. 0.41 to 0.81 on the blocks of 神魔之井
GREW = 3  # looks in which blocks of 5 x 5 px were drawn that had been blank in view just before: more lights up there as he goes on
BULK = 11  # px around: a square of 23 of them has to be blank for more to light up there. The cursor hides squares of 15 at most, seen again as he goes on; 31 and more were blank wherever a cave did light up
PATCH, AT_ONCE = 5, 300  # px all around, and px: so broad and large is what lights up all at once far from him, not bit by bit at the edge of the light. At the rim of a lawn of 蜀山故道, 20261230-202418, t=607.9, a strip of 17 x 65 px did;
# what is new behind him only because he is looked for up to NEAR px beside where he is comes in strips narrower than that. Of the view 0.52 agreed then and of the walls 0.90, so a new map was begun
GLOWED = 3  # looks in which walls came into view right around him as he went on: it is dark there, however much of it was lit before
RIM = 4  # px that have come into view equally far from him: there the light ends. Single ones flicker along walls he has long seen: 3 at most equally far from him in 九龙坡, more than 20 px off
BLIND = 3.0  # seconds he may walk on with no wall in view while we only reckon where he must be: the beach of 蓬莱 is wider than the small map, half a second at his pace
PACED = 1.0, 0.3  # seconds of walking his pace is taken from, and how many it needs at least
SPARE = 8  # px we may be off by then
# How far he has come along a straight corridor the small map does not tell: it looks the same all the way. In 锁妖塔陆层, where he had light only around him, they were drawn too short, and then he was lost: five maps of one floor,
# 20261231-183034, t=1386 to 1790. But what is behind him in the picture of the game slides as he goes, the arrow shows which way, and on each map he goes at a pace of its own: 7 to 45 px/s on 75 maps, half of all stretches within 5% of it.
SCENERY = np.s_[60:560:5, 250:690:5]  # without the small map, the faces and the clock …
_scenery = np.ones((100, 88), bool)
_scenery[18:56, 16:46] = False  # … and the hero himself
GLIDES = 12, 0.10, 0.03  # so much brighter or darker are more than this share of its points between two looks if he goes, and less than that one if he stands: 0.22 to 0.47 and 0.01
ROUGH = 0.15  # of its points differ by as much from the next one: otherwise it is too dark or too plain to tell that he stands
TURNED = 1.5  # degrees the view has turned between two looks: then all of it moves, whatever he does
STRIDES = 1.0, 20, 3, 31  # s he has to go on like that, degrees the arrow may turn meanwhile, stretches that are needed to know his pace, and how many of the last are kept
LAGS = 0.7, 0.2  # s for which the view goes on after he has stopped, until it is still: 7 to 10 px too many at each stop, and 17 at the end of a corridor of 370; and s after which it is still for sure, and it was not the same picture twice
ROUND = 0.97, 24  # share that agrees where his pace has taken him, below which he is looked for so many px around it: what has added up on the way is seen when the corner comes into view
DRIFTS = 0.3  # … and so much farther along his way for each px that he has gone since something told where he is
AS_KEPT = 0.9, 0.1, 0.8  # share that agrees if orange is taken as the ground there, at least, by how much that has to be better than as walls, and how much of the orange in view has to lie on ground of our map, see `_ground_as_kept`: 0.99 and 0.71 in 锁妖塔贰层, 0.96 and 0.74 on a trunk in 仙人洞壹层, 20270101-035512, t=118.6 to 119.2, where with 0.97 a new map began; on the bridge behind it 0.96 and 0.83
HALF = 0.5  # of what is in view has to be known where he is by his pace
AGAINST = 25  # px that have to fit better elsewhere before he is taken to be there and not where his pace has taken him. 1 px beside a wall across his way it is that many; but 5 to 16 px at the edge of the light, whose colours are not true, held him back at each look, t=1533 to 1550
TELLS = 4, 0.01  # so many px farther on and back so much less has to agree: then there is something around him that tells where he is
FASTEST = 60.0  # px/s
SURE = 8  # looks in a row that show something else before a map is changed there
LINE_SURE = 2  # … but so many for a way less than 5 px wide where the map has teal, see `spread`, also right beside one that is drawn: it comes out 2 px off now and then, and then the count began anew. With SURE the way that led on from him had gaps for 40 s, and explore saw no end of it
SLID = 2  # px beside where we have it: an outline seen there is the same one, and is not drawn anew. As he walks he is often placed 1 px off; the walls were drawn over there, he was found by those, and so the map of 渝州北部 slid by 5 px in one walk of 48 s and by 11 in half an hour, away from its marks, exits and his steps. With 1 px it still slid by 1, with 2 not at all
STRANGE = 8  # looks in a row that fit nowhere before a new map is begun …
GRACE = 3  # … and when the small map was gone in between: a box may just be closing
ROOM = 5  # looks at a room before we take it that we went through a door
SAME_EXIT = 40  # px between two places that lead to the same other place and are one exit
SAME_LINK = 14  # px between two jumps that are the same one
CLIMB = 11  # px on the map that a pole or a ladder takes him, at most: 1 to 10 in 九龙坡. Past the corner of 大渡口 that is drawn as a wall he walked 11.7 to 14.9
SAME_WAY = 4  # px between the ends of two ways over that are the very same one: 0 to 2.8 where he walked again at the stones of 大渡口 and 镇江 and through a gate in 宾化; 5.7 where he only took a step at the head of a ladder in 九龙坡 before he climbed it
ON = 3  # px from his steps over a link: he stands on it. At the end of the bridge of 大渡口 he stood 1 to 2 px beside them
LANDED = 3  # looks in a row at the other piece of ground before we take it that he has crossed over
LEAPT = 9  # px at least from where he jumped to where he came down: 10.0 and more in 38 jumps from one level to another, 8.1 where he only hopped along
FLYING = 15  # looks after the last one that belongs to the jump in which he may still be in the air: it takes 0.9 s, and the player may have pressed a key by then
ARROW = 12  # px around him that he cannot see for the arrow: 9, and a cell and a step more
POCKET = 40  # cells that hang together, below which it is a hole in a wall and no ground to walk on
HEMMED = 7  # px around him: with no wall there he is in no such hole, as a square of 15 px has more cells than that
THICK, FILLED = 4, 500  # px of orange with this much of it all around: 6 at most in 800 views with walls as lines, 3217 and more in 80 where the ground is orange
AMONG = 0.1, 0.1, 0.3  # of the ring around the arrow, at most bluish, at least orange and at least teal: he stands on an orange way across teal, however narrow. So it is beyond the stone dragons of 神魔之井, 20261231-112552, t=1016 to 1070: ways 8 px wide, 0.07
# at most and 0.18 and 0.42 and more; read as walls, as FILLED never came, and nothing could go along them. In 84 other recordings this is so on orange ground only, and where walls are broad borders, see `bordered`
LEAVES = 0.33, 10, 0.25  # … or, with leaves in view, that much of all orange lies more than 5 px from any blue patch 5 px wide and more; and on so many places, and so much of his steps there, before orange is no wall on that map. On the branches of 神树伍层, 20261231-143619, he walks on orange
# 7 px wide, but its leaves are blue with an orange rim, so `bordered` said that these are walls: all branches were kept as walls, and walk_on_map found no way 7 times. 0.36 and more there, 0.23 at most on the bridges of three towns; in two caves 0.35 to 0.45, so
# his steps have to tell as well: 0.45 of them there, 0.07 at most, on 8 places, on 20 other maps
CLOSED = 1.2, 0.1  # times as much of the outline of a blue patch is orange as is cut off by the rim of the view, at least, and teal at most: then it is ground with an orange rim, such as a leaf. What is not lit yet, or lies past the edge of the game's map, ends at teal, or is cut off straight
BROAD, MASSIVE = 8, 700  # px of orange with this much of it all around: 244 at most in 119 views with broad borders, which have up to 1215 by THICK, and more on the screen than in the recordings; 1556 and more on orange ground …
ENDS, TEAL = 100, 0.7  # … where the bluish part ends on so many px, and at teal on less than this share of them: 184 px and more and 0.61 at most with borders; on narrow orange ground 95 px at most, or 0.78 and more
ALONG = 12  # places with the best walls that are looked at closer, on such ways
ACROSS = 8  # px at most between two parts of such a way with nothing but lines between them: 8 at a bridge of 霹雳堂总舵, with both its lines
BRIDGED = 16  # px from there he is still on it: at both ends of a bridge a way is so narrow that hardly any olive is left around the arrow, over some 10 px
TROD, APART = 12, 4  # places on such ways, so many px apart, before olive is ground on that map for good, also when he goes down into a yard beside it
ON_OLIVE = 0.1  # of the ring around the arrow is olive: he stands on such a way. 0.12 and more on the ways of 霹雳堂总舵, but for the ends of bridges; 0.07 at most in all other places, where it is a bar that lies across
BESIDE_BARS, ON_IT = 8, 20  # px beside something brown, and places 2 px wide there where he has walked on bluish ground: then he is below the ways that are brown, and not on them, see `Area.banded`. In the maze of 神魔之井
# 76, and 51 in one look of ten; 13 at most in 古藤林, where he walks on the crowns, and 5 on the ledges of 蜀山故道壹层. In the yards of 霹雳堂总舵 30, but there he had stood on olive before
OFF_IT = 3  # px around him have none of the ground of a level: he is on the other one …
ROCKY = 0.3  # … and up there if so much of the ring around the arrow is solid rock on the lower map: 0.41 to 0.81 in and around the shaft of the lift. A strip along the rock in the west is drawn as a wall all over and has a way above it, 20261231-103413, t=1440: 0.19 at most
OVER_WALLS = 2  # or if he has gone right across so many walls
MAZE = 0.65, 2500  # share of the walls and solid ground in view that has to agree with the maze at the place where he is found on either level, if it knows so many px there: 0.76 and more in 808 looks in 神魔之井. The back side of it has no brown ways, so of the upper level nothing but
# solid rock is read there, and that agreed by 0.80 with the rock around #171, 20261231-121351, t=1187.7: he was kept there, and all of the back side was drawn over the maze. With that 0.55 at most, on 11 looks and all places
ABOVE, UNBANDED = 60, 100  # px of a bar, each with 2 px of it all around, over ground that is orange all over, and px of brown at most in view: the bar is a way of the level above, see `Area.paved`. In the halls of 神魔之井 the
# ground is orange as well, but beside them lies the maze with its brown bands: 223 px and more of them in 63 views, 42 at most in 24 of 锁妖塔, none in 39 of three other places
AROUND = 24  # px on each side of him in which such a way is lit for sure. They light up as he goes on, some 40 px ahead, while the maze below is lit much farther: what was not drawn yet was kept as rock, and he was
# taken to have left the walkway when he walked on there, 20261231-165655, t=2257 and 2408
ON_BARE, BARES = 0.1, 3  # of it is brown, as such ways are past the edge of what is below: 0.14 to 0.81 there, 0.07 at most in 4,600 pictures of all other places. So many looks in a row settle it
WAYS = 3  # looks in a row on such a way with which a new map begins: then olive is ground there from the first. On the dark ledges of 蜀山故道, 20261230-193759, t=104 to 215, TROD never came, and four maps were begun on 30 px. Of 724
# looks on 256 maps in 57 recordings none was on such a way but in the places that have them, and one on #84
DIMMER = 11  # … and there LEAST is only this: on those ledges the light ends 12 to 14 px from him, as a rule. What lay up to 14 px off was kept as ground though it was not lit yet, and as teal came up there only 0.75 of the next look agreed, less than SAME
DIMLY = 0.5  # … if so much at most is drawn of what lies 15 to 17 px from him: 0.14 to 0.33 on those ledges, 0.68 and more on the ways of 古藤林 and 霹雳堂总舵, where the light reaches farther and there are yards or another level below
_beyond_dim = _clear & (_far >= 15) & (_far <= 17)
THIN_LINES, FAINT, THINLY = 60, 5, 5  # px of orange lines, and how many times as many as have the colour of walls, for them to be walls all the same; so many looks in a row, and it is so all over that place. On 蜀山 the small map is drawn on a smaller scale: the walls are 1 px wide there, half mixed with
# what is beside them, and 1 to 21 px of 121 to 386 had their colour, 20261231-024127. So he was not found again after a fight, t=2630. Elsewhere 25 px and more of 90, in 500 looks at all places before
TEALED = 0.93  # of the view is teal, and what is left of it has to say where he is: teal lies on teal anywhere. West of 蜀山, 20261231-041653, t=440 to 540, a way of slabs 1 px wide was all there was, 0.94 to 0.99 were teal, and he was taken
# to go north while he went west. In 439 looks of 36 other recordings 0.90 at most, but for one of 0.96 on 蜀山故道
LINE = (62, 114, 100), (30, 14, 18)  # such a way, half transparent on teal: (32, 103, 113) to (87, 125, 89), teal there is (10, 95, 105) to (24, 111, 131)
SMALL_LINE = (62, 117, 98), (30, 17, 25)  # … and where thin walls in view show that the map is drawn on the small scale: there it is as yellow as (87, 126, 79) where it lies on one row of px, and 3 px thick where it goes from one row to the next. By LINE,
# and without what is 3 px thick, it broke off beside him: it hung together over less than ON_LINE in 21 of 105 looks on the slabs, t=380 to 572, now in one. Between two rows it is as dim as (42, 122, 123). Not elsewhere: in the caves of 蜀山故道 so much yellow joins the rims of other things, up to 147 px.
# Of 1721 looks in 83 recordings none with so much teal around him has thin walls, but those on 蜀山. Its green goes up to 133 there: with 128 at most, four px in a row were missing at t=392.5, 396.9 and 431.0, all beyond them was read as teal, and explore
# would have found no end in the west. With 134 the line goes on to the rim of the view in 414 of 423 looks, with 128 it did in 367
RIMMED = 2  # px from olive 3 px wide and more: there it is no such line, but the rim of a broad way, where olive and teal mix to the same colour. On the ledges of 蜀山故道 50 to 130 px of that hung together beside him, and up to 530 were in view where all else was teal;
# `spread` made ground of it on the teal, up to 280 px, and gaps in the walls: 20261230-211257, t=2206, 20261230-224623, t=71. Now 33 px at most are left there, and none of the line is lost in 259 looks on the slabs
PRESSED = 0.2  # … and it is not drawn where the way is: as far to the east and west, but to the north and south only so much of the way, counted from him, while all the rest slides as he does. By 1205 columns of it and his own steps, where walls told
# where he was, t=395 to 437 and 543 to 576: 0.196, 0.0 px off right at him, and each column off by 0.4 px, 2 px on the ground. Taken as it is drawn it met 0.18 of his steps at most, so he was placed up to 10 px too far to the south
BETTER = 0.05  # by so much the line has to agree better elsewhere on the map than where it has slid to since the last look. Without it he was drawn on by 8 px at each look towards what is not known yet, as nothing there speaks against it; by the last look alone he was 18 px off after 400
STEEP = 6  # px to the north or south for each to the side, at most: 4 where the slabs turn south, t=420. Farther off it is the rim of a wall that looks alike
DIM_TEAL = 24  # red of the teal beside it, at most: how much more there is of it tells where between two rows the line lies
STRETCH = 60  # px of it in view and on the map to tell by: 106 and more at the door where it ends
ON_LINE = 0.85, 45  # of the ring around the arrow is teal, and px of such a line that hang together from there: he stands on it, whatever else is in view. Where all else is teal so many px in view will do: 73 and more in 470 looks. 0.88 to 0.95 and up to 205 px on the slabs. There only 0.80 of the view was teal at
# t=424, so the line was read as teal, though it went on to the rim: explore said that it goes on nowhere. Elsewhere hardly any is left with so much teal around him, see RIMMED
AT_LINE = 0.5, 80, 2  # … or so much teal where walls are thin, but then so many px, and none so near to anything orange, as the rims of walls have the colour of the line: he stands in front of the first slab. 127 and more at the hole of 蜀山, 20261231-041653, t=377.8 to 378.8 and 571 to 582, with
# 0.59 to 0.85 of teal: explore found no end in the west there. 38 at most in 89 looks at other places of 蜀山, up to 165 with the rims
ROOF, ROOF_OFF = 100, (14, 10, 12)  # px in the middle of orange patches, for there to be a roof; how far its colour may be off from the one there: 10 at most was seen, walls are 16 and more redder
UNDER_ROOF, OUT, WITHIN = 0.15, 0.9, 4.0  # of the ring around him was brown, and so much of it is ground without anything over it so many seconds later: he has walked out from below a roof. Four times in
# 蜀山故道贰层, 20261230-224623 (0.29 to 0.93), and never in 11 recordings of 古藤林, 霹雳堂总舵 and 蜀山故道壹层, where brown is a way over nothing and he cannot leave it
WALLED_IN = 0.07  # of that ring is wall: he may be in a passage. 0.06 at most before two of those four times, so the first time in 蜀山故道贰层 it was seen
TRUE_TO = 0.9  # of his steps are on ground on a map of the lower level if he was down there and it is drawn in the right place: 0.95 and more. 0.83 where it lay beside it, 0.61 at most where he walked on ways above it
THIN = 0.6  # of the outline is the same one step later, if there are only lines 2 px wide: 0.66 and more in 40 such looks, with 0.96 and more of the lines give or take 2 px
STILL = 0.9  # of the outline is the same as when he was seen last, before a fight for instance: he is still there
COVERS = 5  # times 2 px: so thick may the walls be that lie below a way, two of them side by side with hardly a passage between
DEEP = 14  # px along a passage with something above it before he is taken to be down there: see `Atlas._level`
ASIDE = 9  # px at most from his steps to its walls, on both sides
LINING = 40  # px of its walls within ASIDE of him: less, and there is no passage. 50 and more at each step into one in 古藤林, none at all on the ledges of 蜀山故道, where they jut out over nothing: 20261230-193759, t=910 and 1258, he was thought to be below them, and
# was stopped for that
OVER = 4  # px around him where the level below has no ground: he is above it. What is drawn may lie 3 px beside what he can walk on, see NARROW
UP = 3  # places in a row where it is so, or SURE looks if he stands still: up a vine he comes in one leap, and a mark he made there was kept on the lower map
OPEN_AIR = 0.3  # of the ring around him has something above it, at most: he is in the open. 0.00 to 0.31 there and 0.58 to 1 in the passages of 古藤林
BELOW = 0.35  # of the ring around the arrow is ground on the lower level: he has not climbed onto the upper one. 0.05 to 0.13 after three climbs up in 古藤林, 0.57 after one down
HOLE = 14  # px between two places that lead from one level to the other and are the same one
STEP = 2  # px of the grid on which ways are looked for
OPENS_UP = 2  # cells from there to ground that is wider: then it is not narrow, only beside a wall. At the end of the rail in 德阳 his steps on both sides of it drew the way into the rail
INSIDE = 3  # px from a place that is drawn as a wall to the ground it belongs to: he was seen up to 2 px in the rail of 德阳, and up to 3 px beside the pier of 渝州北部
MERGED = 16, 6, 0.05  # px from him at most; px of wall with 2 px of wall all around, at least; and of all walls in view at most so much is as thick. In the cave of 草海, 20270101-000328, t=1448, a passage is so narrow that its two walls are drawn as one broad one,
# 16 such px, 0.017 in view, though he could walk through. Of 240 times that explore said that it ends, this was so there, where a way over water-lily leaves began in 璧山, 20261229-182457, t=407 (8 px, 0.022), and at a mere corner (10 px, 0.032). Where all walls are broad it is 0.12 and more
BAR = 3, 3  # px from him to a wall that is not on the map, and how far it goes to either side of his way: less than the place 5 px ahead that is shut otherwise, which may be the goal itself. He stands 1 to 2 px beside the walls of the stairs behind 剑楼
THICKER = 4  # px of wall, at least, between the ground on the side he came from and the ground nearest to him, for him to be kept to his side, see `Area.foothold`: 4 at the stairs behind 剑楼. At the pier of 渝州北部, where he walks on the lines themselves, 3 at most
NARROW = 2  # cells to the next wall, at most, where the way keeps to his own steps: what is drawn may lie beside what he can walk on. At the pier of 渝州北部, 3 px wide on the map, he was 2 to 3 px west of that on each of five walks over it, partly on its wall
TIP = 0.25  # cells of room, as it were, in one that is mostly wall, see `_tips`: a step into it counts as 9, as 3 along a wall, so the way goes there only where nothing else joins
PACES = 5  # px from there to steps of his that show it
PASSED = 10, 24, 40.0  # px from where he is held up to where the way goes on beyond that, at least and at most, and of his own steps between the two: see `Area.steps_past`
TO_AND_FRO = 8, 24, 10  # px from a step; px that he went, before or after it, until he was so far off; and so many such steps within PACES: he was held up there. Of 103,000 steps on 36 maps half take 10 px for that, 95 of 100 at most 19;
# 37 such steps lie before the first slab of 蜀山, 20261231-054847, and 10 and more at some 25 places on all those maps
BLACK, LIGHT = 2.5, 6  # mean of the picture: it has turned black, and it is there again. The night scenes stay above that
CARRIED = 2  # times it turned black without him being movable in between: a scene has taken him elsewhere. 2 to 6 in five scenes; once at most by raft, through a hall or out on foot
DUSK, SENT = 6, 2  # mean of the scene, without what lies on it: black, though the portrait or the small map is still there, or there again; and in how many looks: he is sent elsewhere, as when he is caught in the store of 永安当. It
# fades within a second then: 2 looks and more, 0.1 s apart, in 50 of 51 such cases, and in the other he had been ALONE. In 387 of 387 other ways to another place none, but one by raft and one through the air. The darkest cave has 12.7
_scene = np.s_[120:370:6, 240:700:6]
ALONE = 20.0  # s without portrait, small map or box: he has not just gone through an exit. 8.7 at most when he had; 35 to 79 when he had been in the store, where neither is there, or had fought. Then he is far from where he was seen last
CLOSE = 60  # px: what stays blank so near to where he walked lies past the edge of the game's map. Beyond an exit it was up to 55 away; farther off, `beyond` may take a court behind a wall for that
_close = _clear & (np.hypot(_y - HERO[0], _x - HERO[1]) <= CLOSE)
SAME_END = 14  # px between two places where it goes on that are the same one
HANDS_OFF = 20  # tries, 0.1 s apart, to put a new file in the place of the old one: Windows refuses that as long as another program has the old one open. It did once in 20261230-052023, t=2055.8, and at the next save it was free
AT_WORK = 4  # threads that look something up on all maps. With 76 maps, 20261231-001946, that took some 11 s after every few steps on a new one, and the player waited for 414 s of 46 min. Now 2 s, with one thread 5.7, with 8 no less
MENDED = 17  # goes up whenever mend.py learns something new: maps kept with a lower number go through it once more


def is_open(frame: np.ndarray) -> bool:
    """Is the small map there, and nothing on top of it? Its frame is always the same: a light line on the left, a blue one on the right.
    In the window twice as large the light one comes out more blue, 224 to 240, and up to 254 with dark leaves beside it, see UNBLUR in kit.py. With only 40
    allowed there as well the map was missed in 27 of 690 pictures. At 20261230-135817, t=109, a flower had just sent him elsewhere, and for a second he
    was told that the map was gone, though it was there. So it is 57: now 0.94 of the line and more is seen with the map, 0.49 at most in 552 pictures without it."""
    if frame.shape[:2] != (600, 800):
        return False
    left, right = frame[400:520, 36:39].astype(int), frame[415:545, 215:219].astype(int)
    light = (abs(left - (119, 131, 199)) < (40, 40, 57)).all(2).any(1).mean()
    blue = ((right[..., 2] - right[..., 0] > 60) & (right[..., 2] > 110)).any(1).mean()
    return bool(light > 0.9 and blue > 0.9)


def pointed_at(frame: np.ndarray) -> bool:
    """Does the cursor lie on the small map? Its blade is nearly white: 125 to 146 px, 69 as it fades in; nothing else there is, 0 px in
    300 pictures without it."""
    part = frame[TOP : TOP + SIZE[0], LEFT : LEFT + SIZE[1]]
    return is_open(frame) and bool(((part.min(2) > 185) & _clear).sum() >= 40)


def on_olive(frame: np.ndarray) -> bool:
    """Does he stand on a way that is olive on the small map, or brown past the edge of what is below? See `raised`. Where the ground is orange
    all over, olive is only a bar."""
    if not is_open(frame) or (_coloured(frame, OLIVE)[_ring].mean() < ON_OLIVE and not on_bare(frame)):
        return False
    return not all_orange(frame)


def all_orange(frame: np.ndarray) -> bool:
    """Is the ground orange all over, see `plain`?"""
    return bool((~widened(~(_coloured(frame, 0) | _coloured(frame, 1)), THICK)).sum() >= FILLED)


def _coloured(frame: np.ndarray, i: int | tuple, loose: int = 1) -> np.ndarray:
    """Where the small map has this one of the COLOURS, or nearly so: `loose` times as far off as elsewhere."""
    colour, off = COLOURS[i][1:] if isinstance(i, int) else i  # colour, how far off
    return (np.abs(frame[TOP : TOP + SIZE[0], LEFT : LEFT + SIZE[1]].astype(np.int16) - colour) <= np.multiply(off, loose)).all(2) & _clear


def on_bare(frame: np.ndarray) -> bool:
    """Does he stand where such a way goes on past the edge of what is below it?"""
    return is_open(frame) and bool(_broad(_coloured(frame, BARE))[_ring].mean() >= ON_BARE)


def _broad(m: np.ndarray) -> np.ndarray:
    """Without what is narrower than 3 px, as the seams of walls are."""
    return widened(~widened(~m, 1), 1)


def read(frame: np.ndarray, olive: bool = False) -> np.ndarray | None:
    """The small map as codes, UNSEEN where there is no telling. None if it is not open. `olive`: that is ground there, see `raised`."""
    if not is_open(frame):
        return None
    out = as_drawn(frame)
    return raised(out, _coloured(frame, OLIVE, 2), _coloured(frame, RED), _coloured(frame, BROWN)) if olive else plain(out)


def raised(codes: np.ndarray, olive: np.ndarray, red: np.ndarray, bare: np.ndarray) -> np.ndarray:
    """Where he walks on ways of stone above water and yards, as in 霹雳堂总舵: they are olive, half transparent orange on teal, and nothing marks
    their sides. The same as elsewhere, with walls beside them. At both ends of a bridge lines run across the way, but he walks on over them:
    they are red where they lie on it, also while nothing behind them is lit yet. Where the yards and the water end the ways go on past them, `bare`, with
    nothing but the blue of an empty map on both sides: on the crowns of 古藤林, 20261230-153541, t=1092,
    he was sent on over that edge for 70 s. (Not beside every way: the light ends in the same blue.) Elsewhere olive is only a bar across teal."""
    bare, way = _broad(bare), _broad(olive)  # a thin seam between a wall and teal looks olive too
    for _ in range(COVERS):
        way |= red & widened(way, 2)
    for turned, m in ((way, way.copy()), (way.T, way.T.copy())):  # what lies between two parts of a way, one beyond the other
        above, below = np.zeros_like(m), np.zeros_like(m)
        for i in range(1, ACROSS + 1):
            above[i:] |= m[:-i]
            below[:-i] |= m[i:]
        turned |= above & below
    way |= bare
    way = (way | widened(way, 1) & (codes == UNSEEN)) & (olive | bare | (codes == UNSEEN) | (codes == WALL)) & _clear
    out = np.where(way, FLOOR, np.where(olive & (codes == SOLID), UNSEEN, codes)).astype(np.uint8)  # a scrap of a way, between two lines and the arrow
    out[(codes == SOLID) & ~way & ~olive & widened(way, 2) | (codes == FLOOR) & ~way & widened(bare, 5)] = WALL
    return out


def as_drawn(frame: np.ndarray) -> np.ndarray:
    """The small map as codes: every colour for what it is nearly everywhere. It is asked for several times in one look, and takes 7 ms."""
    global _last_look
    part, last = frame[TOP : TOP + SIZE[0], LEFT : LEFT + SIZE[1]], _last_look
    if last is None or not np.array_equal(last[0], part):
        _last_look = last = part.copy(), _as_drawn(frame)
    return last[1].copy()


_last_look: tuple[np.ndarray, np.ndarray] | None = None  # the last small map and its codes


def _as_drawn(frame: np.ndarray) -> np.ndarray:
    out = _by_colour(frame)
    if (lines := _thin_walls(frame, out)) is not None:
        orange = _orange(frame)
        way = widened(~widened(~orange, 2), 2)  # of stones above the clouds, as broad as 5 px …
        way |= orange & widened(way, 2) & widened(out == FLOOR, 1)  # … and the line that runs across where it comes to a yard
        out[lines] = WALL
        out[way] = FLOOR
    line = _thin_line(frame, out, lines is not None)
    if line.any():
        out[line | _coloured(frame, LINE) & widened(out == SOLID, 1) & (out != WALL)] = SOLID  # also the scraps of it that do not hang together with the rest
        out[_way_of(line, frame) & (out == SOLID)] = FLOOR
    return out


def _way_of(line: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """The way that this line stands for, see `spread`."""
    red = frame[TOP : TOP + SIZE[0], LEFT : LEFT + SIZE[1], 0].astype(float)
    return spread(line, np.clip(red - DIM_TEAL, 0.1, None))


def _thin_line(frame: np.ndarray, codes: np.ndarray, small: bool) -> np.ndarray:
    """A way that is only a line on teal: every such line if there is hardly anything but teal in view, otherwise the one he stands on, as far as it hangs together, see ON_LINE.
    `codes`: the view without it. `small`: walls are drawn as thin lines there, see `_thin_walls`, and so the line is read as in SMALL_LINE."""
    line = _coloured(frame, SMALL_LINE if small else LINE)
    line &= ~(widened(~widened(~line, 2), 2) if small else _broad(line)) & ~widened(_broad(_coloured(frame, OLIVE)), RIMMED)
    n, teal, least = 0, (codes == SOLID)[_ring].mean(), ON_LINE[1]
    if across_teal(codes):
        way, n = line, int(line.sum())
    else:
        if small and AT_LINE[0] <= teal < ON_LINE[0]:
            line, least = line & ~widened(_orange(frame), AT_LINE[2]), AT_LINE[1]
        way = line & _ring
        if way.any() and (teal >= ON_LINE[0] or least == AT_LINE[1]):
            while n < (n := int(way.sum())):
                way = widened(way, 3) & line
    return way if n >= least else np.zeros_like(line)


def spread(line: np.ndarray, much: np.ndarray) -> np.ndarray:
    """Where the way lies that such a line stands for, 3 px wide as his own steps are drawn, see `Area.tread`: farther to the north and south than it is drawn, see PRESSED.
    `much`: how much of the line each px has."""
    at = {HERO[1]: 0.0}  # it always goes through him, below the arrow
    for c in np.flatnonzero(line.any(0)):
        r = np.flatnonzero(line[:, c])
        if r[-1] - r[0] <= 3:
            r = np.arange(max(0, r[0] - 1), min(SIZE[0], r[-1] + 2))
            at[int(c)] = float(np.average(r, weights=much[r, c])) - HERO[0]
    cs = np.array(sorted(at))
    rs = np.array([np.mean([at[n] for n in range(c - 2, c + 3) if n in at]) / PRESSED + HERO[0] for c in cs])
    out = np.zeros(SIZE, bool)
    for c, r, c2, r2 in zip(cs, rs, cs[1:], rs[1:]):
        n = int(max(c2 - c, abs(r2 - r))) + 1
        if c2 - c <= 2 * ARROW and abs(r2 - r) <= STEEP * (c2 - c):
            y, x = np.rint(np.linspace(r, r2, n + 1)).astype(int), np.rint(np.linspace(c, c2, n + 1)).astype(int)
            ok = (y >= 0) & (y < SIZE[0])
            out[y[ok], x[ok]] = True
    return widened(out, 1) & _clear


def across_teal(codes: np.ndarray) -> bool:
    """Is there hardly anything but teal in this view? See TEALED."""
    return bool((codes == SOLID).sum() >= TEALED * _clear.sum())


def _but_teal(codes: np.ndarray) -> np.ndarray:
    """All that is drawn on teal as WALL and the teal as FLOOR, so that only the first counts when two of them are compared."""
    return np.where(codes == UNSEEN, UNSEEN, np.where(codes == SOLID, FLOOR, WALL)).astype(np.uint8)


def _by_colour(frame: np.ndarray) -> np.ndarray:
    part = frame[TOP : TOP + SIZE[0], LEFT : LEFT + SIZE[1]].astype(np.int16)
    out = np.where(part[..., 2] > part[..., 0] + 8, FLOOR, UNSEEN).astype(np.uint8)  # the ground shines through, but always bluish
    for code, colour, off in COLOURS:
        out[(np.abs(part - colour) <= off).all(2)] = code
    return np.where(_clear, out, UNSEEN).astype(np.uint8)


def _thin_walls(frame: np.ndarray, codes: np.ndarray) -> np.ndarray | None:
    """Orange lines less than 3 px wide that are not the rim of a way or a roof, if walls are drawn like that there, see THIN_LINES. `codes`: see `_by_colour`."""
    orange, enough = _orange(frame), max(THIN_LINES, FAINT * (codes == WALL).sum())
    if orange.sum() < enough:
        return None
    patches = _broad(orange | _coloured(frame, OLIVE, 2) | _coloured(frame, BROWN) | _coloured(frame, BARE) | ~_clear)  # the arrow may lie on one
    lines = orange & ~_broad(orange) & ~widened(patches, 2)
    return lines if lines.sum() >= enough else None


def beneath(frame: np.ndarray) -> np.ndarray | None:
    """The same view as `read` with olive as ground, but of what lies below: the orange over it is half transparent. Teal shows through as olive, walls as red,
    and ground as brown. So where he crawls below the trees of 古藤林 the passage and its walls are all there to be seen."""
    if not is_open(frame):
        return None
    codes = as_drawn(frame)
    return np.where(_broad(_coloured(frame, BROWN)) & (codes == UNSEEN), FLOOR, codes).astype(np.uint8)


def _orange(frame: np.ndarray) -> np.ndarray:
    """All that is orange in some way: walls, bars and roofs, whatever shines through them. Olive and teal are not."""
    r, g, b = np.moveaxis(frame[TOP : TOP + SIZE[0], LEFT : LEFT + SIZE[1]].astype(np.int16), 2, 0)
    return (r - b > 40) & (r > g + 8) & _clear


def aloft(frame: np.ndarray) -> np.ndarray | None:
    """Of two levels that are drawn as in 神魔之井, see `Area.banded`, the upper one: nothing but its ways. They are half transparent orange: brown on the ground below them, olive on the middle of a
    wall, and a brighter orange on its sides. All else there is as good as solid rock, with walls beside the ways."""
    if not is_open(frame):
        return None
    way = _coloured(frame, BROWN) | _coloured(frame, OLIVE, 2) | _coloured(frame, RED)
    way = ~widened(~widened(way, 1), 1)  # along a wall each of these is only 1 or 2 px wide, with seams between them …
    whole = widened(~widened(~way, 2), 2)  # … and a wall that no way lies over has scraps of these colours, up to 4 px wide …
    way = whole | _broad(way) & widened(whole, 6)  # … as has a way at its bends
    way = widened(~widened(~widened(way, 2), 2), 1) & _clear  # their outermost px have a colour of their own: on the narrowest one, beside a wall, he goes along right there
    return np.where(way, FLOOR, np.where(_clear, np.where(widened(way, 2), WALL, SOLID), UNSEEN)).astype(np.uint8)


def over_blocks(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Both levels where the lower one is orange all over, see `Area.paved`: the ways above it, and what lies below them. The first are olive on its rocks and a brighter orange on its
    ground. Where they end farther off they may go on in the dark, see AROUND."""
    if not is_open(frame):
        return None
    up = aloft(frame)
    return np.where((_far > AROUND) & (up > FLOOR), UNSEEN, up).astype(np.uint8), plain(as_drawn(frame), True, False)


def has_bars(frame: np.ndarray) -> bool:
    """Is there ground that is orange all over in view, and a way of another level above it?"""
    bars = _broad(_coloured(frame, OLIVE) | _coloured(frame, RED))
    return int((~widened(~bars, 2)).sum()) >= ABOVE and all_orange(frame) and int(_broad(_coloured(frame, BROWN)).sum()) <= UNBANDED


def outline(frame: np.ndarray) -> np.ndarray | None:
    """What is drawn on the small map, whatever it stands for: orange as WALL, teal as SOLID. It slides along as he goes, and does not depend on how it is read."""
    if not is_open(frame):
        return None
    teal = _coloured(frame, 2) | _coloured(frame, OLIVE)
    return np.where(_clear, np.where(teal, SOLID, np.where(_orange(frame), WALL, FLOOR)), UNSEEN).astype(np.uint8)


def below_roofs(frame: np.ndarray) -> np.ndarray | None:
    """The small map where orange patches lie like roofs over ground that he walks on, see `Area.roofs`: walls and solid ground show through them, all else there is
    ground. A roof has the colour of what lies behind the small map mixed in, 137 to 163 of red in one walk of 蜀山故道贰层, so with the fixed COLOURS it was now unknown, now
    ground and now wall, and he was lost though he stood still (20261230-224623, t=709). So it is told from walls by the colour in its middle."""
    if not is_open(frame):
        return None
    out, orange = as_drawn(frame), _orange(frame) & ~_coloured(frame, RED)
    if (thick := ~widened(~orange, 2)).sum() < ROOF:
        return out
    part = frame[TOP : TOP + SIZE[0], LEFT : LEFT + SIZE[1]].astype(np.int16)
    roof = _broad(orange & (np.abs(part - np.median(part[thick], 0)) <= ROOF_OFF).all(2))
    wall = out == WALL
    square = wall[:-1, :-1] & wall[1:, :-1] & wall[:-1, 1:] & wall[1:, 1:]  # its rim looks like a wall 1 px wide
    whole = np.zeros_like(wall)
    for rows in (np.s_[:-1], np.s_[1:]):
        for columns in (np.s_[:-1], np.s_[1:]):
            whole[rows, columns] |= square
    out[roof | widened(roof, 1) & orange & ~(wall & whole)] = FLOOR
    return out


def on_orange(codes: np.ndarray) -> bool:
    """Does he stand on a narrow orange way, with teal beside it? See AMONG."""
    return _on_narrow(codes) and not bordered(codes)


def among_leaves(codes: np.ndarray) -> bool:
    """The same where ground with an orange rim is in view as well, see LEAVES. A bridge may look like that, so a single look does not settle it."""
    orange, blue = codes == WALL, widened(~widened(codes != FLOOR, 2), 2)
    return _on_narrow(codes) and bordered(codes) and bool((orange & ~widened(blue, 5)).sum() >= LEAVES[0] * orange.sum())


def _on_narrow(codes: np.ndarray) -> bool:
    around = codes[_ring]
    return bool((around == FLOOR).mean() <= AMONG[0] and (around == WALL).mean() >= AMONG[1] and (around == SOLID).mean() >= AMONG[2] and (~widened(codes != WALL, THICK)).sum() < FILLED)


def enclosed(codes: np.ndarray) -> np.ndarray:
    """The blue patches with orange around them, on a view or a whole map, see CLOSED: leaves, and what is blue in the middle of a broad branch."""
    blue, (h, w) = codes == FLOOR, codes.shape
    rim = ~_clear & (np.hypot(_y - HERO[0], _x - HERO[1]) > 9) if codes.shape == SIZE else widened(_whole(codes == UNSEEN), 1)  # the arrow is none
    beside = np.pad(np.where(rim, UNSEEN, np.where(codes == UNSEEN, FLOOR, codes)), 2, constant_values=UNSEEN)
    parts = _parts(blue)
    ends = np.zeros((SOLID + 1, parts.max() + 1), int)
    for dy, dx in ((0, 2), (4, 2), (2, 0), (2, 4)):  # 2 px off: right beside it lies a seam of mixed colours
        there = beside[dy : dy + h, dx : dx + w]
        for code in (UNSEEN, WALL, SOLID):
            ends[code] += np.bincount(parts[blue & (there == code)], minlength=ends.shape[1])
    closed = (ends[WALL] > CLOSED[0] * ends[UNSEEN]) & (ends[SOLID] <= CLOSED[1] * ends[WALL])
    closed[0] = False
    out = closed[parts]
    return out | (codes == UNSEEN) & widened(out, 1) & widened(codes == WALL, 1)


def _parts(m: np.ndarray) -> np.ndarray:
    """The px that hang together, numbered from 1; 0 where there is nothing. Row by row: each stretch joins those that it touches in the row above."""
    edges = np.diff(np.pad(m, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    (rows, begins), ends = np.nonzero(edges == 1), np.nonzero(edges == -1)[1]
    of = list(range(len(rows)))

    def first(i: int) -> int:
        while of[i] != i:
            of[i] = i = of[of[i]]
        return i

    at, begin, end, k = rows.tolist(), begins.tolist(), ends.tolist(), 0
    for i in range(len(at)):
        while at[k] < at[i] - 1 or at[k] == at[i] - 1 and end[k] <= begin[i]:
            k += 1
        j = k
        while at[j] == at[i] - 1 and begin[j] < end[i]:
            of[first(j)] = first(i)
            j += 1
    out = np.zeros(m.shape, np.int32)
    out[m] = np.repeat([first(i) + 1 for i in of], ends - begins) if of else 0
    return out


def plain(codes: np.ndarray, sure: bool = False, leaves: bool = True) -> np.ndarray:
    """Where the ground is orange all over: the same as elsewhere, with walls around it. He walks on the orange there, and beside it
    are rocks and water, teal as always. What is bluish lies past the edge of the game's map, or is not lit yet. When he comes into a
    cave there may be so little orange that only the colour right around him tells. At the rim of the view bluish says nothing, see
    BLOCKS: a wall there cut off the passages in the cave of 璧山, and stayed on our map as he went on. `sure`: it is known to be so on this map.
    Then what is blue with orange around it is ground as well, see `enclosed`, but not where there are no `leaves`."""
    orange = codes == WALL
    around = codes[_ring] if codes.shape == SIZE else codes[:0]  # it may be a whole map
    sure = sure or bool(around.size) and on_orange(codes)
    if not sure:
        if (~widened(~orange, THICK)).sum() < FILLED and not (around.size and (around == WALL).mean() >= 0.4 and (around == FLOOR).mean() <= 0.05):
            return codes
        if bordered(codes):
            return codes
    ground = orange | enclosed(codes) if sure and leaves else orange
    out = np.where(ground, FLOOR, np.where(codes == FLOOR, UNSEEN, codes)).astype(np.uint8)
    walls = ~ground & (codes != UNSEEN) & widened(orange, 2)
    if codes.shape == SIZE:
        walls &= ~(_rim & (codes == FLOOR) & ~widened(codes == SOLID, 2))
    out[walls] = WALL
    return unlit(out) if sure and codes.shape == SIZE else out  # so narrow a way is not seen to go on at the edge of what is lit, see `lit_square`


def bordered(codes: np.ndarray) -> bool:
    """Are the walls broad borders of orange, two or three blocks of 5 px, with the ground bluish between them? So it is in the cave behind
    the hut of 九龙坡 and on the river. The bluish part ends at orange there, while around narrow orange ground it ends at teal."""
    orange, blue = codes == WALL, _whole(codes == FLOOR)
    if (codes > FLOOR).sum() < LITTLE:  # not lit yet
        return False
    beside = widened(blue, 3) & ~widened(blue, 1)
    teal, ends = int((beside & (codes == SOLID)).sum()), int((beside & (codes > FLOOR)).sum())
    whole = ~widened(~widened(orange, 2), 2)  # without the specks of a recording, which make it look thinner
    return ends >= ENDS and teal < TEAL * ends and int((~widened(~whole, BROAD)).sum()) < MASSIVE


def unlit(view: np.ndarray) -> np.ndarray:
    """The view without the walls that `plain` has drawn between orange ground and what is not lit yet: there it goes on."""
    blank = widened(_whole(_clear & (view == UNSEEN)), 3)
    return np.where((view == WALL) & blank & ~widened(view == SOLID, 2), UNSEEN, view).astype(np.uint8)


def light(view: np.ndarray) -> int:
    """How far around him is it drawn, straight up, down, left and right of him: the farthest of those that end in view, as the others may be the edge of the game's map. 0 if none does."""
    blank, (y, x) = _whole(_clear & (view == UNSEEN)), HERO
    ways = [blank[y::-1, x], blank[y:, x], blank[y, x::-1], blank[y, x:]]
    return max(int(way.argmax()) for way in ways)


def lit_square(view: np.ndarray) -> bool:
    """Does the ground end at what is blank, all along the square that is lit around him?"""
    return bool(((view == WALL) & (unlit(view) == UNSEEN)).sum() >= OPEN)


def beyond(view: np.ndarray, farther: tuple[np.ndarray, ...] = ()) -> np.ndarray:
    """What lies past the edge of the game's own map: a strip along a side of the view that looks like ground all over, right beside a
    straight line where walls and solid ground end. `farther`: what our map has below, above, to the right and to the left of the view.
    If there are walls, the strip is a passage across the whole view, as in the maze of 蓬莱, and no edge."""
    out = np.zeros(view.shape, bool)
    for i, (v, o, hero) in enumerate(((view, out, HERO[0]), (view.T, out.T, HERO[1]))):
        for j, (part, strip, h) in enumerate(((v, o, hero), (v[::-1], o[::-1], len(v) - 1 - hero))):
            if farther and (farther[2 * i + j] > FLOOR).sum() >= ENOUGH:
                continue
            share = (part > FLOOR).sum(1) / np.maximum(1, (part != UNSEEN).sum(1))
            last = int(np.flatnonzero(share > 0.02).max(initial=-1))
            if h + 4 < last + 1 < len(part) - 5 and share[max(0, last - 2) : last + 1].max() > 0.3:
                strip[last + 1 :] = True
    return out


def cut_off(view: np.ndarray) -> bool:
    """Is it dark but for what he has been near? Solid ground has a wall around it, but where the light ends it just stops. In a lit place
    that is so at the edge of the game's map, and there far more is in view."""
    solid, floor = view == SOLID, np.pad(view == FLOOR, 1)
    beside = floor[:-2, 1:-1] | floor[2:, 1:-1] | floor[1:-1, :-2] | floor[1:-1, 2:]
    return bool((view > FLOOR).sum() < FEW and (solid & beside & ~widened(view == WALL, 3)).sum() >= CUT)


def is_dark(view: np.ndarray) -> bool:
    """Does this view alone show that the place is dark? The light ends in it, or there is nothing but what is right around him."""
    return cut_off(view) or not (view > FLOOR)[~_wide].any() and bool((view == FLOOR)[_clear & ~_wide].mean() > 0.9)


def heading(frame: np.ndarray) -> float | None:
    """Which way the view looks, in degrees from north to the east; that is where the hero goes with the key up. None: cannot be read."""
    r = NORTH_AT[1]
    part = frame[NORTH[1] - r : NORTH[1] + r + 1, NORTH[0] - r : NORTH[0] + r + 1].astype(int)
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    sign = (part[..., 0] > 190) & (part[..., 1] > 190) & (part[..., 2] < 130) & (np.hypot(y, x) >= NORTH_AT[0]) & (np.hypot(y, x) <= r)
    if sign.sum() < 25:
        return None
    return (-math.degrees(math.atan2(x[sign].mean(), -y[sign].mean())) - TILT) % 360


def _arrow(k: int) -> np.ndarray:
    """What the arrow on the small map covers if it points 5 k degrees from north to the east: 15 px long to the east, 12 to the north."""
    a, fine = math.radians(5 * k), 4
    y, x = (np.mgrid[: 29 * fine, : 29 * fine] + 0.5) / fine - 14.5
    x, y = (x - 1) / 1.2, y - 0.4
    on, side = x * math.sin(a) - y * math.cos(a), np.abs(x * math.cos(a) + y * math.sin(a))
    inside = (side <= 4.9 * (4.8 - on) / 13.2) & (side >= 4.9 * (-5.2 - on) / 3.2)  # between its tip and the notch behind
    return inside.reshape(29, fine, 29, fine).mean((1, 3))


_arrows_at = np.array([_arrow(k).ravel() for k in range(72)])
_arrows_at /= np.linalg.norm(_arrows_at, axis=1)[:, None]


def faces(frame: np.ndarray) -> float | None:
    """Which way the arrow on the small map points, in degrees from north to the east. So he goes, but along a wall that he runs against.
    Within 10 degrees of the way he went, most of the time. None: it is not there."""
    r, c = TOP + HERO[0], LEFT + HERO[1]
    part = frame[r - 14 : r + 15, c - 14 : c + 15].astype(int)
    yellow = ((part[..., 0] > 200) & (part[..., 1] > 190) & (part[..., 2] < 150)).ravel()
    return None if yellow.sum() < 25 else 5.0 * int((_arrows_at @ yellow).argmax())


# The green sign ▼ at the end of a page of a talk, a row of 21 px in each number: the pixels that are bright green or cyan. It stands
# at the right end of the box, or left of a portrait that is there, and bobs by 5 px. It comes at once with all the words.
SIGN = np.array([[int(row, 16) >> 20 - i & 1 for i in range(21)] for row in (
    "0 1f00 2780 33c0 7fc0 7fc0 3fc0 30000 1e8033 f3fbf fbf3e 79f3c 39f3c 1df78 1ce70 ce60 6ec0 66c0 3680 3580 1580 1700 b00 e00 e00 e00 600"
).split()], bool)  # fmt: skip
SIGN_AT = (508, 762)  # its left edge
SIGNED = 0.72  # of its pixels and those lit around it are the same: 0.94 and more in 516 pictures with it, 0.50 at most in 3478 others


def sign(frame: np.ndarray) -> Pos | None:
    """Where the upper left corner of the sign ▼ is, at any height, None if there is none: only then is a page of a talk complete."""
    if frame.shape[:2] != (600, 800):
        return None
    best = 0.0, 0, 0
    for x in SIGN_AT:
        part = frame[:, x : x + SIGN.shape[1]].astype(np.int16)
        lit = np.lib.stride_tricks.sliding_window_view((part[..., 1] > 130) & (part[..., 1] - part[..., 0] > 50), SIGN.shape)[:, 0]
        q = (lit & SIGN).sum((1, 2)) / (lit | SIGN).sum((1, 2))
        best = max(best, (float(q.max()), x, int(q.argmax())))
    return best[1:] if best[0] > SIGNED else None


def way_out(frame: np.ndarray) -> tuple[Pos, float] | None:
    """The yellow arrow on the ground where another place begins: where its middle is on the screen, and which way it points, in degrees from
    straight up the screen to the right, as on the ground, which is seen at a slant. Three triangles one before the other, orange, darker yellow
    and yellow, each of one colour. In 455 pictures of 38 recordings with so much of such colours: every arrow of which most was in sight had
    0.19 and more of each, their middles 1.35 times and more as far apart as each is wide, the second one half way; flowers, fire, wood and
    dresses, where they are mixed, 1.1 at most."""
    if frame.shape[:2] != (600, 800):
        return None
    r, g, b = (frame[..., i].astype(np.int16) for i in range(3))
    bright = (r > 170) & (100 * g > 62 * r) & (g <= r + 4) & (100 * b < 42 * r) & (r - b > 120)
    if found := _arrows(r, g, b, bright, False):
        return min(found)[1:]
    dim = (r > 100) & (100 * g > 64 * r) & (100 * g < 116 * r) & (100 * b < 36 * r) & (r - b > 75)
    found = _arrows(r, g, b, dim, True)
    return min(found)[1:] if found else None


def _arrows(r: np.ndarray, g: np.ndarray, b: np.ndarray, lit: np.ndarray, dim: bool) -> list[tuple[float, Pos, float]]:
    """The arrows among these points, with how far they are from the hero. Where it is dark they are half as bright and greener, or let the ground
    shine through, as in the passage of 蓬莱, 20261230-052023, t=739. Then a third of the points each counts as one tone, and as grass and earth
    have such colours too, it has to have a smooth outline and to stand out: red less blue 76 and more over the ground around it in 15 such
    arrows, 43 at most in 49 other patches of the 14,000 in all recordings that were like one otherwise."""
    for part in (np.s_[:112, 715:], np.s_[380:, :225], np.s_[:75, 320:480]):  # the portrait, the small map with the compass, the name of the place
        lit[part] = False
    some = lit.reshape(150, 4, 200, 4).sum((1, 3)) >= (6 if dim else 3)
    left, found = {(int(y), int(x)) for y, x in np.argwhere(some)}, []
    while left:
        todo, patch = [left.pop()], []
        while todo:
            y, x = todo.pop()
            patch.append((y, x))
            near = {(y + i, x + j) for i in (-1, 0, 1) for j in (-1, 0, 1)} & left
            left -= near
            todo += near
        if len(patch) < 12:
            continue
        (y0, x0), (y1, x1) = np.min(patch, 0) * 4, np.max(patch, 0) * 4 + 4
        part = lit[y0:y1, x0:x1]
        ys, xs = np.nonzero(part)
        if not 200 <= len(ys) <= 1400:
            continue
        hue = g[y0:y1, x0:x1][ys, xs] / r[y0:y1, x0:x1][ys, xs]
        tone = np.digitize(hue, np.quantile(hue, (1 / 3, 2 / 3)) if dim else (0.76, 0.88))
        if np.bincount(tone, minlength=3).min() < 0.15 * len(tone):
            continue
        middle = np.array([(xs[tone == i].mean(), ys[tone == i].mean()) for i in range(3)])
        wide = np.mean([math.hypot(xs[tone == i].std(), ys[tone == i].std()) for i in range(3)])
        long = math.dist(middle[0], middle[2])
        if long < 1.25 * wide or math.dist(middle[1], (middle[0] + middle[2]) / 2) > 0.35 * long:
            continue
        if dim:
            rim = np.pad(part, 1)
            around = np.s_[max(0, y0 - 6) : y1 + 6, max(0, x0 - 6) : x1 + 6]
            over, on = (r - b)[around], lit[around]
            ragged = ((rim[1:] != rim[:-1]).sum() + (rim[:, 1:] != rim[:, :-1]).sum()) / math.sqrt(len(ys))
            if ragged > 18 or np.median(over[on]) - np.median(over[~on]) < 58:
                continue
        at = round(x0 + xs.mean()), round(y0 + ys.mean())
        dx, dy = middle[2] - middle[0]
        found.append((math.dist(at, (400, 310)), at, math.degrees(math.atan2(dx, -2 * dy))))
    return found


def talks(frame: np.ndarray) -> bool:
    """Is a box with words at the bottom of the screen? It has the sign ▼, or, before that comes, is nearly black, with some blue, all
    over its middle, and has an upright line of cyan at its sides, which move apart as it opens. Water, roofs and walls at night and the
    floor of a fight are as dark, but have no such line: 0 of its 45 rows in 125 such pictures, all of them in 110 with a box that opened.
    One side is enough, a portrait may hide the other.
    The ground shines through, and where it is sunny the box is not blue. Then the line has to be on both sides, equally far from the
    middle: all rows in 30 such boxes, while in the menus 0.7 of them at most look like it, and on one side only. Bright water by day may
    have it on both, but is at 199 and more where a box is at 53 at most. Nearer to the middle than column 200 is the frame of the small map."""
    if (at := sign(frame)) and at[1] > 440:
        return True
    part, sides = frame[530:575, 200:560].astype(int), frame[495:540]
    line = ((sides[..., 0] < 90) & (sides[..., 1:].min(2) > 180)).mean(0) > 0.8
    if ((part.max(2) < 60) & (part[..., 2] > part[..., 0] + 6)).mean() > 0.75:
        return bool(line[:220].any() or line[580:].any())
    both = line[2:200] & (line[798:600:-1] | line[799:601:-1])  # their columns add up to 800 or 801
    return bool(both.any() and (part.max(2) < 100).mean() > 0.75)


def asks(frame: np.ndarray) -> bool:
    """Is there a box with choices? Its size varies, but its middle is always that of the screen, so its blue lines on the left and the
    right are equally far from there. Of 51 rows all are blue in 194 pictures with it on both sides, 0.84 at most in a window that
    only looks like it, and where one side has more the other has none. The cursor may hide half of one side."""
    if frame.shape[:2] != (600, 800):
        return False
    blue = (np.abs(frame[275:326].astype(np.int16) - (3, 78, 182)).max(2) < 28).mean(0)
    left, right = blue[380:200:-1], blue[421:601]
    lines = blue[200:601].mean() < 0.2  # and not blue all over, as a page before the title is
    return bool(lines and ((np.maximum(left, right) > 0.92) & (np.minimum(left, right) > 0.4)).any())


def walks(frame: np.ndarray) -> bool:
    """Is the hero's portrait in the upper right corner, as whenever he can be moved? By the share of blue in its frame of waves:
    0.31 to 0.35 in 287 pictures that had it, 0 in scenes, 0.38 and more in the menus. A cursor that rests on the portrait hides a part of
    them: 0.22 to 0.26 are left, 0.15 at least wherever it was laid on. Then the waves above tell, which it does not reach from there: 0.29 to
    0.32 with the portrait, 0.22 at most in 760 pictures without, that one in a fight with a beam of light across the corner."""
    waves, above = (((p[..., 2] > 170) & (p[..., 2] - p[..., 0] > 50)).mean() for p in (frame[52:92, 765:800].astype(int), frame[8:48, 765:800].astype(int)))
    return bool(0.28 < waves < 0.36 or 0.12 < waves <= 0.28 and 0.26 < above < 0.35)


def in_menu(frame: np.ndarray) -> bool:
    """Is the menu open, on any of its pages? By the share of teal in the bar with the round signs at the bottom: 0.69 to 0.72 on its pages, 0.44
    in a shop, 0.58 at most before the title. Water may have as much and more, but there the portrait is in the corner."""
    if frame.shape[:2] != (600, 800) or walks(frame):
        return False
    part = frame[556:590, 60:740].astype(np.int16)
    return bool(0.63 < (part[..., 1:].min(2) > part[..., 0] + 25).mean() < 0.77)


def choosing(frame: np.ndarray) -> list[bool]:
    """Below which of the portraits in the menu is the yellow arrow: whom is it for, what has been chosen? It bobs by some px.
    220 to 226 px of it are yellow, 2 at most where it is not."""
    part = frame[155:560, 705:752].astype(np.int16)
    yellow = (part[..., 0] > 170) & (part[..., 1] > 150) & (part[..., 2] < 90)
    return [int(yellow[y : y + 45].sum()) >= 120 for y in range(0, 361, 120)]


def used(before: np.ndarray, after: np.ndarray) -> bool:
    """Has something been used on the page of the menu with what they carry, or chosen for somebody? Then a number in the column 数量 has changed, or
    the arrow has come or gone. All else that changes there goes on moving by itself: the thing that turns, the numbers that roll up, the clock.
    15 px and more of the column differ when something was used, 0 in 30 steps on that page that used nothing."""
    if not all(in_menu(f) and carried(f) for f in (before, after)):
        return False
    numbers = (np.abs(before[215:495, 490:526].astype(np.int16) - after[215:495, 490:526]).max(2) > 60).sum()
    return bool(numbers >= 8 or choosing(before) != choosing(after))


def gets(frame: np.ndarray) -> bool:
    """Is the box open that says what they have got, in the middle after a fight? By the light blue lines along its top and bottom with the dark
    right inside them: all of it in 17 pictures with the box, 0.2 at most in 1411 others, though the lines alone are as light on the open sea."""
    if frame.shape[:2] != (600, 800):
        return False
    lines, inside = (frame[rows, 300:500].astype(np.int16) for rows in ([261, 262, 334, 335], [266, 267, 329, 330]))
    return bool(((lines[..., 2] > 150) & (lines[..., 2] - lines[..., 0] > 60) & (inside.max(2) < 110)).mean() > 0.6)


def carried(frame: np.ndarray) -> bool:
    """Is the page with what they carry the one that is open in the menu? The second round sign at the bottom is yellow then."""
    r, g, b = frame[560:584, 168:192].mean((0, 1))
    return bool(r > b + 20)


def turn(frame: np.ndarray) -> bool | None:
    """In a fight, does somebody stand in the box in the middle of the bar at the top? Whoever is to be told what to do waits there. None: no
    fight, or no telling, as when a spell flashes over it. With somebody there the middle of the box is pink, red by 150 and more and by 40 over
    green; empty it is cyan, red by 83 at most. Half of the white lines of the bar were asked for here once, and fewer are light enough before a black sky, see `fights`."""
    if not fights(frame):
        return None
    r, g, b = frame[33:36, 690:693].mean((0, 1))
    if r > 130 and r - g > 40 and abs(g - b) < 30:
        return True
    return False if r < 100 and min(g, b) > 110 else None


def stands(frame: np.ndarray) -> bool:
    """As `turn`, but also with the sign of an enemy in the box over that of whoever waits there. While the cursor points at that enemy it blinks between red
    and violet, some 0.25 s each. An order that was given at a violet look was told to have had no effect, 20261231-191825, t=2211.9, and three times before. At
    its most violet it is (180, 155, 240), red by 23 and more over green; white, as in a flash, by 0 to 10."""
    if turn(frame):
        return True
    r, g, b = frame[33:36, 690:693].mean((0, 1))
    return bool(fights(frame) and r > 130 and r - g > 15 and b - g >= 30)


def acted(before: np.ndarray, after: np.ndarray) -> bool:
    """Has the one who waited there got his order from one picture to the other? Then the box is empty and his portrait above it has gone: 0.34
    and more of that part changed each time in 238 steps. Enemies hang below the bar, so it stays as it is when one of them passes the box."""
    if not stands(before) or turn(after) is not False:
        return False
    return bool((np.abs(before[5:27, 682:701].astype(np.int16) - after[5:27, 682:701]).max(2) > 24).mean() > 0.2)


def fights(frame: np.ndarray) -> bool:
    """Is the bar of a fight there? By its two white lines: 0.92 and more of them are light in most fights. Before a black sky the upper one is at 199 to 202 only,
    so 0.2 were left for 2 s, 20261231-085620, t=1648, and 0.45 at 20261231-121351, t=165. 0.09 and more in fights, 0 as soon as one is over; where he walks 0.16 at most, for a moment."""
    return bool(frame.shape[:2] == (600, 800) and (frame[[29, 37], 705:760].min((0, 2)) > 200).mean() > 0.05)


ARMS = ((372, 85), (49, 143, 163)), ((404, 56), (66, 165, 184)), ((404, 116), (59, 163, 182)), ((434, 86), (40, 181, 205))  # row and column of the middle of each arm of the disk with the orders, and its mean colour over 10 x 10 px


def orders(frame: np.ndarray) -> bool:
    """Is the disk with the orders there, on the left in a fight? Nothing shines through it, and it is always in the same place. So its four arms
    between the signs tell, one of which the cursor may hide: three are off by less than 5 in 5183 pictures with it, by 55 and more in 19658 without.
    It is not there while a list is open or a target is to be chosen, nor for those who fight by themselves, who stand in the box of the bar too.
    The bar has to be there as well: water all of this colour would do otherwise."""
    if not fights(frame):
        return False
    off = sorted(np.abs(frame[y - 5 : y + 5, x - 5 : x + 5].mean((0, 1)) - colour).max() for (y, x), colour in ARMS)
    return bool(off[2] < 25)


IN_MENU, BEFORE_TITLE = (53, 505), (77, 573)  # row, column of the first of five boxes for pictures in the list of saved games


def flies(frame: np.ndarray) -> bool:
    """Is he asked whether to fly to a place, on the painted map from which he flies by sword? That map can be moved about, but the box is always in the same place: both its
    buttons are at 179 to 193 on average, and 0.99 and more between them is dark, 0.5 at most in bright places without it. And hardly anything around it is dark, 0.06 of the picture,
    while with the same box 0.21 and more is where he walks, in the menu and before the title. Once that map is open there is no way back but to fly."""
    if frame.shape[:2] != (600, 800) or walks(frame):
        return False
    lit = min(frame[283:296, l:r].mean() for l, r in ((288, 358), (454, 524))) > 150
    return bool(lit and (frame[283:296, 366:446].max(2) < 100).mean() > 0.8 and (frame.max(2) < 60).mean() < 0.12)


def lists_saves(frame: np.ndarray, places=(IN_MENU, BEFORE_TITLE)) -> bool:
    """Is the list of saved games open, to load or to save, from the menu or before the title? It has five boxes for pictures, 92 px
    apart, all black but the chosen one, and lighter lines between them: 0.9 of that is light there, 0.1 at most in other dark pictures."""
    if frame.shape[:2] != (600, 800):
        return False
    for top, left in places:
        black = (frame[top : top + 460, left + 4 : left + 84].max(2) < 24).reshape(5, 92, 80)
        if (black[:, 4:63].mean((1, 2)) > 0.97).sum() >= 3 and black[:4, 68:91].mean((1, 2)).max() < 0.5:
            return True
    return False


def loads(frame: np.ndarray) -> bool:
    """Is a saved game about to be loaded? Before the title the list is there for nothing else. In the menu a box always asks first, on the
    page for loading, whose sign is the light one of two: 182 to 186 on average, the other 96 or 97, as on the page for saving the other way
    round. The two buttons of the box are at 178 and more, at 54 and 30 where the list is only looked at."""
    if frame.shape[:2] != (600, 800):
        return False
    saving, loading, yes, no = (frame[t:b, l:r].mean() for t, b, l, r in ((14, 34, 160, 250), (14, 34, 412, 505), (283, 296, 288, 358), (283, 296, 454, 524)))
    return bool(88 < saving < 105 and 174 < loading < 194 and min(yes, no) > 150) or lists_saves(frame, (BEFORE_TITLE,))


def _agree(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """How well two views fit where both know something: (share of the walls and solid ground that is the same, how much of it there is)."""
    both = (a != UNSEEN) & (b != UNSEEN)
    marked = both & ((a > FLOOR) | (b > FLOOR))
    n = int(marked.sum())
    return (float((a == b)[marked].mean()) if n else 0.0), n


def _whole(m: np.ndarray) -> np.ndarray:
    """The px with nothing else around them: a line that is seen 1 px beside where it was makes none."""
    return ~widened(~m, 1)


def _lines(a: np.ndarray, b: np.ndarray, code: int = WALL, off: int = 2) -> float:
    """The share of the walls (or of another code) that is the same where both know something, give or take 2 px (or `off`)."""
    both = (a != UNSEEN) & (b != UNSEEN)
    walls = [(m == code) & both for m in (a, b)]
    n = sum(int(m.sum()) for m in walls)
    return sum(int((m & widened(o, off)).sum()) for m, o in (walls, walls[::-1])) / n if n else 0.0


def _slid(here: np.ndarray, view: np.ndarray) -> np.ndarray:
    """Where two views may differ only because one lies a bit beside the other: what each of them has there, the other has within SLID px."""
    near = lambda a, b: np.any([(a == code) & widened(b == code, SLID) for code in (FLOOR, WALL, SOLID)], 0)  # noqa: E731
    return near(here, view) & near(view, here)


@dataclass
class Link:
    """A way from one piece of ground to another that the small map does not show: he jumped there, climbed or simply went."""

    start: Pos
    end: Pos
    how: str  # "jump" (the right button), "click" (on something, such as a pole), "door" (through a house), "gate" (something there sends him to another part of the same map, as the flowers in the forest of 安宁村), "walk" or "sent" (he walked, sent there by clicks on the ground); "back" (see `Area.ashore`, never kept)
    sure: bool = True  # he has gone this way; if not, only the other way round
    via: tuple[Pos, ...] = ()  # his steps, where he walked over what is drawn as a wall: a bridge may be orange all over
    seen: bool = False  # of "click": that it takes one was seen, he stood there as on a climb or the keys did not do. Until 20261230 every way that he was sent over by clicks on the ground was kept as "click"

    def near(self, other: Link) -> bool:
        one, two = ((x.end[0] - x.start[0], x.end[1] - x.start[1]) for x in (self, other))
        return math.dist(self.start, other.start) < SAME_LINK and math.dist(self.end, other.end) < SAME_LINK and one[0] * two[0] + one[1] * two[1] > 0


@dataclass
class Area:
    id: int
    name: str = ""
    marks: dict[str, Pos] = field(default_factory=dict)
    exits: dict[Pos, tuple[int, Pos]] = field(default_factory=dict)  # where we left → area and place we came to
    chosen: set[Pos] = field(default_factory=set)  # those of them where a box with choices came up on the way over the last time, as at the raft of 渝州: walking on does not get him through
    closed: set[Pos] = field(default_factory=set)  # … and those where to walk on to all sides did not take him out the last time. The way back from a place is only supposed: from the top of 锁妖塔 he fell into the middle of the storey below, 20261231-174246, t=1236, and travel_to went to that spot time and again
    doors: list[Pos] = field(default_factory=list)  # where the small map went away and came back: into a room and out again
    trail: list[Pos] = field(default_factory=list)  # where we walked
    links: list[Link] = field(default_factory=list)  # from one level to another
    refused: list[Link] = field(default_factory=list, repr=False)  # links that did not work the other way round
    blocked: dict[Pos, float] = field(default_factory=dict, repr=False)  # where something that is not on the small map kept him from going on, such as a tree, and when
    codes: np.ndarray = field(default_factory=lambda: np.zeros((512, 512), np.uint8), repr=False)
    doubts: np.ndarray = field(default=None, repr=False)  # how often in a row each of them has looked different
    origin: Pos = (256, 256)  # column, row of position (0, 0)
    walked: int = 0  # px, while the map is young
    dark: bool = False  # the small map shows only what he has been near; this may change
    unlit: set[Pos] = field(default_factory=set, repr=False)  # his steps while it was, or was taken for it: ground farther off was left out then. What is blank around them may be ground all the same, see `_past`
    lit: int = LEAST  # how much lights up on each side of him there, or less
    sizes: list[int] = field(default_factory=list, repr=False)  # how far off something new has come into view there, look by look
    rims: list[int] = field(default_factory=list, repr=False)  # how far around him it was drawn, look by look, see `light`: that does not depend on where he is thought to be
    lights: float = 0.0  # px around him that have just turned from ground into solid ground as he went on: they do so only where it is dark
    shines: float = field(default=0.0, repr=False)  # the same farther off
    dim: bool = field(default=False, repr=False)  # they did, since he came there or a saved game was loaded: it is dark, however much of it he has lit before
    passing: bool = field(default=False, repr=False)  # it began although the small map had not been gone: he may just have been lost
    grows: bool = False  # what is blank in view there may just not be lit yet, and is not past the edge of the game's map
    grew: int = field(default=0, repr=False)  # looks that have shown so
    wide: bool = False  # it is open ground on which more is drawn as he goes on: he is found by how far it is drawn. Along a corridor, where that is much the same all the way, the walls tell more
    squares: int = field(default=0, repr=False)  # looks at a lit square of ground there
    first: bool = field(default=False, repr=False)  # he is there for the first time, and has not left it since: all that this map has is lit
    last: tuple[np.ndarray, Pos] | None = field(default=None, repr=False)  # the last view that was painted, and from where
    glowed: int = field(default=0, repr=False)  # looks since then that have shown him new walls near by
    olive: bool = False  # what is olive there is ground, see `raised`
    roofs: bool = False  # … or the level above it: the ground goes on below the orange patches there, and he walks in and out below them as below a roof, see `below_roofs`
    thin: bool = False  # the small map is drawn on a smaller scale there, see THIN_LINES
    banded: bool = False  # both levels there are drawn as in 神魔之井: a maze with walls and blue ground, and the ways of the upper level as brown bands across all of it, see `aloft`
    paved: bool = False  # … or the ground of the lower one is orange all over, and the ways above it are a brighter orange, and olive on its rocks: so it is in 锁妖塔, 20261231-165655, t=1400, where a walkway of stone goes all around above the maze. It was
    # read as ground of the maze, so walk_on_map led him to and fro up there, 20261231-174246, t=300, or found no way, t=2685
    stood: bool = field(default=False, repr=False)  # he has stood on a way of olive there, not only on something brown
    orange: bool = False  # he walks on orange ways across teal there, and nothing that is orange is a wall, see AMONG
    strides: list[float] = field(default_factory=list, repr=False)  # px/s he went there, stretch by stretch, see SCENERY
    paths: list[Pos] = field(default_factory=list, repr=False)  # places where he was seen on such a way
    leafy: list[Pos] = field(default_factory=list, repr=False)  # … with leaves in view, see LEAVES
    thinly: int = field(default=0, repr=False)  # looks in a row that have shown so
    trod: list[Pos] = field(default_factory=list, repr=False)  # places where he was seen on such ground
    under: Area | None = field(default=None, repr=False)  # the level below it, with the same positions, if it is olive. It has a number of its own once he has been there
    over: int = 0  # which map is the level above it
    shown: np.ndarray | None = field(default=None, repr=False)  # for the time of one look, where one level lies over another: what is not blue as an empty map is, and so is lit for sure
    aloft: bool = field(default=False, repr=False)  # … and he stands on such a way: what is blue beside it may as well be empty or not lit yet, and is no ground until he goes down there

    told: np.ndarray | None = field(default=None, repr=False)  # … and in which of its columns a thin way across teal is read as ground: to the east and west it is drawn where it is, see PRESSED

    def __post_init__(self):
        self.doubts = np.zeros_like(self.codes)

    @property
    def walkway(self) -> bool:
        """Is this nothing but ways above ground that is orange all over? They light up bit by bit, each time as far as AROUND and more."""
        return self.paved and not self.over

    @property
    def stride(self) -> float:
        """His pace on this map, in px/s. 0: not known yet."""
        return float(np.median(self.strides)) if len(self.strides) >= STRIDES[2] else 0.0

    @property
    def label(self) -> str:
        return f"#{self.id}" + (f"「{self.name}」" if self.name else "")

    @property
    def other(self) -> int:
        """Which map is the other level of the same place, if he has been on both."""
        return self.over or (self.under.id if self.under else 0)

    def out(self, p: Pos) -> bool:
        """Is p right at an exit?"""
        return any(math.dist(p, q) <= (HOLE if i == self.other else SAME_EXIT) for q, (i, _) in self.exits.items())

    @property
    def empty(self) -> bool:
        """It began while he was under way and he never took a step on it: on open water, with little in view, ten of them began on one trip."""
        return self.passing and len(self.trail) < 2 and not (self.name or self.marks or self.doors or self.links)

    def _corner(self, p: Pos) -> tuple[int, int]:
        """Row and column of the upper left corner of the view from p."""
        return p[1] + self.origin[1] - HERO[0], p[0] + self.origin[0] - HERO[1]

    def _room(self, p: Pos, margin: int = 0) -> None:
        r, c = self._corner(p)
        h, w = self.codes.shape
        t, l, b, e = max(0, margin - r), max(0, margin - c), max(0, r + SIZE[0] + margin - h), max(0, c + SIZE[1] + margin - w)
        if t or l or b or e:
            t, l, b, e = (-(-v // 256) * 256 for v in (t, l, b, e))
            self.codes, self.doubts = (np.pad(m, ((t, b), (l, e))) for m in (self.codes, self.doubts))
            self.origin = self.origin[0] + l, self.origin[1] + t

    def view(self, p: Pos) -> np.ndarray:
        """What this map holds around p."""
        self._room(p)
        r, c = self._corner(p)
        return self.codes[r : r + SIZE[0], c : c + SIZE[1]]

    def known(self, view: np.ndarray, dark: bool) -> np.ndarray:
        """The view without the ground that may just as well be dark."""
        if not dark:
            return view
        # Beside ways past the edge of what is below walls are put in, see `raised`; but where the light ends it is only dark there.
        dim = view == FLOOR if self.shown is None else ((view == FLOOR) | (view == WALL)) & ~self.shown
        off = dim & (_far > self.lit)
        if self.aloft and self.shown is not None and self.lit <= MOST:  # with more light, as in 霹雳堂总舵, the yards beside it are in view
            off |= dim & (view == FLOOR)
        return np.where(off, UNSEEN, view).astype(np.uint8)

    def walk_on_orange(self, view: np.ndarray | None = None, p: Pos = (0, 0)) -> None:
        """Nothing that is orange is a wall there, see AMONG and LEAVES. What was drawn as one becomes ground, and the ways over it are none any more. `view`: the one from p, read like that.
        If all that he has seen there lies around p, no more than that is kept: on the leaf where he came to 神树壹层, 20261231-143619, t=895, all that was not lit yet was taken for ground."""
        self.orange, self.doubts = True, np.zeros_like(self.codes)
        if view is not None and all(math.dist(p, q) <= FAR for q in self.trail):
            here = self.view(p)
            self.codes[:] = UNSEEN
            here[:] = view
        elif sum(self.codes[y + self.origin[1], x + self.origin[0]] == WALL for x, y in self.trail) >= LEAVES[2] / 2 * len(self.trail):  # else the ways are drawn as ground already
            self.codes = plain(self.codes, True)
        self.tread_again()

    def tread_again(self) -> None:
        """All his steps are ground on a map of orange ways, as they are drawn there while he walks, see `Atlas._stand`. Until that was known of it they were not, and another map that is made a part
        of it may have drawn over them. So it was on #208, 神树壹层: the steps on two flowers, which are teal on the small map, 20261231-160757, t=108 to 116, and 20261231-152207, t=2558, were lost
        when #214 became a part of it, and at the fork of 20261231-143619, t=1490, the steps lay 3 px beside the branch: 406 of 1264 steps could not be reached from the rest.
        Not what he leapt or climbed over. Ways over a link that only walks where all is ground now are none any more."""
        over = [x for x in self.links if x.how not in ("walk", "sent")]
        for p, q in zip(self.trail, self.trail[1:]):
            if math.dist(p, q) <= NEAR + 4 and not any(math.dist(x.start, t) + math.dist(t, x.end) <= math.dist(x.start, x.end) + 2 for x in over for t in (p, q)):
                self.tread(self.codes, (p, q))
        pieces = Pieces(self)
        self.links = [x for x in self.links if x in over or pieces.of(x.start) != pieces.of(x.end)]

    def without_patch(self, view: np.ndarray, p: Pos) -> np.ndarray | None:
        """The view from p without the large patches far from him of which this map knows nothing: they have just been lit all at once. None if there are none."""
        new = (view > FLOOR) & _behind & (self.view(p) == UNSEEN)
        patch = widened(~widened(~new, PATCH), PATCH + 2) & new
        return np.where(patch, UNSEEN, view).astype(np.uint8) if patch.sum() >= AT_ONCE else None

    def lit_up(self, view: np.ndarray, p: Pos) -> bool:
        """Is much more in view from p than what he has been near? So it is after a saved game has been loaded. Whether our map has it already
        does not matter: 九龙坡 was known all over when it was dark again, and then all of it was lit once more. But no ground may lie in
        view where we know of walls: that is still dark."""
        return not self.dim and self.unwalked(view, p) >= BRIGHT and not cut_off(view) and self.fit(view, p, 2, False)[1] >= SAME

    def darkened(self, view: np.ndarray, p: Pos) -> bool:
        """Is it dark at p now, although our map was lit? That has to be seen: taken for dark, a lit view fits nearly always, as its ground
        does not count. So a town became dark where its map was a bit off. Either this view shows it, or much is gone that our map has."""
        if self.grows:  # there it is blank, not like ground
            return False
        far = (self.view(p) > FLOOR) & (view != UNSEEN) & ~_wide
        return is_dark(view) or bool(far.sum() >= ENOUGH and (view[far] == FLOOR).mean() >= GONE)

    def unwalked(self, view: np.ndarray, p: Pos) -> int:
        """How many px of walls and solid ground are in view from p that he has never been near."""
        far = (view > FLOOR) & ~_wide
        if not self.trail or not far.any():
            return int(far.sum())
        steps = self._steps((p[0] + 2, p[1] + 1), GLOW)
        return int((far & ~widened(steps, GLOW)[GLOW:-GLOW, GLOW:-GLOW]).sum())

    def _steps(self, p: Pos, margin: int = 0, joined: bool = False) -> np.ndarray:
        """Where he has walked, in the view from p and `margin` px around it. `joined`: also what lies between one step and the next."""
        steps = np.zeros((SIZE[0] + 2 * margin, SIZE[1] + 2 * margin), bool)
        if self.trail:
            trail = np.array(self.trail)
            if joined:
                a, by = trail[:-1], np.diff(trail, axis=0)
                near = np.hypot(*by.T) <= NEAR + 4  # as in `_stand`
                trail = np.concatenate([trail, *(a[near] + np.rint(by[near] * i / (NEAR + 4)).astype(int) for i in range(1, NEAR + 4))])
            x, y = (trail - p).T + np.array([[HERO[1] + margin], [HERO[0] + margin]])
            ok = (x >= 0) & (x < steps.shape[1]) & (y >= 0) & (y < steps.shape[0])
            steps[y[ok], x[ok]] = True
        return steps

    def _measure(self, view: np.ndarray, here: np.ndarray, p: Pos) -> None:
        """How much lights up around him? As he goes on, walls come into view at the rim of it."""
        marked = view > FLOOR if self.shown is None else (view == SOLID) | (view == WALL) & self.shown  # no walls that were put in where it is dark
        rim = np.flatnonzero(np.bincount(_far[marked & (here == UNSEEN) & _wide]) >= RIM)
        if self.lit <= MOST and len(rim) and (not self.trail or 1 <= math.dist(p, self.trail[-1]) <= 6):
            self.sizes = [*self.sizes[-99:], int(rim[-1])]
            self.glowed += 1
            self.dim |= self.glowed >= GLOWED  # a story had lit a part of 大渡口 before he walked there himself
            if len(self.sizes) >= MEASURED:
                self.lit = int(np.clip(np.percentile(self.sizes, 40) - 3, DIMMER if self.olive else LEAST, MOST))

    def _grow(self, view: np.ndarray, p: Pos) -> None:
        """Is more and more drawn of what was blank in view? So it is in caves where the ground is orange, block by block. What the cursor
        hides is blank as well, but small, and comes into view as the map slides on below it."""
        last, self.last = self.last, (view, p)
        if (view != UNSEEN).sum() < LITTLE:
            self.grows = True
        if last is None or self.grows or not 2 <= math.dist(p, last[1]) <= NEAR + 4:
            return
        x, y = p[0] - last[1][0], p[1] - last[1][1]
        now, then = (slice(max(0, -y), SIZE[0] - max(0, y)), slice(max(0, -x), SIZE[1] - max(0, x))), (slice(max(0, y), SIZE[0] + min(0, y)), slice(max(0, x), SIZE[1] + min(0, x)))
        blank = widened(~widened(~(_clear & (last[0] == UNSEEN)), BULK), BULK)
        new = (view != UNSEEN)[now] & blank[then]
        self.grew += bool((~widened(~new, 2))[2:-2, 2:-2].sum() >= LIGHTS)
        self.grows = self.grew >= GREW

    def _reach(self, view: np.ndarray, here: np.ndarray) -> None:
        """How far around him is it drawn there? What is new as he goes on lies at the rim of that."""
        rim = np.flatnonzero(np.bincount(_far[_whole(_clear & (view != UNSEEN) & (here == UNSEEN))]) >= RIM)
        if self.trail and len(rim):
            self.sizes = [*self.sizes[-99:], int(rim[-1])]
            if len(self.sizes) >= MEASURED:
                self.lit = int(max(LEAST, np.percentile(self.sizes, 20) - 3))

    def paint(self, view: np.ndarray, p: Pos, like: Area | None = None, below: np.ndarray | None = None) -> None:
        """What has been seen stays until it has looked different SURE times in a row: a box that opens may cover a part of the small
        map for some moments, but a bridge that has come down stays down. Outlines that only lie a bit beside ours do not count, see SLID.
        `like`: he is on that map now, the other level of the same place, so it is as dark here as it is there.
        `below`: the same look at the level below. On the crowns of trees all that lights up around him is ground, but solid ground on the lower map."""
        if self.walkway:
            self.dark, self.lit, self.grows = False, AROUND, True
        elif like and not self.paved:
            if like.dark and not self.dark:
                self._forget_dark([*like.trail, *self.trail, p], like)
            self.dark, self.lit, self.grows = like.dark, like.lit, like.grows
        elif not like:
            self._grow(view, p)
        here = self.view(p)
        if self.grows:
            view, self.dark = unlit(view), False
            if not like and not self.walkway:
                self._reach(view, here)
        r, c = self._corner(p)
        doubts = self.doubts[r : r + SIZE[0], c : c + SIZE[1]]
        if not self.dark and not self.grows and not like:
            fresh = not self.trail and is_dark(view)
            went = math.dist(p, self.trail[-1]) if self.trail else 0
            if went >= 2:
                now, was, known = (view, here, doubts) if below is None or not self.under else (below, self.under.view(p), 0)
                turned = _whole(now == SOLID) & _whole(was == FLOOR) & (known < 3)
                if self.thin:  # a way 3 px wide that is read as teal from farther off, see `_thin_line`: by up to 48 px at a step on the slabs of 蜀山, 20261231-041653, t=416, all of the place was taken for dark
                    turned &= ~widened(was != FLOOR, 2)
                if self.orange:  # his steps are ground there whatever is drawn, as on the flowers of 神树, 20261231-152207, t=203: that was teal at every look, so all of the floor was taken for dark, and half of its ground was gone
                    turned &= ~widened(self._steps(p, joined=True), 3)
                self.lights = FADE ** (went / 2) * self.lights + int((turned & _wide).sum())
                self.shines = FADE ** (went / 2) * self.shines + (int((turned & ~_wide).sum()) if went <= GLOW else 0)
                if self.shines > SHINES and self.lights <= LIGHTS:
                    self.lit = min(ABOARD, int(np.percentile(_far[turned & ~_wide], 90)) - EDGE) if (turned & ~_wide).any() else ABOARD
            if fresh or self.lights > LIGHTS or self.shines > SHINES:
                self.dark, self.dim, self.lights, self.shines = True, not fresh, 0.0, 0.0  # counted anew once it is lit
                self._forget_dark([*self.trail, p], self.under)
        if self.dark and not like:
            self._measure(view, here, p)
        b, e, codes = r + SIZE[0], c + SIZE[1], self.codes
        farther = codes[b : b + SIZE[0], c:e], codes[max(0, r - SIZE[0]) : r, c:e], codes[r:b, e : e + SIZE[1]], codes[r:b, max(0, c - SIZE[1]) : c]
        off = np.zeros(view.shape, bool) if self.dark or self.walkway else beyond(view, farther) & (view != UNSEEN)
        view = np.where(off, UNSEEN, self.known(view, self.dark))
        off &= here == FLOOR
        doubts[off] += 1
        gone = off & (doubts >= SURE)
        here[gone], doubts[gone] = UNSEEN, 0
        seen = view != UNSEEN
        other = seen & (here != view)
        new = (here == UNSEEN) | widened(other & (here != UNSEEN) & ~_slid(here, view), SLID + 1)
        if self.olive or self.thin or self.banded or self.orange:  # a line across a way is in view before the way behind it is lit, and again while the arrow hides that; so narrow a way has walls near all of it
            new |= (here == WALL) & _whole(view == FLOOR)
            new &= ~((here == FLOOR) & (view == WALL) & widened(self._steps(p), 2))
            new &= ~((here == FLOOR) & (view == SOLID) & widened(self._steps(p, joined=True), 2))  # slabs 1 px wide are read as ground only while there is hardly anything but teal in view, see `across_teal`: they were wiped out behind him
        looks = SURE
        if self.thin:
            thin = lambda m, n: (m == FLOOR) & ~widened(~widened(m != FLOOR, n), n)  # noqa: E731  # less than 2 n + 1 px wide
            line = thin(view, 2) & (here == SOLID)
            new |= line
            if self.told is not None and not self.dark:
                # The line of such a way is read as teal while he is beside it, and also where it does not hang together with the part he stands on, see `_thin_line`: that says nothing
                # against what is kept of it. On the way back to the hole of 蜀山, 20261231-041653, t=398, 60 px of it were read, and the slabs farther off, on which he had not walked yet,
                # were wiped out: 453 px down to 241. They have no walls beside them, as the rims of other ground have, and are up to 6 px wide where they were drawn twice, some px off
                new &= ~(thin(here, 3) & (view == SOLID) & ~self.told & ~widened(here == WALL, 2))
            looks = np.where(line, LINE_SURE, SURE)
        other &= new
        doubts[seen & ~other] = 0
        doubts[other] += 1
        new = other & ((here == UNSEEN) | (doubts >= looks))
        here[new], doubts[new] = view[new], 0

    def _forget_dark(self, steps: list[Pos], other: Area | None = None) -> None:
        """It is dark here, so ground far from his steps may be no ground at all, unless the other level shows that something is lit there."""
        lit = np.zeros(self.codes.shape, bool)
        for q in steps:
            self._room(q)
            if lit.shape != self.codes.shape:
                return self._forget_dark(steps, other)
            y, x = self._corner(q)
            lit[y : y + SIZE[0], x : x + SIZE[1]] |= _far <= self.lit
        if other and other.codes.any():
            here, there = other._beside(self, (0, 0)) if self.codes.any() else (None, None)
            if here is not None:
                there[(there == FLOOR) & (here <= FLOOR) & ~self._cut(lit)] = UNSEEN
        else:
            self.codes[(self.codes == FLOOR) & ~lit] = UNSEEN

    def _cut(self, whole: np.ndarray) -> np.ndarray:
        """The part of such a mask where anything is drawn, as in `_beside`."""
        ys, xs = np.nonzero(self.codes)
        return whole[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    def fit(self, view: np.ndarray, guess: Pos, reach: int, dark: bool, flat: np.ndarray | None = None, ways: bool = False, paced: bool = False) -> tuple[Pos, float, int]:
        """Where within `reach` px of `guess` the view lies best: (position, how well, on how many pixels). In a long straight passage
        many places are as good: then the one nearest to the guess. `flat`: the view as it was read before, which is as good.
        `ways`: what is olive is ground in this view, see `raised`. `paced`: the guess is where his pace has taken him. Then it does not count that there is
        less to compare farther on: what has just lit up ahead of him is always new, and for that he was held back by some px/s all along a dark corridor."""
        self._room(guess, reach)
        r, c = self._corner(guess)
        # Where it is dark the game keeps showing what has been lit, and we have seen all of it: if there is something new behind him,
        # this is not the place. In a passage that looks the same everywhere nothing else says how far he has come.
        old = (view > FLOOR) & _behind if dark and self.lit <= MOST else None
        gone = _whole(_clear & (view == UNSEEN)) if self.grows and self.first else None  # nor if there is nothing now where something was lit
        view, flat = self.known(view, dark), None if flat is None else self.known(flat, dark)

        whole = max(1, int((view > FLOOR).sum()))  # a view that hardly touches what is known fits nearly everywhere

        def at(d: Pos, step: int) -> tuple[float, float, int]:
            part = self.codes[r + d[1] : r + d[1] + SIZE[0], c + d[0] : c + d[0] + SIZE[1]]
            seen = view if flat is None else np.where(part == flat, flat, view)
            q, n = _agree(part[::step, ::step], seen[::step, ::step])
            if old is not None and n:
                q *= n / (n + int((old & (part == UNSEEN))[::step, ::step].sum()))
            n *= step * step
            less = 0.2 * max(0.0, (HALF if paced else 1) - n / whole)
            if gone is not None and n:
                less += 0.3 * (1 - n / (n + step * step * int((gone & (part != UNSEEN))[::step, ::step].sum())))
            return (q - 0.0015 * math.hypot(*d) - less if n >= REACH else -1.0), q, n

        if ways or flat is not None:  # nearly all is teal there, and that fits anywhere: only the end of a way, or one beside it, says how far he has come
            along, leap = self._along(view, flat, r, c, reach), 1 if reach <= 12 else 2

            def best(places: list[Pos]) -> tuple[float, float, int, Pos]:
                close = sorted(zip(along(places).tolist(), places), key=lambda x: 0.0015 * math.hypot(*x[1]) - x[0])[:ALONG]
                return max(((s + same, q, n, d) for same, d in close for s, q, n in (at(d, 1),)), key=lambda x: x[0])

            q, n, d = best([(x, y) for x in range(-reach, reach + 1, leap) for y in range(-reach, reach + 1, leap)])[1:]
            if leap > 1:
                q, n, d = best([(x, y) for x in range(d[0] - 1, d[0] + 2) for y in range(d[1] - 1, d[1] + 2) if max(abs(x), abs(y)) <= reach])[1:]
            return (guess[0] + d[0], guess[1] + d[1]), q, n
        leap = 1 if reach <= 4 else 2 if reach <= 12 else 4  # walls are some 6 px thick
        tried = {(x, y) for x in range(-reach, reach + 1, leap) for y in range(-reach, reach + 1, leap)}
        for by, step, keep in ((leap - 1, 3, 4), (1, 1, 1)):  # ever closer around the best ones
            best = sorted(tried, key=lambda d: -at(d, 3)[0])[:keep] if by or step == 3 else tried
            tried = {(x + i, y + j) for x, y in best for i in range(-by, by + 1) for j in range(-by, by + 1) if max(abs(x + i), abs(y + j)) <= reach}
        done = {d: at(d, 1) for d in tried}
        d = max(done, key=lambda k: done[k][0])
        if paced and (there := at((0, 0), 1))[0] > 0 and (1 - there[1]) * there[2] - (1 - done[d][1]) * done[d][2] < AGAINST:
            d = 0, 0
            done[d] = there
        return (guess[0] + d[0], guess[1] + d[1]), done[d][1], done[d][2]

    def _along(self, view: np.ndarray, flat: np.ndarray | None, r: int, c: int, reach: int) -> Callable[[list[Pos]], np.ndarray]:
        """How much of the walls alone is the same, to the px, if the view lies so far from (r, c): for many places at once. See `fit`. All that is counted
        is how many px of the one lie on px of the other, and that for all places at the same time: one by one it took 120 ms at each look in 古藤林."""
        ground = self.codes[r - reach : r + SIZE[0] + reach, c - reach : c + SIZE[1] + reach]
        size = _round(ground.shape[0]), _round(ground.shape[1])
        wall = view == WALL
        teal = np.zeros_like(wall) if flat is None else wall & (flat == SOLID)  # as it was kept before
        spectrum = lambda x: np.fft.rfft2(x.astype(np.float32), size)  # noqa: E731
        count = lambda x: np.rint(np.fft.irfft2(x, size)[: 2 * reach + 1, : 2 * reach + 1]).astype(float)  # noqa: E731
        lines, walls = spectrum(ground == WALL), np.conj(spectrum(wall))
        known = spectrum(ground != UNSEEN) * walls + lines * np.conj(spectrum(view != UNSEEN))
        if teal.any():
            known -= spectrum(ground == SOLID) * np.conj(spectrum(teal))
        same = 2 * count(lines * walls) / np.maximum(count(known), 1)

        def share(places: list[Pos]) -> np.ndarray:
            dx, dy = np.array(places).T
            return same[dy + reach, dx + reach]

        return share

    def walls(self, view: np.ndarray, p: Pos, dark: bool, flat: np.ndarray | None = None) -> float:
        """How much of the walls alone is the same, give or take 2 px, if the view is the one from p. `flat`: see `fit`."""
        here = self.view(p)
        return _lines(here, self.known(view if flat is None else np.where(here == flat, flat, view), dark))

    def scant(self, view: np.ndarray, p: Pos, dark: bool) -> bool:
        """Are there too few walls, here and in the view from p, to tell by them?"""
        here, view = self.view(p), self.known(view, dark)
        both = (here != UNSEEN) & (view != UNSEEN)
        return int(((here == WALL) & both).sum() + ((view == WALL) & both).sum()) < SCANT

    def knows(self, view: np.ndarray, p: Pos, other: Area | None = None) -> bool:
        """Is there enough on this map around p to say that the view is from there? A scrap of water or rock lies alike in many places. Of a
        place that was dark, or not all lit, it knows little once all is, but there he comes back to where he was. `other`: see `lies_known`."""
        covers = self.covers(view, p)
        if self.dark or self.grows:
            return self.lies_known(p, other) and (covers >= COVERED or covers * (view > FLOOR).sum() >= GLIMPSE)
        return covers >= COVERED

    def lies_known(self, p: Pos, other: Area | None = None) -> bool:
        """May he be taken to be at p, as far as that depends on where he has been? See `knows`. `other`: the other level of the same place, with the same positions."""
        return not (self.dark or self.grows) or any(math.dist(p, q) <= BEEN for q in (*self.trail, *(other.trail if other else ())))

    def covers(self, view: np.ndarray, p: Pos) -> float:
        """The share of the walls and solid ground in view of which this map knows something if the view is the one from p."""
        return float((self.view(p) != UNSEEN)[view > FLOOR].mean())

    def covers_walls(self, view: np.ndarray, p: Pos) -> float:
        """The same for the walls alone. All of them if there are none."""
        walls = view == WALL
        return float((self.view(p) != UNSEEN)[walls].mean()) if walls.any() else 1.0

    def find(self, view: np.ndarray) -> tuple[Pos, float, float] | None:
        """Where on the whole map the view lies best: (position, how well, how well the next best place fits). On a grid of 2 px: how much of
        the walls and solid ground agrees, times how much of the walls does, give or take a cell. Solid ground alone looks alike everywhere."""
        ys, xs = np.nonzero(self.codes)
        t, l = (max(0, int(n) - size) // 2 * 2 for n, size in zip((ys.min(), xs.min()), SIZE))  # he may stand at the rim of what is known
        a = _coarse(self.codes[t : ys.max() + SIZE[0], l : xs.max() + SIZE[1]])
        (h, w), (m, n) = a.shape, (size // 2 for size in SIZE)
        if h < m or w < n:
            return None
        size = _round(h), _round(w)  # no more is needed: what comes in again from the other side only spoils places that are not looked at
        spectrum = lambda x: np.fft.rfft2(x.astype(np.float32), size)  # noqa: E731
        together = lambda x: np.fft.irfft2(x, size)[: h - m + 1, : w - n + 1]  # noqa: E731
        spectra = lambda x: [spectrum(k) for k in (x != UNSEEN, x > FLOOR, x == WALL, x == SOLID, widened(x == WALL, 1))]  # noqa: E731
        hits, (known, marked, wall, solid, wide) = [], spectra(a)
        for dark in (False, True):
            lit = self.known(view, dark)
            b = _coarse(lit)
            seen, there, walls, solids, wides = map(np.conj, spectra(b))
            either = together(known * there + marked * (seen - there))  # summed up first: to turn them back is what takes the time
            lines = together(wall * seen + known * walls)
            enough = (together(known * seen) > 0.35 * min((a != UNSEEN).sum(), (b != UNSEEN).sum())) & (either > ENOUGH / 4) & (lines > 40)
            if not enough.any():
                continue
            same = together(wall * walls + solid * solids) / np.maximum(either, 1)
            q = np.where(enough, same * np.minimum(1, together(wide * walls + wall * wides) / np.maximum(lines, 1)), 0.0)
            r, c = (int(v) for v in np.unravel_index(q.argmax(), q.shape))
            best = float(q[r, c])
            q[max(0, r - 5) : r + 6, max(0, c - 5) : c + 6] = 0
            p, _, _ = self.fit(lit, (2 * c + l + HERO[1] - self.origin[0], 2 * r + t + HERO[0] - self.origin[1]), 3, dark)
            hits.append((p, best, float(q.max())))
        return max(hits, key=lambda hit: round(hit[1], 3), default=None)  # as good either way: then as lit, where the next best place was farther behind in all of 38 views. It was left to the last digit

    def outward(self, p: Pos) -> float:
        """Which way it goes out at an exit, in degrees from north to the east: away from where he walked near it."""
        near = [q for q in self.trail if 3 < math.dist(p, q) < 60] or [(0, 0)]
        x, y = np.mean(near, 0)
        return math.degrees(math.atan2(p[0] - x, y - p[1])) % 360

    def by_choice(self, p: Pos) -> bool:
        """Did a box with choices come up when he went through this exit the last time, or came in by it?"""
        return any(math.dist(p, q) <= SAME_EXIT for q in self.chosen)

    def _beside(self, other: Area, by: Pos) -> tuple[np.ndarray, np.ndarray]:
        """The part of this map that `other` covers if it is moved by `by` px, and what is on `other` there."""
        ys, xs = np.nonzero(other.codes)
        t, l, b, e = (int(v) for v in (ys.min(), xs.min(), ys.max() + 1, xs.max() + 1))
        x, y = l - other.origin[0] + by[0], t - other.origin[1] + by[1]
        self._room((x, y))
        self._room((x + e - l, y + b - t))
        r, c = y + self.origin[1], x + self.origin[0]
        return self.codes[r : r + b - t, c : c + e - l], other.codes[t:b, l:e]

    def read_as(self, other: Area) -> Area:
        """This map as it is if nothing orange is a wall there, when that is known of the other one and both may be of the same place: it takes some steps to find out, see AMONG."""
        if self.orange or not other.orange or self.olive or self.banded or self.over or self.under:
            return self
        there = copy(self)
        there.codes, there.orange = plain(self.codes, True), True
        return there

    def alike(self, other: Area, by: Pos) -> float:
        """How well both maps agree where both know something: share of all that is marked, times the same for the walls give or take 2 px."""
        a, b = self._beside(other, by)
        return _agree(a, b)[0] * _lines(a, b)

    def shares(self, other: Area, by: Pos) -> bool:
        """Do both maps know enough of the same ground to tell by it? Teal lies on teal nearly anywhere: a ledge of 九顶山 agreed by 0.99 on
        6500 px with the passage behind the beach of 蓬莱, but had 58 px of walls there, on a quarter of it."""
        a, b = self._beside(other, by)
        both = (a != UNSEEN) & (b != UNSEEN)
        walls = min(int(((m == WALL) & both).sum()) for m in (a, b))
        return _agree(a, b)[1] >= MUCH and walls >= WALLED and ((b > FLOOR) & both).sum() >= SCRAP * min((other.codes > FLOOR).sum(), (self.codes > FLOOR).sum())

    def drawn_alike(self, other: Area, by: Pos) -> bool:
        """Do both maps show the same walls all over, though one of them may lie some px off here and there? See DRAWN."""
        return self.shares(other, by) and _lines(*self._beside(other, by)) >= DRAWN

    def has_ground(self, p: Pos, around: int = OVER) -> bool:
        """Is there any ground as near as that to p? Where nothing is known there may be."""
        y, x = p[1] + self.origin[1], p[0] + self.origin[0]
        part = self.codes[max(0, y - around) : y + around + 1, max(0, x - around) : x + around + 1]
        return not part.size or bool((part <= FLOOR).any())

    def walked_on(self, trail: list[Pos]) -> int:
        """At how many of these places is ground drawn?"""
        return sum(bool((self.view(p)[HERO[0] - 1 : HERO[0] + 2, HERO[1] - 1 : HERO[1] + 2] == FLOOR).any()) for p in trail)

    def lined(self, p: Pos) -> bool:
        """Are there walls right beside p, as in any passage?"""
        near = self.view(p)[HERO[0] - ASIDE : HERO[0] + ASIDE + 1, HERO[1] - ASIDE : HERO[1] + ASIDE + 1]
        return int((near == WALL).sum()) >= LINING

    def floor(self, p: Pos, around: int) -> bool:
        """Has ground been seen as near as that to p?"""
        y, x = p[1] + self.origin[1], p[0] + self.origin[0]
        return bool((self.codes[max(0, y - around) : y + around + 1, max(0, x - around) : x + around + 1] == FLOOR).any())

    def is_solid(self, p: Pos) -> bool:
        return bool(self.codes[p[1] + self.origin[1], p[0] + self.origin[0]] == SOLID)

    def is_rock(self, p: Pos) -> bool:
        """Is there neither ground around p nor a wall? The two walls of a narrow passage may be drawn without any ground between them, for up to 25 px
        in 古藤林, 20261230-162859, t=287, while he goes along beside them."""
        y, x = p[1] + self.origin[1], p[0] + self.origin[0]
        return not self.has_ground(p) and not (self.codes[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] == WALL).any()

    def passage(self, steps: list[Pos], upper: Area) -> int:
        """Has he come DEEP px along a passage of this level that lies below ground of the `upper` one, walls and all? Then the first of these steps on which he was in it, or 0."""
        gone, i = 0.0, len(steps) - 1
        while i > 0 and self._walled(steps[i], steps[max(0, i - 3)], steps[min(len(steps) - 1, i + 3)], upper):
            if math.dist(steps[i], steps[-1]) >= DEEP:
                gone = i
            i -= 1
        return i + 1 if gone else 0

    def _walled(self, p: Pos, a: Pos, b: Pos, upper: Area) -> bool:
        """Is p on ground here, with a wall on both sides of the way from a to b, and is there ground above one of them at least? Not above both
        where the passage lies along the edge of what is above: 20261230-162859, t=497. Where it is drawn as narrow as 1 px he walks up to 4 px
        beside that, on its wall: t=290."""
        far = math.dist(a, b)
        if not far:
            return False
        dx, dy = (b[1] - a[1]) / far, (a[0] - b[0]) / far
        aside, above = ASIDE, False
        if not self.has_ground(p, 1):
            beside = [(round(p[0] + i * dx), round(p[1] + i * dy)) for j in range(2, OVER + 1) for i in (j, -j)]
            p, aside = next((q for q in beside if self.has_ground(q, 0)), None), NARROW
            if p is None:
                return False
        for side in (1, -1):
            for i in range(1, aside + 1):
                q = round(p[0] + side * i * dx), round(p[1] + side * i * dy)
                at, over = (int(m.codes[q[1] + m.origin[1], q[0] + m.origin[0]]) for m in (self, upper))
                if at > FLOOR:
                    break
            if at != WALL:
                return False
            above |= over == FLOOR
        return above

    def lit_before(self) -> np.ndarray:
        """The walls and solid ground that are drawn here though he has never been near enough on this map for light to reach them: he was there
        before, but on another map of ours, and has been sent to and fro within one place of the game."""
        near = np.zeros(self.codes.shape, bool)
        for x, y in self.trail:
            near[y + self.origin[1], x + self.origin[0]] = True
        return np.where(widened(near, max(self.lit, GLOW) + NEAR + 2) | (self.codes <= FLOOR), UNSEEN, self.codes)

    def absorb(self, other: Area, by: Pos) -> None:
        """`other` has turned out to be a part of this map, `by` px from where it thought it was."""
        if other.codes.any():  # nothing may have been drawn of a level where he has never been
            part, new = self._beside(other, by)
            part[new != UNSEEN] = new[new != UNSEEN]
        there = lambda p: (p[0] + by[0], p[1] + by[1])  # noqa: E731
        self.trail += map(there, other.trail)
        self.unlit |= set(map(there, other.unlit))
        self.doors += [q for q in map(there, other.doors) if all(math.dist(q, d) > 6 for d in self.doors)]
        self.marks |= {k: there(p) for k, p in other.marks.items()}
        self.exits |= {there(p): to for p, to in other.exits.items() if to[0] != self.id}
        self.chosen |= set(map(there, other.chosen))
        self.closed |= set(map(there, other.closed))
        self.banded |= other.banded
        self.paved |= other.paved
        self.orange |= other.orange
        self.olive |= other.olive
        self.thin |= other.thin
        for x in other.links:
            self._link(Link(there(x.start), there(x.end), x.how, via=tuple(map(there, x.via)), seen=x.seen))
        self.name = self.name or other.name

    def outline(self, view: np.ndarray, guess: Pos, reach: int) -> tuple[Pos, int]:
        """Where more is drawn as he goes on: the place within `reach` px of `guess` at which the least speaks against the view, and how many
        px do. What has been drawn stays, so nothing may be missing of what this map has, and anything new lies in the square around him.
        On open ground there may be nothing else to go by. Where a straight strip looks the same all along, the guess decides."""
        self._room(guess, reach + 4)  # around the best ones it is looked for a bit farther off
        r, c = self._corner(guess)
        view = np.where(_clear, view, UNSEEN)
        # `lit` is what lights up there at the least. In 神魔之井 that was taken for 38 px, as at the edges of the blocks less does, and all that came into view 78 px from him spoke against the right place, 20261231-125946, t=2207.
        self.rims = [*self.rims[-99:], light(view)]
        lit = max(self.lit, int(np.percentile(self.rims, 80)))
        drawn, far = view != UNSEEN, _far > lit + 6

        def against(d: Pos, step: int) -> float:
            part = self.codes[r + d[1] : r + d[1] + SIZE[0], c + d[0] : c + d[0] + SIZE[1]][::step, ::step]
            seen, there = part != UNSEEN, drawn[::step, ::step]
            wrong = seen & ~there & _clear[::step, ::step] | there & ~seen & far[::step, ::step] | seen & there & ((part == SOLID) != (view[::step, ::step] == SOLID))
            return float(wrong.sum()) * step * step

        cost = lambda d, step: against(d, step) + 3 * math.hypot(*d)  # noqa: E731
        leap = 1 if reach <= 2 else 2 if reach <= 8 else 4
        best = sorted(((x, y) for x in range(-reach, reach + 1, leap) for y in range(-reach, reach + 1, leap)), key=lambda d: cost(d, 3))[:3]
        near = {(x + i, y + j) for x, y in best for i in range(1 - leap, leap) for j in range(1 - leap, leap)} | {(0, 0)}
        x, y = min(near, key=lambda d: cost(d, 1))
        return (guess[0] + x, guess[1] + y), int(against((x, y), 1))

    # --- ways --------------------------------------------------------------------------------------------------------------
    def _with(self, over: Link | None) -> np.ndarray:
        """The map with his steps on the way over a link as ground, 3 px wide. Only for that way: below the bridge of 大渡口 a ditch runs across,
        and with his steps on it as ground for good he could climb from there onto the bridge."""
        if not over or not over.via:
            return self.codes
        out = self.codes.copy()
        self.tread(out, over.via)
        return out

    def tread(self, codes: np.ndarray, steps: tuple[Pos, ...]) -> None:
        """Make his steps ground on this copy of the map, 3 px wide."""
        for p, q in zip(steps, steps[1:]):
            n = max(abs(q[0] - p[0]), abs(q[1] - p[1]), 1)
            for i in range(n + 1):
                x, y = (round(a + (b - a) * i / n) + o for a, b, o in zip(p, q, self.origin))
                codes[y - 1 : y + 2, x - 1 : x + 2] = FLOOR

    def ground(self, shut: list[Pos] = (), over: Link | None = None, bars: list[Pos] = ()) -> np.ndarray:
        """Which cells of STEP px can be walked, for ways: at least half ground, so that a slit between two walls counts, and `_tips`. `shut`: places that have just refused us.
        `over`: see `_with`. `bars`: single places on a wall that is not on the map, see `bar`."""
        h, w = (n // STEP * STEP for n in self.codes.shape)
        cells = self._with(over)[:h, :w].reshape(h // STEP, STEP, w // STEP, STEP)
        free = ((cells == FLOOR).sum((1, 3)) >= STEP * STEP / 2) | self._tips(over)
        hidden = self._hidden() & (cells == UNSEEN).any((1, 3)) & ~(cells > FLOOR).any((1, 3))
        free |= hidden & ~self._void(hidden)
        for p in (*shut, *self.blocked):
            r, c = self.cell(p)
            free[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2] = False
        for p in bars:
            free[self.cell(p)] = False
        return free

    @staticmethod
    def bar(p: Pos, q: Pos) -> list[Pos]:
        """A piece of wall right before him at p, across the way to q, see BAR: every half px of it, so that no way slips through between two cells."""
        ahead, wide = BAR
        a = math.atan2(q[1] - p[1], q[0] - p[0])
        return list({(round(p[0] + ahead * math.cos(a) - n / 2 * math.sin(a)), round(p[1] + ahead * math.sin(a) + n / 2 * math.cos(a))) for n in range(-2 * wide, 2 * wide + 1)})

    def _tips(self, over: Link | None = None) -> np.ndarray:
        """The cells with less than half ground that belong to ground 2 px wide, or in which two such pieces touch. Without them it depends on
        how the cells happen to lie whether a slanting way hangs together: at one bend of the pier of 渝州北部 its rows have 1 px in
        common, and with the map 1 px farther to the side that px was alone in its cell and the way ended there. With any single px as
        ground, he was taken to stand on mere scraps of it in 璧山."""
        h, w = (n // STEP * STEP for n in self.codes.shape)
        codes = self._with(over)[:h, :w]
        ground = codes == FLOOR
        whole = ground[:-1, :-1] & ground[1:, :-1] & ground[:-1, 1:] & ground[1:, 1:]  # 2 x 2 px, by the upper left one
        wide = np.zeros((h + 2, w + 2), bool)  # with a rim of 1 px
        for part in (wide[1:-2, 1:-2], wide[2:-1, 1:-2], wide[1:-2, 2:-1], wide[2:-1, 2:-1]):
            part |= whole
        touch = ground & (wide[:-2, 1:-1] | wide[2:, 1:-1]) & (wide[1:-1, :-2] | wide[1:-1, 2:])
        ground, wide, wall = (m.reshape(h // STEP, STEP, w // STEP, STEP) for m in (ground, wide[1:-1, 1:-1] | touch, codes > FLOOR))
        return wide.any((1, 3)) & (ground.sum((1, 3)) < STEP * STEP / 2) & wall.any((1, 3))  # beside the arrow the rest is only hidden

    def _joints(self, over: Link | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Which cells hang together with the next one to the right, and with the next one below: ground has to touch ground there. Two
        cells that are half ground each may well have a thin wall between them, the edge of a level for example."""
        h, w = (n // STEP * STEP for n in self.codes.shape)
        codes = self._with(over)[:h, :w]
        cells = codes.reshape(h // STEP, STEP, w // STEP, STEP)
        under = self._hidden() & ~(cells > FLOOR).any((1, 3))  # the arrow
        ground = (codes == FLOOR) | (np.repeat(np.repeat(under, STEP, 0), STEP, 1) & (codes == UNSEEN))
        right, below = np.zeros((h // STEP, w // STEP), bool), np.zeros((h // STEP, w // STEP), bool)
        right[:, :-1] = (ground[:, STEP - 1 : -1 : STEP] & ground[:, STEP::STEP]).reshape(h // STEP, STEP, -1).any(1)
        below[:-1] = (ground[STEP - 1 : -1 : STEP] & ground[STEP::STEP]).reshape(h // STEP - 1, w // STEP, STEP).any(2)
        return right, below

    def _hidden(self) -> np.ndarray:
        """The cells that may never have been seen because the arrow lay on them: taken for ground until he has left them."""
        out = np.zeros(tuple(n // STEP for n in self.codes.shape), bool)
        if self.trail:
            c, r = ((np.array(self.trail) + self.origin) // STEP).T
            out[r, c] = True
        return widened(out, 10 // STEP)

    def _void(self, cells: np.ndarray) -> np.ndarray:
        """Which of these blank cells near his steps were in view from other steps, with no arrow on them, and are blank all the same? They lie
        past the edge of the game's own map, see `_past`. In 九龙坡 such a strip along the east edge joined both sides of a ditch: he pushed
        against the edge, and the place to jump was not looked for."""
        out = np.zeros_like(cells)
        r, c = np.nonzero(cells)
        if self.dark or not len(r):
            return out
        steps = np.array(self.trail) + self.origin
        told = np.array([p not in self.unlit for p in self.trail], bool)
        far = np.hypot(*(np.stack((c, r), 1)[:, None] * STEP + STEP // 2 - steps).transpose(2, 0, 1))
        seen = told & (far > ARROW) & (far <= (self.lit if self.grows else CLOSE))
        out[r, c] = seen.any(1) & (far.min(1) > STEP)  # where he has walked there is ground
        return out

    def _past(self) -> np.ndarray:
        """Where he was so near that he would have seen ground: what is blank there lies past the edge of the game's own map. In a dark
        place it may just not be lit, and where more is drawn as he goes on it is so only as far as that reaches. The gate of 神界, 20261231-135002,
        was taken for dark until 20261231-143619, t=80: from then on none of the 19 ways that he had not gone was shown any more."""
        out = np.zeros(self.codes.shape, bool)
        near = _clear & (_far <= self.lit) if self.grows or self.orange else _close
        for p in () if self.dark else [p for p in self.trail if p not in self.unlit]:
            r, c = self._corner(p)
            out[r : r + SIZE[0], c : c + SIZE[1]] |= near
        return out

    def cell(self, p: Pos) -> tuple[int, int]:
        return (p[1] + self.origin[1]) // STEP, (p[0] + self.origin[0]) // STEP

    def centre(self, cell: tuple[int, int]) -> Pos:
        return cell[1] * STEP + STEP // 2 - self.origin[0], cell[0] * STEP + STEP // 2 - self.origin[1]

    def _footing(self, cell: tuple[int, int], codes: np.ndarray) -> Pos:
        """Where he is to walk in this cell: its middle, or the ground next to that if it is drawn as a wall. A way led 6 px along the edge of a box
        at the foot of the stairs in 德阳, on ground that was only the other half of its cells."""
        x, y = self.centre(cell)
        if codes[y + self.origin[1], x + self.origin[0]] != WALL:
            return x, y
        r, c = np.nonzero(codes[cell[0] * STEP : (cell[0] + 1) * STEP, cell[1] * STEP : (cell[1] + 1) * STEP] == FLOOR)
        return min(((cell[1] * STEP + int(j) - self.origin[0], cell[0] * STEP + int(i) - self.origin[1]) for i, j in zip(r, c)), key=lambda p: math.dist(p, (x, y)), default=(x, y))

    def way(self, a: Pos, b: Pos, near: int = 14, shut: list[Pos] = (), over: Link | None = None, bars: list[Pos] = ()) -> tuple[list[Pos], bool]:
        """A way on seen ground from a to b, keeping off the walls where there is room: (places on it, does it end within `near` px
        of b). If it cannot get there, it leads to the reachable place that is nearest. `over`: it may lead over this link. `bars`: see `ground`."""
        free, (right, below), tips = self.ground(shut, over, bars), self._joints(over), self._tips(over)
        room = np.where(tips, TIP, _room_around(free & ~tips))
        joined = lambda c, n: (right[c[0], min(c[1], n[1])] if c[0] == n[0] else below[min(c[0], n[0]), c[1]])  # noqa: E731
        start, end = self._nearest(free, (right, below), self.cell(a), self._to_ground(a, over)), self.cell(b)
        if start is None:
            return [], False
        ahead = lambda c: math.hypot(c[0] - end[0], c[1] - end[1])  # noqa: E731
        heap, cost, came, closest = [(ahead(start), 0.0, start)], {start: 0.0}, {}, start
        while heap:
            _, g, c = heapq.heappop(heap)
            if g > cost[c]:
                continue
            if ahead(c) < ahead(closest) and not tips[c]:  # they only join, he cannot stand there
                closest = c
            if c == end:
                break
            for dr, dc in _AROUND:
                n = c[0] + dr, c[1] + dc
                if not (0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1]) or not free[n]:
                    continue
                if dr and dc:  # not across a corner
                    one, two = (c[0] + dr, c[1]), (c[0], c[1] + dc)
                    if not (free[one] and free[two] and joined(c, one) and joined(one, n) and joined(c, two) and joined(two, n)):
                        continue
                elif not joined(c, n):
                    continue
                new = g + math.hypot(dr, dc) * (1 + 2.0 / room[n])
                if new < cost.get(n, math.inf):
                    cost[n], came[n] = new, c
                    heapq.heappush(heap, (new + ahead(n), new, n))
        line = [closest]
        while line[-1] in came:
            line.append(came[line[-1]])
        there, codes = self.centre(closest), self._with(over)
        narrow = (room <= NARROW) & ~widened(room > NARROW, OPENS_UP)
        return self._trodden([(self._footing(c, codes), narrow[c]) for c in reversed(line)], over), math.dist(there, b) <= near

    def _trodden(self, line: list[tuple[Pos, bool]], over: Link | None = None) -> list[Pos]:
        """The way, but where it is narrow in the middle of the steps he has taken there. Which pieces of ground hang together is told by the
        map alone. Steps in the water are from when a map had slid."""
        steps = np.array([p for p in set(self.trail) if self.codes[p[1] + self.origin[1], p[0] + self.origin[0]] != SOLID]).reshape(-1, 2)
        out = []
        for p, narrow in line:
            near = steps[np.hypot(*(steps - p).T) <= PACES] if narrow else steps[:0]
            out.append(near.mean(0) if len(near) > 1 else np.array(p, float))
        whole = lambda v: tuple(int(n) for n in np.rint(v))  # noqa: E731

        def even(i: int) -> Pos:
            """In the middle of the three, but not where that cuts the corner of a wall: round the end of a rail in 德阳 it went through it."""
            before, at, after = (whole(p) for p in out[i - 1 : i + 2])
            mid = whole(np.mean(out[i - 1 : i + 2], 0))
            return mid if over or self.crossed(before, mid) + self.crossed(mid, after) <= self.crossed(before, at) + self.crossed(at, after) else at

        return [even(i) if 0 < i < len(out) - 1 else p for i, (p, _) in enumerate(line)]

    def held_up(self, line: list[Pos]) -> list[Pos]:
        """The places on this way where he once went to and fro instead of getting on, see TO_AND_FRO."""
        steps, (off, most, enough) = np.array(self.trail).reshape(-1, 2), TO_AND_FRO

        def lingered(i: int) -> bool:
            for by in (-1, 1):
                j, gone = i, 0.0
                while math.dist(self.trail[i], self.trail[j]) < off:
                    if not 0 <= j + by < len(steps) or (d := math.dist(self.trail[j], self.trail[j + by])) > NEAR:  # he was elsewhere in between
                        break
                    j, gone = j + by, gone + d
                    if gone >= most:
                        return True
            return False

        near = [np.flatnonzero(np.hypot(*(steps - q).T) <= PACES) for q in line]
        to_and_fro = {i: lingered(i) for i in {int(i) for some in near if len(some) >= enough for i in some}}
        return [q for q, some in zip(line, near) if sum(to_and_fro.get(int(i), False) for i in some) >= enough]

    def steps_past(self, p: Pos, line: list[Pos]) -> list[Pos]:
        """What holds him at p is not on the map, but has he ever gone past it? His own steps from beside p to where this way goes on beyond, taken in one go, in whichever
        direction: the shortest such stretch, [] if there is none. West of the square of 蜀山, 20261231-054847, t=63 and 1313, the ground ends at x = -130, and only for y = -14 to -10 do slabs
        lead on. He went over there on all of 8 walks, but the map has ground down to y = -6, and `_trodden` took the mean of those steps and the many he had taken while he was held up."""
        steps, on = np.array(self.trail).reshape(-1, 2), [q for q in line[:PASSED[1]] if PASSED[0] <= math.dist(p, q) <= PASSED[1]]
        if not on or not len(steps):
            return []
        off = np.hypot(*(steps - p).T)
        beside, there = (off <= PACES + 3) & ((steps - p) @ (np.mean(on, 0) - p) <= 0),(off >= PASSED[0]) & (np.min([np.hypot(*(steps - q).T) for q in on], 0) <= 3)
        ends = np.flatnonzero(beside | there)
        gone = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(steps, axis=0).T))])
        cuts = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(steps, axis=0).T) > NEAR)])  # he was elsewhere in between
        best, found = PASSED[2], []
        for i, j in zip(ends, ends[1:]):
            if beside[i] != beside[j] and cuts[i] == cuts[j] and gone[j] - gone[i] < best:
                best, found = gone[j] - gone[i], self.trail[i : j + 1] if beside[i] else self.trail[i : j + 1][::-1]
        return list(found)

    def been(self, over: Link | None = None) -> np.ndarray:
        """Where he has walked, give or take 1 px, whatever is drawn there."""
        out = np.zeros(self.codes.shape, bool)
        if self.trail:
            c, r = (np.array(self.trail) + self.origin).T
            out[r, c] = True
        return widened(out, 1) & (self.codes != SOLID) | (self._with(over) == FLOOR)

    def _to_ground(self, p: Pos, over: Link | None = None) -> Callable[[np.ndarray, np.ndarray], np.ndarray] | None:
        """How far it is from p to the ground in each of these cells, if p itself is drawn as a wall; None if it is not. The middle of a cell is up
        to 1 px off, and at the rail of the stairs in 德阳, 4 px wide and he 2 px in it, both sides were as near: the way began behind it."""
        x, y, codes = p[0] + self.origin[0], p[1] + self.origin[1], self._with(over)
        if codes[y, x] != WALL:
            return None

        def far(rs: np.ndarray, cs: np.ndarray) -> np.ndarray:
            at = [(rs * STEP + i, cs * STEP + j) for i in range(STEP) for j in range(STEP)]
            ground = np.min([np.where(codes[r, c] == FLOOR, np.hypot(r - y, c - x), np.inf) for r, c in at], 0)
            return np.where(np.isinf(ground), np.hypot(rs * STEP + STEP // 2 - y, cs * STEP + STEP // 2 - x), ground)  # what the arrow hides

        return far

    def foothold(self, steps: list[Pos]) -> Pos:
        """Where the way has to begin for him who has come by these steps: where he is, or if that is drawn as a wall, the ground beside it on the side he came from.
        The nearest ground may be the other side. On the outer line of the stairs behind 剑楼, 20270101-000328, t=444.7, 4 px wide and he 2 to 3 px in it, he was taken to be on
        them: he pushed against their side, the door itself was shut for that, and the way led to their other side. Here `been` does not count: the steps that took him into a wall
        open all of it. Not on olive ways, see `apart`."""
        p, on = steps[-1], None
        wall = lambda q: self.codes[q[1] + self.origin[1], q[0] + self.origin[0]] == WALL  # noqa: E731
        if self.olive or not wall(p):
            return p
        for q in steps:
            if not wall(q):
                on = q
            elif on:
                near = sorted(((q[0] + i, q[1] + j) for i in range(-INSIDE - 1, INSIDE + 2) for j in range(-INSIDE - 1, INSIDE + 2)), key=lambda g: math.dist(g, q))
                ground = [g for g in near if self.codes[g[1] + self.origin[1], g[0] + self.origin[0]] == FLOOR]
                on = next((g for g in ground if not self.crossed(on, g)), None) if math.dist(on, q) <= NEAR + 4 else None
        return on if on and self.crossed(on, ground[0]) >= THICKER else p

    def crossed(self, p: Pos, q: Pos) -> int:
        """How many px of wall lie on the straight line from p to q."""
        n = max(abs(q[0] - p[0]), abs(q[1] - p[1]), 1)
        x, y = (np.rint(np.linspace(a, b, n + 1)).astype(int) + o for a, b, o in zip(p, q, self.origin))
        return int((self.codes[y, x] == WALL).sum())

    def apart(self, p: Pos, q: Pos, been: np.ndarray, beside: int = 0) -> bool:
        """Does a wall lie on the straight line from p to q? `been`: see there; what he has walked on is none, whatever is drawn: the pier of 渝州北部
        lies 2 px beside its picture. He may be a bit inside a wall himself: then it counts from the ground next to it.
        `beside`: nor may one lie so many px to either side of that line, if he is right at a wall now and may be caught on its end.
        Not on olive ways: the lines at their bridges are none, he walks on over them."""
        x, y = p[0] + self.origin[0], p[1] + self.origin[1]
        if beside and not self.olive and (self.codes[y - 2 : y + 3, x - 2 : x + 3] == WALL).any():  # he is some 4 px wide
            d = math.dist(p, q) or 1
            x, y = round((q[1] - p[1]) / d), round((p[0] - q[0]) / d)
            return any(self.apart((p[0] + n * x, p[1] + n * y), (q[0] + n * x, q[1] + n * y), been) for n in range(-beside, beside + 1))
        walked = lambda at: been[at] if been.shape == self.codes.shape else self.codes[at] <= FLOOR  # noqa: E731  # else it has grown since
        ends = []
        for x, y in (p, q):
            x, y, by = x + self.origin[0], y + self.origin[1], INSIDE
            r, c = np.nonzero(walked(np.s_[y - by : y + by + 1, x - by : x + by + 1]))
            if not len(r):
                return False
            n = np.hypot(r - by, c - by).argmin()
            ends.append((x - by + int(c[n]), y - by + int(r[n])))
        (x, y), (x2, y2) = ends
        n = max(abs(x2 - x), abs(y2 - y), 1)
        on = np.rint(np.linspace(y, y2, n + 1)).astype(int), np.rint(np.linspace(x, x2, n + 1)).astype(int)
        return bool(((self.codes[on] == WALL) & ~walked(on)).any())

    @staticmethod
    def _nearest(free: np.ndarray, joints: tuple[np.ndarray, np.ndarray], c: tuple[int, int], far: Callable | None = None, most: int = 8) -> tuple[int, int] | None:
        """The free cell to start from: the nearest one that is more than a pocket. He may stand on something that is drawn as a wall, see
        `_to_ground` for `far`.
        Cells hang together only by their joints, as in `_flood`: behind a house in 渝州西南 he stood on two with others right beside
        them, but walls in between, and there was no way from there."""
        (right, below), t, l = joints, max(0, c[0] - most), max(0, c[1] - most)
        rs, cs = np.nonzero(free[t : c[0] + most + 1, l : c[1] + most + 1])
        order = (far(rs + t, cs + l) if far else np.hypot(rs + t - c[0], cs + l - c[1])).argsort()
        cells, seen = [(int(rs[i]) + t, int(cs[i]) + l) for i in order], set()
        for start in cells:
            if start in seen:
                continue
            group, todo = {start}, [start]
            while todo and len(group) < POCKET:
                r, k = todo.pop()
                for n, whole in (((r + 1, k), below[r, k]), ((r - 1, k), below[r - 1, k]), ((r, k + 1), right[r, k]), ((r, k - 1), right[r, k - 1])):
                    if whole and 0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1] and free[n] and n not in group:
                        group.add(n)
                        todo.append(n)
            if len(group) >= POCKET:
                return start
            seen |= group
        return cells[0] if cells else None

    def reachable(self, p: Pos) -> np.ndarray:
        """The cells that hang together with p on seen ground, or with where he can go back to from there, see `ashore`."""
        pieces, out = Pieces(self), np.zeros(tuple(n // STEP for n in self.codes.shape), bool)
        for q in (p, *(x.end for x in [self.ashore(p, pieces)] if x)):
            if (i := pieces.of(q)) is not None:
                out |= pieces.masks[i]
        return out

    def ashore(self, p: Pos, pieces: Pieces | None = None) -> Link | None:
        """The way back in his own steps to the ground he has come from, if he stands on hardly any and what is nearest lies behind a wall; None if there is no need.
        In the hall of 水幕, 20270101-044102, t=1336, he was on the end of a broken slab: its edges are drawn 5 px thick and run into one of 13 px before the bank, so a pocket of 4 x 13 px was
        left of it. The nearest ground was a strip beyond its outer edge, the way began there, and he pushed against that edge for 8 s. His steps led onto the slab through that wall.
        On 1000 maps of 79 other recordings it is so 13 times, 10 of them where whole ways are orange. Not there, nor on olive ways, see `apart`, nor where his steps lead to the
        ground that is nearest."""
        x, y, by = p[0] + self.origin[0], p[1] + self.origin[1], HEMMED
        if self.olive or self.orange or self.banded or not self.trail or not (self.codes[y - by : y + by + 1, x - by : x + by + 1] == WALL).any():
            return None
        pieces = pieces or Pieces(self)
        if pieces.under(p) is not None:
            return None
        cell = self._nearest(pieces.free, pieces.joints, self.cell(p))
        if cell is None or self.crossed(p, self.centre(cell)) < THICKER:
            return None
        steps = np.array([*self.trail, p])
        heap, cost, came = [(0.0, len(steps) - 1)], {len(steps) - 1: 0.0}, {}
        while heap:
            gone, i = heapq.heappop(heap)
            if gone > cost[i]:
                continue
            if (on := pieces.under(q := tuple(steps[i].tolist()))) is not None:
                line = [i]
                while line[-1] in came:
                    line.append(came[line[-1]])
                return None if on == pieces.of(p) else Link(p, q, "back", via=tuple(tuple(steps[k].tolist()) for k in reversed(line)))
            far = np.hypot(*(steps - steps[i]).T)
            beside = far <= INSIDE + 1
            beside[max(0, i - 1) : i + 2] |= far[max(0, i - 1) : i + 2] <= NEAR + 4  # one right after the other, as in `_stand`
            for k in np.flatnonzero(beside).tolist():
                if (new := gone + float(far[k])) < cost.get(k, math.inf):
                    cost[k], came[k] = new, i
                    heapq.heappush(heap, (new, k))
        return None

    # --- from one level to another ---------------------------------------------------------------------------------------------
    def learn(self, path: list[tuple[Pos, str]]) -> bool:
        """`path`: where he has just been, look by look, and what brought him there: "jump", "climb" (a click after which he climbed), "door",
        "click" (he only walked there) or "walk" (by the keys). Did he come from one piece of ground to another that does not hang together
        with it on the map? Then this can be done again."""
        if not any(self.codes[p[1] + self.origin[1], p[0] + self.origin[0]] > FLOOR for p, _ in path):
            return False
        pieces, on = Pieces(self), []
        for k, (p, _) in enumerate(path):
            if (i := pieces.under(p)) is not None:
                on.append((i, p, k))
        found = leapt = self._leaps(path, pieces)
        for n in range(1, len(on) - LANDED + 1):
            (i, p, k), (j, q, m) = on[n - 1], on[n]
            if i != j and all(x == j for x, _, _ in on[n : n + LANDED]):
                steps = path[k : m + 1]
                did = {how for _, how in steps[1:]}
                how = next(x for x in ("jump", "climb", "door", "click", "walk") if x in did)
                went = {x: sum(math.dist(s[0], t[0]) for s, t in zip(steps, steps[1:]) if t[1] == x) for x in ("click", "walk")}
                if how == "click":
                    how = "walk" if went["walk"] > went["click"] else "sent"
                how, climbed = ("click", True) if how == "climb" else (how, False)
                via = tuple(t[0] for s, t in zip([(None, ""), *steps], steps) if t[0] != s[0]) if how in ("walk", "sent") else ()
                if how == "jump" and leapt:  # known already, and this may be a place he only flew over
                    continue
                self._link(Link(p, q, how, via=via, seen=climbed))
                if how in ("walk", "sent"):
                    self._link(Link(q, p, how, via=via[::-1]))
                found = True
        return found

    def _leaps(self, path: list[tuple[Pos, str]], pieces: Pieces) -> bool:
        """The jumps among it, by where he stood before and where he came down, though that may be drawn as a wall or as solid ground: edges
        are. As no piece of ground lies under him there, 4 of 7 jumps in 九龙坡 were not noted down, and he could not go back that way."""
        found, k = False, 1
        while k < len(path):
            end = next((n for n in range(k, len(path)) if path[n][1] != "jump"), len(path))
            if end > k:
                p = path[k - 1][0]
                q = next((path[n][0] for n in range(end - 1, min(end + FLYING, len(path))) if path[n][0] == path[n - 1][0]), p)  # he has come down
                if math.dist(p, q) >= LEAPT and pieces.of(p) != pieces.of(q):
                    self._link(Link(p, q, "jump"))
                    found = True
            k = end + 1
        return found

    def _link(self, new: Link) -> None:
        """That he walked is what is left when nothing else is seen: it does not take the place of a pole that he climbed there. In 九龙坡 the
        second climb was 5 px on the map, and from then on he was pushed against the cliff. But if his steps go farther than any climb, or all
        the way from one end to the other of what nobody has seen him climb, he did walk, see `Link.seen`. Where the keys did not do, only the
        keys can show that they do.
        An old "click" beside that one goes with it if it joins the same two grounds and nobody has seen him climb it either. By the pond of
        璧山 two were kept, 12 and 22 px long, the ends on one bank 13 px apart: the long one kept the short one from being put right, and
        he would still have been stopped at it on the way back."""
        there = [x for x in self.links if x.how not in ("walk", "sent") and (x.near(new) or Link(x.end, x.start, x.how).near(new))]

        def walked(x: Link) -> bool:
            if x.how != "click" or not new.via or x.seen and new.how == "sent":
                return False
            same = any(max(math.dist(p, new.start), math.dist(q, new.end)) <= SAME_WAY for p, q in ((x.start, x.end), (x.end, x.start)))
            return math.dist(new.start, new.end) > CLIMB or same and not x.seen

        if new.how in ("walk", "sent") and (left := [x for x in there if not walked(x)]):
            if len(left) == len(there) or any(x.how != "click" or x.seen for x in left):
                return
            pieces = Pieces(self)
            grounds = lambda x: {pieces.of(x.start), pieces.of(x.end)}  # noqa: E731
            if any(grounds(x) != grounds(new) for x in left):
                return
            self.links = [x for x in self.links if x not in there]  # whichever way they go: the way back is learned next, and would find only the long one
        self.links =[x for x in self.links if not x.near(new)] + [new]

    def climbed(self, p: Pos) -> None:
        """He has just climbed here: what was taken for a walk before he was up, as the player had a look in between, was a part of it."""
        for x in self.links:
            if x.how == "sent" and min(math.dist(p, x.start), math.dist(p, x.end)) < SAME_LINK:
                x.how, x.via, x.seen = "click", (), True

    def route(self, a: Pos, b: Pos, pieces: Pieces | None = None) -> list[Link]:
        """The links to take from a to b, as few as possible: none if no link is needed, and none if none helps. Where he has only come
        the other way it may work as well, or not: it is steep. `pieces`: those of this map, if they are known already.
        From hardly any ground the first one may be the way back he has come, see `ashore`, but not if the ground that is nearest is where he wants to get to: he may be about to cross over."""
        if not self.links and not self.ashore(a, pieces):
            return []
        pieces = pieces or Pieces(self)
        end = pieces.of(b)
        on = self._on_link(a, pieces) or [x for x in [self.ashore(a, pieces)] if x and pieces.of(a) != end]
        start = -1 if on else pieces.of(a)
        back = [Link(x.end, x.start, x.how, False, x.via[::-1]) for x in self.links]
        ways = self.links + [x for x in back if not any(x.near(y) for y in (*self.links, *self.refused))]
        ends = [(pieces.of(x.start), pieces.of(x.end), x) for x in ways] + [(-1, pieces.of(x.end), x) for x in on]
        heap, seen, n = [(0, 0, start, [])], set(), 0
        while heap:
            cost, _, i, taken = heapq.heappop(heap)
            if i == end:
                return taken
            if i in seen:
                continue
            seen.add(i)
            for one, other, x in ends:
                if one == i and other not in seen:
                    n += 1
                    heapq.heappush(heap, (cost + (1 if x.sure else 4), n, other, [*taken, x]))
        return []

    def all_ends(self, p: Pos) -> list[Pos]:
        """`open_ends`, also of the levels that can be reached from p by links he has taken."""
        if not self.links:
            return self.open_ends(p)
        pieces, out, seen = Pieces(self), [], set()
        todo = [x.end for x in self._on_link(p, pieces)] or [p]
        while todo and None not in seen:
            q = todo.pop()
            if (i := pieces.of(q)) not in seen:
                seen.add(i)
                out += [e for e in self.open_ends(q) if e not in out]
                todo += [x.end for x in self.links if pieces.of(x.start) == i]
        return out

    def unblocked(self) -> Area:
        """The same map as if nothing had ever been in his way that is not on it."""
        return replace(self, blocked={})

    def barred_ends(self, p: Pos) -> list[Pos]:
        """What `all_ends` leaves out only because something that is not on the map was in the way there. It may be gone by now: a gate that has
        been opened, somebody who has walked on. In 九龙坡, 20261229-204254, t=2057, two were left out 3 s after he had been held up, and he
        was told that there were none."""
        if not self.blocked:
            return []
        ends = self.all_ends(p)
        return [e for e in self.unblocked().all_ends(p) if all(math.dist(e, q) > SAME_END for q in ends)]

    def _on_link(self, p: Pos, pieces: Pieces) -> list[Link]:
        """What is left of the ways over a link if he stands on one of them, on what is drawn as a wall, such as the end of a bridge. The ground
        that is nearest there may be the ditch below it."""
        if pieces.under(p) is not None:
            return []
        out = []
        for x in self.links:
            i = min(range(len(x.via)), key=lambda n: math.dist(x.via[n], p), default=None)
            if i is not None and math.dist(x.via[i], p) <= ON:
                out.append(Link(p, x.end, x.how, via=(p, *x.via[i:])))
        return out

    def open_ends(self, p: Pos, least: int = 2) -> list[Pos]:
        """Where ground that can be reached from p goes on into what was never in view, the middle of each stretch of at least so many px.
        A passage may show only as a slit between two walls at first: of one in the cave of 草海, 20270101-000328, t=1533, 5 px wide, 2 px could be read where
        the light ended, and with 3 asked for `explore` said that it ends there. On 2100 s of three walks in the dark 14 ends showed by 2 px only, and ground came
        up behind all of them. On 76 maps that were kept they are 4 more, to 336.
        Where the light ends the last px may not be read, as walls and ground mix there: at t=1435 in the same cave 1 px lay between the slit and the dark, and `explore` said
        that it ends there. So in the dark ground ends at it over such a px as well, if no other end is near.
        That gave 2 more ends on three walks in the dark, with ground behind both, and 7 more on the 46 dark maps that were kept, to 169."""
        dark = self.codes == UNSEEN
        dark = widened(~widened(~dark, 1), 1)  # without single px that could not be read
        dark &= ~self._past()
        dark[[0, -1]] = dark[:, [0, -1]] = True
        near = widened(self.reachable(p), 1)  # next to a wall there is no whole cell
        near &= ~self._hidden()

        def ends(rim: int) -> list[Pos]:
            r, c = np.nonzero((self.codes == FLOOR) & widened(dark, rim))
            ok = near[np.minimum(r // STEP, near.shape[0] - 1), np.minimum(c // STEP, near.shape[1] - 1)]
            out, left = [], set(zip(r[ok].tolist(), c[ok].tolist()))
            while left:
                group, todo = [], [left.pop()]
                while todo:
                    y, x = todo.pop()
                    group.append((y, x))
                    for n in [(y + i, x + j) for i in range(-3, 4) for j in range(-3, 4)]:
                        if n in left:
                            left.remove(n)
                            todo.append(n)
                if len(group) >= least:
                    middle = np.mean(group, 0)
                    y, x = min(group, key=lambda g: math.dist(g, middle))
                    out.append((x - self.origin[0], y - self.origin[1]))
            return out

        out = ends(1)
        return out + [q for q in ends(2) if all(math.dist(q, e) > SAME_END for e in out)] if self.dark else out


def merged(view: np.ndarray) -> Pos | None:
    """Where near him two walls may run into one, with what is between them not to be seen, by how far it lies to the east and south of him; None if nowhere, see MERGED."""
    deep = _room_around(view == WALL, 3) >= 3
    y, x = np.nonzero(deep)
    near = np.hypot(y - HERO[0], x - HERO[1]) < MERGED[0]
    if near.sum() < MERGED[1] or len(y) > MERGED[2] * (view == WALL).sum():
        return None
    return round(float(x[near].mean())) - HERO[1], round(float(y[near].mean())) - HERO[0]


def _flood(free: np.ndarray, joints: tuple[np.ndarray, np.ndarray], start: tuple[int, int]) -> np.ndarray:
    """The free cells that hang together with this one."""
    (right, below), out, todo = joints, np.zeros_like(free), deque([start])
    out[start] = True
    while todo:
        r, c = todo.popleft()
        for n, whole in (((r + 1, c), below[r, c]), ((r - 1, c), below[r - 1, c]), ((r, c + 1), right[r, c]), ((r, c - 1), right[r, c - 1])):
            if whole and 0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1] and free[n] and not out[n]:
                out[n] = True
                todo.append(n)
    return out


class Pieces:
    """The pieces of ground of an area that do not hang together, numbered as they are asked for."""

    def __init__(self, area: Area):
        self.area, self.free, self.joints, self.masks = area, area.ground(), area._joints(), []

    def _at(self, cell: tuple[int, int]) -> int:
        for i, m in enumerate(self.masks):
            if m[cell]:
                return i
        self.masks.append(_flood(self.free, self.joints, cell))
        return len(self.masks) - 1

    def under(self, p: Pos) -> int | None:
        """The piece that p itself lies on, None if this is no ground, or hardly more than a hole in a wall."""
        cell = self.area.cell(p)
        if not self.free[cell]:
            return None
        i = self._at(cell)
        return i if self.masks[i].sum() >= POCKET else None

    def of(self, p: Pos) -> int | None:
        """The piece that is nearest to p."""
        cell = self.area._nearest(self.free, self.joints, self.area.cell(p))
        return None if cell is None else self._at(cell)


def _coarse(codes: np.ndarray) -> np.ndarray:
    """On a grid of 2 px: a wall wherever there is some of it, then solid ground, then floor."""
    h, w = (n // 2 * 2 for n in codes.shape)
    cells = codes[:h, :w].reshape(h // 2, 2, w // 2, 2)
    out = np.where((cells == FLOOR).any((1, 3)), FLOOR, UNSEEN)
    for code in (SOLID, WALL):
        out[(cells == code).any((1, 3))] = code
    return out


def _drawn(codes: np.ndarray) -> tuple[np.ndarray, Pos]:
    """The part of such a map where anything is drawn, and the row and column where that begins."""
    ys, xs = np.nonzero(codes)
    t, l = int(ys.min()), int(xs.min())
    return codes[t : ys.max() + 1, l : xs.max() + 1], (t, l)


def _round(n: int) -> int:
    """The next size that the Fourier transform is quick with."""
    return min(2**i * 3**j for i in range(4, 13) for j in range(3) if 2**i * 3**j >= n)


_AROUND = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]


def _room_around(free: np.ndarray, most: int = 5) -> np.ndarray:
    """For every cell how many cells away the next one is that cannot be walked, up to `most`."""
    out, left = np.ones(free.shape, np.int16), free.copy()
    for _ in range(most - 1):
        p = np.pad(left, 1)
        left = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        out += left
    return out


READINGS = "_flat", "_orange", "_roofs", "_read", "_bands"  # of `Atlas`: the last look as other maps hold it, see `_as_kept` and `_beneath`


class Atlas:
    """All maps, and where the hero is on them."""

    def __init__(self, folder: Path | None = None):
        self.folder, self.areas, self.area, self.pos = folder, {}, None, (0, 0)
        self.sure = False  # do we know where we are right now?
        self.changed = 0  # goes up whenever a map does
        self._away = False  # the small map was gone
        self._left: tuple[int, Pos] | None = None  # where we were when it went
        self._slid = (0, 0)  # between the last two looks: he goes on like that
        self._strange = 0  # looks in a row that fitted nowhere
        self._indoors = 0  # looks at a room since the small map went away
        self._loads = False  # a saved game was loaded since then, or he has flown, see `flies`: he may be anywhere now, without having walked there
        self._black, self._fades = False, 0  # the screen is black; how often it turned so since he could be moved last
        self._asked = False  # a box with choices was there since the small map went away: in all 8 trips by raft, in none of some 80 other ways to another place
        self._carried = False  # a scene has taken him elsewhere since the small map went away
        self._broadly = False  # hardly anything but orange ground is in view, see BROADLY
        self._dusk = 0  # looks at a black scene with the portrait or the small map there, since he was last seen in the light
        self._dim = False  # the last look was one
        self._alone = 0.0  # s without either since then
        self._seen: np.ndarray | None = None  # the last look, if the small map has been there since
        self._pace: list[tuple[int, int, float]] = []  # his last steps while the keys sent him on: px to the east, to the south, and seconds
        self._blind, self._exact = 0.0, (0.0, 0.0)  # since when nothing could be compared, and where he is by reckoning
        self._backdrop: tuple[np.ndarray, float | None] | None = None  # the scenery at the last look, and which way the view looked
        self._idle = 0.0  # s since it has moved
        self._way_on: tuple[float, float] | None = None  # since the last look he has gone on like this: to the east and to the south, in s times how much of it goes there; (0, 0) if he stood, None if nobody can tell
        self._paced = False  # `_slid` has been told by that
        self._clock, self._lately, self._glided = 0.0, deque(maxlen=40), False  # s of looks at the small map; when he was where, by that; and whether he has gone on since the view was still for the last time
        self._back: Pos | None = None  # the view has just come to rest: where he was when he stopped
        self._went: tuple[float, float] | None = (0.0, 0.0)  # the same in px since he was placed last
        self._stretch: tuple[Pos, float, float] | None = None  # where he was when he began to go on without a stop, which way, and for how long
        self._untold = 0.0  # px he has gone since something around him told where he is
        self._square = False  # only a square around him is lit, and all of it is ground
        self._olive = False  # he stands on a way that is olive
        self._bare = 0  # looks in a row at which it was brown
        self._ways = 0  # … and at which he stood on such a way with hardly any light around him, see DIMLY
        self._talked = False  # a box with talk was there since the small map has gone
        self._read: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # the last look where one level lies over another: the upper one, as it is drawn, and the lower one
        self._steps: list[Pos] = []  # his last places on this map, without a gap
        self._up: list[Pos] = []  # the last of them where he cannot be on the lower level, on which he is taken to be, or is in the open
        self._under: list[Pos] = []  # the last of them, from the open on, where he has gone on below something, on ground of the lower level or its walls
        self.keep_level = False  # he is being led along on the map of this level: it is not changed only because he comes out into the open
        self._sent_down = False  # he was in the open when the lower map was taken, to go in somewhere from there
        self._way: Pos | None = None  # where he was seen to do so last, if he has not been lost since
        self._flat: np.ndarray | None = None  # the last look with what is olive as solid ground, if it is not. Maps were kept like that until 20261230
        self._roofs: np.ndarray | None = None  # the last look as it is read where there are roofs, if any map has some
        self._orange: np.ndarray | None = None  # … and where he walks on orange ways across teal
        self._narrow = 0  # looks in a row on one of these
        self._crossed: list[Pos] = []  # where he has gone across a wall of the lower level, see OVER_WALLS
        self._lift = 0  # the level on which he was last at a known way to the other one, if nothing has told since that he is still there
        self._guessed = False  # nothing has told yet on which of two such levels he is: then where he is seen to be on the other one no way leads there
        self._bars = 0  # looks in a row at ways above ground that is orange all over
        self._bands: dict[bool, tuple[np.ndarray, np.ndarray]] = {}  # … and where the ways above cross all of it as bands: the upper level and the lower one, if that is orange all over (`Area.paved`) and if not
        self._outline: np.ndarray | None = None  # … and what is drawn on it, see `outline`
        self._known_by: tuple[np.ndarray, int, Pos] | None = None  # the same from when he was seen last, on which map and where
        self._brown = math.inf  # s since there was brown around him, with the small map there all the time
        self._between = False  # … and there were walls beside him meanwhile: out of a passage of 古藤林 he comes into the open as well
        self._elsewhere: tuple[np.ndarray, np.ndarray | None] | None = None  # the last look, and what goes into _flat, as it is read in other places than this. So it is where there are roofs, and where nobody walks on olive, if the ground is orange all over though he was on such ways until now. Out of 蜀山故道 into 安宁村,
        # 20261230-202418, t=1373, the first look took all the ground there for walls: a map of its own began with it, both exits led to that one, and travel_to went to and fro between the two places
        self._due: tuple[Area, Pos, np.ndarray] | None = None  # a new map that has grown, for `settle`: where he was, and what was in view
        self._due_read: tuple = ()  # … and how else that look was read, see READINGS
        self._hints: tuple[int, list[dict[int, Pos]]] = 0, []  # which new map was looked up last, and how far off it lay on which older ones, each time, see STEADY
        if folder and (folder / "atlas.json").exists():
            self._load()

    # --- following him ------------------------------------------------------------------------------------------------------
    def look(self, frame: np.ndarray, dt: float = 0.0, walking: bool = False) -> bool:
        """Take in one picture of the game, `dt` seconds after the last; `walking`: he has been sent on by the keys all the time. Returns
        whether we know where we are."""
        self._way_on = self._goes(frame, dt)
        self._outline = outline(frame)
        if self._comes_out(frame, dt):
            self._uncover(self.area)
        self._bare = self._bare + 1 if on_bare(frame) else 0
        if self._below_bands(frame):
            self._uncover(self.area, True)
        if self._below_bars(frame):
            self._uncover(self.area, True, True)
        banded = self.area is not None and self.area.banded
        self._bands = {x.paved: (over_blocks(frame) if x.paved else (aloft(frame), beneath(frame))) for x in {x.paved: x for x in self.areas.values() if x.banded}.values()} if is_open(frame) else {}
        olive = self.area is not None and (self.area.olive or self.area.over > 0)
        self._olive = on_olive(frame)
        self._roofs = below_roofs(frame) if any(x.roofs for x in self.areas.values()) else None
        roofs = self._roofs if self.area is not None and self.area.roofs else None
        if banded and is_open(frame):
            up, low = self._bands[self.area.paved]
            self._read = up, as_drawn(frame), low
        else:
            self._read = (read(frame, True), as_drawn(frame), beneath(frame) if roofs is None else roofs) if (olive or self._olive) and is_open(frame) else None
        self._ways = self._ways + 1 if self._olive and not self._bare and (self._read[1] > FLOOR)[_beyond_dim].mean() <= DIMLY else 0
        olive |= self._olive
        view, self._flat = (self._read[:2] if olive and self._read else (read(frame), None))
        self._elsewhere = (read(frame), None) if olive and self._read and all_orange(frame) else None
        if roofs is not None and self.area.over:
            self._elsewhere = self._elsewhere or (self._read[:2] if self._olive else (read(frame), None))
        if banded and view is not None:
            self._flat, self._elsewhere = None, (read(frame, True), as_drawn(frame)) if self._olive else (read(frame), None)
        self._orange = plain(as_drawn(frame), True) if is_open(frame) and any(x.orange for x in self.areas.values()) else None
        turns = False
        if view is not None and self.area is not None and not olive and not self.area.thin and roofs is None:
            if not self.area.orange:
                drawn = as_drawn(frame)
                self._narrow = self._narrow + 1 if self.sure and on_orange(drawn) else 0
                if self._narrow and all(math.dist(self.pos, q) >= APART for q in self.area.paths):
                    self.area.paths.append(self.pos)
                if self.sure and among_leaves(drawn) and all(math.dist(self.pos, q) >= APART for q in self.area.leafy):
                    self.area.leafy.append(self.pos)
                # So much of his steps, which are 2 px apart: between two walls the ground may be as narrow as 4 px, and where the arrow hid it, he seemed to be on such a way at three places within 11 px. So all walls of 锁妖塔陆层 became ground, 20261231-200753, t=1144, after 4463 steps
                paths, leafy = (len(x) >= least and len(x) * APART >= LEAVES[2] * 2 * len(self.area.trail) for x, least in ((self.area.paths, UP), (self.area.leafy, LEAVES[1])))
                turns = paths or len(self.area.trail) < 2 and self._narrow >= WAYS or leafy
                here = self.area.view(self.pos)[(drawn == WALL) & _ring]
                if view is not drawn and on_orange(drawn) and (here == WALL).sum() > (here == FLOOR).sum():  # he came from a leaf, and until it is settled the map has these ways as they are drawn: read otherwise he was not found on it, t=993
                    view = drawn
                elif not banded and np.array_equal(view, drawn):
                    view = self._ground_as_kept(drawn)
        if self._orange is not None and self.area is not None and self.area.orange and not (self.area.olive or self.area.over or self.area.thin or banded or roofs is not None):
            # Also beside something olive. In 锁妖塔肆层, 20261231-205501, he is carried across a pool from one platform to the next, and chains hang over it: where one came near him, t=973 and 1226, the small map was read as on the ways of 霹雳堂总舵, nothing was where the map had it, and a new map began
            view, self._flat = self._orange, None
            self._elsewhere = self._elsewhere or (read(frame), None)  # the next place may have broad walls: behind the door of 仙人洞贰层 they became the ground, and a few steps on another map began, 20270101-044102, t=378 and 440
        below = self._read[2] if banded and self._read and self.area.over else view  # what he walks on
        self._broadly = below is not None and (below == FLOOR).mean() >= BROADLY and all_orange(frame)
        self._loads |= view is None and (loads(frame) or flies(frame))
        self._asked |= view is None and asks(frame)
        self._talked |= view is None and frame.shape[:2] == (600, 800) and talks(frame)
        free = view is None and frame.shape[:2] == (600, 800) and walks(frame) and not talks(frame)
        self._fade(frame, free or view is not None)
        self._sent(frame, view is not None, dt)
        if self.area and view is not None and not self.area.thin:
            self.area.thinly = self.area.thinly + 1 if _thin_walls(frame, _by_colour(frame)) is not None else 0
            self.area.thin = self.area.thinly >= THINLY
        levels = [] if view is None or not self.area or not (self.area.olive or self.area.over) else [self.area, self.areas[self.area.over] if self.area.over else self._below(self.area)]
        for area in levels:
            area.shown, area.aloft = self._read[1] != FLOOR, self._olive and not area.over  # out of a passage the ground goes on into the open
        if (thin := self.area) and thin.thin and view is not None:
            drawn = _by_colour(frame)
            line = _thin_line(frame, drawn, _thin_walls(frame, drawn) is not None)
            thin.told = np.repeat((_way_of(line, frame) if line.any() else line).any(0)[None], SIZE[0], 0)
        try:
            before = self.area
            known = self.take(view, free and heading(frame) is None, dt, walking)  # a room has no compass
            if turns and known and self.area is before:
                self._seen = plain(as_drawn(frame), True)
                before.walk_on_orange(self._seen, self.pos)
                self.changed += 1
            return known
        finally:
            for area in (*levels, *filter(None, [self.area])):
                area.shown, area.aloft = None, False
            if thin:
                thin.told = None

    def _ground_as_kept(self, drawn: np.ndarray) -> np.ndarray:
        """Orange that is read as walls is the ground after all, if it lies like that on our map where he is, and as walls it fits much worse near there. In 锁妖塔贰层 all the ground is orange, but
        at the head of a chain he stands on a few small squares of it, and these look like the broad borders of a cave, see `bordered`: read now as the one and now as the other, 0.99 and 0.71
        of it agreed, and two new maps began within 20 s, 20261231-214058, t=2428 and 2444.
        Where the view is mostly water, as on the bridges of 仙人洞壹层, as much as 0.83 agrees either way, so only the two are compared."""
        area, ground = self.area, plain(drawn, True, False)
        if _agree(area.view(self.pos), area.known(drawn, area.dark))[0] > 1 - AS_KEPT[1] or (drawn == WALL).sum() < REACH:
            return drawn
        (_, as_walls, _), (p, as_ground, n) = (area.fit(x, self.pos, NEAR, area.dark) for x in (drawn, ground))
        there = area.view(p)[drawn == WALL]
        there = there[there != UNSEEN]
        same = there.size >= REACH and (there == FLOOR).mean() >= AS_KEPT[2]
        return ground if same and as_ground >= max(AS_KEPT[0], as_walls + AS_KEPT[1]) and n >= ENOUGH and area.walls(ground, p, area.dark) >= WALLS else drawn

    def _goes(self, frame: np.ndarray, dt: float) -> tuple[float, float] | None:
        """How he has gone on since the last look, by the scenery behind him and the arrow. See `_way_on`."""
        if frame.shape[:2] != (600, 800) or not is_open(frame):
            self._backdrop, self._stretch = None, None
            return None
        if self._backdrop is not None and dt <= 0:
            return 0.0, 0.0
        self._back = None
        self._clock += min(dt, 0.5)
        last, now = self._backdrop, (frame[SCENERY].astype(np.int16).sum(2) // 3, heading(frame))
        self._backdrop = now
        if last is None or dt > 0.5:
            self._stretch, self._idle = None, 0.0
            return None
        if last[1] is None or now[1] is None or abs((now[1] - last[1] + 180) % 360 - 180) > TURNED:
            self._stretch, self._idle = None, 0.0
            return None
        moved = float((np.abs(now[0] - last[0]) > GLIDES[0])[_scenery].mean())
        if moved < GLIDES[2] and (np.abs(np.diff(now[0], axis=1)) > GLIDES[0]).mean() < ROUGH:
            self._stretch, self._idle = None, 0.0
            return None
        if moved < GLIDES[2]:
            self._idle += dt
            if self._glided and self._idle >= LAGS[1]:
                self._glided, back = False, self._clock - self._idle - LAGS[0]
                self._back = next((p for t, area, p in reversed(self._lately) if t <= back and area is self.area), None)
            self._stretch = self._stretch if self._idle <= 2 * dt else None  # the same picture of the game may have been seen twice
            return 0.0, 0.0
        way, dt = faces(frame), dt + (self._idle if self._idle <= 0.15 else 0.0)
        self._idle, self._glided = 0.0, True
        if moved < GLIDES[1] or way is None:
            self._stretch = None
            return None
        if self._stretch:
            at, first, time = self._stretch
            self._stretch = (at, first, time + dt) if abs((way - first + 180) % 360 - 180) <= STRIDES[1] else None
        return dt * math.sin(math.radians(way)), -dt * math.cos(math.radians(way))

    def _paces(self, area: Area, view: np.ndarray, p: Pos) -> None:
        """Learn how fast he goes on this map, from two places where something around him tells where he is."""
        if self._way_on is None or self._way_on == (0.0, 0.0):
            return
        size = math.hypot(*self._way_on)
        on, view = [x / size for x in self._way_on], area.known(view, area.dark)
        here = _agree(area.view(p), view)[0]
        self._untold += area.stride * size
        if any(here - _agree(area.view((round(p[0] + by * on[0]), round(p[1] + by * on[1]))), view)[0] < TELLS[1] for by in (TELLS[0], -TELLS[0])):
            return
        if here >= ROUND[0]:
            self._untold = 0.0
        if self._stretch and self._stretch[2] >= STRIDES[0]:
            at, first, time = self._stretch
            gone = p[0] - at[0], p[1] - at[1]
            along = gone[0] * math.sin(math.radians(first)) - gone[1] * math.cos(math.radians(first))
            if (far := math.hypot(*gone)) and along >= 0.9 * far and far / time <= FASTEST:
                area.strides = [*area.strides, far / time][-STRIDES[3]:]
            self._stretch = None
        if self._stretch is None:
            self._stretch = p, math.degrees(math.atan2(on[0], -on[1])) % 360, 0.0

    def _below_bands(self, frame: np.ndarray) -> bool:
        """Does he walk on beside what is brown on this map, and not on it? The maze of 神魔之井 is drawn like that, 20261231-103413: walls as teal with orange on both sides, the ground
        blue, and brown bands across it. These are the ways of the level above it, and at first they were taken for those that he was on, as on the crowns of 古藤林. So they got walls on both sides: he
        was led to and fro in a room that they had cut in two, t=1306 to 1390, and a way through the maze could not be found. At t=2212 a lift took him up, and then he did walk on them."""
        area = self.area
        if self._bare < BARES or area is None or not self.sure or area.stood or area.over or area.roofs or area.thin or area.under and area.under.id:
            return False
        blue = (self._outline == FLOOR) & (as_drawn(frame) == FLOOR)
        blue &= ~widened(_clear & ~blue, 2)  # he is placed 1 or 2 px off now and then
        blue &= widened(_broad(_coloured(frame, BROWN)), BESIDE_BARS)
        at = {(p[1] - self.pos[1] + HERO[0], p[0] - self.pos[0] + HERO[1]) for p in area.trail}
        return len({(y // 2, x // 2) for y, x in at if 0 <= y < SIZE[0] and 0 <= x < SIZE[1] and blue[y, x]}) >= ON_IT

    def _below_bars(self, frame: np.ndarray) -> bool:
        """Is there a level above this ground that is orange all over, see `Area.paved`? Whether he is on it `_by_bands` tells."""
        area = self.area
        if area is None or area.over or area.roofs or area.olive or area.thin or area.orange or not self.sure:
            self._bars = 0
            return False
        self._bars = self._bars + 1 if is_open(frame) and has_bars(frame) else 0
        return self._bars >= BARES

    def _comes_out(self, frame: np.ndarray, dt: float) -> bool:
        """Has he just walked from brown out onto ground, on a map that is not known to have roofs?"""
        if self._outline is None or self.area is None:
            self._brown, self._between = math.inf, False
            return False
        self._brown += min(dt, 0.5)
        drawn = as_drawn(frame)
        if _broad(_coloured(frame, BROWN))[_ring].mean() >= UNDER_ROOF:
            self._brown = 0.0
            self._between |= bool(((drawn == WALL) | _coloured(frame, RED))[_ring].mean() >= WALLED_IN)
        if ((drawn == FLOOR) & (self._outline == FLOOR))[_ring].mean() < OUT:
            return False
        out = self._brown <= WITHIN and not self._between
        self._brown, self._between = math.inf, False
        return out and self.sure and not self.area.roofs and not self.area.thin  # what is orange and broad there is a way of stones

    def _uncover(self, area: Area, banded: bool = False, paved: bool = False) -> None:
        """He has not been on the ways above another level but below them: this is the map of the lower level from now on, with all that he has seen and marked, and the upper one gets one of its own.
        On the sand of 蜀山故道贰层 he goes from the open right below such a patch, 20261230-233304, t=830 to 950, and what is in the open belongs to the lower level. Later he stood on top of one,
        t=143 to 214, and walked on over the walls below it and out over the edge of the rock."""
        area = self.areas.get(area.over, area)
        seen = {"dark": False, "lit": AROUND, "grows": True} if paved else {"dark": area.dark, "lit": area.lit}
        top = Area(max(self.areas) + 1, f"{area.name}上层" if area.name else "", walked=YOUNG, olive=True, roofs=True, banded=banded, paved=paved, under=area, **seen)
        if low := area.under:
            if low.id:
                self.area = area if self.area is low else self.area  # both have the same positions
                area.trail += [p for p in low.trail if p not in area.trail]
                area.doors += low.doors
                area.marks |= low.marks
                area.links += low.links
                area.chosen |= low.chosen
                area.exits |= low.exits
                del self.areas[low.id]
                for other in self.areas.values():
                    other.exits = {q: (area.id, to[1]) if to[0] == low.id else to for q, to in other.exits.items()}
                area.exits = {q: to for q, to in area.exits.items() if to[0] != area.id}
            # What was drawn of the level below has none of the edges of what lies above it. But he has walked on ground all the way: on #118 of 蜀山故道贰层 that level once lay (27, -30) off, 20261230-233304.
            known = [p for p in area.trail if low.view(p)[HERO] != UNSEEN]
            if known and low.walked_on(known) >= TRUE_TO * len(known):
                if not banded:  # there nothing of the lower level belongs to the upper one
                    top.codes, top.doubts, top.origin = area.codes.copy(), area.doubts.copy(), area.origin
                part, new = area._beside(low, (0, 0))
                part[new != UNSEEN] = new[new != UNSEEN]
        self.areas[top.id] = top
        area.olive, area.under, area.over, area.roofs, area.banded, area.paved, area.trod = False, None, top.id, True, banded, paved, []
        area.grows, area.wide = area.grows and (paved or not banded), area.wide and (paved or not banded)  # a maze with blue ground is all drawn from the first
        self._steps, self._up, self._under, self._way, self._seen = [], [], [], None, None
        if self._left and self._left[0] not in self.areas:
            self._left = area.id, self._left[1]
        self.changed += 1

    def _fade(self, frame: np.ndarray, free: bool) -> None:
        """Count how often the screen turns black while he cannot be moved."""
        light = frame[::8, ::8].mean()
        if free:
            self._black, self._fades = False, 0
        elif light < BLACK and not self._black:
            self._black, self._fades = True, self._fades + 1
        elif light > LIGHT:
            self._black = False
        self._carried |= self._fades >= CARRIED

    def _sent(self, frame: np.ndarray, there: bool, dt: float) -> None:
        """Is he being sent elsewhere, or has he been somewhere without our seeing it? See DUSK and ALONE."""
        there |= frame.shape[:2] == (600, 800) and walks(frame)
        self._dim = there and bool(frame[_scene].mean() < DUSK)
        self._dusk += self._dim
        if not there and not talks(frame) and not asks(frame):
            self._alone += min(dt, 0.5)

    def take(self, view: np.ndarray | None, room: bool = False, dt: float = 0.0, walking: bool = False) -> bool:
        high = view, self._flat
        if low := view is not None and self.area is not None and self.area.over > 0 and self._read is not None:
            view, self._flat = self._read[2], None
        last, self._seen = self._seen, view
        if not walking or view is None or dt > PACED[1]:
            self._pace = []
        if view is None:
            if self.sure:
                self._left = self.area.id, self.pos
            self.sure, self._away, self._slid = False, True, (0, 0)
            self._indoors += room
            return False
        self._square = lit_square(view) and not (self.area and self.area.banded and not (self.area.paved and self.area.over))  # a maze with blue ground is all drawn from the first, and between the ways above there is nothing
        wide = self.area is not None and self.area.grows and self.area.wide
        if self._square or wide:  # its outline goes on with him
            view = unlit(view)
        if wide and not self._loads and (p := self._on_open_ground(view, dt)):
            return self._stand(view, self.area, p)
        bare = max((v > FLOOR).sum() for _, v, _ in self._levels(view)) < ENOUGH
        # In a straight passage of 古藤林 it looks as if he stood still, so on such ways the maps are asked first.
        led = self._by_outline() if self.area is not None and self.area.roofs else None
        if bare:  # an open square: nothing to go by
            if p := led or self._reckon(last, view, dt) or self._by_outline():
                return self._stand(view, self.area, p)
            if not self._square or wide:
                self.sure = False
                return False
        if self.area is not None and not bare:
            near = self._gone_on()
            self._paced = near is not None and not led
            if led:
                self._slid = led[0] - self.pos[0], led[1] - self.pos[1]
                if self.sure and led == self.pos and (self._known_by[0] != self._outline).sum() < REACH:  # he stands still
                    return self._stand(view, self.area, led)
            elif near:
                self._slid = round(near[0]) - self.pos[0], round(near[1]) - self.pos[1]
            hit = (None if self.area.banded else self._across_teal(view, last)) or self._by_both(view, led is not None)
            if hit:
                _, p, dark, reach = hit
                self._slid = (p[0] - self.pos[0], p[1] - self.pos[1]) if reach == NEAR and (self.sure or not near) else (0, 0)
                self._pace = [*self._pace, (p[0] - self.pos[0], p[1] - self.pos[1], dt)] if self.sure else []
                while sum(x[2] for x in self._pace) > PACED[0]:
                    del self._pace[0]
                self._blind, self._exact = 0.0, tuple(x if round(x) == q else q for x, q in zip(near, p)) if near else p
                self._went = 0.0, 0.0
                self._paces(self.area, view, p)
                # What is lit fits a map that is taken for dark as well, so that alone does not tell.
                self.area.dark = (dark or self.area.dark) and not self.area.lit_up(view, p)
                return self._stand(view, self.area, p)
            if p := led or self._reckon(last, view, dt) or self._by_outline() or self._open_after_all(view, dt):
                return self._stand(view, self.area, p)
        if low:
            view, self._flat = high
            self._seen = view
        self._strange += 1
        if self.area is not None and self._strange < (GRACE + 1 if self._away else STRANGE):
            self.sure = False
            return False
        if self._elsewhere is not None:  # he has left those ways
            view, self._flat = self._elsewhere
            self._seen = view
        if hit := (None if self._loads else self._way_back(view)) or self._known(view, list(self.areas.values())):
            area, p = self._which_level(*hit)
            return self._stand(self._as_kept(view, area) if area.over or area.banded or area.orange else view, area, p)
        area = Area(max(self.areas, default=0) + 1, passing=self.area is not None and not self._away)
        self.areas[area.id] = area
        return self._stand(view, area, (0, 0))

    def _gone_on(self) -> tuple[float, float] | None:
        """Where he must be by the way he has gone since he was placed last, and his pace on this map. None: nobody can tell."""
        pace = self.area.stride or (self.areas[self.area.other].stride if self.area.other in self.areas else 0.0)
        if self._away or self._went is None or self._way_on is None or not pace and self._way_on != (0.0, 0.0):
            self._went = None
            return None
        self._went = self._went[0] + pace * self._way_on[0], self._went[1] + pace * self._way_on[1]
        if self._back and self.sure:
            return self._back
        at = self._exact if math.dist(self._exact, self.pos) <= 1.5 else self.pos
        return at[0] + self._went[0], at[1] + self._went[1]

    def _near(self, area: Area, view: np.ndarray, other: np.ndarray | None, led: bool = False) -> tuple[float, Pos, bool, int] | None:
        """Where on this map is he, not far from where he was? How well the walls agree, where, whether it is dark there, how far off it was looked for.
        `other`: the view as it was read before, see `Area.fit`. `led`: `_by_outline` has told where he is, so it is only looked right there."""
        guess = self.pos[0] + self._slid[0], self.pos[1] + self._slid[1]
        modes = [area.dark]
        if area is self.area and (area.dark or self._strange >= GRACE):  # all may have been lit at once, or be dark again and not just covered by a box
            modes.append(not area.dark)
        hit = None
        for flat, dark in [(v, d) for v in ((None,) if other is None else (None, other)) for d in modes]:
            for start, reach in ((guess, NEAR),) if led else ((guess, NEAR), (self.pos, FAR)) if not self._away else ((self.pos, FAR),):
                paced = self._paced and start == guess and reach == NEAR
                p, q, n = area.fit(view, start, reach, dark, flat, other is not None or area.over > 0, paced)
                if paced and q < ROUND[0] and self.sure and self._way_on != (0.0, 0.0):
                    q1, n1, size, seen = q, n, math.hypot(*self._way_on), area.known(view, dark)
                    for by in sorted(range(-(k := math.ceil(DRIFTS * self._untold / (2 * ROUND[1]))), k + 1), key=abs):  # what has added up lies along the way he goes
                        # Farther off only the walls tell: on a stone that carries him over the pool of 锁妖塔肆层 there is nothing but teal, and his own way, which is ground on the map, was all that did not agree: he was put 37 px ahead, 20261231-205501, t=996
                        at = tuple(round(x + 2 * ROUND[1] * by * y / size) for x, y in zip(start, self._way_on))
                        p2, q2, n2 = area.fit(view, at, ROUND[1], dark, flat, other is not None or area.over > 0)
                        if n2 >= HALF * n1 and q2 >= SAME and (1 - q1) * n1 - (1 - q2) * n2 >= 2 * AGAINST and (1 - q2) * n2 <= (1 - q1) * n1 / 2 and (1 - q2) * n2 < (1 - q) * n and (not by or (seen == WALL).sum() >= REACH and area.walls(view, p2, dark, flat) >= max(WALLS, area.walls(view, p, dark, flat))):
                            p, q, n = p2, q2, n2
                    if q > q1:
                        self._untold = 0.0
                same = area.walls(view, p, dark, flat)
                # A dark place beyond an exit fitted as well as if this one were dark: 0.98 of all, 0.67 at most of the walls. Here 0.91 and more.
                least = LINED if dark != area.dark else WALLS if reach == FAR else 0
                if dark and not area.dark and not area.darkened(view, p):
                    continue
                if reach == FAR and max(abs(p[0] - self.pos[0]), abs(p[1] - self.pos[1])) >= FAR:  # he may be farther away than that, and only nearly right here
                    continue
                fits = q >= SAME and same >= least or not (dark or area.dark) and q >= LOOSE and same >= LINED
                if fits and n >= max(ENOUGH, 0.4 * (view > FLOOR).sum() * (dark == area.dark)):
                    if hit is None or same > max(hit[0], WALLS):
                        hit = same, p, dark, reach
                    if reach == NEAR and same >= BESIDE:
                        break
            if hit:
                break
        if hit is None and self.sure and area.dark and (rest := area.without_patch(view, area.fit(view, guess, NEAR, True, other, other is not None or area.over > 0)[0])) is not None:
            return self._near(area, rest, None if other is None else np.where(rest == view, other, UNSEEN), led)
        return hit

    def _levels(self, view: np.ndarray) -> list[tuple[Area | None, np.ndarray, np.ndarray | None]]:
        """Where one level lies over another: both maps, each with this view as it holds it and as it was read before. Otherwise only the map he is on."""
        area, out = self.area, [(self.area, view, self._flat)]
        if area and area.roofs and area.over:  # nothing of what lies above is a wall down there, and the edges of it are drawn as walls on that map
            return out
        if area and self._read and (area.over or area.olive and area.under and area.under.codes.any()):
            out.append((self.areas[area.over], *self._read[:2]) if area.over else (area.under, self._read[2], None))
        return out

    def _by_both(self, view: np.ndarray, led: bool = False) -> tuple[float, Pos, bool, int] | None:
        """Where he is by either level, as both have the same positions. In the middle of the upper one there may be nothing but ground around him, but the
        walls of the passages below show how far he has come. So he is looked for first on the one with more walls in view."""
        tries = sorted(self._levels(view), key=lambda x: -int((x[0].known(x[1], x[0].dark) == WALL).sum()))
        return next((hit for x in tries if (hit := self._near(*x, led)) and self._in_the_maze(self.area, hit[1])), None)

    def _in_the_maze(self, area: Area, p: Pos) -> bool:
        """Where the ways of the upper level are bands: does the maze below them speak against p? See MAZE. Everywhere else nothing is said against it."""
        if not area.banded or area.paved not in self._bands or not (low := area if area.over else area.under):
            return True
        same, n = _agree(low.view(p), low.known(self._bands[area.paved][1], low.dark))
        return n < MAZE[1] or same >= MAZE[0]

    def _across_teal(self, view: np.ndarray, last: np.ndarray | None = None) -> tuple[float, Pos, bool, int] | None:
        """Where he is if there is hardly anything but teal in view: by the rest of it alone, the bends and the end of a thin way for instance. As in `_near`.
        Behind a box with talk he was not found there either, as no wall was in view, and another map was begun: t=489.
        `last`: the look before. An earlier program has drawn the slabs as teal; there the way tells by how far it has slid since then."""
        area = self.area
        if not across_teal(view) or ((line := _but_teal(view)) == WALL).sum() < STRETCH:
            return None
        kept, went = Area(0, codes=_but_teal(area.codes), origin=area.origin), None
        if last is not None and self.sure:  # not as he went on before: along a straight piece one place is as good as the next, and he was taken to go on by 10 px at each look while he stood still
            before = Area(0, codes=_but_teal(last), origin=(HERO[1], HERO[0]))
            (x, y), _, n = before.fit(line, (0, 0), NEAR, False, ways=True)
            if n >= STRETCH and (same := before.walls(line, (x, y), False)) >= SAME:
                went = same, (self.pos[0] + x, self.pos[1] + y), area.dark, NEAR
        least = kept.walls(line, went[1], False) + BETTER if went else 0.0
        for start, reach in (went[1] if went else self.pos, NEAR), (self.pos, FAR):  # after a talk he mostly stands where he stood
            p, _, n = kept.fit(line, start, reach, False, ways=True)
            if n >= STRETCH and (same := kept.walls(line, p, False)) >= (LOOSE if reach == NEAR and not self._away else SAME):
                return went if same < least else (same, p, area.dark, reach)
        return went

    def _on_open_ground(self, view: np.ndarray, dt: float) -> Pos | None:
        """Where more is drawn as he goes on: near where his pace takes him, or else somewhere around where he was."""
        time = sum(t for _, _, t in self._pace)
        on = [self._exact[i] + (sum(step[i] for step in self._pace) / time * dt if time >= PACED[1] else 0.0) for i in (0, 1)] if self.sure else self.pos
        for guess, reach in (((round(on[0]), round(on[1])), NEAR), (self.pos, FAR)):
            p, wrong = self.area.outline(view, guess, reach)
            if wrong < ASTRAY:
                self._slid, self._blind = (p[0] - self.pos[0], p[1] - self.pos[1]), 0.0
                self._pace = [*self._pace, (*self._slid, dt)][-20:] if self.sure and dt <= PACED[1] else []
                self._exact = on if self.sure and math.dist(p, on) <= 1 else p  # he goes in leaps
                return p
        return None

    def _open_after_all(self, view: np.ndarray, dt: float) -> Pos | None:
        """He is lost where hardly anything but orange ground is in view: that may be open ground, though too little of its rim has been seen for `lit_square`. On the blocks of 神魔之井
        the rim is 120 to 425 px long, 20261231-125946, t=2028: a new map was begun there in 6 of 13 replays, each with its looks at other moments, and nine of them in four minutes of the game."""
        area = self.area
        if self._away or self._loads or area.wide or area.dark or area.olive or (area.over or area.roofs) and not (area.paved and area.over) or area.thin or area.orange or not self._broadly or not (rim := light(view)):
            return None
        lit, area.lit = area.lit, max(area.lit, rim - EDGE)
        if p := self._on_open_ground(unlit(view), dt):
            area.wide = area.grows = True
            return p
        area.lit = lit
        return None

    def _reckon(self, last: np.ndarray | None, view: np.ndarray, dt: float) -> Pos | None:
        """Where he must be if nothing in view is on our map: from how far this view has slid since the last one, or, with nothing in both
        to compare, from his pace until now. Only from a place where we knew him, and if nothing there speaks against it."""
        if last is None or not self.sure or not self.area:
            return None
        before = Area(0, codes=last.copy(), origin=(HERO[1], HERO[0]))
        (x, y), q, n = before.fit(view, (0, 0), FAR, False)
        least = LOOSE if self.area.grows and self.area.wide and max(abs(x), abs(y)) <= NEAR and dt <= PACED[1] else SAME  # trees are small, and drawn a bit differently with each step
        if q < least or n < SCARCE or before.walls(view, (x, y), False) < least:
            time = sum(t for _, _, t in self._pace)
            self._blind += dt
            if time < PACED[1] or self._blind > BLIND:
                return None
            x, y = (sum(step[i] for step in self._pace) / time * dt for i in (0, 1))
            old = before.view((round(x), round(y)))
            inside = ~widened(old == UNSEEN, SPARE) | (np.hypot(_y - HERO[0], _x - HERO[1]) < 2 * SPARE)
            if (((old > FLOOR) | (view > FLOOR)) & inside).sum() >= ENOUGH:  # there is something in both, and it does not agree
                return None
        x, y = self._exact[0] + x, self._exact[1] + y
        dx, dy = x - self.pos[0], y - self.pos[1]
        far = math.hypot(dx, dy)
        view = self.area.known(view, self.area.dark)
        marked = view > FLOOR
        beside = widened(marked, SPARE)
        # He goes in leaps of 6 px. If walls lie where we know of ground, he has come a bit farther, or not so far.
        for off in sorted(range(-2 * SPARE, 2 * SPARE + 1), key=abs) if far else (0,):
            self._exact = (x + dx / far * off, y + dy / far * off) if far else (x, y)
            p = round(self._exact[0]), round(self._exact[1])
            here = self.area.view(p)
            wrong = (here > FLOOR) & (view == FLOOR) & ~beside | marked & (here == FLOOR) & ~widened(here > FLOOR, SPARE)
            if wrong.sum() <= max(SCARCE, 0.1 * marked.sum()):
                return p
        return None

    def _by_outline(self) -> Pos | None:
        """Where he must be by how far all that is drawn has slid since he was seen last. On the sand of 蜀山故道贰层 there are hardly any walls, but the roofs show it, 20261230-224623: ten maps
        were begun there within 6 minutes. Only below a roof or where there are some, as elsewhere the maps do."""
        if not self._known_by or self._outline is None or self._loads or not (self._bare or self.area.roofs) or self._known_by[1] != self.area.id:
            return None
        old, _, (x, y) = self._known_by
        before = Area(0, codes=old.copy(), origin=(HERO[1], HERO[0]))
        new = _broad(self._outline == SOLID) & ~widened(old == SOLID, NEAR)  # the sea of rock below the sand is lit in one piece as he comes to the edge, t=746
        looks = [(NEAR, self._outline)] if self._away else [(NEAR, self._outline), (FAR, self._outline), *([(NEAR, np.where(widened(new, 4), UNSEEN, self._outline))] if new.sum() >= SCARCE else [])]
        for reach, now in looks:
            (dx, dy), q, n = before.fit(now, (0, 0), reach, False)
            if n >= (ENOUGH if self._away else SCARCE) and q >= (STILL if self._away else SAME if reach == FAR else THIN) and before.walls(now, (dx, dy), False) >= BESIDE:
                self._exact, self._blind = (x + dx, y + dy), 0.0
                return x + dx, y + dy
        return None

    def _as_kept(self, view: np.ndarray, area: Area) -> np.ndarray:
        """The view as this map holds it: with what is olive as solid ground if it is not known to be ground there."""
        if area.over or area.banded:
            return self._beneath(view, area)
        if area.orange and self._orange is not None and self._orange.shape == view.shape:
            return self._orange
        return view if area.olive or self._flat is None or self._flat.shape != view.shape else self._flat

    def _looked_up(self, view: np.ndarray, areas: list[Area]) -> list[tuple[float, int, Pos, float, float]]:
        """On each map the place that this view fits best: how well, which map, where, how well the next best place, how much it knows there."""
        areas = [area for area in areas if area.codes.any()]  # nothing may have been drawn of a level where he has never been
        with ThreadPoolExecutor(AT_WORK) as pool:  # each of them has a map of its own
            hits = pool.map(lambda area: area.find(self._as_kept(view, area)), areas)
            found = sorted(((hit[1], area.id, hit[0], hit[2], area.covers(self._as_kept(view, area), hit[0])) for area, hit in zip(areas, hits) if hit), reverse=True)
        # Two levels of a place are both in view, so each would hide the other: only the one on which it is found better counts.
        return [x for n, x in enumerate(found) if self.areas[x[1]].other not in [y[1] for y in found[:n]]]

    def _known(self, view: np.ndarray, areas: list[Area]) -> tuple[Area, Pos] | None:
        """The map and the place on it that this view shows, if there is hardly a doubt."""
        return self._surely(view, self._looked_up(view, areas))

    def _surely(self, view: np.ndarray, found: list[tuple[float, int, Pos, float, float]]) -> tuple[Area, Pos] | None:
        found = self._one(found)
        # Scraps do not hide a place that is known well; but if none is, they show that views like this one are found in many places.
        # Of a place that was not all lit when he was there it is the same once it knows enough: the first floor of 神树 was all lit when he came back, 20261231-152207, t=244, its map had a
        # third of what was in view then, right by 0.87, but two scraps of one and two steps with a 15th of it hid that, and another map was begun.
        most = [x for x in found if x[4] >= COVERED or (area := self.areas[x[1]]).grows and area.knows(self._as_kept(view, area), x[2], self.areas.get(area.other))]
        for some in ([[most[0], *(x for x in found if x is not most[0] and x[4] >= SCRAP * most[0][4] and not self._blank(view, x, most[0]) and not self._far_worse(view, x, most[0]))]] if most else []) + [found]:
            if some and some[0][0] >= KNOWN and some[0][0] - max([x[3] for x in some] + [x[0] for x in some[1:]]) >= AHEAD:
                area, p = self.areas[some[0][1]], some[0][2]
                view = self._as_kept(view, area)
                # Two parts of 霹雳堂总舵 begin with a way across teal: 0.89 of it all was the same, but one way is broader, and 0.62 of the walls.
                if area.knows(view, p, self.areas.get(area.other)) and (self._flat is None or area.walls(view, p, area.dark) >= LINED):
                    break
        else:
            return None
        if not area.dark and area.darkened(view, p):  # see `take`
            if area.walls(view, p, True) < LINED:
                return None
            area.dark = True  # or the ground that is only dark would be painted over all that he has seen
        return area, p

    def _blank(self, view: np.ndarray, x: tuple[float, int, Pos, float, float], best: tuple[float, int, Pos, float, float]) -> bool:
        """Does the map of x know hardly any of the walls in view, while the best one has them where they are? See BLANK."""
        (other, there), (area, p) = (self.areas[x[1]], x[2]), (self.areas[best[1]], best[2])
        seen = self._as_kept(view, area)
        return other.covers_walls(self._as_kept(view, other), there) < BLANK * area.covers_walls(seen, p) and area.walls(seen, p, area.dark) >= LINED

    def _far_worse(self, view: np.ndarray, x: tuple[float, int, Pos, float, float], best: tuple[float, int, Pos, float, float]) -> bool:
        """Looked at closely, is the map of x less than half as good as the best one? See CLOSELY."""
        there, here = (_agree(area.view(p), area.known(seen := self._as_kept(view, area), area.dark))[0] * area.walls(seen, p, area.dark) for area, p in ((self.areas[y[1]], y[2]) for y in (x, best)))
        return there < CLOSELY * here

    def _one(self, found: list[tuple[float, int, Pos, float, float]]) -> list[tuple[float, int, Pos, float, float]]:
        """Maps on which a view is found as well as on the best one, and which agree with it all over, are of the same place: he had a
        glimpse of different parts of it. They become one, or each would hide the other, and with every glimpse another would begin.
        Where they cannot be made one, as one was kept in the dark, the one that he knows here is enough: on the sand of 蜀山故道贰层 one more began each time a game was
        loaded there, 20261231-001946, t=646, 877, 1560, as the ones before all agreed by 0.93 and more. Of two that both know him here it is the older one, with the marks: at the
        circle above the vine, t=1789, 1882, 2052, there were four such maps, each hid the others, and one more was begun each time."""
        since = lambda area: min(area.id, area.other or area.id)  # noqa: E731
        left = found[:1]
        for x in found[1:]:
            (q, i, p, second, covers), (j, at) = left[0], x[1:3]
            best, other, by = self.areas[i], self.areas[j], (p[0] - at[0], p[1] - at[1])
            if x[0] < KNOWN or min(covers, x[4]) < SCRAP or best.grows or other.grows:
                left.append(x)
                continue
            twins = x[0] >= TWINS and _agree(*best._beside(other, by))[1] >= MUCH and best.alike(other, by) >= TWINS
            if not twins and not best.drawn_alike(other, by):
                left.append(x)
            elif not twins or best.dark or other.dark or any(a.over and not a.roofs for a in (best, other)):
                here, there = best.lies_known(p, self.areas.get(best.other)), other.lies_known(at, self.areas.get(other.other))
                if there and (not here or x[4] >= COVERED and since(other) < since(best)):
                    left[0] = x
            elif i < j:
                self.unite(best, other, by)
                left[0] = q, i, p, second, max(covers, x[4])
            else:
                self.unite(other, best, (-by[0], -by[1]))
                left[0] = q, j, at, second, max(covers, x[4])
        return left

    def _way_back(self, view: np.ndarray) -> tuple[Area, Pos] | None:
        """Did he go through an exit we know? Then we know where he should be now. Where one level lies over another either of them may tell, as both have
        the same positions: back in 古藤林, 20261230-162859, t=2284, the upper one agreed by 0.75 only and the lower one by 0.96, and another map was begun."""
        left = self._left or (self.area.id, self.pos) if self.area else self._left  # it may have been gone too briefly to be missed
        if left and left[0] in self.areas:
            for q, (i, p) in self.areas[left[0]].exits.items():
                if math.dist(q, left[1]) <= SAME_EXIT and i in self.areas and i != self.areas[left[0]].other:
                    area = self.areas[i]
                    levels = [(area, self._beneath(view, area), None) if area.over or area.banded else (area, self._as_kept(view, area), None) if area.orange else (area, view, self._flat)]
                    if area.banded and area.other in self.areas:
                        levels.append((self.areas[area.other], self._beneath(view, self.areas[area.other]), None))
                    elif self._read and (area.over in self.areas or area.under and area.under.codes.any()):
                        levels.append((self.areas[area.over], *self._read[:2]) if area.over else (area.under, self._read[2], None))
                    for on, seen, flat in levels:
                        for dark in (on.dark, not on.dark):
                            at, same, n = on.fit(seen, p, FAR, dark, flat)
                            bare = dark == on.dark and same >= SAFE and n >= PLENTY and on.scant(seen, at, dark)
                            if same >= KNOWN + AHEAD and n >= ENOUGH and (bare or on.walls(seen, at, dark, flat) >= LINED) and self._in_the_maze(area, at):  # 0.92 and more in 10 right ones; the bow of a ship was taken for its stern by 0.65, 38 px off
                                return area, at
        return None

    def settle(self) -> None:
        """A new map may turn out to be a part of an older one, now that he has seen more of it: then they become one. To look it up on
        all maps takes a second or more, in which he would walk on unseen, so this is for when the game is held."""
        due, self._due, now = self._due, None, [getattr(self, x) for x in READINGS]
        # He may have gone on since, or the small map is gone: `_as_kept` would take the last look for the one from there.
        for x, then in zip(READINGS, self._due_read):
            setattr(self, x, then)
        try:
            if due and self.areas.get(due[0].id) is due[0] and self.join(*due):
                self._slid = (0, 0)
                self.changed += 1
        finally:
            for x, last in zip(READINGS, now):
                setattr(self, x, last)

    def join(self, new: Area, p: Pos, view: np.ndarray) -> bool:
        """Make a map one with an older one, if the view from p on it is found there and all the rest agrees as well. One view alone may look like
        several places, as at the beach of 蓬莱, 20261230-052023, t=1029 to 1190: that of the right map fitted by 0.86 to 0.98, but parts of a cave
        and the bow of a ship by up to 0.97. Then all that has been seen of the new map tells: 0.93 to 0.98 there, 0.41 at most on any other. On 62 maps
        of three games 0.84 to 1.0 where it was the same place, 0.62 at most elsewhere. If two agree, as two levels might, it is left as it is."""
        low, new = new, self.areas.get(new.over, new)
        if part := self.part_of(new) or self.part_by_what_is_below(new):
            self.unite(*part)
            return True
        if low.over and not low.roofs:
            return False
        new = low
        if new.walked >= YOUNG:
            return False
        found = self._looked_up(view, [a for a in self.areas.values() if a.id < new.id])
        if steady := self._steady(new, p, found):
            area, by = steady
        elif hit := self._surely(view, found):
            area, at = hit
            by = at[0] - p[0], at[1] - p[1]
            there = new.read_as(area)
            alike, n = area.alike(there, by), _agree(*area._beside(there, by))[1]
            if alike < (KNOWN if n >= MUCH else TWINS) or n < SHARED:  # a passage that looks like another
                return False
        else:
            alike = []
            for q, i, at, _, _ in found:
                area, by = self.areas.get(i), (at[0] - p[0], at[1] - p[1])
                if q >= KNOWN and area and not (area.dark or area.grows or new.dark or new.grows) and area.shares(there := new.read_as(area), by):
                    alike.append((area.alike(there, by), i, by))
            alike.sort(reverse=True)
            if not alike or alike[0][0] < TWINS or alike[1:] and alike[1][0] >= KNOWN:
                return False
            _, i, by = alike[0]
            area = self.areas[i]
        self.unite(area, new, by)
        return True

    def _steady(self, new: Area, p: Pos, found: list[tuple[float, int, Pos, float, float]]) -> tuple[Area, Pos] | None:
        """On which older map does the new one lie, and how far off, if the last look-ups all say the same? See STEADY. Not if two maps do."""
        times, off, least, agreed = STEADY
        before = self._hints[1] if self._hints[0] == new.id else []
        here = {i: (at[0] - p[0], at[1] - p[1]) for q, i, at, _, covers in found if q >= least and covers >= COVERED}
        self._hints = new.id, [*before, here][-times:]
        if len(self._hints[1]) < times:
            return None
        same = [(self.areas[i], by) for i, by in here.items() if i in self.areas and all(i in x and math.dist(x[i], by) <= off for x in self._hints[1])]
        same = [(area, by) for area, by in same if area.alike(there := new.read_as(area), by) >= agreed and _agree(*area._beside(there, by))[1] >= MUCH]
        return same[0] if len(same) == 1 else None

    def part_of(self, new: Area) -> tuple[Area, Area, Pos] | None:
        """Where it is dark what he has lit stays drawn. In the forest of 安宁村, 20261230-131231, flowers sent him from one part to another, and
        each began a map of its own; but on the third, the end of the second was in view. So what was lit before he came tells where he is: on
        one of the maps from which he got here, by whatever way. Returns the older one, the other, and how far off that one lies on it.
        Not for a lower level: that of 蜀山故道贰层, 20261230-224623, lay on the one above it, was made a part of it, and drawing that one failed from then on."""
        if not new.dark or new.over or new.lit >= ABOARD or ((part := new.lit_before()) == WALL).sum() < BEFORE:
            return None
        near, todo = {new.id}, [new.id]
        while todo:
            i = todo.pop()
            for a in self.areas.values():
                for j, _ in a.exits.values():
                    if i in (a.id, j) and (other := j if i == a.id else a.id) not in near and other in self.areas and self.areas[other].dark and not self.areas[other].over:
                        near.add(other)
                        todo.append(other)
        return self._lies(new, part, new.origin, [(self.areas[i], self.areas[i]) for i in near - {new.id}], BEFORE, AGREED)

    def part_by_what_is_below(self, new: Area) -> tuple[Area, Area, Pos] | None:
        """The same where one level lies over another, for a map that is still young. Of the upper one only the edges are drawn, a bit differently each time,
        but the walls of the lower one tell."""
        if not new.under or new.walked >= 2 * YOUNG or (new.under.codes == WALL).sum() < CLEAR:
            return None
        part = np.where(new.under.codes <= FLOOR, UNSEEN, new.under.codes)
        return self._lies(new, part, new.under.origin, [(a, a.under) for a in self.areas.values() if a is not new and a.under], CLEAR, CLEARLY)

    @staticmethod
    def _lies(new: Area, part: np.ndarray, origin: Pos, on: list[tuple[Area, Area]], least: int, agreed: float) -> tuple[Area, Area, Pos] | None:
        """On which of these maps, and where, does this part of `new` lie, with `least` px of walls and `agreed` or more? Not if another place is nearly as good.
        Of those that agree the one with most walls in common: 20261230-171834, t=2480, a scrap of the same place, begun just before, agreed by 0.99 on
        676 px and hid the map that had 9291 of them, by 0.94. A few px beside a place it is still the same one."""
        if not part.any():
            return None
        part, there = _drawn(part)

        def places(pair: tuple[Area, Area]) -> list[tuple[float, int, Area, Pos]]:
            (area, codes), best = pair, []
            on, here = _drawn(codes.codes)
            size = tuple(_round(n + m) for n, m in zip(on.shape, part.shape))
            fa, fb = ([np.fft.rfft2((m == code if code else m != UNSEEN).astype(np.float32), size) for code in (WALL, SOLID, 0)] for m in (on, part))
            walls, solid, both = (np.rint(np.fft.irfft2(a * b.conj(), size)) for a, b in zip(fa, fb))
            alike = np.where(walls >= least / 2, (walls + solid) / np.maximum(both, 1), 0)  # for every way to lay the one on the other
            for _ in range(2):
                r, c = np.unravel_index(alike.argmax(), size)
                y, x = (int(i - n if i >= m else i) + h - t for i, n, m, h, t in zip((r, c), size, on.shape, here, there))
                best.append((float(alike[r, c]), int(walls[r, c]), area, (x + origin[0] - codes.origin[0], y + origin[1] - codes.origin[1])))
                alike[np.ix_(np.arange(r - 2 * NEAR, r + 2 * NEAR + 1) % size[0], np.arange(c - 2 * NEAR, c + 2 * NEAR + 1) % size[1])] = 0
            return best

        with ThreadPoolExecutor(AT_WORK) as pool:
            best = [x for some in pool.map(places, [(a, x) for a, x in on if x.codes.any()]) for x in some]
        best.sort(key=lambda x: (x[0] >= agreed and x[1] >= least, x[1]), reverse=True)
        if not best or best[0][0] < agreed or best[0][1] < least or any(x[0] > best[0][0] - AHEAD and x[1] >= SCRAP * best[0][1] for x in best[1:]):
            return None
        area, by = best[0][2:]
        return (area, new, by) if area.id < new.id else (new, area, (-by[0], -by[1]))

    def unite(self, area: Area, new: Area, by: Pos, below: bool = False) -> None:
        """`new` is a part of `area`, `by` px from where it thought it was: only that one is left. Where he went from one to the other he was sent
        through the place, and may be again."""
        if not below:  # not the lower levels of two that are being united
            if area.banded and not new.banded and new.under:  # begun up there, with the bands read as ways over nothing: only the maze below them and his steps are of use
                new.codes, new.roofs = np.zeros_like(new.codes), area.roofs
            elif area.roofs != new.roofs and not (area.over and not new.under):
                self._uncover(new if area.roofs else area, area.banded or new.banded, area.paved or new.paved)
            if area.roofs and new.roofs:
                area, new = (self.areas.get(x.over, x) for x in (area, new))
        self._steps, self._up, self._under = [], [], []
        if self._known_by and self._known_by[1] == new.id:
            self._known_by = self._known_by[0], area.id, (self._known_by[2][0] + by[0], self._known_by[2][1] + by[1])
        gates = [Link(p, (q[0] + by[0], q[1] + by[1]), "gate") for p, (i, q) in area.exits.items() if i == new.id]
        for x in ((area, new) if area.dark != new.dark and area.under and new.under else ()):
            if not x.dark:
                x.lit = min(x.lit, area.lit, new.lit)
                x._forget_dark(x.trail, x.under)
                if x.under:
                    x.under._forget_dark([*x.trail, *x.under.trail], x)
                x.dark = True
        if area.orange and not new.orange:
            new.codes = new.read_as(area).codes
        elif new.orange and not area.orange:
            area.codes, area.doubts = area.read_as(new).codes, np.zeros_like(area.codes)
        area.absorb(new, by)
        if area.orange:
            area.tread_again()
        if new.under:
            low = self._below(area)
            if new.under.id:
                self._number(area)
                self.unite(low, new.under, by, True)
            else:
                low.absorb(new.under, by)
        for x in gates:
            if new.dark and math.dist(x.start, x.end) > SAME_EXIT:
                area._link(x)
        del self.areas[new.id]
        for other in self.areas.values():
            other.exits = {q: (area.id, (to[1][0] + by[0], to[1][1] + by[1])) if to[0] == new.id else to for q, to in other.exits.items() if not (to[0] == new.id and other is area)}
        if self.area is new:
            self.area, self.pos = area, (self.pos[0] + by[0], self.pos[1] + by[1])
            area.dim, area.glowed = new.dim, new.glowed  # he is still there. Without them all of the cave of 九顶山 was taken for lit after two fights
        if self._left and self._left[0] == new.id:  # the small map has just gone
            self._left = area.id, (self._left[1][0] + by[0], self._left[1][1] + by[1])

    def _beneath(self, view: np.ndarray, area: Area) -> np.ndarray:
        """This look as this map of a lower level holds it, or either of two where the ways of the upper one are bands."""
        if area.banded:
            return self._bands[area.paved][area.over > 0] if area.paved in self._bands else view
        if area.roofs and self._roofs is not None and self._roofs.shape == view.shape:
            return self._roofs
        return self._read[2] if self._read else view

    def _below(self, area: Area) -> Area:
        """The level below this one: what has been seen of it."""
        if not area.under:
            area.under = Area(0, over=area.id)
        return area.under

    def _number(self, area: Area) -> Area:
        """He has been on the level below this one: from now on it is a map like the others."""
        low = self._below(area)
        if not low.id:
            low.id, low.name, low.walked = max(self.areas) + 1, f"{area.name}下层" if area.name else "", YOUNG
            self.areas[low.id] = low
        return low

    def _which_level(self, area: Area, p: Pos) -> tuple[Area, Pos]:
        """He has been found on this map. If it has two levels: on which of them? Where only one of them has ground, or else where he has walked nearer by."""
        if area.other not in self.areas:
            return area, p
        upper, low = (self.areas[area.over], area) if area.over else (area, self.areas[area.other])
        if area.banded:
            if (on := upper.floor(p, 1)) != low.floor(p, 1):
                return upper if on else low, p
            self._guessed = True
            if self.area in (upper, low) and not self._loads:  # a fight or an open menu takes him to no other level
                return self.area, p
        apart = [min((math.dist(p, q) for q in x.trail), default=math.inf) for x in (upper, low)]
        return (low if low.has_ground(p) and apart[1] < apart[0] else upper), p

    def _covered(self) -> float:
        """How much of what is right around him has something of the upper level drawn over it?"""
        return float(((self._read[1] != FLOOR) & (self._read[0] == FLOOR))[_ring].mean())

    def _level(self, area: Area, p: Pos) -> None:
        """In 古藤林 he walks on the crowns of trees, and in holes below them, and the small map shows one through the other. Both levels are drawn at each
        look, each on its own map with the same positions. On which of them is he? Above, if there is no ground here below. The other way round
        nothing shows it at once, as there is ground above all of the passage. But nobody walks along between two walls for long that he does not know of;
        and who comes from the open and never has solid rock right below him has gone in below, while a log leads up over the edge of it. What is in
        the open is on both maps. There he is on the upper one: 20261230-162859, t=247, he was still on the lower one in the open and was led away to a
        hole he had once come down through. Where he goes in and out below what is above (`Area.roofs`) the open belongs to the lower level."""
        if area.banded:
            return self._by_bands(area, p)
        if area.over:
            upper = self.areas[area.over]
            upper.paint(self._read[0], p, area)
            free = self._covered() < OPEN_AIR
            self._sent_down &= free
            out = free and not self._sent_down and not self.keep_level and not area.roofs
            if out or area.is_rock(p) and (not area.roofs or self._covered() >= OPEN_AIR):  # not while he climbs up a rock
                self._up.append(p)
                if len(set(self._up)) >= UP or len(self._up) >= SURE:
                    self._change_level(area, upper, next((q for q in reversed(self._steps) if area.has_ground(q, 1)), p), self._up[0])
            else:
                self._up = []
            return
        low = self._below(area)
        low.paint(self._read[2], p, area)
        if area.roofs:
            if self._covered() < OPEN_AIR and low.has_ground(p, 1):
                self._up.append(p)
                if len(set(self._up)) >= UP or len(self._up) >= SURE:
                    self._change_level(area, self._number(area), next((q for q in reversed(self._steps) if q not in self._up), p), self._up[0])
            else:
                self._up = []
            return
        if self._covered() < OPEN_AIR:
            self._under = [p]
        elif self._under and (low.is_solid(p) or not low.lined(p)):
            self._under = []
        elif self._under and p != self._under[-1]:
            self._under.append(p)
        if self._under and math.dist(self._under[0], p) >= DEEP and self._under[0] in self._steps:
            self._change_level(area, self._number(area), self._under[0], self._under[0])
        elif self._covered() >= 0.5 and (at := low.passage(self._steps, area)):
            before = next((q for q in reversed(self._steps[: at + 1]) if not low.has_ground(q, 1)), self._steps[at])
            self._change_level(area, self._number(area), before, self._steps[at])

    def _by_bands(self, area: Area, p: Pos) -> None:
        """As `_level`, where the ways of the upper level cross the lower one as bands, see `Area.banded`. A lift took him up in the middle of a hall, 20261231-103413, t=2212: on the lower
        map there is nothing but rock there. Up there all beside the ways is empty, and down there he goes on beside them. Where a way lies over ground nothing tells, and he is where he was.
        When it took him down, 20261231-125946, t=610 to 645, he had gone 30 px on below the platform before he came out beside it, and an exit was kept there that is none. So if he has been
        at a known one, and at no place since then that is on this level only, that is where he has changed."""
        other = self.areas[area.over] if area.over else self._below(area)
        other.paint(self._read[0 if area.over else 2], p, area)
        on, there = area.floor(p, OFF_IT), other.floor(p, 1)
        if area.over:
            q = self._steps[-2] if len(self._steps) > 1 else p
            n = max(abs(p[0] - q[0]), abs(p[1] - q[1]), 1)
            if not there and on:
                self._crossed = []
            elif there and any(area.is_solid((round(q[0] + (p[0] - q[0]) * k / n), round(q[1] + (p[1] - q[1]) * k / n))) for k in range(n + 1)) and all(math.dist(p, c) > DEEP for c in self._crossed):
                self._crossed.append(p)
            gone = not on and (area.view(p)[_ring] == SOLID).mean() >= ROCKY or len(self._crossed) >= OVER_WALLS
        else:
            gone = not on and area.codes[p[1] + area.origin[1], p[0] + area.origin[0]] != UNSEEN
        if on and not other.floor(p, OFF_IT):
            self._guessed = False
        if any(to[0] == other.id and math.dist(p, q) <= HOLE for q, to in area.exits.items()):
            self._lift = area.id
        elif not other.floor(p, OFF_IT):
            self._lift = 0
        if there and gone:
            self._up.append(p)
            if len(set(self._up)) >= UP or len(self._up) >= SURE:
                known = self._lift == area.id or self._guessed
                self._guessed = False
                if area.paved and area.over and not any(area.floor(q, 1) for q in area.trail):
                    self._all_above(area, other)
                    known = True
                self._change_level(area, other, next((q for q in reversed(self._steps) if q not in self._up), p), self._up[0], known)
        else:
            self._up = []

    def _all_above(self, low: Area, upper: Area) -> None:
        """He came to this place on the upper level, and has never been below: all that he has done there belongs to that one."""
        upper.trail, low.trail = low.trail, []
        upper.marks, low.marks = upper.marks | low.marks, {}
        upper.exits, low.exits = upper.exits | {p: to for p, to in low.exits.items() if to[0] != upper.id}, {}
        upper.chosen, low.chosen = upper.chosen | low.chosen, set()
        upper.closed, low.closed = upper.closed | low.closed, set()
        upper.doors, low.doors = upper.doors + low.doors, []
        upper.links, low.links = upper.links + low.links, []
        upper.walked, upper.name, low.name = low.walked, low.name, f"{low.name}下层" if low.name else ""
        for other in self.areas.values():
            other.exits = {p: (upper.id, to[1]) if to[0] == low.id else to for p, to in other.exits.items()}

    def come_down(self) -> bool:
        """He has gone where a way leads to the level below. If he stands on ground with nothing over it, that is on both maps, and now he is down there."""
        low = self.area.under
        if not low or not low.id or low.banded or not self._read or not low.has_ground(self.pos, 1) or self._covered() >= OPEN_AIR:
            return False
        self._change_level(self.area, low, self.pos, self.pos)
        self._sent_down = True
        return True

    def come_out(self) -> bool:
        """He has been led along on the lower map. If he is in the open now, he is on the upper one again."""
        area, self.keep_level = self.area, False
        if not self.sure or not area or area.roofs or area.over not in self.areas or not self._read or self._sent_down or self._covered() >= OPEN_AIR:
            return False
        self._change_level(area, self.areas[area.over], self.pos, self.pos)
        return True

    def come_up(self) -> bool:
        """He has climbed and stands still. If what lies over the lower level is right around him, and hardly any ground below that, he is up there now. He may
        well stay in the one place where he came up, and `_level` waits for UP of them."""
        low = self.area
        if not low.over or low.banded or not self._read or not self._olive or (self._read[2][_ring] == FLOOR).mean() >= BELOW or low.has_ground(self.pos, 2):  # that is a narrow passage
            return False
        self._change_level(low, self.areas[low.over], next((q for q in reversed(self._steps) if low.has_ground(q, 1)), self.pos), self.pos)
        return True

    def _change_level(self, area: Area, to: Area, a: Pos, b: Pos, known: bool = False) -> None:
        """He has gone from one level to the other, between these two places. `known`: by an exit that is on both maps, so these are not kept as one."""
        for x, p, y, q in ((area, a, to, b), (to, b, area, a)):
            if not known and all(i != y.id or math.dist(p, e) > HOLE for e, (i, _) in x.exits.items()):
                x.exits[p] = y.id, q
        to.dim, to.glowed = area.dim, area.glowed  # see `unite`
        i = self._steps.index(b) if b in self._steps else len(self._steps)
        to.trail += [p for p in self._steps[i:] if p not in to.trail]
        self.area, self._steps, self._up, self._under, self._sent_down, self._way, self._crossed = to, self._steps[i:], [], [], False, None, []
        self._seen = self._read[2 if to.over else 0]
        self.changed += 1

    def _drop(self, area: Area) -> None:
        del self.areas[area.id]
        for other in self.areas.values():
            other.exits = {q: to for q, to in other.exits.items() if to[0] != area.id}

    def _stand(self, view: np.ndarray, area: Area, p: Pos) -> bool:
        same = self.sure and self.area is area
        came = self.pos if same else p
        before = None if self._loads or self._carried or self._dusk >= SENT or self._alone > ALONE else self._left or ((self.area.id, self.pos) if self.area else None)
        if self.area and self.area is not area and self.area.empty and not self._away:
            earlier = next(iter(self.area.exits.values()), None)
            self._drop(self.area)
            before = earlier if before and before[0] not in self.areas else before
        if before and before[0] != area.id:
            left = self.areas[before[0]]
            left.exits = {q: to for q, to in left.exits.items() if to[0] != area.id or math.dist(q, before[1]) > SAME_EXIT} | {before[1]: (area.id, p)}
            left.closed = {q for q in left.closed if q in left.exits and q != before[1]}
            if all(to[0] != left.id or math.dist(q, p) > SAME_EXIT for q, to in area.exits.items()):
                area.exits[p] = before  # the way back must be somewhere here
            for side, at in ((left, before[1]), (area, p)):
                side.chosen = {q for q in side.chosen if math.dist(q, at) > SAME_EXIT} | ({at} if self._asked else set())
        elif before and self._indoors >= ROOM and all(math.dist(d, before[1]) > 6 for d in area.doors):
            area.doors.append(before[1])
        elif before and self._left and self._indoors < ROOM and not self._talked and math.dist(before[1], p) > SAME_EXIT and (pieces := Pieces(area)).of(before[1]) != pieces.of(p):
            area._link(Link(before[1], p, "gate"))  # the small map had gone, and it was no scene in which he walked on
        self._talked, self._went = False, (0.0, 0.0)
        self._lately.append((self._clock, area, p))
        if self.area is not area:
            self._slid, self._stretch = (0, 0), None
        if self.area is not area or self._loads:
            area.dim, area.glowed, area.grows, area.grew, area.squares, area.last = False, 0, self._square, 0, 0, None  # all of it may be lit by now
            area.first = not area.trail
        if self._square and area.first:
            blank = _far[_whole(_clear & (view == UNSEEN)) & (_far > LEAST)]
            area.lit = max(LEAST, int(np.percentile(blank, 1)) - 3) if len(blank) else area.lit
        self.area, self.pos, self.sure, self._away, self._left, self._strange, self._indoors, self._loads, self._carried, self._asked = area, p, True, False, None, 0, 0, False, False, False
        self._dusk, self._alone = self._dusk if self._dim else 0, 0.0
        area.squares += self._square
        area.wide |= self._square and not area.trail or area.squares >= GREW
        area.grows |= area.wide and self._square
        if self._outline is not None:
            self._known_by = self._outline, area.id, p
        area.stood |= self._olive and not self._bare
        if self._olive and not area.olive and not area.over and not area.roofs and not area.orange:  # there it is what hangs over the ways
            if all(math.dist(p, q) >= APART for q in area.trod):
                area.trod.append(p)
                area.olive = len(area.trod) >= TROD or self._bare >= BARES
            if len(area.trail) < 2 and self._ways >= WAYS:
                area.olive, area.lit = True, DIMMER
            if area.olive and self._read:  # `look` did not know yet
                area.shown, area.aloft = self._read[1] != FLOOR, True
        area.paint(view, p, below=self._read[2] if area.olive and area.under and self._read else None)
        (area.unlit.add if area.dark else area.unlit.discard)(p)
        self._way = p if self._olive else self._way if same else None
        if area.banded:
            pass  # its ways are 10 px wide and more, and what he treads in the lift would be ground down there
        elif area.olive and self._way and math.dist(p, self._way) <= BRIDGED:  # the lines at the ends of a bridge are seen before what is behind them, and were kept as walls
            area.tread(area.codes, (came, p) if math.dist(came, p) <= NEAR + 4 else (p, p))
        elif (area.thin or area.orange or across_teal(view)) and same and math.dist(came, p) <= NEAR + 4:  # the ways are 3 px wide there, or 1, and he is placed 1 px off now and then
            area.tread(area.codes, (came, p))
        if not area.trail or math.dist(area.trail[-1], p) >= 2:
            self.changed += 1
            if p not in area.trail[-200:]:
                gone = round(min(NEAR, math.dist(area.trail[-1], p))) if area.trail else 0
                area.trail.append(p)
                if len(self.areas) > 1 and (area.walked < YOUNG or area.dark and area.exits):
                    area.walked += gone
                    if area.walked % AGAIN < gone:
                        self._due, self._due_read = (area, p, view), tuple(getattr(self, x) for x in READINGS)
        self._steps = [*self._steps[-99:], p] if same and self._steps and math.dist(self._steps[-1], p) <= NEAR + 4 else [p]
        if (area.olive or area.over) and self._read:
            self._level(area, p)
        return True

    # --- keeping ----------------------------------------------------------------------------------------------------------------
    def save(self) -> None:
        if not self.folder:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        every = [*self.areas.values(), *(a.under for a in self.areas.values() if a.under and not a.under.id)]
        key = lambda a: str(a.id or f"{a.over}-")  # noqa: E731
        about = {
            "mended": MENDED,
            "here": [self.area.id if self.area else None, self.pos],
            "areas": [
                {"id": a.id, "name": a.name, "marks": a.marks, "exits": [[p, *to] for p, to in a.exits.items()], "chosen": sorted(a.chosen), "closed": sorted(a.closed), "doors": a.doors, "trail": a.trail, "origin": a.origin, "walked": a.walked, "dark": a.dark, "unlit": sorted(a.unlit.intersection(a.trail)), "lit": a.lit, "passing": a.passing, "grows": a.grows, "wide": a.wide, "olive": a.olive, "roofs": a.roofs, "thin": a.thin, "banded": a.banded, "paved": a.paved, "orange": a.orange, "over": a.over, "stride": round(a.stride, 2), "links": [[x.start, x.end, x.how, x.via, x.seen] for x in a.links]}
                for a in every
            ],
        }
        for name, write in (("maps.npz", lambda f: np.savez_compressed(f, **{key(a): a.codes for a in every})), ("atlas.json", lambda f: f.write(json.dumps(about, ensure_ascii=False).encode()))):
            new = self.folder / f"{name}.new"
            with new.open("wb") as f:
                write(f)
            for left in reversed(range(HANDS_OFF)):
                try:
                    new.replace(self.folder / name)
                    break
                except PermissionError:
                    if not left:
                        raise
                    time.sleep(0.1)

    def _load(self) -> None:
        about, lower = json.loads((self.folder / "atlas.json").read_text(encoding="utf-8")), []
        with np.load(self.folder / "maps.npz") as maps:
            for a in about["areas"]:
                points = {k: [tuple(p) for p in a[k]] for k in ("doors", "trail")}
                exits = {tuple(p): (to, tuple(q)) for p, to, q in a["exits"]}
                area = Area(a["id"], a["name"], {k: tuple(v) for k, v in a["marks"].items()}, exits, codes=maps[str(a["id"] or f"{a['over']}-")], origin=tuple(a["origin"]), walked=a["walked"], dark=a["dark"], unlit={tuple(p) for p in a.get("unlit", a["trail"] if a["dark"] else ())}, lit=a.get("lit", LEAST), passing=a.get("passing", True), grows=a.get("grows", False), wide=a.get("wide", False), olive=a.get("olive", False), roofs=a.get("roofs", False), thin=a.get("thin", False), banded=a.get("banded", False), paved=a.get("paved", False), orange=a.get("orange", False), stood=a.get("olive", False), over=a.get("over", 0), strides=[a["stride"]] * STRIDES[2] if a.get("stride") else [], chosen={tuple(p) for p in a.get("chosen", [])}, closed={tuple(p) for p in a.get("closed", [])}, links=[Link(tuple(p), tuple(q), how, via=tuple(tuple(s) for v in more[:1] for s in v), seen=any(more[1:])) for p, q, how, *more in a.get("links", [])], **points)
                if area.id:
                    self.areas[area.id] = area
                if area.over:
                    lower.append(area)
        for area in lower:  # the one above it may come later: #72 lay below #73 in 20261230-162859, and #73 did not know of it
            if area.over in self.areas:
                self.areas[area.over].under = area
        here, pos = about["here"]
        self.area, self.pos, self._away = self.areas.get(here), tuple(pos), True
        if (known := int(about.get("mended", 0))) < MENDED:
            from .mend import mend  # it needs the maps of this module

            mend(self, known)
            self.changed += 1
        for area in [a for a in self.areas.values() if a.empty and a is not self.area]:
            self._drop(area)
