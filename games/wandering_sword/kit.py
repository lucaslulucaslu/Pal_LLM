"""What the program knows about this game: the box of a talk, how to read a talk to its end, when a fight waits for the player,
how to change a move for another of its kind, how to click where the game is slow to follow the cursor, how to walk several ways in a row until something
comes up, and the buttons beside the hero when he is close to somebody or something."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import numpy as np
from PIL import Image

from pal_llm import kit
from pal_llm.kit import INT, MAX_HOLD, MAX_WAIT, NUM, STR, Report, Tool
from pal_llm.pictures import GROUND, changed, strips

# The white "v" at the bottom right of nearly every talk bobs up and down; its tip is always in one of these rows, and in the first of
# these columns where somebody speaks, in the second where the story is told, with no face and no name.
TIP, TIPS = (1077, 1079), range(683, 706)
ARM = np.arange(7)  # px its two arms go up and outwards from the tip
# Grey levels between the "v" and what is around it: 39 and more in talks, the least before pale crates. Elsewhere, where EVEN holds
# too, 27 at most in pictures at rest, and once 35 for a moment while the view moved.
V = 37
EVEN = 35  # and between its own pixels: 29 at most. Pale stones and stairs, up to 86 by the measure above, have 41 and more
WHITE = 30  # red above blue in its pixels: 22.5 at most in 4137 pictures of talks. Sunlit tiles and walls that pass for a "v" have 38 to 95
TEXT, NAME = np.s_[600:660, 366:1010], np.s_[676:712, 180:310]
INK = 190  # the writing is brighter than this, what shines through the box is darker
OTHER = 0.35  # share of the ink that differs: 0.1 at most while a sentence stands there, 0.6 and more from one to the next
STRIP = np.s_[586:706, 130:1130]  # speaker and sentence: a name ends at 699, what is told without one begins at 590
# On the sheet only SAID of each strip, with NAMED moved up to UNDER, where nothing but the face is. In 1277 boxes the writing went from
# 590 to 659 (three lines, once), a name from 676 to 700 and from 146 to 338.
SAID, NAMED, UNDER = np.s_[:, 1:75], np.s_[:, 88:116, :215], np.s_[:, 46:74, :215]
MOST = 1494  # px: as much fits on one sheet in full size
ROOMY = 20  # sentences that fit like that. With no more at a time, 12 of 34 readings in one run were only full, and the next went on with the last
# More of them stand closer: the name BESIDE the first line, and only the lines that are written on. That was one in 1452 of 1933 sentences,
# two in 471, three in 10, and below these rows not one px was brighter than 140, let alone INK. Without a name, 0 px of ink there
# instead of 81 and more, all rows stay.
BESIDE, WORDS, LINES, SPECK, NAMELESS = np.s_[:28, :215], np.s_[:, 236:915], (28, 52), 3, 40
BETWEEN = 2  # px between two sentences then, to tell them from two lines of one
LONGEST = 76  # px of one with three lines: the next may be one
# Some boxes have no "v" at all: "呜哇！", told by nobody, which waits for a key, and "是否立刻离开地窖？" with its options. And
# something like a "v" was there without a box: for one picture while the view moved, for seconds on a page with a guide. But the
# brushwork at the right end of the box is always the same, so it alone tells: places in it, (x, y) bright and 6 px away dark.
BRUSH = np.array([
    (1117, 693, 1123, 693), (1135, 602, 1141, 602), (1148, 608, 1148, 602), (1099, 607, 1093, 607), (1102, 699, 1108, 699), (1123, 593, 1129, 593),
    (1158, 631, 1152, 631), (1105, 624, 1111, 624), (1056, 686, 1056, 680), (1011, 693, 1005, 693), (1116, 609, 1122, 609), (1068, 646, 1062, 646),
    (1055, 638, 1049, 638), (1143, 591, 1143, 585), (1104, 591, 1110, 591), (1066, 625, 1072, 625),
])  # fmt: skip
INKED = 25  # grey levels between the two in three quarters of them: 32 and more with a box, 18 at most without, in all 454315 pictures of 23 recordings
# So is the left end of the strip behind each option. They are 40 px apart, the lowest always here; the one under the cursor turns white.
OPTION = np.array([
    (729, 539, 723, 539), (746, 545, 752, 545), (752, 536, 752, 530), (824, 538, 818, 538), (840, 547, 846, 547), (775, 545, 769, 545),
    (766, 533, 760, 533), (778, 530, 772, 530), (792, 544, 786, 544), (835, 534, 835, 540),
])  # fmt: skip
OFFERED = 16  # the same for them, in pictures with a box: 20 and more with options, 12 at most without

# A fight in which the player gives the orders has six slips at the bottom, each with its number on a black dot.
DOTS = (438, 518, 596, 674, 752, 834)
FIELD = np.s_[60:590]  # rows between the writing at the top and the slips
# Places where 32 x 20 px are all blue: 68 and more on one's turn, 13 at most while others act. Only the sky in one close-up had
# 47 to 66 for two seconds, with everything in motion.
CELL = 24
STILL = 3.5  # s without any movement. Others once took 2.9 s at speed x1, a fight that waits for an order stands still for good
LATELY = 0.5  # s between two looks at the field. Beams of light wander: 0.3 of the field in 17 s, with nobody moving
MOVED = 0.1  # of the field in that time: torches, glows and beams change 0.068 of it, whoever walks or strikes 0.2 and more
# But in two fights on sunlit ground the light alone changed 0.08 to 0.17, for as long as the cells were blue: one wait took 23 s, another 14 s. The view
# stood there, see STOOD: 0.53 and more of it was where it had been. In close-ups it stands too, and their sky passes for blue cells, for 1.0 s
# at most in 282 waits; with others acting and no cells for 2.0 s at most. So this is only for what stays longer: s for blue cells, without them STILL.
SETTLED = 2.0
# s more for what is there when the time is up, but not at rest yet: twice the page after a fight had come 0.9 s before, and was
# reported as not there. From its first picture to its rest it took 1.0 to 2.9 s in 22 fights.
COMING = 3.0
# s one of these waits may take. With MAX_WAIT, 51 of 478 rows of them in 56 recordings took more than one, most in fights that go by themselves: 8 of
# them more than 60 s in all, 5 more than 90, the longest 121. A shortcut cannot ask again, it stops at a wait that ran out.
MOST_TURN = 120.0
SHOTS = 72  # pictures kept from on the way, for the few that are shown: with one every 0.5 s all the time they would take 700 MB
# The page after a fight has a white dragon on either side of the title: places on it, and beside it. What is told about an
# item may cover one of them.
DRAGONS = [
    (((360, 126), (360, 147), (387, 147), (414, 147), (432, 126), (432, 147)), ((360, 98), (387, 98), (378, 119), (369, 140))),
    (((855, 126), (846, 133), (873, 147), (900, 147), (927, 126), (927, 147)), ((864, 98), (882, 98), (873, 119), (873, 126))),
]
APART = 130  # grey levels between the two: 219 and more in 58 pictures of that page, 41 at most in 1749 others
# Two numbers on it, points and money, count up from 0, some 33 a second. A click while they do only makes them jump to their end,
# the page goes at the next one: so it was with all 40 single clicks in the recordings where they can be read.
NUMBERS = np.r_[246:260, 323:337]  # rows, in columns 625 to 690
COUNTED = 10  # px of their white that differ 0.2 s later: 13 and more while they count, 7 at most when they stand
# The box that asks how many to buy, make, use or write: its "-", "+", "最小" and "最大", places as in BRUSH. "使用数量" has them all moved a little.
AMOUNT = np.array([
    (777, 296, 783, 296), (777, 290, 771, 290), (588, 294, 588, 300), (581, 294, 581, 288), (770, 331, 770, 325), (619, 328, 625, 328),
    (779, 328, 785, 328), (582, 330, 582, 336), (741, 328, 735, 328), (598, 311, 598, 305), (755, 311, 755, 305), (610, 330, 610, 336),
    (748, 331, 748, 325), (592, 311, 592, 305), (776, 325, 770, 325), (761, 328, 761, 334),
])  # fmt: skip
AMOUNTS = (0, 0), (-4, 18)
ASKED = 50  # grey levels, as INKED: 150 and more with the box, 69 with a notice across it, 24 at most in 4500 other pictures of 29 recordings
# From one number to the next only 11 to 60 px of the field differ, less than SAME. Not to be taken for that: the caret, a column of
# 15 px that comes and goes, and the blue behind a number that is selected, 82 px and more, with which the number moves by 1 px.
CARET, SELECTED = 13, 40
DIGIT = 60  # grey levels: with more than that between them, 0 px differ from a number to itself, 11 and more to another
BRIGHT = 200  # for one selected before and not after, only what is brighter counts: 1 px at most to itself, 5 and more to another
OTHER_NUMBER = 3  # px, between those
# Clicked into without selecting, the field only gets the caret: brighter than BRIGHT in 15 rows of its column, a digit in 9 at most.
# It blinks, 0.25 s there and 0.25 s gone, so one picture without it does not tell.
BLINK = 0.4  # s to look for it
# Two pages where a click may change nothing but a few digits, 201 px of the picture, while the glow around what is chosen changes
# up to 1340 by itself: that of the meridians, with the points left and "玉堂 0 / 3", and "继承库", with its points. Places on their
# titles, as in BRUSH, and the parts with those numbers. DIGIT and OTHER_NUMBER hold here too: 0 px while nothing is done and after
# clicks on what was chosen already, 17 and more after each of some 90 clicks that spent points.
COUNTS = [
    (np.array([
        (700, 91, 700, 85), (699, 102, 705, 102), (692, 91, 692, 85), (714, 103, 714, 109), (742, 104, 742, 110), (738, 98, 738, 92),
        (730, 98, 724, 98), (724, 104, 724, 98), (1052, 130, 1046, 130), (1110, 131, 1104, 131), (1104, 123, 1104, 129), (1068, 129, 1068, 123),
        (1090, 126, 1096, 126), (1084, 128, 1090, 128), (1074, 132, 1074, 126), (1099, 129, 1105, 129),
    ]), (np.s_[628:645, 548:616], np.s_[555:576, 1010:1130])),
    (np.array([
        (62, 25, 62, 19), (52, 22, 58, 22), (108, 39, 108, 33), (91, 33, 91, 39), (120, 33, 126, 33), (115, 38, 115, 44),
        (123, 27, 123, 33), (120, 41, 120, 47), (635, 81, 641, 81), (652, 75, 652, 69), (656, 81, 656, 87), (637, 69, 637, 63),
        (615, 81, 615, 87), (655, 68, 661, 68), (613, 73, 613, 67), (637, 76, 637, 82),
    ]), (np.s_[107:126, 286:342],)),
]  # fmt: skip
TITLED = 70  # grey levels, as INKED: 120 and more on these pages, 10 at most in 1400 other pictures of 31 recordings
# The button "快速升级" on the page of the martial arts is a switch that looks the same on and off. Only a round white icon beside the
# cursor tells, and between two actions the cursor is given back to the user: mostly nothing at all is seen to change. While the
# cursor is on the button, it is yellow, and the icon comes or goes within 0.1 s of the click. Places on its writing, as in BRUSH.
QUICK = np.array([
    (868, 678, 873, 678), (739, 684, 734, 684), (804, 674, 809, 674), (742, 688, 742, 693), (809, 669, 809, 674), (786, 672, 781, 672),
    (739, 678, 734, 678), (868, 672, 873, 672), (868, 684, 873, 684), (781, 667, 781, 672), (771, 672, 776, 672), (739, 672, 734, 672),
    (740, 664, 735, 664), (792, 675, 797, 675), (809, 683, 809, 678), (831, 684, 831, 679),
])  # fmt: skip
SWITCH = np.s_[662:691, 739:869]  # the button
LABELLED = 20  # grey levels, as INKED: 65 and more before 44 clicks on it, 30 and more with notices drifting across, 10 at most in 1200 other pictures
YELLOW, UNDER_IT = np.s_[664:688, 744:784], 30  # red above blue there: 62 to 66 with the cursor on it, 3 at most without
ICON = 200  # px of white from 7 px left of and above the cursor to 25 right and 23 below: 394 to 400 with the icon, 0 without, in 66 pictures
# A lost fight ends with "战斗失败" (a trial of strength, one goes on where one was) or with "人有失手，马有失蹄，胜负乃兵家常事" (back
# to the title). White writing, always in the same places, all of it there from the first picture on: places as in BRUSH.
LOST = [
    np.array([
        (733, 344, 739, 344), (663, 347, 663, 353), (471, 336, 465, 336), (557, 332, 557, 338), (810, 334, 804, 334), (519, 340, 525, 340),
        (679, 331, 679, 325), (791, 345, 785, 345), (831, 348, 831, 342), (763, 342, 763, 348), (591, 330, 591, 336), (455, 350, 461, 350),
        (607, 351, 613, 351), (544, 353, 538, 353), (714, 356, 720, 356), (495, 351, 495, 345),
    ]),
    np.array([
        (968, 308, 962, 308), (1014, 304, 1020, 304), (873, 302, 873, 308), (417, 309, 411, 309), (371, 310, 371, 316), (780, 302, 780, 308),
        (326, 304, 326, 310), (921, 303, 921, 309), (827, 389, 821, 389), (557, 303, 557, 309), (604, 307, 598, 307), (506, 299, 506, 305),
        (829, 308, 835, 308), (657, 312, 657, 318), (572, 386, 572, 392), (737, 307, 743, 307),
    ]),
]  # fmt: skip
WRITING = 100  # grey levels, as INKED: 190 and more on these pages, in the 6 lost fights of 24 recordings, 33 at most in 140000 other pictures of fights and walks

# While the cursor is on a move that has others of its kind, a small icon stands above it. It goes as soon as the cursor is
# elsewhere, and between two actions the cursor is given back to the user. A thin grey line runs around it, black outside.
SIDE = 47  # px from the line on one side to the line on the other
EDGE = 0.4  # share of the line seen at its left, top and bottom, for what is told may cover the right: 0.69 and more with the icon, 0.08 at most without
OTHER_ICON = 0.3  # share of the picture inside that differs: 0.72 and 0.84 when the moves had changed places, 0.002 when not
# The small icons may go at the very click. Then the slip tells: its icon, in the same size, 7 px left of the small one, always in
# this row. That it is another is not enough: the icon of a move let go turns grey, with a number on it.
ROW, ASIDE = 657, -7
LIKE = 0.65  # how alike the clicked icon and the one on the slip are: 0.82 and more in 7 changes, 0.31 at most before them, 0.48 at most for other moves
# What is told about a move lies right of the icons, but there is no room for that beside those of "轻功" and "心法": it covers them, and lets
# 0.14 of their light through. The line has 13 to 16 there, 0 to 3 outside. Only the writing on top is brighter than 37, and hides parts of it.
FAINT, NIGHT, WRITTEN = (9, 24), 7, 30
COVERED = 0.43  # share of the line seen where nothing is written, mean of the two worst sides: 0.5 and more for 40 such icons, 0.36 at most without in 270 pictures of fights
GLYPH = 45  # grey levels: brighter than that, or beside it, is writing. LIKE holds for the rest: 0.75 and more for the same icon, 0.58 at most for others
ON_IT = 0.1  # s from the small icon to the press, for the game to notice the cursor there

# While a move is aimed, the red cells turn to the cursor within 0.1 s or so, and once the button is down only if it goes on to another
# cell; the move goes where they are when it is let go. A click presses 0.02 s after the cursor has come: often too soon. A drag presses after 0.08 s:
# they had turned to where it began, and followed to where it ended, in all 39 from one cell to another.
REST, MOST_REST = 0.5, 3.0  # s: as long as `point` rests, with which they had turned every time they did at all
# They turn only when the cursor comes to another cell. The game keeps the last one, in a white bracket, while the cursor is away
# from the field: back on the same cell nothing turned, 7 times of 7; from another cell they turned every time. So go there by way of another.
BY_WAY = 90  # px to the side, a cell is some 73 wide
NOTICED = 0.2  # s there, unless `reach` waits for the user anyway: they turn within 0.1 s or so
SHORT = 30  # px: a drag that goes less far either way may stay in one cell. Three of 15 px and less on the kept cell turned nothing; those to another went 46 and more

# Whoever stands close enough to somebody or something gets buttons beside him: a thin grey line runs around each, dark on both sides.
AROUND = slice(150, 660)  # rows: the frames of the menus have such lines at 120
TALL, WIDE = 19, 60  # px from the line at the top to the one at the bottom, always; px of them looked at, the shortest have 69
CLEAR = 25  # grey levels between the line and what is above and below it: mostly 46 and more
WHOLE = 0.8  # share of the columns with both lines: 0.93 and more with a button, seldom above 0.55 without
LEFT = 0.35  # and of the line at the left end: 0.62 and more; 0.12 at most for the planks of a pier and for strips of news ("气血 +100")
LOOK = 0.3  # s to look after each step: buttons came up to 0.2 s after the key was let go
STEP, MOST_STEPS = 0.08, 15  # s a step takes unless said otherwise. Players' own were 0.06 to 0.15, up to 9 in a row
WAYS = ("w", "a", "s", "d", "w+a", "w+d", "s+a", "s+d")
# mean grey level: 4 at most at the darkest moment of 63 changes of place and beginnings of fights, 7.8 and more on walks in a town at night,
# which 10 took for black; 17 and more in caves
BLACK = 6
# s more to look for the end of a gathering ("E 采集"). Until then the button stays and only the hero moves, on 0.5 to 7% of the
# picture; it went 2.0 to 2.9 s after the key in 32 of them, and `same` has looked for 1.6 s and more by then.
GATHERING = 2.0
# Of some 180 walks in three recordings that were followed by a wait or the like, about 60 ran into a black screen: a fight, another
# place, a scene. In 23 of them the keys were still down; most others went black up to 1.0 s after they were let go.
MOST_LEGS = 12
AFTER = 1.0  # s to go on looking after the last leg
# It gets dark for a while before it is black. Twice in 112 walks the look ended in between, with 0.70 and 0.03 of the light that had
# been there: "走完了" was told with a picture that went black. So it was once after the last of the small steps, in 238. After the others there was 0.91 of it once, else 0.978 and more.
DIMMER = 0.95  # of the light: with less than that, look on
FADE = 0.7  # s for it to go black: from there it took 0.2 to 0.4 s mostly, 0.63 at most in 24 cases
LIT = 1.5  # s of light after the black, for a fight or a place to fade in: it took 0.2 to 1.5 s
# s to wait for that: mostly 0.4 to 3.7 s, once 5.8. In one of 366 walks lines came on the black screen, see LINES_AT, after 7.1 s; they and the
# next ones stood there for some 8 s each, with 2 s between them. So while there are any, this time does not run.
MOST_BLACK = 8.0

# The view goes with the hero, so when it stands still while a key is down, something is in his way, though he runs on the spot: in all
# 30 such legs that were looked at he was in the middle, or hidden there. Of 459 walks in four recordings, 103 had a leg that ended like that, 132 s in all, 53 of them with more legs to
# come; "走完了，画面变了 74%" did not say so, and in some he was hidden behind a roof. Tiles of 40 x 40 px without the writing at the edges, every 2nd px:
SCENE, TILES = np.s_[160:680:2, 200:1240:2], (13, 20, 26, 20)
PLAIN, FEW = 6, 12  # a tile with less in it than this does not tell; fewer tiles than this that tell are no picture of a place
SLIGHT = 0.35  # of what moving by 4 px each way would change: a tile with less has not moved
SWAY = (0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)  # the view shakes a little while he runs on the spot: without these 0.54 of the tiles at times
STOOD = 0.5  # share of the tiles, 0.1 s apart: 0.2 at most in 5328 of 5331 pairs with the view moving, 0.7 and more mostly with it at rest, by night too
STUCK = 0.3  # s of that up to the end of a leg. The view starts within 0.3 s of the key in 437 of 457 walks; up to 0.7 s when a place has just been entered

# Before some fights of the story the screen goes black and asks how to fight, in a box without the "v": "回合" in yellow, "即时" in
# red, always in these places. All of it is there from its first picture on.
TURNS, AT_ONCE = np.s_[484:510, 834:882], np.s_[524:550, 834:882]
# px of yellow and of red there: 104 to 150 and 108 to 113 in 20 such prompts, 0 in all other pictures as black above. Lit scenes
# can have as much of both, but there the mean above is 48 and more, with the prompt 0.3 at most: hence BLACK as well.
WRITTEN = 50
CHOICE = "出了战斗方式的选项，“回合”在 (858, 496)，“即时”在 (858, 536)，等人选，没有去点。"
# The window "获得" shows what one has been given. Mostly it stays until a key closes it, and no talk goes on before: reading a talk
# ran into it 99 times in 36 recordings and waited 577 s in all. It may also lie over an open box, where space closed it unseen, and
# twice it went by itself, after 1 s. Places on the two characters of its title, as in BRUSH; all of it is there from its first picture on.
GAINED = np.array([
    (626, 146, 626, 152), (631, 133, 631, 127), (651, 140, 657, 140), (635, 146, 635, 152), (630, 140, 630, 146), (645, 134, 645, 128),
    (649, 137, 655, 137), (652, 146, 652, 152), (642, 141, 636, 141), (629, 144, 629, 150), (645, 144, 639, 144), (623, 144, 617, 144),
    (653, 136, 659, 136), (627, 137, 627, 131), (651, 133, 651, 127), (624, 140, 624, 134),
])  # fmt: skip
ENTITLED = 125  # grey levels, as INKED: 237 and more in 4476 pictures with it, 16 at most in 63187 others of talks and 1207 from everywhere else
# The row of icons at the top right ("Tab", "B", "V" ...) is gone while somebody speaks and in the scenes in between, and comes back when
# the story lets go of the hero. Places on six of them, as in BRUSH, away from the red dots; they are the same where one more icon stands at the left.
ICONS = np.array([
    (851, 48, 845, 48), (858, 61, 858, 67), (873, 55, 873, 61), (919, 36, 913, 36), (937, 61, 937, 67), (988, 44, 982, 44),
    (1010, 65, 1010, 71), (1008, 25, 1008, 19), (1075, 32, 1069, 32), (1084, 61, 1084, 67), (1081, 25, 1081, 19), (1145, 52, 1145, 58),
    (1162, 22, 1168, 22), (1170, 58, 1170, 64), (1227, 61, 1227, 67), (1253, 49, 1253, 55),
])  # fmt: skip
SHOWN = 160  # grey levels, as INKED: 200 and more with them, 80 to 120 behind a page with a guide, 24 at most without, in 1544 readings of talks in 41 recordings
# s they have to stay. Three times in those readings the story went on after all, 0.12 to 0.5 s after they had come. After 1 s it never did,
# though 457 readings waited on, 1633 s in all; three times the hero ran into a fight, 1.4 to 2.9 s after they had come.
LET_GO = 1.0
# Two other icons are at the top right all through a fight, "手动" or "自动" and "×1" or "×2", also when it goes by itself and has no slips.
# Places on both, as in BRUSH, that are the same whatever is written there. They come on the black screen, the field is lit 0.3 s later.
FIGHT = np.array([
    (1126, 90, 1120, 90), (1133, 93, 1133, 99), (1132, 82, 1132, 88), (1109, 77, 1103, 77), (1124, 80, 1118, 80), (1120, 86, 1126, 86),
    (1109, 88, 1115, 88), (1136, 86, 1136, 92), (1202, 81, 1202, 75), (1192, 91, 1186, 91), (1201, 92, 1201, 98), (1185, 86, 1179, 86),
    (1194, 107, 1200, 107), (1194, 64, 1194, 58), (1165, 85, 1165, 79), (1172, 86, 1172, 92),
])  # fmt: skip
# grey levels, as INKED: 198 and more with them, 133 to 142 in one picture while they come or go, 8 at most without, in 1619 readings of
# talks in 45 recordings. A fight may begin with a talk: two of those did, within 0.5 s of the icons. After LET_GO nobody spoke; once somebody did 9 s
# into a fight, while the player waited. In the first and last pictures of 1449 walks and rows of small steps: 200 and more in the 112
# that ended in a fight, 8 at most in the others.
FIGHTING = 70
# Between two scenes a few lines may stand on the black screen, "十日后" for instance, for some 5 s with their fading; then it is black for 2 s and more.
# No box, so the player never got to see them, and a reading of a talk was often over before the talk went on. They are always in the
# middle: in 253 pictures of them, from 28 of 928 readings of talks in 23 recordings, their rows had it at 340.5 to 343 and their columns at 633 to 643. Above
# and below nothing was brighter than 2. Notices ("好感度增加") come to rest with it at 363, between two thin lines.
LINES_AT, DARK, LEGIBLE = slice(200, 480), 40, 100  # rows for them; grey levels: all else is darker, the writing brighter once it can be read
MIDDLE, OFF = (342, 639.5), (6, 9)  # row and column, and px beside it
RULED = 300  # px brighter than 25 in one row: 184 at most in those lines, 425 and more in the thin ones of a notice
# s: what stands there for longer is no reason to wait on. All 25 that were timed went by themselves, also the 6 during which space was pressed:
# 18 after 3.9 to 7.1 s, the others after 7.9 to 36.2 s, the longest with five lines, 5501 px brighter than LEGIBLE. None took more than
# 5 s and one more for every 153 px. With 10 s for all, readings were over in the middle of them, and the player pressed space.
STANDS, PACE = 10.0, 150  # and a second more for so many px
APART_BY = 8  # rows without writing from one line to the next, 36 or so


def inked(frame: np.ndarray, places: np.ndarray, up: int = 0) -> float:
    """How clearly the brushwork at these places is there, `up` px higher."""
    x, y, u, v = places.T
    return float(np.percentile(frame[y - up, x].mean(1) - frame[v - up, u].mean(1), 25))


def offering(frame: np.ndarray) -> bool:
    """Are there options above the box? One of the two lowest is not under the cursor."""
    return max(inked(frame, OPTION), inked(frame, OPTION, 40)) > OFFERED


def talking(frame: np.ndarray) -> bool:
    """Is the box of a talk open?"""
    return inked(frame, BRUSH) > INKED and not choosing(frame)


def arrow(frame: np.ndarray) -> bool:
    """Is there a "v" at the bottom right of an open box? Without one, something else may look like it."""
    c = frame[660:720, 1056:1098].astype(np.int16)
    g, warm = c.mean(2), c[:, :, 0] - c[:, :, 2]
    for column in TIP:
        x = column - 1056 + np.r_[-ARM, ARM]
        for tip in TIPS:
            y = tip - 660 - np.r_[ARM, ARM]
            low, dark, bright = np.percentile(g[y, x], (20, 10, 90))
            if low - np.percentile(np.r_[g[y - 6, x], g[y + 7, x]], 80) > V and bright - dark < EVEN and np.median(warm[y, x]) < WHITE:
                return True
    return False


def differ(a: np.ndarray, b: np.ndarray) -> bool:
    """Two pictures of an open box: is it another sentence, or another speaker?"""
    for part in TEXT, NAME:
        p, q = a[part].max(2) > INK, b[part].max(2) > INK
        if (p ^ q).sum() > OTHER * max(1, (p | q).sum()):
            return True
    return False


def closer(page: np.ndarray) -> np.ndarray:
    """The strips of a talk, one below the other, without the rows that say nothing."""
    each = page.reshape(-1, STRIP[0].stop - STRIP[0].start, *page.shape[1:])
    if len(each) > ROOMY:
        return np.vstack([closest(strip) for strip in each])
    said = each[SAID].copy()
    said[UNDER] = each[NAMED]
    return said.reshape(-1, *page.shape[1:])


def closest(strip: np.ndarray) -> np.ndarray:
    """One strip with the name beside the first line, no higher than its lines need."""
    said, name = strip[None][SAID][0].copy(), strip[None][NAMED][0]
    if (name.max(2) > INK).sum() > NAMELESS:
        ink = said[WORDS].max(2) > INK
        said = said[: next((h for h in LINES if ink[h:].sum() <= SPECK), len(said))]
        said[BESIDE] = name
    return np.vstack([said, np.full((BETWEEN, *said.shape[1:]), GROUND, said.dtype)])


def caption(frame: np.ndarray) -> np.ndarray | None:
    """The lines that stand in the middle of a black screen, as strips like those of a talk, two lines on each. None without any."""
    if max(frame[: LINES_AT.start].max(), frame[LINES_AT.stop :].max()) > DARK:
        return None
    light = frame[LINES_AT].max(2)
    (ys, xs), at = np.nonzero(light > LEGIBLE), LINES_AT.start
    if not len(ys) or (light > 25).sum(1).max() > RULED:
        return None
    if any(abs((v.min() + v.max()) / 2 + o - m) > off for v, o, m, off in zip((ys, xs), (at, 0), MIDDLE, OFF)):
        return None
    rows = np.unique(ys)
    lines = np.split(rows, np.flatnonzero(np.diff(rows) > APART_BY) + 1)
    out = np.zeros((-(-len(lines) // 2), STRIP[0].stop - STRIP[0].start, STRIP[1].stop - STRIP[1].start, 3), frame.dtype)
    for i, line in enumerate(lines):
        part = frame[line[0] + at - 2 : line[-1] + at + 3, STRIP[1]][:22]
        out[i // 2, 3 + i % 2 * 24 :][: len(part)] = part
    return out.reshape(-1, *out.shape[2:])


def stands(lines: np.ndarray) -> float:
    """For how many seconds at most such lines are waited for, see STANDS."""
    return STANDS + float((lines.max(2) > LEGIBLE).sum()) / PACE


def slips(frame: np.ndarray) -> bool:
    """Are the six slips at the bottom there? Not while a fight goes by itself, nor in close-ups."""
    g = frame[690:711].astype(np.int16).mean(2)
    for x in DOTS:
        dot, paper = g[6:21, x - 8 : x + 9], np.median(np.c_[g[:10, x - 24 : x - 16], g[:10, x + 16 : x + 24]])
        # In every picture of a fight: dot 1 or 2, number 238 and more, paper 93 to 97, or 195 to 197 if chosen.
        if np.percentile(dot, 30) > 15 or dot.max() < 200 or not (75 < paper < 115 or paper > 170):
            return False
    return True


def blue(frame: np.ndarray) -> int:
    """How much of the field is blue cells: the number of places, 4 px apart, where 32 x 20 px are nothing but blue."""
    r, g, b = np.moveaxis(frame[FIELD][::4, ::4].astype(np.int16), 2, 0)
    # On yellow sand the cells are (103 to 148, 132 to 175, 164 to 199), in a cave (51, 112, 187); the range of an enemy is purple.
    cell = (b - r > 35) & (b - g > 8) & (b > 110)
    # In orange firelight they are (76, 124, 128), darker in a shadow: b - r 39 to 61, b - g 1 to 10. That made 0 places; with this
    # there are CELL and more in 214 of 222 such pictures, the others show one cell or two. The glow around some fighters has the
    # same hue, but is brighter, b up to 255: with it 23 places at most, as before.
    cell |= (b - r > 28) & (b - r < 75) & (b - g > -3) & (b - g < 14) & (b > 70) & (b < 160)
    n = np.pad(cell.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return int((n[5:, 8:] - n[:-5, 8:] - n[5:, :-8] + n[:-5, :-8] == 40).sum())


def fight_over(frame: np.ndarray) -> bool:
    """Is it the page that comes after a fight?"""
    return any(min(frame[y, x].mean() for x, y in white) - max(frame[y, x].mean() for x, y in dark) > APART for white, dark in DRAGONS)


def fight_lost(frame: np.ndarray) -> bool:
    """Is it one of the two pages that come after a lost fight?"""
    return any(inked(frame, places) > WRITING for places in LOST)


def counted(a: np.ndarray, b: np.ndarray) -> bool:
    """Two pictures of that page: are the numbers others?"""
    p, q = (f[NUMBERS, 625:690].min(2) > 200 for f in (a, b))
    return int((p ^ q).sum()) > COUNTED


def amount(frame: np.ndarray) -> np.ndarray | None:
    """The field with the number in the box that asks how many, None without that box."""
    for x, y in AMOUNTS:
        if frame.shape[1] > AMOUNT[:, ::2].max() and frame.shape[0] > AMOUNT[:, 1::2].max() + y and inked(frame, AMOUNT + (x, y, x, y)) > ASKED:
            return frame[285 + y : 304 + y, 601 + x : 752 + x].astype(np.int16)
    return None


def selected(field: np.ndarray) -> bool:
    """Is the number in it selected, to be typed over?"""
    return int((field[:, :, 2] - field[:, :, 0] > 60).sum()) > SELECTED


def caret(field: np.ndarray) -> bool:
    """Is the caret to be seen in it?"""
    return bool((field.min(2) > BRIGHT).sum(0).max() >= CARET)


def another_amount(a: np.ndarray, b: np.ndarray) -> bool:
    """Two pictures: does that box have another number in b, or has its field been clicked into, to type there?"""
    p, q = amount(a), amount(b)
    if p is None or q is None:
        return False
    before, after = selected(p), selected(q)
    if not before and (after or caret(q) and not caret(p)):
        return True
    p, q = p.min(2), q.min(2)
    if before and not after:
        p, q = 255 * (p > BRIGHT), 255 * (q > BRIGHT)
    differ_by = []
    for by in (-1, 0, 1):
        d = np.abs(p - np.roll(q, by, 1))[:, 1:-1] > DIGIT
        differ_by.append(int(d[:, d.sum(0) < CARET].sum()))
    return min(differ_by) > OTHER_NUMBER


def another_count(a: np.ndarray, b: np.ndarray) -> bool:
    """Two pictures of one of the pages in COUNTS: are its numbers others, or is another point of the meridian chosen?"""
    for places, parts in COUNTS:
        if all(f.shape[1] > places[:, ::2].max() and f.shape[0] > places[:, 1::2].max() and inked(f, places) > TITLED for f in (a, b)):
            return any(int((np.abs(a[part].min(2).astype(np.int16) - b[part].min(2)) > DIGIT).sum()) > OTHER_NUMBER for part in parts)
    return False


def on_switch(frame: np.ndarray, x: float, y: float) -> bool:
    """Is the button "快速升级" there, and (x, y) on it?"""
    rows, columns = SWITCH
    return (rows.start <= y < rows.stop and columns.start <= x < columns.stop and frame.shape[0] >= 720 and frame.shape[1] >= 1280
            and inked(frame, QUICK) > LABELLED)  # fmt: skip


def switched(frame: np.ndarray, x: float, y: float) -> bool | None:
    """Is it on? From a picture with the cursor on it at (x, y); None if the cursor is not there."""
    c = frame[YELLOW].astype(np.int16)
    if np.median(c[:, :, 0] - c[:, :, 2]) < UNDER_IT:
        return None
    x, y = round(x), round(y)
    return bool((frame[y - 7 : y + 24, x - 7 : x + 26].min(2) > 215).sum() > ICON)


def edge(frame: np.ndarray, x: float, y: float) -> float:
    """How much of the line around a small icon is there, for the best square with (x, y) inside: the least of its three sides."""
    return square(frame, x, y)[0]


def square(frame: np.ndarray, x: float, y: float) -> tuple[float, int, int]:
    """The same, and the middle of that square."""
    x, y = round(x), round(y)
    if not (SIDE + 2 <= x < frame.shape[1] - SIDE - 2 and SIDE + 2 <= y < frame.shape[0] - SIDE - 2):
        return 0.0, x, y
    g = frame[y - SIDE - 2 : y + SIDE + 3, x - SIDE - 2 : x + SIDE + 3].astype(np.int16).mean(2)
    line, black = (g > 80) & (g < 135), g < 25
    left, top, bottom = (np.zeros_like(line) for _ in range(3))
    left[:, 2:], top[2:], bottom[:-2] = line[:, 2:] & black[:, :-2], line[2:] & black[:-2], line[:-2] & black[2:]
    best, u, v = max(
        (float(min(left[v + 4 : v + 44, u].mean(), top[v, u + 4 : u + 30].mean(), bottom[v + SIDE, u + 4 : u + 30].mean())), u, v)
        for v in range(6, SIDE - 1) for u in range(6, SIDE - 1)
    )  # fmt: skip
    return best, x - SIDE - 2 + u + SIDE // 2, y - SIDE - 2 + v + SIDE // 2


def covered(frame: np.ndarray, x: float, y: float) -> tuple[float, int, int]:
    """As `square`, for a small icon with what is told about a move on top of all of it or of a part, see COVERED."""
    x, y = round(x), round(y)
    if not (SIDE + 2 <= x < frame.shape[1] - SIDE - 2 and SIDE + 2 <= y < frame.shape[0] - SIDE - 2):
        return 0.0, x, y
    g = frame[y - SIDE - 2 : y + SIDE + 3, x - SIDE - 2 : x + SIDE + 3].astype(np.int16).mean(2)
    sides = []
    for g, far in ((g, False), (g, True), (g.T, False), (g.T, True)):  # left, right, top, bottom
        out = np.roll(g, -2 if far else 2, 1)
        line = (g >= FAINT[0]) & (g <= FAINT[1]) & (out < NIGHT) | (g > 80) & (g < 135) & (out < 25)
        plain = line | (g <= WRITTEN) & (out <= WRITTEN)
        n, of = (np.pad(a.cumsum(0), ((1, 0), (0, 0))) for a in (line, plain))
        at = np.s_[6 + SIDE : 2 * SIDE - 1] if far else np.s_[6 : SIDE - 1]
        share = (n[50:90, at] - n[10:50, at]) / np.maximum(of[50:90, at] - of[10:50, at], 14)  # of 40 px; with fewer than 14 to go by it is less
        sides.append(share if len(sides) < 2 else share.T)
    best = np.sort(sides, axis=0)[:2].mean(0)
    v, u = np.unravel_index(best.argmax(), best.shape)
    return float(best[v, u]), x - SIDE - 2 + 6 + int(u) + SIDE // 2, y - SIDE - 2 + 6 + int(v) + SIDE // 2


def on_slip(seen: np.ndarray, x: float, y: float, frame: np.ndarray, under: bool = False) -> float:
    """How alike the small icon at (x, y) in `seen` and the icon on the slip below it in `frame` are, 1 for the same. `under`: it is
    covered in `seen`, and only what is not written on counts."""
    _, x, y = (covered if under else square)(seen, x, y)
    use = np.ones((35, 35), bool)
    if under:
        lit = seen[y - 18 : y + 19, x - 18 : x + 19].max(2) > GLYPH
        use = ~(lit[1:-1, 1:-1] | lit[:-2, 1:-1] | lit[2:, 1:-1] | lit[1:-1, :-2] | lit[1:-1, 2:])
        if use.mean() < 0.3:
            return 0.0

    def icon(f, x, y):
        p = f[y - 17 : y + 18, x - 17 : x + 18][use].astype(np.float32)
        return (p - p.mean()) / max(1.0, p.std())

    small = icon(seen, x, y)
    return max(float((small * icon(frame, x + ASIDE + i, ROW + j)).mean()) for i in range(-3, 4) for j in range(-3, 4))


def buttons(frame: np.ndarray) -> list[tuple[int, int]]:
    """The middles of the buttons beside the hero ("交谈", "E 采集"), from top to bottom."""
    g = frame[AROUND].astype(np.int16).sum(2)
    line = (g[1:-1] - g[:-2] > 3 * CLEAR) & (g[1:-1] - g[2:] > 3 * CLEAR)
    n = np.pad((line[:-TALL] & line[TALL:]).cumsum(1), ((0, 0), (1, 0)))
    full, found = n[:, WIDE:] - n[:, :-WIDE] >= WHOLE * WIDE, []
    for y in np.flatnonzero(full.any(1)):
        xs = np.flatnonzero(full[y])
        for part in np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1):
            x, middle = int(part[0] + part[-1] + WIDE) // 2, int(y) + 1 + TALL // 2 + AROUND.start
            a = g[y + 3 : y + TALL, max(0, part[0] - 9) : part[0] + 26]  # its left end
            upright = (a[:, 1:-1] - a[:, :-2] > 3 * CLEAR) & (a[:, 1:-1] - a[:, 2:] > 3 * CLEAR)
            if upright.mean(0).max() > LEFT and not any(abs(x - u) < WIDE and abs(middle - v) < TALL for u, v in found):  # a line may be 2 px thick
                found.append((x, middle))
    return found


def choosing(frame: np.ndarray) -> bool:
    """Does the game ask how to fight, "回合" or "即时"?"""
    if frame[: TURNS[0].start - 30].mean() >= BLACK:
        return False
    (r, g, b), (r2, g2, b2) = (np.moveaxis(frame[part], 2, 0) for part in (TURNS, AT_ONCE))
    yellow, red = (r > 150) & (g > 120) & (b < 90), (r2 > 150) & (g2 < 70) & (b2 < 70)
    return bool(min(yellow.sum(), red.sum()) > WRITTEN)


def gained(frame: np.ndarray) -> bool:
    """Is the window "获得" open?"""
    return inked(frame, GAINED) > ENTITLED


def let_go(frame: np.ndarray) -> bool:
    """Are the icons at the top right there, which are gone as long as a talk or a scene goes on?"""
    return inked(frame, ICONS) > SHOWN


def fighting(frame: np.ndarray) -> bool:
    """Are the two icons of a fight at the top right there? Also while it goes by itself; not on the pages that come after it."""
    return inked(frame, FIGHT) > FIGHTING


def ended(frame: np.ndarray) -> str:
    """Which page after a fight is there, in words, "" if none is. Nobody speaks before a click: of 35 such pages in 14
    recordings, 2 of them of lost fights, that were only watched until the next key or click, none went by itself. Two readings of talks waited 12 s before one."""
    if fight_over(frame):
        return "出了战斗结束的那一页，没有去点"
    return "打输了，出了战败的那一页，没有去点" if fight_lost(frame) else ""


def moved_on(frame: np.ndarray) -> str:
    """What shows that the game has gone on from a talk, in words, "" if nothing does."""
    if what := ended(frame):
        return what
    if fighting(frame):
        return "进了战斗"
    return "右上角那排图标又出来了" if let_go(frame) else ""


def unmoved(a: np.ndarray, b: np.ndarray) -> float:
    """Two pictures a moment apart: the share of the view that is where it was. People, grass and water that move by themselves are a
    small part of it. 0 where there is nothing to tell by, as on a black screen."""
    a, b = (f[SCENE].astype(np.int16).sum(2) for f in (a, b))

    def differs(c, d):
        return np.abs(c - d).reshape(TILES).mean((1, 3))

    own = differs(a, np.roll(a, 2, 1)) + differs(a, np.roll(a, 2, 0))
    tells = own > PLAIN
    if tells.sum() < FEW:
        return 0.0
    return max(float((differs(np.roll(a, by, (0, 1)), b) < SLIGHT * own)[tells].mean()) for by in SWAY)


def came_up(frame: np.ndarray) -> str:
    """What puts an end to a walk, in words, "" if nothing does."""
    if what := stage(frame):
        return {"talk": "对话框开了", "choice": "出了战斗方式的选项", "over": "出了战斗结束的那一页", "lost": "出了战败的那一页"}.get(what, "进了战斗")
    if frame.mean() < BLACK:  # first: the icons of a fight come on the black screen, and the field is still to be waited for
        return "画面黑了"
    return "进了战斗" if fighting(frame) else ""  # one that goes by itself has no slips


def stage(frame: np.ndarray) -> str:
    """What a fight shows: "over" when it was won, "lost", "talk", "choice" of how to fight, "blue" cells to walk to, "none" of them,
    or "" if the slips are not there."""
    if fight_over(frame):
        return "over"
    if fight_lost(frame):
        return "lost"
    if talking(frame):
        return "talk"
    if choosing(frame):
        return "choice"
    return "" if not slips(frame) else "blue" if blue(frame) >= CELL else "none"


class Kit(kit.Kit):
    waits = ("wait", "wait_turn")
    facts = {"对话框": "画面底部是不是开着对话框（一句话写在两端有灰白墨迹的暗底上，右下角多半有一个向下的白色小箭头，少数没有；人物说话时左边有头像和名字，旁白和提示没有；黑屏上问“回合”还是“即时”的不算）？"}

    @classmethod
    def see(cls, frame: np.ndarray) -> dict:
        return {"对话框": talking(frame)}

    def sheet(self, pages: list[np.ndarray]) -> Image.Image:
        """Talks closer together: only their pages are as wide as STRIP, whole pictures are wider. Nothing is cut off them: the
        name is the same in two talks by one speaker."""
        talk = STRIP[1].stop - STRIP[1].start
        pages = [closer(p) if p.shape[1] == talk else p for p in pages]
        return strips(pages, whole={p.shape for p in pages if p.shape[1] == talk})

    def mark(self) -> np.ndarray:
        """With the caret in the box that asks how many, if there is one: it blinks."""
        f, end = self.win.capture(), self.win.now() + BLINK
        while (field := amount(f)) is not None and not selected(field) and not caret(field) and self.win.now() < end:
            self.win.sleep(0.05)
            f = self.win.capture()
        return f

    def same(self, a, b) -> bool:
        """A click that made the numbers after a fight jump to their end did something, little as it changes. So did a key after
        which the button beside the hero goes: what it was for has been gathered. And so did one that made it another amount, or
        spent points on one of the pages in COUNTS."""
        if another_amount(a, b) or another_count(a, b):
            return False
        if counted(a, b) and fight_over(a) and fight_over(b):
            self.win.sleep(0.2)
            if not counted(b, self.win.capture()):
                return False
        if not super().same(a, b):
            return False
        return not (buttons(a) and (not buttons(b) or self._until(lambda f: not buttons(f), GATHERING)))

    def tools(self) -> list[Tool]:
        by_way = f"战斗里底部招式栏露着时，指战场上的地方会先经过左边或右边 {BY_WAY} 像素处，再移到 (x, y)。"
        switch = "点武学页的“快速升级”时，点之前、之后各把鼠标停在按钮上看一眼有没有圆形图标，报告它打开了、关掉了还是没有变。"
        more = {"click": switch, "point": by_way, "drag": f"战斗里底部招式栏露着时，在战场上横竖都不到 {SHORT} 像素的短拖，会先到起点左边或右边 {BY_WAY} 像素处停一下再拖。"}
        return [
            *(replace(t, description=t.description + more.get(t.name, "")) for t in super().tools()),
            Tool("read_dialogue", "翻对话",
                 f"从眼前这一句起，用空格把对话一句句往下翻，每句的说话人和文字都拼在一张图里给你看，放满一张就停：都是一行的约 48 句，两行的约 27 句（名字在文字左边，头像只露一部分；超过 {ROOMY} 句时排得更紧，名字和第一行并排，两句之间有细蓝线），没有头像的旁白也算一句，右下角没有小箭头的也算。只在对话框开着时才按空格。"
                 f"对话框不见了就等下一个，等满 wait 秒（不填是 4，最多 {MAX_WAIT:g}）还没有就停；翻过话、或黑屏上出过字以后，右上角那排图标（Tab、B、V 等）又出来满 {LET_GO:g} 秒，或进了战斗（自动的也认）满 {LET_GO:g} 秒，就不再等，并说明是哪一种。战斗结束或战败的那一页在画面上满 {LET_GO:g} 秒，也停并说明，不去点；一句都没翻到、开始时它已经在，也一样。按了空格还是同一句也会停，比如出了选项；没有小箭头又带选项的提示，一次空格也不按就停。过场时黑屏正中出的字（如“十日后”）也按先后排在图里，不算句数，会报告有几段；字在时不计时（一段最多等十几秒到约五十秒，字越多越久），收起后重新等 wait 秒。剧情战前黑屏上出了“回合”“即时”的选项，马上停，不去点。出了“获得”窗口也马上停，不按键去关，窗口留在画面上。"
                 "会报告翻了几句、为什么停。两句之间的过场和一闪而过的提示不留画面。",
                 {"wait": NUM}, lambda a: self.read_dialogue(a.get("wait", 4)), [], move=True),
            Tool("wait_turn", "等轮到",
                 f"战斗里用：不按键也不点，让战斗自己走，直到下面一样出现就停：可走的蓝格亮起来并停稳（约半秒；地上光影一直在变时，镜头停住 {SETTLED:g} 秒）；战斗结束的那一页；战败的那一页（会报告打输了，快捷动作停在这一步）；对话框；剧情战前“回合”“即时”的选项；“获得”窗口（不去关）；黑屏正中出的字（不等它收起）；"
                 f"招式栏在、没有蓝格、战场停住 {STILL:g} 秒没有动静（比如人已走到位，或在等人选方向、点目标、调息）。"
                 f"等满 seconds 秒（不填是 20，最多 {MOST_TURN:g}）还没有就算没等到；期满时这几样（招式栏那一样除外）刚露出来、还没停稳，会再看最多 {COMING:g} 秒。会报告等了多久、为什么停。"
                 "pictures 是途中留几张画面给你看（不填是 4，最多 12）。",
                 {"seconds": NUM, "pictures": INT}, lambda a: self.wait_turn(a.get("seconds", 20),a.get("pictures", 4)), [], move=True),
            Tool("swap_move", "换招式",
                 "战斗里用：鼠标停在招式图标 (x, y) 上，等上方冒出同类招式的小图标，再直接移到小图标 (to_x, to_y) 上左键点一下，中间鼠标不离开。"
                 "点之前会看 (to_x, to_y) 处有没有小图标的方框，没有就不点；被半透明的说明框盖住的（心法、轻功）也认。会报告点没点、换没换成：点后小图标换成了另一个，或底部的招式图标换成了点的那个，都算换成；没换成算没做成。"
                 "留两张画面：点之前，和最后鼠标还在那里时；小图标被说明框盖住时，第二张是鼠标离开以后的。",
                 {"x": NUM, "y": NUM, "to_x": NUM, "to_y": NUM}, lambda a: self.swap_move((a["x"], a["y"]), (a["to_x"], a["to_y"])), move=True),
            Tool("rest_click", "停稳再点",
                 f"先把鼠标移到左边或右边 {BY_WAY} 像素处，再移到 (x, y)，停 rest 秒（不填是 {REST:g}，0.1 到 {MOST_REST:g}），中间不离开，再在原处左键点一下。用在要等画面跟上鼠标才能点的地方，比如战斗里选招式方向的红格。"
                 "留一张按下之前的画面，会报告画面变了多少。它不认红格，转没转过来、招放没放出去要看画面。停着时用户动了鼠标就不点，算没做成。",
                 {"x": NUM, "y": NUM, "rest": NUM}, lambda a: self.rest_click(a["x"], a["y"], a.get("rest", REST)), ["x", "y"], move=True),
            Tool("step_to_button", "走近",
                 f"朝一个方向一小步一小步地走，每步按 seconds 秒（不填是 {STEP:g}，最多 0.3）就松开，看 {LOOK:g} 秒；人旁边一冒出黑底细灰框的按钮（交谈、开启、采集之类）就停，并报告有几个、各在哪里，不去点。"
                 f"最多走 steps 步（不填是 6，最多 {MOST_STEPS}），走完还没有就算没做成。按钮露了一下又没了、对话框开了、画面黑了、进了战斗（自动的也认），也马上停。"
                 f"画面黑了会等它亮起来 {LIT:g} 秒（黑着最多等 {MOST_BLACK:g} 秒），所以给你看的是黑过以后的画面，亮起来是战斗也会说明。黑屏正中出了字就等它收起，字在时不计时，一段最多等十几秒到约五十秒，字越多越久；字按先后留在图里，会报告有几段。走完时画面正在变暗，会再多看最多 {FADE:g} 秒。"
                 "开始时按钮已经在、对话框开着或在战斗里，就一步不走。",
                 {"key": {**STR, "enum": list(WAYS)}, "steps": INT, "seconds": NUM},
                 lambda a: self.step_to_button(a["key"], a.get("steps", 6), a.get("seconds", STEP)), ["key"], move=True),
            Tool("walk", "连着走",
                 f"按 legs 里的顺序一段接一段地走，每段朝 key 按住 seconds 秒，中间不停；最多 {MOST_LEGS} 段，一共最多 {MAX_HOLD:g} 秒。途中一直看着画面：画面黑了（换地方、开战、过场）、对话框开了、出了战斗方式的选项、进了战斗（自动的也认），就马上松开键，后面的不走；开始时就是这样，一步也不走。"
                 f"走完再看 {AFTER:g} 秒有没有这几样，那时画面正在变暗就再多看最多 {FADE:g} 秒。画面黑了会等它亮起来 {LIT:g} 秒（黑着最多等 {MOST_BLACK:g} 秒），所以给你看的是黑过以后的画面，亮起来是战斗也会说明；开始时就黑着也这样等，但一步不走。黑屏正中出了字就等它收起，字在时不计时，一段最多等十几秒到约五十秒，字越多越久；字按先后留在图里，会报告有几段。"
                 "会报告每段画面变了多少、停在哪一段、为什么停；没走完算没做成。"
                 f"视野平时跟着人走：一段走到最后，视野有 {STUCK:g} 秒以上没动（多半是被挡住了），会报告从第几秒起没有再动。它不认路，这时也照样走下一段；stop_when_stuck 为 true 时，后面的段就不走了，算没走完。each_picture 为 true 时，每段走完留一张画面。",
                 {"legs": {"type": "array", "items": {"type": "object", "properties": {"key": {**STR, "enum": list(WAYS)}, "seconds": NUM}, "required": ["key", "seconds"]}},
                  "each_picture": {"type": "boolean"}, "stop_when_stuck": {"type": "boolean"}},
                 lambda a: self.walk([(leg["key"], leg["seconds"]) for leg in a["legs"]], a.get("each_picture", False), a.get("stop_when_stuck", False)), ["legs"], move=True),
        ]  # fmt: skip

    def click(self, x: float, y: float, button: str = "left", double: bool = False, seconds: float = 0) -> Report:
        """On "快速升级" with a look before and after, the cursor resting there: nothing else shows what the click did, see QUICK."""
        if button != "left" or not on_switch(self.win.capture(), x, y):
            return super().click(x, y, button, double, seconds)
        was = switched(self.win.point(x, y, NOTICED), x, y)
        rep = super().click(x, y, button, double, seconds)
        now = switched(self.win.point(x, y, NOTICED), x, y)
        icon = "有圆形图标" if now else "没有圆形图标"
        if now is None:
            what = "没看清鼠标旁有没有圆形图标，不知道“快速升级”开没开。"
        elif was is None:
            what = f"“快速升级”现在{'开' if now else '关'}着：鼠标旁{icon}。点之前没看清。"
        elif was == now:
            what = f"“快速升级”没有变，还是{'开' if now else '关'}着：点之前、之后鼠标旁都{icon}。"
        else:
            what = f"“快速升级”{'打开' if now else '关掉'}了：现在鼠标旁{icon}，点之前{'没有' if now else '有'}。"
        return replace(rep, text=f"{rep.text}{what}", acted=None not in (was, now) and was != now)

    def step_to_button(self, key: str, steps: int = 6, seconds: float = STEP) -> Report:
        """Small steps, not one long one: whoever walks past somebody has the button for 0.06 to 0.2 s only."""
        if key not in WAYS:
            return Report(f"没有走：方向只能是 {'、'.join(WAYS)}。", ok=False)
        before = self.win.capture()
        if (what := stage(before)) or fighting(before):  # the buttons stay beside an open talk
            return Report("没有走：" + (CHOICE if what == "choice" else "对话框开着，或者在战斗里。"), ok=False)
        if found := buttons(before):
            return Report(f"没有走：按钮已经在了，{self._places(found)}。", acted=True)
        steps, seconds = max(1, min(MOST_STEPS, steps)), max(0.03, min(0.3, seconds))
        for n in range(1, steps + 1):
            self.win.tap(key, round(seconds * 1000))
            seen, end, f, light = False, self.win.now() + LOOK, before, 0.0
            while self.win.now() < end:
                self.win.sleep(0.05)
                f = self.win.capture()
                light = max(light, f.mean())
                if f.mean() < BLACK:  # at once: it lasted 0.24 to 0.5 s in 8 of these walks, and may be over at the end of the look
                    break
                found = buttons(f)
                seen = seen or bool(found)
            walked = f"朝 {key} 走了 {n} 步，每步 {seconds:g} 秒。"
            if why := came_up(f):
                return self._no_button(walked, why)
            if found:
                return Report(f"{walked}按钮出来了，{self._places(found)}。", acted=True)
            if seen:
                return Report(f"{walked}最后一步里按钮露了一下又没了，停在这里。", ok=False)
        told = self._difference(before)
        if why := self._dimmed(light):
            return self._no_button(walked, why)
        return Report(f"{walked}没有等到按钮。{told}", ok=False)

    def _no_button(self, walked: str, why: str) -> Report:
        lines: list[np.ndarray] = []
        if why == "画面黑了":
            why += self._lit(lines)
            self.settle()
        return Report(f"{walked}{why}。停在这里，没有等到按钮。", lines, ok=False)

    def walk(self, legs: list[tuple[str, float]], each: bool = False, careful: bool = False) -> Report:
        """One leg after the other, without a stop between them, for as long as nothing comes up. `careful`: nor after a leg that
        ended with something in the way, see STUCK."""
        if not 0 < len(legs) <= MOST_LEGS:
            return Report(f"没有走：要有 1 到 {MOST_LEGS} 段，这里有 {len(legs)} 段。", ok=False)
        if bad := next((key for key, _ in legs if key not in WAYS), ""):
            return Report(f"没有走：没有 {bad} 这个方向，只能是 {'、'.join(WAYS)}。", ok=False)
        legs = [(key, max(0.05, seconds)) for key, seconds in legs]
        if (total := sum(seconds for _, seconds in legs)) > MAX_HOLD + 1e-6:
            return Report(f"没有走：一共 {total:g} 秒，最多 {MAX_HOLD:g} 秒。", ok=False)
        seen, lines = [self.win.capture()], []  # at the beginning and after each leg; what was written on a black screen
        if why := came_up(seen[0]):
            if why == "画面黑了":  # another place comes after a talk: once, in 971 walks and small steps
                why += self._lit(lines)
                self.settle()
            return Report(f"没有走：开始时{why}。", lines, ok=False)
        down: list[str] = []
        stood: dict[int, float] = {}  # leg → s after which the view did not move any more
        old, held = seen[0], False
        try:
            for key, seconds in legs:
                keys = key.split("+")
                for k in [k for k in down if k not in keys]:
                    self.win.key_up(k)
                    down.remove(k)
                for k in [k for k in keys if k not in down]:
                    down.append(k)
                    self.win.key_down(k)
                start = moved = self.win.now()
                while not why and (left := start + seconds - self.win.now()) > 0:
                    self.win.sleep(min(0.1, left))
                    if left > 0.2:  # looking takes time, and the leg is to end when it should
                        f = self.win.capture()
                        why = came_up(f)
                        old, moved = f, self.win.now() if unmoved(old, f) < STOOD else moved
                went = min(seconds, self.win.now() - start)
                if why:
                    break
                seen.append(self.win.capture())
                if why := came_up(seen[-1]):
                    break
                old, moved = seen[-1], self.win.now() if unmoved(old, seen[-1]) < STOOD else moved
                if self.win.now() - moved > STUCK - 0.01:
                    stood[len(seen) - 1] = moved - start
                    if held := careful and len(seen) <= len(legs):
                        break
        finally:
            for k in down:
                self.win.key_up(k)
        done, end, light = len(seen) - 1, self.win.now() + AFTER, 0.0
        while not why and self.win.now() < end:
            self.win.sleep(0.1)
            f = self.win.capture()
            why, light = came_up(f), max(light, f.mean())
        why = why or self._dimmed(light)
        still = {i: f"，从 {s:.1f} 秒起视野没有再动" if s > 0.05 else "，整段视野没有动" for i, s in stood.items()}
        told = [f"{i} {key} {seconds:g} 秒，画面变了 {changed(a, b):.0%}{still.get(i, '')}" for i, ((key, seconds), a, b) in enumerate(zip(legs, seen, seen[1:]), 1)]
        if held:
            told.append("后面的段没有走")
        elif done < len(legs):
            told.append(f"{done + 1} {legs[done][0]} 走到 {went:.1f} 秒停下")
        text = f"{'走完了' if done == len(legs) else '没走完'}，一共 {len(legs)} 段：{'；'.join(told)}。"
        if why:
            text += f"{why}{self._lit(lines) if why == '画面黑了' else ''}。"
            self.settle()
        return Report(text, [*(seen[1:] if each else []), *lines], ok=done == len(legs), stop=why, acted=bool(why))

    def _dimmed(self, light: float) -> str:
        """The look is over, `light` was the brightest in it: if it is getting dark, what comes of that, as `came_up` says it."""
        end = self.win.now() + FADE
        while (f := self.win.capture()).mean() < DIMMER * light:
            if (why := came_up(f)) or self.win.now() >= end:
                return why
            self.win.sleep(0.05)
        return ""

    def _lit(self, lines: list[np.ndarray]) -> str:
        """Wait until the screen has been light again for a while. What there is to see then, in words. What is written on the
        black screen meanwhile is put on `lines`."""
        start = dark = self.win.now()  # dark: when nothing was written there yet, or was last
        since = begun = None
        while True:
            self.win.sleep(0.1)
            f, now = self.win.capture(), self.win.now()
            if (what := came_up(f)) == "画面黑了":
                since, begun = None, self._written(f, now, begun, lines)
                if begun is not None and now - begun < stands(lines[-1]):
                    dark = now
                if now - dark < MOST_BLACK:
                    continue
                text = f"，等了 {now - start:.1f} 秒还没有亮"
            else:
                since, begun = now if since is None else since, None
                if what not in ("对话框开了", "出了战斗方式的选项") and now - since < LIT:
                    continue
                text = f"，{since - start:.1f} 秒后亮了" + (f"，{what}" if what else "")
            return text + (f"，黑屏正中出过 {len(lines)} 段字，按先后留在图里（底是全黑的）" if lines else "")

    @staticmethod
    def _written(f: np.ndarray, now: float, begun: float | None, told: list[np.ndarray]) -> float | None:
        """Put the lines on a black screen on `told`, each once. `begun`: when those came that were there a moment ago; returns it for now."""
        if (lines := caption(f)) is None:
            return None
        if begun is None:
            told.append(lines)
            return now
        if lines.sum() > told[-1].sum():  # they fade in, and out again
            told[-1] = lines
        return begun

    @staticmethod
    def _places(found: list[tuple[int, int]]) -> str:
        return f"有 {len(found)} 个，从上到下在 " + "、".join(f"({x}, {y})" for x, y in found)

    def swap_move(self, a: tuple[float, float], b: tuple[float, float]) -> Report:
        """`point` and then `click` cannot do it: the cursor goes back to the user in between, and the small icon with it."""
        win, hands, before = self.win, self.win.hands, self.win.capture()
        if not (self._inside(before, *a) and self._inside(before, *b)):
            return Report("没有点：有一处在画面外。", ok=False)
        win._ready()
        p, q = win._own(*a), win._own(*b)
        was, first, under = hands.reach(*p), before, False

        def there(f: np.ndarray) -> bool:
            nonlocal first, under
            first, under = f, edge(f, *b) <= EDGE
            return not under or covered(f, *b)[0] > COVERED

        try:
            if not self._until(there, 1.0):
                return Report(f"没有点：鼠标在 ({a[0]:g}, {a[1]:g}) 停了 1 秒，({b[0]:g}, {b[1]:g}) 处没有看到小图标。", [win.capture()], ok=False)
            was = self._go_on(was, p, q)
            win.sleep(ON_IT)
            seen = win.capture()
            if edge(seen, *b) <= EDGE and not (under and covered(seen, *b)[0] > COVERED):
                return Report("没有点：鼠标移过去时，小图标已经收起了。", [seen], ok=False)
            hands.button("left", *q, True)
            win.sleep(hands.brief)
            hands.button("left", *q, False)
            x, y = round(b[0]), round(b[1])
            inside = np.s_[y - 14 : y + 15, x - 14 : x + 15]
            other = not under and self._until(lambda f: edge(f, *b) > EDGE and changed(seen[inside], f[inside]) > OTHER_ICON or on_slip(seen, *b, f) > LIKE, 0.6)
            if under:
                win.sleep(hands.brief)  # as in `click`: the game has to see it go up before the cursor leaves
            pages = [seen, win.capture()]
        finally:
            hands.back(was)
        if under:  # what is told may cover the slip as well, until the cursor is gone
            other = self._until(lambda f: on_slip(first, *b, f, True) > LIKE, 1.0)
            pages[1] = win.capture()
            what = "底部的招式图标换成了点的那个，招式换过来了。" if other else "鼠标离开后 1 秒内，底部的招式图标没有换成点的那个，多半没换成。"
            return Report(f"鼠标停在 ({a[0]:g}, {a[1]:g})，认出说明框底下的小图标后点了 ({b[0]:g}, {b[1]:g})。{what}", pages, ok=other, acted=other)
        what = "招式换过来了。" if other else "0.6 秒内小图标没有换成另一个，底部的招式图标也没有换成点的那个，多半没换成。"
        return Report(f"鼠标停在 ({a[0]:g}, {a[1]:g})，冒出小图标后点了 ({b[0]:g}, {b[1]:g})。{what}", pages, ok=other, acted=other)

    def rest_click(self, x: float, y: float, rest: float = REST) -> Report:
        """`point` and then `click` cannot do it, for the same reason."""
        win, hands, before = self.win, self.win.hands, self.win.capture()
        if not self._inside(before, x, y):
            return Report(f"没有点：({x:g}, {y:g}) 在画面外。", ok=False)
        rest = max(0.1, min(MOST_REST, rest))
        with self._come_anew(x, y, before) as p:
            at = hands._cursor()
            win.sleep(rest)
            seen = win.capture()
            if hands.borrow and hands._cursor() != at:
                return Report(f"没有点：鼠标在 ({x:g}, {y:g}) 停着时，用户动了鼠标。", [seen], ok=False)
            hands.button("left", *p, True)
            win.sleep(hands.brief)
            hands.button("left", *p, False)
            win.sleep(hands.brief)  # as in `click`: the game has to see it go up before the cursor leaves
        return Report(f"鼠标在 ({x:g}, {y:g}) 停了 {rest:g} 秒，再点了一下，按下之前的画面留了一张。" + self._difference(before), [seen])

    def _rest_on(self, x: float, y: float, before: np.ndarray) -> np.ndarray:
        """On the field of a fight by way of another cell. Not only without blue cells: a night sky passes for some while a move is aimed."""
        if not (FIELD.start <= y < FIELD.stop and slips(before)):
            return super()._rest_on(x, y, before)
        with self._come_anew(x, y, before):
            self.win.sleep(REST)
            return self.win.capture()

    def drag(self, a: tuple[float, float], b: tuple[float, float], button: str = "left") -> Report:
        """A short one on the field of a fight begins after a stop on another cell, see BY_WAY."""
        before = self.win.capture()
        if max(abs(a[0] - b[0]), abs(a[1] - b[1])) < SHORT and self._inside(before, *a) and FIELD.start <= a[1] < FIELD.stop and slips(before):
            self.win.point(self._aside(a[0], before), a[1], NOTICED)
        return super().drag(a, b, button)

    @staticmethod
    def _aside(x: float, frame: np.ndarray) -> float:
        return x + (BY_WAY if x < frame.shape[1] / 2 else -BY_WAY)

    @contextmanager
    def _come_anew(self, x: float, y: float, before: np.ndarray):
        """The cursor on (x, y) by way of another cell, see BY_WAY, and back to the user in the end. Gives the place in the window."""
        win, hands = self.win, self.win.hands
        win._ready()
        p, aside = win._own(x, y), win._own(self._aside(x, before), y)
        was = hands.reach(*aside)
        try:
            if not hands.borrow:
                win.sleep(NOTICED)
            was = self._go_on(was, aside, p)
            yield p
        finally:
            hands.back(was)

    def _go_on(self, was, p: tuple[int, int], q: tuple[int, int]):
        """Take the cursor from p, where `reach` has put it, to q. Returns where it was before, for `back`."""
        hands = self.win.hands
        now = hands.reach(*q)  # waits until the user leaves the mouse alone, with the cursor still on the first place
        if was and now:  # and what the user has moved it by is not lost
            was = tuple(w + n - h for w, n, h in zip(was, now, hands._screen(*p)))
        return was

    def _until(self, there, seconds: float) -> bool:
        """Watch until `there` says yes to a picture; False if it does not for so long."""
        end = self.win.now() + seconds
        while self.win.now() < end:
            self.win.sleep(0.05)
            if there(self.win.capture()):
                return True
        return False

    def wait_turn(self, seconds: float = 20, pictures: int = 4) -> Report:
        """Until the player is asked for something. Twelve others in a row once took 15 s."""
        seconds, pictures, every = max(1.0, min(MOST_TURN, seconds)), max(0, min(12, pictures)), 0.5
        start = since = at = rests = self.win.now()  # rests: since when the view stands, whatever the light does
        old, seen, on_the_way, why = None, "", [], ""  # old: the field a moment ago (at), seen: what it showed when it last moved
        while not why:
            self.win.sleep(0.1)
            f, now = self.win.capture(), self.win.now()
            if now - start >= every * (len(on_the_way) + 1):
                on_the_way.append(f)
                if len(on_the_way) == SHOTS:
                    on_the_way, every = on_the_way[1::2], 2 * every
            # A fight of the story may end without its page: twice in 554 of these waits, with lines on the black screen and with the window
            # "获得". The waits went on for 21 s and 16 s after these had come. In none of the others was there anything like either, see ENTITLED: 34 at most.
            what = stage(f) or ("gained" if gained(f) else "lines" if caption(f) is not None else "")
            if old is None or what != seen or changed(old[FIELD], f[FIELD]) > MOVED:
                if old is None or what != seen or unmoved(old, f) < STOOD:
                    rests = now
                old, seen, since, at = f, what, now, now
            elif now - at >= LATELY:
                old, at = f, now
            still = now - since
            if what == "over" and still >= 1:  # what was won fades in
                why = "战斗结束的那一页出来了。"
            elif what == "lost" and still >= 1:
                why = "打输了，战败的那一页出来了，没有去点。"
            elif what == "talk" and still >= 0.3:
                why = "对话框开了。"
            elif what == "choice" and still >= 0.3:
                why = CHOICE
            elif what == "gained" and still >= 0.3:
                why = "出了“获得”窗口，没有按键去关。"
            elif what == "lines" and still >= 1:  # from the first that can be read to full brightness it takes 1 s
                why = "黑屏正中出了字，没有等它收起。"
            elif what == "blue" and (still >= 0.5 or now - rests >= SETTLED):  # the view has come to rest: cells can be clicked where they are seen
                why = "蓝格亮着，可以走动。"
            elif what == "none" and now - rests >= STILL:  # rests is never later than since
                why = f"没有蓝格，战场停住 {STILL:g} 秒没有动静。"
            elif now - start >= seconds + (COMING if what in ("over", "lost", "talk", "choice", "gained", "lines", "blue") else 0):
                break
        n = min(pictures, len(on_the_way))
        pages = [on_the_way[(i + 1) * len(on_the_way) // (n + 1)] for i in range(n)]
        return Report(f"等了 {now - start:.1f} 秒。{why or '没等到：没有蓝格停稳，没有结束页，也没有对话框。'}", pages, ok=bool(why), stop="打输了" if what == "lost" else "")

    def read_dialogue(self, wait: float = 4) -> Report:
        wait, told, count, height, on = max(0.5, min(MAX_WAIT, wait)), [], 0, 0, False  # told: strips, in their order; on: a key took the talk on, though the screen may end up as it was
        page = self._sentence(None, wait, told)
        if page is None:
            sheet, more = [np.vstack(told)] if told else [], self._captions(len(told))
            if what := self._instead():
                return Report(f"没有按键：{what}{more}", sheet, ok=False)
            if what := (moved_on if told else ended)(self.win.capture()):
                return Report(f"没有按键：没有看到对话框，{what}，没有再等。{more}", sheet, ok=False)
            return Report(f"没有按键：等了 {wait:g} 秒，没有看到对话框。{more}", sheet, ok=False)
        measured = 0  # of told, for the height
        while True:
            told.append(page[STRIP])
            count += 1
            height += sum(len(closest(strip)) for part in told[measured:] for strip in part.reshape(-1, *told[-1].shape))
            measured = len(told)
            if height + LONGEST > MOST:
                why = "一张图放满了，一次最多翻这么多，最后一句还开着，后面可能还有。"
                break
            if offering(page) and not arrow(page):  # nobody has tried what the key does there: it may choose
                why = "最后一句带着选项，没有小箭头，没有按空格，停在这一句。"
                break
            for _ in range(2):  # a key may get lost
                self.win.tap("space")
                following = self._sentence(page, wait, told)
                if following is not page:
                    on = True
                    break
            if following is None:
                if what := self._instead():
                    why = f"最后一句之后{what}"
                elif what := moved_on(self.win.capture()):
                    why = f"最后一句之后对话框关了，{what}，没有再等下一句。"
                else:
                    why = f"最后一句之后对话框关了，等了 {wait:g} 秒没有再出现。"
                break
            if following is page:
                why = "最后一句按了两次空格都没有变，停在这一句。"
                break
            page = following
        return Report(f"翻了 {count} 句。{why}{self._captions(len(told) - count)}", [np.vstack(told)], acted=on)

    @staticmethod
    def _captions(n: int) -> str:
        return f"黑屏上出过 {n} 段字，没有算在句数里，也按先后排在图里（底是全黑的）。" if n else ""

    def _instead(self) -> str:
        """What has come that ends the reading of a talk, in words, "" if there is just no box."""
        f = self.win.capture()
        if gained(f):
            return "出了“获得”窗口，没有按键去关。" + ("它后面的对话框还开着，那一句可能还没有翻到。" if talking(f) else "")
        return CHOICE if choosing(f) else ""

    def _sentence(self, old: np.ndarray | None, wait: float, told: list[np.ndarray]) -> np.ndarray | None:
        """The next sentence once it stands still, `old` itself if that one just stays, None if there is no box for so long, or at once if the game asks how to fight or the window "获得" is open.
        None as well once the page after a fight has been there for a while, and after a talk the icons or a fight: before one, these two tell nothing,
        unless there were lines on a black screen: the story goes on then. In 14 of 16 such cases in 56 recordings the talk came without the icons; in the other two they came, and nobody spoke.
        What stands on a black screen in between is put on `told`, and the time to wait begins anew when it has gone.
        Notices ("好感度增加") drift up through the box for half a second: 0.49 and more of the ink differs from one look to the next."""
        start = seen = moving = held = self.win.now()  # held: when nothing of `over` was last there
        over = ended if old is None else moved_on
        last = None  # the picture before, if it had a new sentence
        begun = None  # when the lines on the black screen came that are still there
        while True:
            self.win.sleep(0.1)
            f, now = self.win.capture(), self.win.now()
            if gained(f):  # even over an open box: space would close it before anybody has seen it
                return None
            # Should the box be lost for a moment before something pale: that once made nine sentences of one, when it was known by
            # its "v". While the old sentence stands there, the box is open.
            if not talking(f) and (old is None or differ(old, f)):
                old = last = None  # whatever comes now is new, even with the same words
                if not over(f):
                    held = now
                begun = self._written(f, now, begun, told)
                over = moved_on if told else over
                if begun is not None and now - begun < stands(told[-1]):
                    seen = now
                if now - seen >= wait or choosing(f) or now - held >= LET_GO:  # no talk comes before the player has chosen
                    return None
                continue
            seen = held = now
            if old is not None and not differ(old, f):
                if now - start >= 1.5:
                    return old
                last = None
            elif last is None:
                last, moving = f, now
            elif not differ(last, f) or now - moving >= 3:  # s, should it never stand still
                return f
            else:
                last = f
