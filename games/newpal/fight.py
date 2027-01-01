"""Is this a fight that waits for a command? Then round buttons lie along the edges of the screen, always the same ones in the same places.
And is it won? Then a scroll says "战斗胜利", and below it others with what it has brought."""

from __future__ import annotations

import numpy as np

# Eight points (x, y, red, green, blue) on each of four buttons: 物品, 法術, 防禦, 投擲. They were the same in fights by day and night, in
# caves, with one hero and with three.
POINTS = np.array([
    (515, 89, 205, 153, 57), (519, 107, 205, 125, 41), (509, 118, 74, 254, 238), (528, 125, 131, 254, 246),
    (511, 128, 148, 254, 246), (539, 129, 115, 198, 189), (513, 130, 156, 254, 246), (508, 135, 189, 149, 82),
    (589, 88, 246, 214, 98), (572, 94, 180, 161, 106), (609, 95, 164, 129, 49), (603, 99, 255, 238, 213),
    (575, 114, 24, 157, 139), (619, 118, 57, 198, 180), (610, 125, 131, 254, 246), (613, 126, 82, 157, 148),
    (41, 348, 246, 214, 139), (44, 356, 222, 173, 74), (29, 364, 57, 254, 238), (61, 364, 57, 254, 238),
    (67, 368, 32, 125, 115), (61, 375, 65, 141, 131), (29, 376, 131, 246, 238), (55, 377, 131, 234, 222),
    (134, 429, 49, 254, 238), (128, 430, 57, 254, 238), (105, 437, 106, 254, 238), (107, 437, 90, 210, 197),
    (108, 437, 106, 254, 238), (129, 437, 106, 254, 238), (100, 440, 131, 254, 246), (112, 444, 156, 254, 246),
], np.int16)  # fmt: skip
ENOUGH = 16  # of them: in 706 pictures of 14 runs it was 27 (one button lit up) or all 32 in a fight, and 1 at most elsewhere
# The same for the scroll "战斗胜利": words and edge, then paper. In 30100 pictures of 3 runs all 24 were there after 39 fights, and 5 at most
# in all others, so half of them is in the middle.
VICTORY = np.array([
    (266, 179, 106, 72, 57), (267, 196, 74, 48, 32), (268, 168, 65, 48, 32), (270, 182, 115, 80, 49),
    (271, 193, 131, 97, 65), (291, 167, 139, 113, 90), (317, 164, 106, 72, 49), (344, 165, 115, 80, 49),
    (387, 195, 74, 48, 24), (389, 170, 123, 88, 65), (389, 201, 131, 97, 57), (391, 201, 115, 80, 57),
    (399, 183, 115, 80, 57), (399, 197, 115, 80, 57), (283, 173, 255, 250, 230), (285, 173, 255, 242, 213),
    (287, 179, 255, 250, 246), (295, 183, 255, 250, 230), (302, 181, 246, 242, 222), (307, 173, 255, 250, 213),
    (341, 204, 255, 250, 238), (351, 181, 255, 250, 205), (354, 201, 255, 250, 222), (376, 197, 255, 250, 213),
], np.int16)  # fmt: skip
HALF = 12
RESULT = slice(150, 345)  # rows in which the three scrolls lie that come up together: won, experience, money


def _like(f: np.ndarray, points: np.ndarray) -> int:
    there = f[points[:, 1], points[:, 0]].astype(np.int16)
    return int((np.abs(there - points[:, 2:]).max(1) <= 8).sum())


def waits(f: np.ndarray) -> bool:
    return _like(f, POINTS) >= ENOUGH


def won(f: np.ndarray) -> bool:
    """Does the scroll "战斗胜利" lie there in full? It fades first of the three."""
    return _like(f, VICTORY) >= HALF
