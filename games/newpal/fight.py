"""Is this a fight that waits for a command? Then round buttons lie along the edges of the screen, always the same ones in the same places."""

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


def waits(f: np.ndarray) -> bool:
    there = f[POINTS[:, 1], POINTS[:, 0]].astype(np.int16)
    return int((np.abs(there - POINTS[:, 2:]).max(1) <= 8).sum()) >= ENOUGH
