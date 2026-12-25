"""What the program knows about this game: the box of a talk, how to read a talk to its end, and when a fight waits for the player."""

from __future__ import annotations

import numpy as np

from pal_llm import kit
from pal_llm.kit import INT, MAX_WAIT, NUM, Report, Tool
from pal_llm.pictures import changed

# The white "v" at the bottom right of every talk bobs up and down; its tip is always in this column, in one of these rows.
TIP, TIPS = 1077, range(684, 706)
ARM = np.arange(7)  # px its two arms go up and outwards from the tip
V = 50  # grey levels between the "v" and what is around it: 76 and more in 1290 pictures of talks, 33 at most in 3680 others
TEXT, NAME = np.s_[600:660, 366:1010], np.s_[676:712, 180:310]
INK = 190  # the writing is brighter than this, what shines through the box is darker
OTHER = 0.35  # share of the ink that differs: 0.1 at most while a sentence stands there, 0.6 and more from one to the next
STRIP = np.s_[594:714, 130:1130]  # speaker and sentence
MOST = 12  # sentences at a time; as many strips fit on one sheet in full size

# A fight in which the player gives the orders has six slips at the bottom, each with its number on a black dot.
DOTS = (438, 518, 596, 674, 752, 834)
FIELD = np.s_[60:590]  # rows between the writing at the top and the slips
# Places where 32 x 20 px are all blue: 68 and more on one's turn, 13 at most while others act. Only the sky in one close-up had
# 47 to 66 for two seconds, with everything in motion.
CELL = 24
STILL = 3.5  # s without any movement. Others once took 2.9 s at speed x1, a fight that waits for an order stands still for good
LATELY = 0.5  # s between two looks at the field. Beams of light wander: 0.3 of the field in 17 s, with nobody moving
MOVED = 0.1  # of the field in that time: torches, glows and beams change 0.068 of it, whoever walks or strikes 0.2 and more
# The page after a fight has a white dragon on either side of the title: places on it, and beside it. What is told about an
# item may cover one of them.
DRAGONS = [
    (((360, 126), (360, 147), (387, 147), (414, 147), (432, 126), (432, 147)), ((360, 98), (387, 98), (378, 119), (369, 140))),
    (((855, 126), (846, 133), (873, 147), (900, 147), (927, 126), (927, 147)), ((864, 98), (882, 98), (873, 119), (873, 126))),
]
APART = 130  # grey levels between the two: 219 and more in 58 pictures of that page, 41 at most in 1749 others


def talking(frame: np.ndarray) -> bool:
    """Is the box of a talk open?"""
    g = frame[660:720, 1056:1098].astype(np.int16).mean(2)
    x = TIP - 1056 + np.r_[-ARM, ARM]
    for tip in TIPS:
        y = tip - 660 - np.r_[ARM, ARM]
        if np.percentile(g[y, x], 20) - np.percentile(np.r_[g[y - 6, x], g[y + 7, x]], 80) > V:
            return True
    return False


def differ(a: np.ndarray, b: np.ndarray) -> bool:
    """Two pictures of an open box: is it another sentence, or another speaker?"""
    for part in TEXT, NAME:
        p, q = a[part].max(2) > INK, b[part].max(2) > INK
        if (p ^ q).sum() > OTHER * max(1, (p | q).sum()):
            return True
    return False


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


def stage(frame: np.ndarray) -> str:
    """What a fight shows: "over", "talk", "blue" cells to walk to, "none" of them, or "" if the slips are not there."""
    if fight_over(frame):
        return "over"
    if talking(frame):
        return "talk"
    return "" if not slips(frame) else "blue" if blue(frame) >= CELL else "none"


class Kit(kit.Kit):
    waits = ("wait", "wait_turn")
    facts = {"对话框": "画面底部是不是开着人物对话框（左边有说话人的头像和名字，右下角有一个向下的白色小箭头）？"}

    @classmethod
    def see(cls, frame: np.ndarray) -> dict:
        return {"对话框": talking(frame)}

    def tools(self) -> list[Tool]:
        return [
            *super().tools(),
            Tool("read_dialogue", "翻对话",
                 f"从眼前这一句起，用空格把对话一句句往下翻，最多 {MOST} 句，每句的说话人和文字都拼在一张图里给你看。只在对话框开着时才按空格。"
                 f"对话框不见了就等下一个，等满 wait 秒（不填是 4，最多 {MAX_WAIT:g}）还没有就停。按了空格还是同一句也会停，比如出了选项。"
                 "会报告翻了几句、为什么停。两句之间的过场和一闪而过的提示不留画面。",
                 {"wait": NUM}, lambda a: self.read_dialogue(a.get("wait", 4)), [], move=True),
            Tool("wait_turn", "等轮到",
                 "战斗里用：不按键也不点，让战斗自己走，直到下面一样出现就停：可走的蓝格亮起来并停稳；战斗结束的那一页；对话框；"
                 f"招式栏在、没有蓝格、战场停住 {STILL:g} 秒没有动静（比如人已走到位，或在等人选方向、点目标、调息）。"
                 f"等满 seconds 秒（不填是 20，最多 {MAX_WAIT:g}）还没有就算没等到。会报告等了多久、为什么停。"
                 "pictures 是途中留几张画面给你看（不填是 4，最多 12）。",
                 {"seconds": NUM, "pictures": INT}, lambda a: self.wait_turn(a.get("seconds", 20),a.get("pictures", 4)), [], move=True),
        ]  # fmt: skip

    def wait_turn(self, seconds: float = 20, pictures: int = 4) -> Report:
        """Until the player is asked for something. Twelve others in a row once took 15 s."""
        seconds, pictures = max(1.0, min(MAX_WAIT, seconds)), max(0, min(12, pictures))
        start = since = at = self.win.now()
        old, seen, on_the_way, why = None, "", [], ""  # old: the field a moment ago (at), seen: what it showed when it last moved
        while not why:
            self.win.sleep(0.1)
            f, now = self.win.capture(), self.win.now()
            if now - start >= 0.5 * (len(on_the_way) + 1):
                on_the_way.append(f)
            what = stage(f)
            if old is None or what != seen or changed(old[FIELD], f[FIELD]) > MOVED:
                old, seen, since, at = f, what, now, now
            elif now - at >= LATELY:
                old, at = f, now
            still = now - since
            if what == "over" and still >= 1:  # what was won fades in
                why = "战斗结束的那一页出来了。"
            elif what == "talk" and still >= 0.3:
                why = "对话框开了。"
            elif what == "blue" and still >= 0.5:  # the view has come to rest: cells can be clicked where they are seen
                why = "蓝格亮着，可以走动。"
            elif what == "none" and still >= STILL:
                why = f"没有蓝格，战场停住 {STILL:g} 秒没有动静。"
            elif now - start >= seconds:
                break
        n = min(pictures, len(on_the_way))
        pages = [on_the_way[(i + 1) * len(on_the_way) // (n + 1)] for i in range(n)]
        return Report(f"等了 {now - start:.1f} 秒。{why or '没等到：没有蓝格停稳，没有结束页，也没有对话框。'}", pages, ok=bool(why))

    def read_dialogue(self, wait: float = 4) -> Report:
        wait, pages = max(0.5, min(MAX_WAIT, wait)), []
        page = self._sentence(None, wait)
        if page is None:
            return Report(f"没有按键：等了 {wait:g} 秒，没有看到对话框。", ok=False)
        while True:
            pages.append(page)
            if len(pages) == MOST:
                why = "一次最多翻这么多，最后一句还开着，后面可能还有。"
                break
            for _ in range(2):  # a key may get lost
                self.win.tap("space")
                following = self._sentence(page, wait)
                if following is not page:
                    break
            if following is None:
                why = f"最后一句之后对话框关了，等了 {wait:g} 秒没有再出现。"
                break
            if following is page:
                why = "最后一句按了两次空格都没有变，停在这一句。"
                break
            page = following
        return Report(f"翻了 {len(pages)} 句。{why}", [np.vstack([p[STRIP] for p in pages])])

    def _sentence(self, old: np.ndarray | None, wait: float) -> np.ndarray | None:
        """The next sentence once it stands still, `old` itself if that one just stays, None if there is no box for so long.
        Notices ("好感度增加") drift up through the box for half a second: 0.49 and more of the ink differs from one look to the next."""
        start = seen = moving = self.win.now()
        last = None  # the picture before, if it had a new sentence
        while True:
            self.win.sleep(0.1)
            f, now = self.win.capture(), self.win.now()
            if not talking(f):
                old = last = None  # whatever comes now is new, even with the same words
                if now - seen >= wait:
                    return None
                continue
            seen = now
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
