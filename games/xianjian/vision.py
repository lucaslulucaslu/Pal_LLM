"""Reading and drawing the screen. Pixels only: nothing here touches game memory or files.

Everything works on "native" frames: the game renders 320x200, the window scales it up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from pal_llm.pictures import changed, font, rulers  # noqa: F401  (used through this module)

W, H = 320, 200  # native resolution
OUT_W, OUT_H = 960, 720  # size of the game picture shown to the model (4:3 like the window)
SX, SY = OUT_W / W, OUT_H / H
FEET = (160, 112)  # the camera keeps the hero's feet here
HERO = np.s_[62:115, 146:176]  # and here is the rest of him


def to_native(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("RGB"))
    h, w = a.shape[:2]
    ys = ((np.arange(H) + 0.5) * h / H).astype(int)
    xs = ((np.arange(W) + 0.5) * w / W).astype(int)
    return a[ys][:, xs]


def only_ripples(a: np.ndarray, b: np.ndarray) -> bool:
    """Do two pictures taken 0.1 s apart differ only because each row sways a little by itself, as under water or near lava?
    0.02 to 0.3 of the pixels change then, but once every row may slide only 0.003 to 0.02 are left, 0.04 with a big monster
    moving in the water. Where the hero walks or the game scrolls 0.17 and more are left, and in a fade nothing is gained."""
    n, a, b = 3, a.astype(np.int16), b.astype(np.int16)
    off = np.array([(np.abs(a[:, n + d : W - n + d] - b[:, n : W - n]).max(2) > 24).mean(1) for d in range(-n, n + 1)])
    slide = (off + 0.001 * abs(np.arange(-n, n + 1))[:, None]).argmin(0) - n
    if any((slide == d).mean() > 0.9 for d in range(-n, n + 1) if d):  # all rows alike: the picture scrolls slowly
        return False
    left = off.min(0).mean()
    return bool(left < 0.06 and left < 0.5 * off[n].mean())


# Half steps along UP and RIGHT that the scene may have moved between two pictures. Whole steps come first: they win a tie.
_SLIDES = sorted([(s * n, 0) for n in (1, 2, 3) for s in (1, -1)] + [(0, s * n) for n in (1, 2, 3) for s in (1, -1)] + [(1, 1), (1, -1), (-1, 1), (-1, -1)], key=lambda h: (h[0] % 2 + h[1] % 2, h))


def slide(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """How far the whole scene has moved from a to b, taken at most 0.2 s apart, in half steps along UP and RIGHT. (0, 0): not
    at all, or no telling. A walking hero is only ever seen a whole number of steps on. What the game moves by itself, a leaf
    drifting on a pond or the way through a hollow tree, goes half a step every 0.1 s: there 0.97 and more of the pixels are
    the same once moved back, and 0.3 to 0.4 as they are. On open water a whole step leaves 0.95 the same as they are."""
    a, b = a.astype(np.int16), b.astype(np.int16)

    def same(u: int, r: int) -> float:
        dx, dy = 8 * (u + r), 4 * (r - u)
        y, x = np.arange(max(0, -dy), H - max(0, dy), 3), np.arange(max(0, -dx), W - max(0, dx), 3)
        hero = (y[:, None] > 45 - max(0, dy)) & (y[:, None] < 130 + max(0, -dy)) & (x > 130 - max(0, dx)) & (x < 192 + max(0, -dx))
        alike = np.abs(a[np.ix_(y + dy, x + dx)] - b[np.ix_(y, x)]).max(2) <= 14
        return float(alike[~hero].mean())

    still = same(0, 0)
    if still > 0.985:
        return 0, 0
    fit, _, best = max((round(same(*h), 2), -i, h) for i, h in enumerate(_SLIDES))
    return best if fit >= 0.9 and 1 - fit < 0.3 * (1 - still) else (0, 0)


def wings(a: np.ndarray, b: np.ndarray, moved: tuple[int, int]) -> float:
    """Part of the picture beside the hero's head that has not moved with the scene from a to b, on the side where it is less:
    something flies along with him. Companions trail behind him on one side. `moved`: what `slide` says."""
    u, r = moved
    dx, dy = 8 * (u + r), 4 * (r - u)
    return min(changed(a[35 + dy : 80 + dy, x + dx : x + 35 + dx], b[35:80, x : x + 35]) for x in (100, 185))


# --- night -----------------------------------------------------------------
NIGHT = np.array([0.464, 0.9, 1.0])  # at night every colour on screen, menus included, is multiplied by this


def tint(colours: np.ndarray) -> np.ndarray:
    """Day colours as they look at night (the game's colours are multiples of 4)."""
    return (np.round(np.asarray(colours) / 4 * NIGHT) * 4).astype(np.uint8)


def is_night(frame: np.ndarray) -> bool | None:
    """None: too dark to tell (nothing bright in view, or the picture is fading)."""
    r, g = int(frame[..., 0].max()), int(frame[..., 1].max())
    if r > 120:
        return False
    return g >= 1.5 * r if g >= 100 else None


# A flashback is all yellow: green x 0.9, blue x 0.4 and a little more where there is much green. `frame @ SEPIA` undoes it.
# Text is (196, 164, 68) and names (104, 180, 72) there, in one scene that stayed a little darker (189, 158, 65) and
# (100, 174, 69). With one factor for the blue either those names or that text would be more than 10 off.
SEPIA = np.array([[1.0, 0.0, 0.1], [0.0, 1 / 0.9, -0.1], [0.0, 0.0, 1 / 0.4]])


def is_sepia(frame: np.ndarray) -> bool:
    """A flashback. Its brightest green is 0.86 to 0.94 of the brightest red and the blue 0.38 to 0.41 (0.84 and 0.35 where only
    text is in view). By day, in samples of all recordings, such green came with a blue of 0.52 and more, and the ▼ alone has
    0.44; the opening film had 0.42 once, with as much green as red. Half a picture can look like one by day, but not with
    speech or narration in it: their blue is 0.52 of the brightest possible red and more."""
    r, g, b = (int(frame[..., i].max()) for i in range(3))
    return r >= 100 and 0.8 * r <= g <= 0.96 * r and 0.32 * r <= b <= 0.43 * r


def daylight(frame: np.ndarray, night: bool | None = None) -> np.ndarray:
    """The frame in day colours (within ±5, a flashback ±10), so that text, menus and places can be recognised at night too.
    `night`: known already. If not, look for the colours of a flashback as well."""
    if is_night(frame) if night is None else night:
        day = frame / NIGHT
    elif night is None and is_sepia(frame):
        day = frame @ SEPIA
    else:
        return frame
    return np.clip(np.round(day), 0, 255).astype(np.uint8)


# --- text on screen --------------------------------------------------------
NAME = (100, 200, 168)  # speaker name
BODY = (196, 184, 172)  # dialogue text
CENTRE = (252, 220, 132)  # narration in the middle of the screen
BOX = (160, 148, 120)  # paper colour of message and choice boxes
FRAME = (168, 144, 108)  # border of the full-width item list, always at the same place
FRAME_X = ((4, 7), (312, 314))
# Wood grain of the status page and the equipment page; their right edge is never covered.
_WOOD = np.array((
    (112, 76, 48), (128, 92, 60), (100, 80, 52), (120, 72, 4), (112, 92, 64), (132, 88, 4), (100, 64, 36), (88, 52, 28),
    (144, 100, 8), (88, 68, 44), (108, 60, 0), (72, 52, 32), (72, 36, 16), (124, 108, 76), (96, 48, 0),
    (140, 112, 72), (156, 116, 12), (136, 120, 88),
))
WOOD = np.vstack([_WOOD, tint(_WOOD)]).astype(np.int32) @ (1 << 16, 1 << 8, 1)  # matched exactly, by day and by night
# The bark of a big tree is painted with the same colours (up to 97% of the edge), but hardly ever with this one:
# it makes up 23 to 28% of the edge on both pages, and at most 1% on bark.
GRAIN = WOOD[[1, 1 + len(_WOOD)]]


def _is(frame: np.ndarray, colour, tol: int = 10) -> np.ndarray:
    return (np.abs(frame.astype(np.int16) - np.array(colour, np.int16)) <= tol).all(-1)


def find_arrow(frame: np.ndarray) -> tuple[int, int] | None:
    """The yellow ▼ shown when a dialogue page is complete: rows of 9, 7, 5, 3, 1 px."""
    r, g, b = (frame[..., i].astype(np.int16) for i in range(3))
    m = (r > 150) & (g > 120) & (r - b > 115) & (r - g < 56) & (r >= g)  # skin is redder
    c = np.pad(np.cumsum(m, axis=1), ((0, 0), (3, 12)), mode="edge")
    c[:, :3] = 0
    c = np.pad(c, ((0, 5), (0, 0)))  # column index i of c = pixels left of x = i-2
    x = np.arange(W - 9) + 2
    score = np.zeros((H, W - 9))
    for k in range(5):
        row = c[k : k + H]
        inside = row[:, x + 9 - k] - row[:, x + k]
        outside = row[:, x + 11] - row[:, np.maximum(x - 2, 0)] - inside
        score += inside / (9 - 2 * k) - outside / 6
    for y, xx in np.argwhere(score >= 4.0):
        # The arrow is one flat colour; look-alikes (skin in portraits) are shaded.
        px = np.concatenate([frame[y + k, xx + k : xx + 9 - k] for k in range(5) if y + k < H]).astype(int)
        colour = np.median(px, axis=0)
        if (np.abs(px - colour).max(1) <= 12).mean() < 0.8:
            continue
        # It has a dark rim (0.2 of its brightness) along both slopes and below the tip, 10 px. A patch of bright lava was as
        # flat, but shades off slowly (0.8 to 0.9). At most 0.7 as bright were all 10 px on each of 1778 recorded arrows, even
        # in falling snow or a dissolving picture, and 0 to 6 on everything else.
        rim = [(y + k, xx + 9 - k) for k in range(5)] + [(y + k, xx + k - 1) for k in range(1, 5)] + [(y + 5, xx + 4)]
        if sum(frame[p].max() > 0.7 * colour.max() for p in rim if p[0] < H) <= 2:
            return int(xx), int(y)
    return None


def _boxes(frame: np.ndarray) -> int:
    """Number of separate paper-coloured boxes (1 = message, 2+ = a choice or list)."""
    m = _is(frame, BOX, 6)
    if m.any():
        # Paper is one flat colour: 0.95 and more of these pixels were alike in 1852 recorded pictures with boxes, by day and
        # by night. Two paintings of the closing film dissolving into each other made a "box" of many shades, 0.28 alike.
        code = frame.astype(np.int32) @ (1 << 16, 1 << 8, 1)
        shades, counts = np.unique(code[m], return_counts=True)
        m &= code == shades[counts.argmax()]
    small =m[: H // 4 * 4, : W // 4 * 4].reshape(H // 4, 4, W // 4, 4).mean((1, 3)) > 0.5
    seen, count = np.zeros_like(small), 0
    for y0, x0 in zip(*np.nonzero(small)):
        if seen[y0, x0]:
            continue
        stack, cells = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            # radius 2: glyph strokes split the paper into pieces
            for yy in range(max(0, y - 2), min(small.shape[0], y + 3)):
                for xx in range(max(0, x - 2), min(small.shape[1], x + 3)):
                    if small[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        ys, xs = [c[0] for c in cells], [c[1] for c in cells]
        hh, ww = max(ys) - min(ys) + 1, max(xs) - min(xs) + 1
        if len(cells) >= 12 and hh >= 4 and ww >= 5 and len(cells) >= 0.45 * hh * ww:
            count += 1
    return count


def menu_page_open(frame: np.ndarray) -> bool:
    """Main menu, item list and status page hold text that is not dialogue: names, descriptions, numbers."""
    edge = frame[:, 302:318].astype(np.int32) @ (1 << 16, 1 << 8, 1)
    if np.isin(edge, WOOD).mean() > 0.9 and np.isin(edge, GRAIN).mean() > 0.12:
        return True
    frame = daylight(frame)
    if _is(frame[8:26, 6:88], BOX, 6).mean() > 0.5:  # the money box in the top left corner
        return True
    return any(all(_is(frame[45:120, x], FRAME, 8).mean() > 0.85 for x in side) for side in FRAME_X)


TITLE = (125, 189, (102, 119))  # the two rows of the title screen, a new story and old memories: x0, x1, y centres
CHOSEN = (216, 172, 80)  # the row with the cursor; the other one is in the colour of dialogue text


def title_open(frame: np.ndarray) -> bool:
    """The title screen, with nothing over it: black above, one row gold and the other pale. On all three recorded ones 297 pixels
    are gold in the first row, 249 pale in the second, and all of the top is black. Of 1455 other pictures 127 were as black
    there, and none of them had anything gold in one row and pale in the other. The words are there in full colour only while the screen is not fading."""
    if (frame[:45].max(2) < 12).mean() < 0.97:  # a list of saved games opens there
        return False
    x0, x1, ys = TITLE
    gold, pale = ([int(_is(frame[y - 7 : y + 8, x0:x1], c).sum()) for y in ys] for c in (CHOSEN, BODY))
    return any(gold[i] >= 150 and pale[1 - i] >= 125 for i in (0, 1))


def in_battle(frame: np.ndarray, was_night: bool = False) -> bool:
    """The first fighter's HP panel is on screen: solid dark brown behind the numbers. The colour alone proves nothing: one
    battlefield is speckled with it (38% of these pixels), but never more than 25 in a row; on a panel it is 40 or more.
    Nor do long lines: the edge of a roof has that as well, or a whole tiled roof, every fourth row. There at most 0.01 of these
    pixels have another one right below, on a panel 0.71 and more (9,900 recorded pictures), also with text printed over it.
    `was_night`: the frame has been turned into day colours already, which leaves them a little off."""
    day, n = daylight(frame), 32
    m = _is(day[166:199, 92:164], (48, 20, 8), 3 if day is frame and not was_night else 6)
    if m[:, :31].mean() <= 0.15 or (m[1:] & m[:-1]).sum() < 0.4 * m.sum():
        return False
    c = np.pad(m, ((0, 0), (1, 0))).cumsum(1)
    return bool((c[:, n:] - c[:, :-n] == n).any())


def spoils(frame: np.ndarray) -> bool:
    """The two boxes with experience and money, which only come up when a fight is won, always at the same place: 0.75 and more
    of it is paper. On 16,000 other pictures of rounds and what followed them, messages and flames included, at most 0.03."""
    day = daylight(frame)
    return all(_is(part, BOX, 6).mean() > 0.4 for part in (day[64:90, 90:220], day[109:135, 75:235]))


def ink(frame: np.ndarray) -> np.ndarray:
    """Pixels in a text colour with the text's black shadow. Unlike the scene behind it (water…), text stands still."""
    frame = daylight(frame)
    black = np.zeros(frame.shape[:2], bool)
    black[:-1, :-1] = (frame[1:, 1:] < 12).all(2)
    return (_is(frame, BODY) | _is(frame, NAME) | _is(frame, CENTRE)) & black


def same_text(a: np.ndarray, b: np.ndarray) -> bool:
    i, j = ink(a), ink(b)
    n = max(i.sum(), j.sum())
    if n < 40:  # other lettering, such as dark print on paper boxes
        return changed(a, b) < 0.01
    return bool((i != j).sum() <= 0.08 * n)


HALVES = ((0, 100), (100, H))  # one speaker above, one below


def text_rows(frame: np.ndarray) -> tuple[int, int]:
    """The rows with everything that is being said: both halves if both speakers' words are on screen."""
    i = ink(frame)
    halves = [h for h in HALVES if i[slice(*h)].sum() >= 40] or HALVES
    return halves[0][0], halves[-1][1]


def text_lost(a: np.ndarray, b: np.ndarray) -> bool:
    """Is what somebody says in `a` gone from `b`? A page still being printed only gains text."""
    i, j = ink(a), ink(b)
    old = [(int(i[y0:y1].sum()), int((i & ~j)[y0:y1].sum())) for y0, y1 in HALVES]
    return any(n >= 40 and gone > 0.08 * n for n, gone in old)


@dataclass
class TextState:
    kind: str  # "none" | "talk" | "message" | "choice" | "menu"
    complete: bool = False  # the page has finished printing
    rows: tuple[int, int] = (0, H)  # native rows that contain the text


def read_text_state(frame: np.ndarray) -> TextState:
    if menu_page_open(frame) or title_open(frame):  # taken for speech, the title was "read" with space: a new story began
        return TextState("menu", True)
    st =_read_text(daylight(frame))
    # While the HP panel shows, a battle command is being chosen: text is a list of commands, not speech.
    return TextState("menu", True) if st.kind != "none" and in_battle(frame) else st


def _read_text(frame: np.ndarray) -> TextState:
    boxes = _boxes(frame)
    if boxes >= 2:
        return TextState("choice", True)
    arrow = find_arrow(frame)
    if arrow:
        return TextState("talk", True, (0, 100) if arrow[1] < 98 else (100, H))
    black = np.zeros((H, W), bool)
    black[:-1, :-1] = (frame[1:, 1:] < 12).all(2)  # text has a black shadow down-right
    centre = _is(frame, CENTRE) & black
    ys = np.nonzero(centre.any(1))[0]
    if centre.sum() >= 60:
        return TextState("message", True, (max(0, ys.min() - 6), min(H, ys.max() + 8)))
    if boxes == 1:
        return TextState("message", True, (30, 90))
    name, body = _is(frame, NAME) & black, _is(frame, BODY) & black
    if name.sum() >= 40 or body.sum() >= 60:
        low = np.nonzero((name | body).any(1))[0].max()
        return TextState("talk", False, (0, 100) if low < 98 else (100, H))
    # A cry of "…!!" has 43 of these pixels, a single letter 25 and more. Of 169,000 recorded pictures none without text had
    # 10. Unread, the cry holds the hero still, and the way ahead would be taken for blocked.
    if centre.sum() >= 18:
        return TextState("message", True, (max(0, ys.min() - 6), min(H, ys.max() + 8)))
    return TextState("none")


# --- pictures for the model -------------------------------------------------
def enlarge(frame: np.ndarray) -> Image.Image:
    return Image.fromarray(frame).resize((OUT_W, OUT_H), Image.Resampling.NEAREST)


def page_sheet(pages: list[np.ndarray]) -> Image.Image:
    """Dialogue pages stacked top to bottom (each one a crop of the text area)."""
    ims = [Image.fromarray(p).resize((640, round(p.shape[0] * 2.4)), Image.Resampling.NEAREST) for p in pages]
    sheet = Image.new("RGB", (670, sum(i.height + 6 for i in ims)), (0, 90, 140))
    d, f, y = ImageDraw.Draw(sheet), font(18), 0
    for n, im in enumerate(ims, 1):
        sheet.paste(im, (30, y))
        d.text((6, y + 4), str(n), font=f, fill=(255, 255, 255))
        y += im.height + 6
    return sheet
