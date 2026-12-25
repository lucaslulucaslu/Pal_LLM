"""A little game to try the general tools on: a hero (a white square) on a chequered field, moved by holding w a s d. e opens
a box with a text, which space turns to the next page. A button at the top right has a hint that shows under the cursor."""

import numpy as np
from PIL import Image

from pal_llm.controls import Hands

W, H = 640, 360
STEP = {"w": (0, -1), "s": (0, 1), "a": (-1, 0), "d": (1, 0)}
BUTTON = (560, 20, 620, 50)  # x, y, x2, y2


class FakeWindow:
    gone = False
    title, pid = "Fake Game", None
    hands = Hands(0)  # nobody needs the user's cursor

    def __init__(self, native=None):
        self.native = native  # the picture as frames of another game
        self.t, self.hero, self.page, self.hint, self.pressed, self.typed = 0.0, [100.0, 200.0], 0, False, 0, ""
        self.down: set[str] = set()
        self.held = False
        self.log: list[tuple] = []
        ys, xs = np.mgrid[:H, :W]
        self.field = np.where(((ys // 20 + xs // 20) % 2)[..., None], [60, 90, 60], [70, 105, 70]).astype(np.uint8)

    # --- the picture --------------------------------------------------------------
    def capture(self) -> np.ndarray:
        return self.native(self.capture_full()) if self.native else self._picture()

    def _picture(self) -> np.ndarray:
        f = self.field.copy()
        x, y = (int(v) for v in self.hero)
        f[y - 8 : y + 8, x - 8 : x + 8] = 255
        x, y, x2, y2 = BUTTON
        f[y:y2, x:x2] = (200, 60 + 60 * (self.pressed % 3), 40)
        if self.hint:
            f[60:90, 480:630] = (240, 240, 180)
        if self.page:
            f[270:350, 40:600] = 20
            for i in range(10 * self.page):  # letters, other ones on every page
                f[290 + 20 * (i % 2) : 302 + 20 * (i % 2), 60 + 11 * i : 66 + 11 * i] = 230
        return f

    def capture_full(self) -> Image.Image:
        return Image.fromarray(self._picture()).resize((2 * W, 2 * H), Image.Resampling.NEAREST)

    # --- time -----------------------------------------------------------------------
    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        assert not self.held, "nobody waits for a game that is held"
        self.t += seconds
        if not self.page:
            for k in self.down & set(STEP):
                self.hero[0] = min(W - 20, max(20, self.hero[0] + 100 * seconds * STEP[k][0]))
                self.hero[1] = min(H - 20, max(20, self.hero[1] + 100 * seconds * STEP[k][1]))

    def hold(self) -> None:
        self.held = True

    def release(self) -> None:
        self.held = False

    # --- hands ------------------------------------------------------------------------
    def tap(self, key: str, ms: int = 60) -> None:
        self.release()
        self.log.append(("tap", key))
        if key == "e" and not self.page:
            self.page = 1
        elif key == "space" and self.page:
            self.page = (self.page + 1) % 4
        self.sleep(ms / 1000)

    def key_down(self, key: str) -> None:
        self.release()
        self.down.add(key)

    def key_up(self, key: str) -> None:
        self.down.discard(key)

    def type(self, text: str) -> None:
        self.typed += text

    def _over(self, x: float, y: float) -> bool:
        return BUTTON[0] <= x < BUTTON[2] and BUTTON[1] <= y < BUTTON[3]

    def click(self, x: float, y: float, button: str = "left", seconds: float = 0) -> None:
        self.release()
        self.log.append(("click", x, y, button, seconds))
        self.pressed += self._over(x, y)

    def point(self, x: float, y: float) -> np.ndarray:
        self.release()
        self.hint = self._over(x, y)
        return self.capture()

    def drag(self, a, b, button: str = "left") -> None:
        self.release()
        self.log.append(("drag", a, b, button))

    def scroll(self, x: float, y: float, notches: int) -> None:
        self.release()
        self.log.append(("scroll", x, y, notches))
