"""Which windows are fit for a run? What `pal-llm check` asks this game's kit."""

import numpy as np
import pytest

from games.xianjian.kit import Kit

NATIVE = (np.random.default_rng(1).integers(0, 64, (200, 320, 3)) * 4).astype(np.uint8)


@pytest.mark.parametrize(
    "size, spoil, expected",
    (
        ((1024, 768), None, [True, True]),
        ((640, 480), None, [True, True]),
        ((1920, 1080), None, [False, True]),
        ((1024, 768), lambda a: np.clip(a * 1.07 + 3, 0, 255).astype(np.uint8), [True, False]),
    ),
)
def test_the_window(size, spoil, expected):
    assert [ok for ok, _ in Kit.check([spoil(NATIVE) if spoil else NATIVE], size)] == expected
