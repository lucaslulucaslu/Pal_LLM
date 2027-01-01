"""The upper floors of 神树 are lit all at once, 20261231-143619, t=1880 to 1964. The flowers he rides on are not drawn on the small map: there he stands on teal."""

import numpy as np

from games.pal3 import atlas as A

ALONG_THE_BOUGH = slice(0, 10)  # t=1880.4 on the flower, to 1943.6; six more follow, on the leaf, t=1957.5 to 1963.8


def test_a_flower_does_not_make_it_dark(sample):
    """20261231-152207, t=203: he stepped onto the flower of the fifth floor, and half of the ground of that floor was gone."""
    a, there = A.Atlas(), []
    for part in np.split(sample("tree_lit"), 16, 1)[ALONG_THE_BOUGH]:
        f = np.full((600, 800, 3), 90, np.uint8)
        f[384:600, :224] = part
        there.append(f)
        a.look(f, 0.3)
        a.look(f, 0.3)
    a.area.orange, a.area.codes = True, A.plain(a.area.codes, True)
    before = (a.area.codes == A.FLOOR).sum()
    for _ in range(4):
        for f in there[::-1] + there:
            a.look(f, 0.3)
    assert a.sure and not a.area.dark
    assert (a.area.codes == A.FLOOR).sum() >= 0.98 * before
