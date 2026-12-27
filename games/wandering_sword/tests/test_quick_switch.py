"""20261225-005624, actions 455 and 456: a click on "快速升级" switched it on and was told as having changed nothing, so the player
clicked again and switched it off. Only an icon beside the cursor shows it, and the cursor was gone by then."""

import pytest
from fake_window import FakeWindow

from games.wandering_sword.kit import Kit, on_switch, switched
from pal_llm.shortcuts import Shortcuts

PLACE = 804, 675


class Page(FakeWindow):
    """`works`: False while a small menu takes the click. `away`: at these looks the user has moved the mouse."""

    def __init__(self, sample, on=False, works=True, away=()):
        super().__init__()
        self.plain, self.pictures = sample("quick_page"), {v: sample(n) for v, n in ((True, "quick_on"), (False, "quick_off"))}
        self.on, self.works, self.away, self.looks = on, works, away, 0

    def capture(self):
        return self.plain

    def click(self, *a, **k):
        super().click(*a, **k)
        self.on ^= self.works

    def point(self, x, y, seconds=0.5):
        self.looks += 1
        self.t += seconds
        return self.plain if self.looks in self.away else self.pictures[self.on]


def click(win, **more):
    tool = next(t for t in Kit(win).tools() if t.name == "click")
    assert "快速升级" in tool.description
    return tool.do({"x": PLACE[0], "y": PLACE[1], **more})


@pytest.mark.parametrize("on, works, told, acted", [
    (False, True, "“快速升级”打开了", True), (True, True, "“快速升级”关掉了", True),
    (False, False, "“快速升级”没有变，还是关着", False), (True, False, "“快速升级”没有变，还是开着", False),
])  # fmt: skip
def test_it_tells_what_the_click_did(sample, on, works, told, acted):
    win = Page(sample, on, works)
    rep = click(win)
    assert told in rep.text and rep.acted == acted and rep.ok and len(win.log) == 1, rep.text


def test_no_guess_when_the_user_has_moved_the_mouse(sample):
    rep = click(Page(sample, away=[2]))
    assert "没看清" in rep.text and not rep.acted and "打开了" not in rep.text, rep.text
    rep = click(Page(sample, away=[1]))
    assert "现在开着" in rep.text and "点之前没看清" in rep.text and not rep.acted, rep.text


@pytest.mark.parametrize("works", [True, False])
def test_a_shortcut_goes_on_only_if_it_was_switched(sample, works):
    win = Page(sample, works=works)
    kit, short = Kit(win), Shortcuts()
    moves = {t.name: t.do for t in kit.tools() if t.move}
    short.make("开", "", [{"tool": "click", "args": {"x": PLACE[0], "y": PLACE[1]}}, {"tool": "wait", "args": {"seconds": 1}}], moves, {})
    text, _, whole = short.run("开", {}, 1, moves, kit)
    assert whole == works and ("停在第 1 步" in text) != works, text


def test_other_clicks_are_as_before(sample):
    for more in ({"button": "right"}, {"x": 900}, {"y": 640}):
        win = Page(sample)
        assert "快速升级" not in click(win, **more).text and not win.looks and len(win.log) == 1


def test_where_the_button_is(sample):
    for name in ("quick_page", "quick_on", "quick_off", "quick_notice", "still_before"):  # a notice drifts across it in the fourth
        assert on_switch(sample(name), *PLACE), name
    for name in ("scene_menu", "scene_village", "scene_battle", "fight_aim", "talk_choice", "amount_one", "meridian_up_before", "inherit_helmet_before"):
        assert not on_switch(sample(name), *PLACE), name
    assert not on_switch(FakeWindow().capture(), *PLACE)


def test_the_icon_is_only_looked_for_where_the_cursor_is(sample):
    assert [switched(sample(f"quick_{n}"), *PLACE) for n in ("on", "off", "page")] == [True, False, None]
