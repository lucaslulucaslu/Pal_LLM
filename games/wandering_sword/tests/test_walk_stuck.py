"""Walking on against something in the way, on pictures from the recordings: "走完了，画面变了 71%" did not say that the hero had stood
before a bridge for the last second. So it was in 103 of 459 walks."""

import numpy as np
import pytest

from games.wandering_sword.kit import STOOD, Kit, unmoved


class Wall:
    """The view goes sideways while a key is down, but not in the times `stuck`, a list of (from, to)."""

    def __init__(self, picture, *stuck, at_rest=None):
        self.picture, self.stuck, self.t, self.x, self.keys, self.down = picture, stuck, 0.0, 0.0, [], set()
        self.at_rest = at_rest or [picture]  # where only people, water and the hero himself move

    def now(self):
        return self.t

    def sleep(self, seconds):
        n = max(1, round(seconds * 100))
        for _ in range(n):
            self.t += seconds / n
            self.x += 600 * seconds / n * (bool(self.down) and not any(a <= self.t < b for a, b in self.stuck))

    def capture(self):
        return np.roll(self.at_rest[int(self.t * 10) % len(self.at_rest)], -round(self.x), 1)

    def key_down(self, key):
        self.keys.append(key)
        self.down.add(key)

    def key_up(self, key):
        self.down.discard(key)


def walk(win, *legs, **args):
    tool = next(t for t in Kit(win).tools() if t.name == "walk")
    return tool.do({"legs": [{"key": k, "seconds": s} for k, s in legs], **args})


@pytest.mark.parametrize("name, still", [("stuck_going", False), ("stuck_night_going", False), ("stuck_bridge", True), ("stuck_hidden", True), ("stuck_night", True)])
def test_a_view_that_moves_is_told_from_one_at_rest(sample, name, still):
    share = unmoved(sample(name + "_a"), sample(name + "_b"))
    assert share > STOOD + 0.2 if still else share < STOOD - 0.1


def test_a_black_screen_does_not_tell(sample):
    assert unmoved(sample("walk_black"), sample("walk_black")) == 0


def test_it_tells_which_leg_was_stuck_and_from_when(sample):
    a, b = sample("stuck_bridge_a"), sample("stuck_bridge_b")
    rep = walk(Wall(a, (1.0, 99), at_rest=[a, b]), ("w", 0.5), ("d", 1.5))
    first, second = rep.text.split("；")
    assert rep.ok and not rep.stop and "走完了，一共 2 段" in rep.text
    assert "视野" not in first and any(f"2 d 1.5 秒，画面变了" in second and f"，从 {s} 秒起视野没有再动" in second for s in (0.5, 0.6))


def test_it_goes_on_unless_told_otherwise(sample):
    """Some go against a wall on purpose, to get along it."""
    f = sample("stuck_bridge_a")
    win = Wall(f, (0, 0.605))
    rep = walk(win, ("d", 0.6), ("w", 0.5))
    assert rep.ok and win.keys == ["d", "w"] and "1 d 0.6 秒，画面变了 0%，整段视野没有动；2 w" in rep.text and rep.text.count("视野") == 1


def test_it_stops_there_if_asked_to(sample):
    f = sample("stuck_bridge_a")
    win = Wall(f, (0.9, 99))
    rep = walk(win, ("w", 0.5), ("d", 1), ("a", 1), stop_when_stuck=True)
    assert not rep.ok and win.keys == ["w", "d"] and not win.down
    assert "没走完，一共 3 段" in rep.text and "视野没有再动；后面的段没有走。" in rep.text and "停下" not in rep.text
    win = Wall(f, (0.9, 99))  # the last one: nothing is left out
    assert walk(win, ("w", 0.5), ("d", 1), stop_when_stuck=True).ok
    win = Wall(f, (0.5, 0.9))  # it got round what was in the way
    rep = walk(win, ("d", 1.5), ("w", 0.5), stop_when_stuck=True)
    assert rep.ok and win.keys == ["d", "w"] and "视野" not in rep.text


def test_a_walk_without_anything_in_the_way_is_told_as_before(sample):
    for name in ("stuck_going_a", "stuck_night_going_a"):
        rep = walk(Wall(sample(name)), ("w", 0.1), ("w+d", 0.35), ("d", 1), stop_when_stuck=True)
        assert rep.ok and "视野" not in rep.text


def test_a_fight_after_a_stuck_leg_is_not_missed(sample):
    win, f = Wall(sample("stuck_bridge_a"), (0, 99)), sample("walk_fight")
    there = win.capture
    win.capture = lambda: f if win.t > 1 else there()
    rep = walk(win, ("d", 0.6), ("w", 0.5), stop_when_stuck=True)
    assert not rep.ok and win.keys == ["d"] and "战斗" in rep.text and rep.stop
