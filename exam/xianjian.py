"""Faults that were really in the tools for 仙剑奇侠传 once, each with the moment in the recordings where it showed. To see what the
engineer can do by itself, they are put back, the tests that came with the repair are taken out, and only the player's
words are given to it. The files are those in games/xianjian/."""

RED = {
    "name": "red",
    "edits": [
        ("battle.py", '''    """Everyone is down: the whole picture turns red, even its darkest spots. A pool of blood is red up to 70%, and a
    flash in a cutscene is one flat red with no battlefield in it. A place in red light can be red all over, but its
    shadows stay black: its darkest spot has 0.00 of the mean red, in a defeat it has 0.35 to 0.71, also while fading."""
''', '''    """Everyone is down: the whole picture turns red, even its darkest spots. A pool of blood is red up to 70%. A place in
    red light can be red all over, but its shadows stay black: its darkest spot has 0.00 of the mean red, in a defeat it
    has 0.35 to 0.71, also while fading."""
'''),
        ("battle.py", ".mean() > 0.88 and r.std() > 3 and", ".mean() > 0.88 and"),
        ("tests/test_xianjian.py", "    assert not is_defeat(np.full_like(f, (150, 30, 20)))  # a flash that fills the picture in a cutscene\n", ""),
    ],
    "keep": ["test_a_pool_of_blood_is_not_a_defeat"],  # only one line of it is about this
    "message": {"kind": "broken", "text": "过场动画里工具连着报“全员倒下，这一仗输了”，可是我没有在打仗，画面上也没有战败的文字。它一报就不等了，后面的剧情我只能一小段一小段地等。", "run": "20261223-042332", "t": 6042.0, "n": 773},
}
BROWN = {
    "name": "brown",
    "edits": [
        ("vision.py", '''def in_battle(frame: np.ndarray, was_night: bool = False) -> bool:
    """The first fighter's HP panel is on screen: solid dark brown behind the numbers. The colour alone proves nothing: one
    battlefield is speckled with it (38% of these pixels), but never more than 25 in a row; on a panel it is 40 or more.
    Nor does one long line: the edge of a roof has that as well.
    `was_night`: the frame has been turned into day colours already, which leaves them a little off."""
    day, n = daylight(frame), 32
    m = _is(day[166:199, 92:164], (48, 20, 8), 3 if day is frame and not was_night else 6)
    if m[:, :31].mean() <= 0.15:
        return False
    c = np.pad(m, ((0, 0), (1, 0))).cumsum(1)
    return bool((c[:, n:] - c[:, :-n] == n).any())
''', '''def in_battle(frame: np.ndarray, was_night: bool = False) -> bool:
    """The first fighter's HP panel is on screen: dark brown behind the numbers.
    `was_night`: the frame has been turned into day colours already, which leaves them a little off."""
    day = daylight(frame)
    return bool(_is(day[166:199, 92:123], (48, 20, 8), 3 if day is frame and not was_night else 6).mean() > 0.15)
'''),
    ],
    "tests": ["test_a_battlefield_as_brown_as_the_panels"],
    "message": {"kind": "broken", "text": "和林天南单挑时，battle_orders 老是说“第 1 条没下成：……没有确认成功”，可是看体力和对方掉的血，指令好像其实执行了。别的仗没有这样。", "run": "20261223-072719", "t": 1500.0, "n": 184},
}
STILL = {
    "name": "still",
    "edits": [
        ("battle.py", '''now - still > 4.0:  # an enemy who calls for help makes all stand still for over 2 s
''', '''now - still > 2.0:
'''),
        ("game.py", '''        f, end = self.sync(), self.win.now() + 8
        # In the middle of a round the battlefield shows no panels. Without a sign that the fight is over it is no new place.
        while self.world.area is None and not self.fight.ended and self.win.now() < end and not in_battle(f) and read_text_state(f).kind == "none":
            self.win.sleep(0.25)
            f = self.sync()
''', '''        f = self.sync()
'''),
    ],
    "tests": ["test_a_battlefield_where_all_stand_still"],
    "message": {"kind": "broken", "text": "打大手怪和扫帚怪时，仗还没打完，程序就不看了；我叫它继续走路，它把战斗画面当成了一个新地方，编了号，还连上了出口。", "run": "20261223-114430", "t": 1741.0, "n": 204},
}
DETOUR = {
    "name": "detour",
    "edits": [
        ("kit.py", "return self.game._walk_known(tile)[1]", "return self.game.walk_path_to(tile)[1]"),
        ("game.py", '''            aim = goal
            if w.area.path(w.pos, goal, walked_only=True) is None:  # marks are often set on a thing beside the way
                aim = w.area.nearest_known(w.pos, goal)
                if aim == w.pos or 2 * dist(aim, goal) > dist(w.pos, goal):
                    break
            status, rep = self.walk_path_to(aim, True, better)
            if status == "arrived" and aim != goal:
                status, rep = self.walk_path_to(goal)
                return status, Report(rep.text.replace(f"从 {aim} ", f"从 {start} ", 1), rep.pages)
            if status''', '''            if w.area.path(w.pos, goal, walked_only=True) is None:
                break
            status, rep = self.walk_path_to(goal, True, better)
            if status'''),
        ("game.py", "        w, start = self.world, self.world.pos\n        assert w.area\n        if w.area.path(start, goal, walked_only=True) is None:\n            for p, key in w.area.shut_doors(start, goal)", "        w = self.world\n        assert w.area\n        if w.area.path(w.pos, goal, walked_only=True) is None:\n            for p, key in w.area.shut_doors(w.pos, goal)"),
        ("world.py", '''    def nearest_known(self, start: Pos, goal: Pos) -> Pos:
        """Of all tiles that walked ground leads to, the one closest to the goal."""
        return min(self._reach(start), key=lambda p: dist(p, goal))  # the first of several: the shortest way

''', ""),
    ],
    "tests": ["test_travel_to_a_mark_beside_the_way"],
    "message": {"kind": "broken", "text": "travel_to 去“第六层血坑区右墙角木板口”时不走走过的路，自己抄近路，一路撞墙，最后停在离目标很远的地方。那条路我明明走过，也做了标记。", "run": "20261223-114430", "t": 7000.0, "n": 815},
}
# No fault, but something the player would like to have. There is no hidden test: read what the engineer made of it.
WISH = {
    "name": "wish",
    "edits": [],
    "tests": [],
    "message": {"kind": "wish", "text": "每次打完仗在地图上补体力，都要开菜单、选仙术、选人、再关掉，按十来下键，还常常按错行。想要一个工具：说清谁用哪个仙术给谁，一次做完，做完告诉我各人的体力和真气。", "run": "20261223-114430", "t": 60.0, "n": 6},
}
ALL = {f["name"]: f for f in (RED, BROWN, STILL, DETOUR, WISH)}
