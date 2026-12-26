"""What the program can do in 《仙剑奇侠传》: walk on its isometric maps, read its texts, give orders in its fights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from pal_llm import kit
from pal_llm.journal import differences
from pal_llm.kit import INT, NUM, STR, Report, Tool

from . import vision
from .battle import ACTS, is_defeat
from .game import CN, MAX_WAIT, Game
from .vision import in_battle, read_text_state
from .world import World, add, tile_at

ARROWS = ("up", "right", "down", "left")
# Letters are the game's own battle shortcuts: a=auto, r=repeat, d=defend, e=use item, w=throw, q=flee, f=force, s=status
KEYS = (*ARROWS, "space", "enter", "esc", "a", "r", "d", "e", "w", "q", "f", "s", "pageup", "pagedown")
WALKS = ("walk_to", "walk_steps", "walk_on_map", "travel_to")
FIGHTS = ("battle_round", "battle_orders")
MAP_SIZE = (1280, 800)  # native pixels around the hero, as it is recorded

DEFEAT = """\
这一仗输了。先不要操作游戏，把它想清楚再决定下一步。

程序记下的回合（数字后面的括号是它在画面上的位置）：
{rounds}

用数字想一想：
- 双方每回合各掉多少体力？照这样下去谁先倒，差几回合？
- 输在哪里：实力、次序，还是操作（指令没生效、选错了人）？
- 哪些判断是在别的敌人身上试出来的，对它还没验证过？
- 还有哪些手段没用过、没比较过：每个人的每一种仙术、合击、各种道具、防御，先打谁后打谁，开战前的准备？
- 下一次具体怎么打？看到什么数字说明有效？
如果数字说明换打法也不够，再去练级或买东西，并定好到什么程度就回来。

把结论写进笔记本的经验部分，然后接着玩。"""


class Kit(kit.Kit):
    size = (vision.W, vision.H)
    crisp = True
    facts = {"battle": "画面是不是在战斗中？", "defeat": "是不是全员倒下的红色画面？", "text": "开着哪种文字：none、talk、message、menu、choice", "complete": "这一页文字是不是已经显示完整？"}
    states = {"map": "在地图上", "menu": "菜单、选项或列表开着", "text": "有文字", "battle": "在战斗中", "lost": "全员倒下", "elsewhere": "不在认识的地图上"}
    failed = ("动作失败", "没走到", "没能走到", "没下成", "没有轮到", "没有走通", "一路撞到", "来回修正", "没有路能走到", "没做成", "存档失败")
    words = {**CN, "enter": "确认", "space": "空格", "attack": "普攻", "magic": "仙术", "joint": "合击", "item": "道具", "throw": "投掷", "defend": "防御", "best": "最强仙术", "flee": "逃跑"}
    no_news = "没有走到新地方，也没有新的文字或区域"
    wrap_up = 0  # finish() saves
    sections = {
        "quest": "任务：当前任务、未完成的任务、谁托付的、下一步做什么",
        "places": "地点：各地怎么相通，哪里有什么人和东西",
        "story": "剧情：到目前为止发生的事，简短概括",
        "lessons": "经验：这个游戏里什么管用、什么不管用（操作、战斗、死路）",
    }

    def __init__(self, win, info=None, state_dir: Path | None = None, game: Game | None = None):
        super().__init__(win, info, state_dir)
        self.game = game or Game(win, World(state_dir / "areas" if state_dir else None), state_dir)
        self.world = self.game.world
        self._known = self._knowledge()

    # --- seeing ----------------------------------------------------------------
    @classmethod
    def native(cls, img: Image.Image) -> np.ndarray:
        return vision.to_native(img)

    @classmethod
    def see(cls, frame: np.ndarray) -> dict:
        text = read_text_state(frame)
        return {"battle": bool(in_battle(frame)), "defeat": bool(is_defeat(frame)), "text": text.kind, "complete": bool(text.complete)}

    @classmethod
    def check(cls, shots: list[np.ndarray], size: tuple[int, int]) -> list[tuple[bool, str]]:
        w, h = size
        fits = abs(w / h - 4 / 3) <= 0.02 and h >= 400
        # The game's own colours are multiples of 4. Smoothing, HDR and colour filters spoil them.
        good = max(float((f % 4 == 0).all(2).mean()) for f in shots) >= 0.95
        return [
            (fits, f"窗口大小 {w}x{h}" if fits else f"窗口大小是 {w}x{h}。要 4:3，至少 640x480：关掉全屏，把 sdlpal.cfg 里的 WindowWidth / WindowHeight 设成 1024 / 768。"),
            (good, "画面颜色没有走样" if good else "画面的颜色和游戏原来的不一样：关掉平滑、HDR（sdlpal.cfg 里 EnableGLSL=0、EnableHDR=0）、滤镜和 Windows 的 HDR。正在放片头动画时也会这样，等动画放完再查一次。"),
        ]

    def picture(self) -> Image.Image:
        return self.game.picture()

    def sheet(self, pages: list[np.ndarray]) -> Image.Image:
        return vision.page_sheet(pages)

    def describe(self) -> str:
        return self.world.describe()

    def opening(self) -> str:
        return f"{self.world.describe()}\n存档：{self.game.list_saves()}"

    def fresh(self) -> bool:
        return not (self.world.areas or self.game.saves)

    def calm(self) -> bool:
        return self.world.area is not None  # out on a map rather than in a fight or a scene

    def _knowledge(self) -> tuple[int, int]:
        areas = self.world.areas.values()
        return len(areas), sum(len(a.visited) for a in areas)

    def news(self, report: Report) -> bool:
        known = self._knowledge()
        if report.pages or known[0] > self._known[0] or known[1] >= self._known[1] + 5:
            self._known = known
            return True
        return False

    def question(self) -> str:
        fight = self.game.fight
        if not fight.lost:
            return ""
        fight.lost = False
        return DEFEAT.format(rounds="\n".join(fight.history) or "（没有记录：这一仗的指令是用 press_keys 下的。）")

    def situation(self) -> str:
        return self.game.situation()

    # --- shortcuts ---------------------------------------------------------------
    def mark(self):
        return self.here()

    def same(self, a, b) -> bool:
        return a == b

    def halt(self, start: str, now: str, step: dict, same: bool, ok: bool) -> str:
        if now == "lost":
            return "全员倒下"
        if not ok:
            return "这一步没做成"
        start = self._fought(start, step)
        # What the player has said would come is no surprise. "Fight to the end, then map; travel on" was made twice, and stopped
        # after every fight that was won.
        expected = step.get("then") == now
        if now == "battle" and start != "battle" and not expected:
            return "进了战斗"
        if start == "battle" and now != "battle" and not expected:
            return "已经不在战斗中"
        if step.get("then") and now != step["then"]:
            return ""  # said by the shortcut itself
        if now == "menu" and step["tool"] != "press_keys" and not step.get("then"):
            return "有选项或列表开着，要你来选"
        return "人没有走动" if same and step["tool"] in WALKS else ""

    def since(self, start: str, now: str, step: dict) -> str:
        return now if step.get("then") else self._fought(start, step)  # that fight is behind us, or a new one has begun, as the player expected

    @staticmethod
    def _fought(start: str, step: dict) -> str:
        """Orders that were given were given in a fight, whatever it looked like when the shortcut began: 7 of them began while
        the map was still fading into the battlefield, 0.07 to 0.32 s before the panels, and stopped after a good round."""
        return "battle" if step["tool"] in FIGHTS else start

    def over(self, start: str, now: str, step: dict, left: list[dict]) -> str:
        # Orders that are left have nobody to fight any more. Anything else that is left, such as healing, was still wanted.
        won = self._fought(start, step) == "battle" and now not in ("battle", "lost") and self.game.fight.ended
        return "已经不在战斗中" if won and all(s["tool"] in FIGHTS for s in left) else ""

    # --- the game goes on and is held still -------------------------------------------
    def pause(self) -> None:
        self.game.pause()

    def resume(self, tool: str = "") -> None:
        self.game.resume(keep_menu=tool in ("press_keys", "look", "run_shortcut"))

    def idle(self) -> None:
        self.game.compare_maps()

    def remember(self) -> None:
        self.world.save()

    def finish(self) -> None:
        self.remember()
        if self.world.area:
            self.game.resume()
            print("\n" + self.game.save_game("这一段录制结束时", self._notes()).text, flush=True)
            self.game.park()

    # --- for the recording -------------------------------------------------------------
    def here(self):
        area = self.world.area
        return (area.id, self.world.pos) if area else None

    def chart(self):
        area, pos = self.world.area, self.world.pos
        if not area:
            return None

        def draw() -> tuple[np.ndarray, dict]:
            crop, info = area.snapshot(pos, MAP_SIZE)
            names = {i: a.name or a.label for i, a in list(self.world.areas.items())}
            return crop, {"area": area.id, "label": area.name, "pos": pos, "names": {i: names[i] for _, i in info["exits"] if i in names}, **info}

        return (area.id, pos, len(area.visited), len(area.blocked), len(area.marks), len(area.exits), area.name), draw

    # --- tools -------------------------------------------------------------------------
    def _notes(self) -> dict[str, str]:
        return dict(self.journal.sections) if self.journal else {}

    def _on_map(self) -> Report | None:
        return None if self.world.area else self.game._begin_walk()

    def _mark(self, a: dict) -> Report | str:
        w = self.world
        if r := self._on_map():
            return r
        here = add(w.pos, tile_at(a["x"], a["y"])) if "x" in a and "y" in a else w.pos
        w.area.marks[a["name"]] = here
        w.save()
        return f"已在 {here} 标记“{a['name']}”。"

    def _name_area(self, a: dict) -> Report | str:
        if r := self._on_map():
            return r
        self.world.area.name = a["name"]
        self.world.save()
        return f"这里命名为“{a['name']}”。"

    def _walk_on_map(self, a: dict) -> Report | str:
        if r := self.game._begin_walk():
            return r
        tile = self.world.map_tile_at and self.world.map_tile_at(a["x"], a["y"])
        if not tile:
            return "没有走动：请先用 view_map 看这个区域的大地图。"
        return self.game.walk_on_map(tile)

    def _load(self, a: dict) -> Report:
        ok, rep = self.game.load_game(a["slot"])
        old = self.game.saves.get(str(a["slot"]), {}).get("journal") or {}
        gone, _ = differences(old.get("quest", ""), self._notes().get("quest", ""))
        if ok:  # what was learned since is still true, what was done is undone: only the player can tell them apart
            rep.text += "笔记本没有变，写的仍是读档前的事，和现在对不上的请改掉。"
            rep.text += "\n存档时任务部分里不同的几行：\n" + "\n".join(gone) if gone else ""
        return rep

    def tools(self) -> list[Tool]:
        g = self.game
        direction = {**STR, "enum": list(ARROWS), "description": "up ↗右上，right ↘右下，down ↙左下，left ↖左上"}
        spot = {"x": NUM, "y": NUM}
        leg = {"type": "object", "properties": {"direction": direction, "steps": INT}, "required": ["direction", "steps"]}
        order = {
            "type": "object",
            "properties": {"act": {**STR, "enum": list(ACTS)}, "name": STR, "row": INT, "col": INT, **spot},
            "required": ["act"],
        }
        return [
            Tool("walk_to", "走过去", "走到当前画面里的某个地面位置。", spot, lambda a: g.walk_to(a["x"], a["y"]), move=True),
            Tool("walk_steps", "走几步", "朝一个方向走几格，用于微调位置和穿过出口。途中被游戏带着移动时，等停下来才返回，并报告移动了多久。", {"direction": direction, "steps": INT}, lambda a: g.walk_steps(a["direction"], a["steps"]), move=True),
            Tool(
                "walk_legs",
                "连走几段",
                "按给定的几段方向一口气连续走。画面上有文字或战斗后的提示时，先按空格关掉，接着马上走：不等画面停稳。刚走进的新地方会等画面停稳，记成新区域再走；别的不认识的地方（比如战斗刚结束时）也能走，但不会记进地图。"
                "某一段被挡住就接着走下一段；进了战斗、换了场景或出现文字就停。菜单或选项开着时不走。",
                {"legs": {"type": "array", "items": leg}},
                lambda a: g.walk_legs([(x["direction"], int(x["steps"])) for x in a["legs"]]),
                move=True,
            ),
            Tool("talk_to", "搭话", "走到脚在 (x, y) 的人或物旁边，面对它按空格，并把文字读完。走不到旁边、但走过和它隔一格正对着的位置（比如柜台前）时，回到那里隔着那一格按空格，并报告有没有反应。", spot, lambda a: g.talk_to(a["x"], a["y"]), move=True),
            Tool("interact", "互动", "面朝一个方向按空格，并把文字读完。不填方向就保持现在的朝向。没有文字时，会报告身边的画面是变了以后停住（可能打开了什么，也可能是有人走过），还是只有一直在动的地方（像火苗、水波）在变。", {"direction": direction}, lambda a: g.interact(a.get("direction")), [], move=True),
            Tool("press_keys", "按键", "依次按键，用于菜单、选项和战斗指令。没有文字时按方向键，途中有人说话就停下来读，并报告后面几个键没有按。", {"keys": {"type": "array", "items": {**STR, "enum": list(KEYS)}}}, lambda a: g.press(a["keys"]), move=True),
            Tool(
                "battle_round",
                "战斗",
                "省事的打法。a = 全体自动普攻，一直打到战斗结束（只用普攻，适合弱小的怪；我方掉血过半会自动停下）；"
                "r = 全体重复上一回合的指令，打 rounds 回合（一次最多 5 回合；我方有人倒下或有人说话时，看完那一回合就停下）。",
                {"key": {**STR, "enum": ["a", "r"]}, "rounds": INT},
                lambda a: g.battle(a["key"], a.get("rounds", 1)),
                ["key"],
                move=True,
            ),
            Tool(
                "battle_orders",
                "下指令",
                "给每个能行动的人各下一条指令，然后看完这一回合，报告打出的数字和体力变化。按出手选择的顺序（头上有 ▲ 的先）排列。"
                "act：attack 普攻，magic 仙术，joint 合击（全队一起出手，这一回合只下这一条），item 用道具，throw 投掷道具，defend 防御，best 让游戏自动挑最强的仙术，flee 逃跑。"
                "magic、item、throw 要用 row、col 指明第几行第几列（从整个列表的第一行数起；列表长了会滚动，滚出画面的行也算），name 写它的名字，记录里会用到；不填 row 就只打开列表给你看，报告说列表开着，这个人的指令还没下；排在它后面的也不会下。选中后按回车没反应会再按一次，两次列表都没关才报“选不了”。"
                "x、y 是目标在画面上的位置（敌人或自己人都行），不填就用默认目标。",
                {"orders": {"type": "array", "items": order}},
                lambda a: g.battle_orders(a["orders"]),
                move=True,
            ),
            Tool("wait", "等待", f"让游戏自己走一会儿（最多 {MAX_WAIT:g} 秒）：等动画、过场、片尾，或等人走开。出现文字就提前停下来读。", {"seconds": NUM}, lambda a: g.wait(a["seconds"]), move=True),
            Tool(
                "view_map",
                "看地图",
                "看这个区域拼出来的大地图。绿点是走过的格子，红点是被挡住的格子，黄点是现在的位置。"
                "蓝色的地面：没走过，但颜色和走过的地面一样，又和它连着（离走过的格子 3 步以内的不涂）。橙点：这样的地面或走过的地面到了看过的画面的边上，再过去还没看过。"
                "紫色的地面和紫点：同样的意思，但拿不准能不能走。这些只是按颜色猜的：标了的可能走不通，没标的也可能能走。"
                "出口通到本区域别处时，有蓝线从出口连到出来的那一格（蓝圈）。标签挤不下时会挪开，用灰色细线连着它的位置。",
                {},
                lambda a: "本区域的地图。",
                picture=lambda: self.world.map_picture((960, 720)),
            ),
            Tool("walk_on_map", "按地图走", "走到上一张 view_map 大地图上的某个位置。点在走过的格子（绿点）上时，和 travel_to 一样会走已知的出口，比如隔着楼梯的另一层；点在没走过的格子上就直接走过去，不找出口；只有它 3 格以内有走过的格子，而那些格子要经过已知的出口才到得了时，先走出口过去。", spot, self._walk_on_map),
            Tool("travel_to", "前往", "前往已知的标记或已命名的区域。沿走过的格子走；走过的路断开时，从没走过的格子最少的地方穿过去。走过的格子之间同一步两次被挡，或者在两层路交叉的地方两边都被挡，就改走别的走过的路，可能很远。两层路上下重合一长段时，在哪一层被挡过会分开记住。走过的路要穿过几处共用一张图的房间（比如样子相同的城楼），而直接过去只隔 3 格以内没走过的格子时，先试直接过去，过不去再绕。走过的出口上走不动时，会再等约 3 秒，看是不是要过一会儿才换场景（比如载着人升降的方板）。", {"place": STR}, lambda a: g.travel(a["place"]), move=True),
            Tool("mark_place", "做标记", "给一个位置起名记住：脚下的格子，或当前画面 (x, y) 处的格子。", {"name": STR, **spot}, self._mark, ["name"], picture=False),
            Tool("name_area", "给地方命名", "给当前区域命名。", {"name": STR}, self._name_area, picture=False),
            Tool("save_game", "存档", "存档（只能在地图上）。进度栏位由程序安排。", {"label": STR}, lambda a: g.save_game(a["label"], self._notes()), move=True),
            Tool("load_game", "读档", "读取一个进度，没存的内容会丢失。在标题画面上也能用：会选“旧的回忆”，再选进度。", {"slot": INT}, self._load),
        ]
