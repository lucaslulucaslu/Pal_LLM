"""Actions a player would think in ("walk over there", "talk to her"), carried out key by key
while watching the screen. `win` is a GameWindow or anything with the same methods."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from pal_llm.kit import Report
from pal_llm.pictures import differing, widened

from . import vision
from .battle import Battle, Round, is_defeat
from .vision import HERO, OUT_H, OUT_W, changed, in_battle, read_text_state, same_text
from .world import BESIDE, DIRS, KEEP, KNOWN_AREA, OVER, RETRY, SAME_PLACE, SURELY_KNOWN, Area, Pos, World, add, blind_ahead, dist, tile_at

STEP_TIMEOUT = 0.45  # s without a step while holding an arrow = blocked (one step takes 0.1 s)
# Pixels in the hero's box that change when he turns towards an obstacle: 23 at least in 500 walks that got nowhere, mostly over 300. While
# the story held him (2 recordings, in one of them 3 different arrows) and where he faced that way already: 0.
TURNS = 12
HELD = "按了不同的方向键，人没有转身，也没有移动（撞到障碍时他会转身）。现在他不听方向键，可能是剧情还在放。刚才在这一格按的不算撞到障碍，没有记红 ×。"
# Part of the picture that changes within 0.15 s after the arrow was released, where it fits the map badly. On stairs which
# the game climbs for us 0.24 and more. Of 1600 other walks only 7 ended with so bad a fit, and there it was at most 0.13.
CARRIED = 0.18
# How bright that picture still is after these 0.15 s, if the scene is fading out: 0.75 to 0.83 of what it was. In 776 pictures
# from walks that went on in the same place it was 0.90 at least. A dimmed picture hardly counts as changed.
DIMMED = 0.87
# Darkest picture on the way from one place to another, as a share of how bright it is there. In 33 passages that end within 4
# steps on the same map it was 0.22 at most, seen every 0.13 s; where we had only lost track for a moment 0.93 and more.
FADED = 0.5
DEAF = 2.0  # s for which the game may ignore the arrows once the map is back after a fight; the first step came after 1.4 to 1.8
# Part of the picture around the hero that has changed since space was pressed and then stands still. Where a door, a gate or a
# trapdoor opened 0.026 and more (12 times); 0.007 at most beside braziers, lava or a table full of candles that flicker by
# themselves, and where a drugged head makes everything sway (25 times). Whoever walks by leaves up to 0.09, so that is still told.
STAYS = 0.015
# How well the picture in which a scene change ended (or somebody began to speak) fits the map within 4 steps of where we stand
# when the place is first known. In 432 new places of 74 recordings: 0.09 at most all 7 times when the story had gone on to yet
# another scene. Where it was the same one 0.30 at least: as night had fallen, or a leaf had carried us on; nearly always over 0.8.
ELSEWHERE = 0.2
# Part of the picture that differs by more than ANOTHER_BY from the one no map fitted, before it is worth another look at all maps: that
# takes 1 s with 232 of them. After 364 scene changes into a place we did not know 287 pictures did not change any more at all. In the
# others somebody walking about or a torch changed 0.023 at most, a scene that went on 0.077 and more. At night the maps' colours are
# several times as bright as the picture, so even a small difference counts.
ANOTHER_BY, ANOTHER = 4, 0.04
# vision.wings, the middle value of a ride. Three flights with a big bird that sets the hero down and is gone: 0.24 and more. In 421
# other actions where the picture scrolled (leaves, hollow trees, stairs, plain walks) 0.
FLOWN = 0.12
MAX_BUMPS = 6  # obstacles to feel out during one walk before asking the model again
DOOR_TRIES = 3  # old obstacles to try again when no known way is left: a gate was 3 tiles wide, a wall is not worth more
CN = {"up": "右上", "right": "右下", "down": "左下", "left": "左上"}  # the arrow keys as seen on screen
ALIKE_AHEAD = "再走下去满屏都是一样的地面，认不出走到了哪里"
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}
# Steps to try straight on from an exit that was only assumed where we arrived. On the maps of all recordings the way back was found
# 0 to 3 tiles ahead of there about 700 times, 4 to 7 tiles 17 times and once 10. With 4 steps travel gave those up, one step before the door.
AS_FAR = 8
# Straight stretches without getting nearer to the goal or finding a new obstacle; a safety net against correcting back and forth forever.
# Counted over the whole walk it broke off one of 192 steps and 42 turns through a town that never came to the same tile twice.
MAX_RUNS = 30
# A new fight shows the battlefield without wheel and panels for up to 0.19 s (87 fights), after 0.4 s and more of fading. A shortcut that
# began just then did not know that it was in a fight.
TO_ARMS = 0.6
# s until it gets dark after a known exit has let us no further. A platform that goes down with the hero took 1.7 to 2.2 s from his last step
# on (4 rides); 0.6 s of that are over when we see that he is held.
SINKS = 3.0
MAX_WAIT = 60.0  # s; what is waited for ends it earlier: a text, a lost fight
MAX_RIDE = 40.0  # s the game may carry the hero along before we stop watching; a leaf on a pond took up to 14


class Game:
    _behind: np.ndarray | None = None  # what we saw when the last scene change ended in a place we did not know
    _edge: tuple[Area, Pos, np.ndarray] | None = None  # where _run last stopped before ground that looks the same everywhere, and the picture there
    # Where an arrow last did nothing at all, not even turn the hero: the area, the tile, how he looked, and for each such arrow whether
    # the obstacle noted there was a new one
    _numb: tuple[Area, Pos, np.ndarray, dict[str, bool]] | None = None
    _turns = False  # have we seen him turn to an obstacle since the program began? Before that, not turning tells nothing
    flown = False  # was it something in the air that moved the hero on during the last wait_still?

    def __init__(self, win, world: World, state_dir: Path | None = None):
        self.win, self.world = win, world
        self.saves_path = state_dir / "saves.json" if state_dir else None
        self.saves: dict[str, dict] = {}
        if self.saves_path and self.saves_path.exists():
            self.saves = json.loads(self.saves_path.read_text(encoding="utf-8"))
        for s in self.saves.values():  # what World took off a map when it was loaded
            if (place := s.get("place")) and (to := world.moved.get((place[0], tuple(place[1])))):
                s["place"] = [to[0], to[1]]
                self._write_saves()
        self.fight = Battle(win)
        self._left: tuple[int, Pos, str] | None = None  # where and how we last walked off a map
        self._back: str | None = None  # the arrow that leads back there, if it is not simply the opposite one; "": not from where we are
        self.night = False
        self.darkest = 0.0  # mean brightness of the darkest picture during the last wait_still
        self.ride = (0.0, "")  # s for which the game moved the hero on by itself meanwhile, and the direction at the end
        self.resume()
        self.sync()

    # --- seeing --------------------------------------------------------------
    def sync(self, near: bool = False) -> np.ndarray:
        """Look at the screen and update our position on the map. `near`: see _place."""
        f = self.win.capture()
        self.fight.notice_spoils(f)
        if is_defeat(f):
            self._defeated()
        elif read_text_state(f).kind == "none":
            self._place(f, near)
        return f

    def _defeated(self) -> None:
        """The game goes back to the last save, so where we were and how we came there means nothing any more."""
        self.fight.defeat()
        self._left = None
        self.world.lost()
        if self.saves:
            self._expect(max(self.saves.values(), key=lambda s: max(s.get("time", 0), s.get("loaded", 0))))

    def _expect(self, save: dict) -> None:
        """A saved game is being loaded: that is where we shall be."""
        if place := save.get("place"):
            self.world.last = (place[0], tuple(place[1]))
        for a in self.world.areas.values():
            a.trail.clear()  # we did not walk there from here

    def situation(self) -> str:
        """One word for what is on screen, see shortcuts.STATES."""
        f = self.win.capture()
        if is_defeat(f):
            return "lost"
        kind = read_text_state(f).kind
        if in_battle(f):
            return "battle"
        if kind != "none":
            return "menu" if kind in ("menu", "choice") else "text"
        if self.world.area is None and not self._place(f):
            end = self.win.now() + TO_ARMS
            while self.fight.ended and self.win.now() < end:
                self.win.sleep(0.05)
                if in_battle(f := self.win.capture()):
                    self._place(f)  # the fight begins
            return "elsewhere" if self.fight.ended else "battle"
        return "map"

    def _view(self, f: np.ndarray) -> np.ndarray:
        """Maps are kept in day colours, so a place is the same place at night."""
        night = vision.is_night(f)
        self.night = self.night if night is None else night
        return vision.daylight(f, self.night)

    def _place(self, f: np.ndarray, near: bool = False, faded: bool = False) -> bool:
        """Where are we? `near`: look only around the last place we knew. `faded`: see _link."""
        w = self.world
        if in_battle(f):
            w.lost()
            self.fight.begin()
            return False
        f = self._view(f)
        if w.area:
            around = [add(add(w.pos, (1, 0), i), (0, 1), j) for i in range(-3, 4) for j in range(-3, 4)]
            q, p = w.area.locate(f, around)
            if q >= SAME_PLACE and p is not None:
                w.stand(w.area, p, f, q)
                self.fight.over = True
                return True
            w.lost()
        if w.recognise(f, near):
            self.fight.over = True
            self._link(faded)
            return True
        return False

    def _follow(self, f: np.ndarray) -> None:
        """No text on screen: does the story walk the hero about? Then keep up with him. Left alone he was 11 steps from the last
        place we knew when it was over, too far to be recognised. What he crosses that way is seen, but not taken for ground we
        can walk on. Where the picture tells nothing, dark or on open water, we wait for better."""
        w = self.world
        # The first letter of a page is not taken for text yet, but beside it there is a portrait, which must not get onto the
        # map: 50 of these pixels then, and never more than 1 in 184 pictures without text.
        if not w.area or in_battle(f) or vision.ink(f).sum() >= 10:
            return
        v = self._view(f)
        if w.area.match(v, w.pos) >= SURELY_KNOWN:
            return  # he stands still
        # He walks 10 steps a second, also while our own picture for the player is drawn: 8 steps lay between two actions.
        q, p = w.area.locate(v, [add(w.pos, (i, j)) for i in range(-9, 10) for j in range(-9, 10)], only_here=True)
        if q >= KNOWN_AREA and p is not None and p != w.pos:
            w.pos, w.last = p, (w.area.id, p)
            w.area.paint(v, p, q)

    def _link(self, faded: bool = False) -> None:
        """We arrived somewhere after walking off a map: remember the connection. `faded`: on that very step the picture went
        dark and came back, with no fight or text in between."""
        w = self.world
        if self._left and w.area:
            i, p, k = self._left
            same_spot = w.area.id == i and dist(w.pos, p) <= 4  # e.g. after a battle
            # A passage can be as short as 2 steps, but it takes us on. Out of a door and in again we were back behind p.
            if same_spot and faded and dist(w.pos, p) >= 2 and self._along(p, w.pos, DIRS[k]) > 0:
                same_spot = False
            if not same_spot:
                w.connect(i, p, k, w.area.id, w.pos)
                w.went(i, p)
                # Doors nearly always lead back: assume so until we have walked it. Within one map the way we came may itself end
                # that close to where it began: a way back begins nearer to where we are now.
                back = [at for at, (_, to, q) in w.area.exits.items() if to == i and dist(q, p) <= 6]
                known = any(w.area.id != i or dist(at, w.pos) < dist(at, p) for at in back)
                if self._back != "" and not known and not self._led_on():
                    w.connect(w.area.id, w.pos, self._back or OPPOSITE[k], i, p)
                    w.area.guesses.add(w.pos)
                w.save(w.areas[i])
        self._left = self._back = None

    def _led_on(self) -> bool:
        """Has the story taken us on to another scene since the last scene change? Up the outside of a tower, onto its roof and
        then inside, as recorded. Then there is no door behind us."""
        w = self.world
        if self._behind is None or not w.area:
            return False
        near = [add(w.pos, (i, j)) for i in range(-4, 5) for j in range(-4, 5) if abs(i) + abs(j) <= 4]
        # Not Area.locate: with so many tiles it looks at a few pixels first, and a swaying picture does not get past that.
        return max(w.area.match(self._behind, p) for p in near) < ELSEWHERE

    def wait_still(self, still: float = 0.4, timeout: float = 4.0, tol: float = 0.02, enough=None) -> np.ndarray:
        """Wait until the picture stops changing (fades, animations). `enough` is asked about every picture as bright as the
        one before it, and given both: is there no need to wait any longer? While the game carries the hero along the time is not up, nor
        does any place on the way count."""
        f, begin = self.win.capture(), self.win.now()
        since, end = begin, begin + timeout
        self.darkest, self.ride = float(f.mean()), (0.0, "")
        beside: list[float] = []
        while self.win.now() < end:
            self.win.sleep(0.1)
            g, now = self.win.capture(), self.win.now()
            self.darkest = min(self.darkest, float(g.mean()))
            # A fade changes every pixel by very little at a time: watch the brightness as well.
            fades = abs(float(g.mean()) - float(f.mean())) > 0.01 * float(f.mean())
            moved = vision.slide(f, g)  # on open water hardly a pixel changes
            if any(moved):
                since, end = now, min(now + timeout, begin + max(timeout, MAX_RIDE))
                u, r = moved
                beside.append(vision.wings(f, g, moved))
                self.ride = now - begin, (("up" if u > 0 else "down") if abs(u) >= abs(r) else ("right" if r > 0 else "left"))
            elif fades or (changed(f, g) > tol and not vision.only_ripples(f, g)):
                since = now
            f, before = g, f
            if self.win.now() - since >= still or (enough and not fades and not self.ride[0] and enough(f, before)):
                break
        self.flown = bool(beside) and float(np.median(beside)) > FLOWN
        return f

    def picture(self) -> Image.Image:
        """Current screen as shown to the model."""
        f = self.sync()
        img = vision.rulers(vision.enlarge(f))
        if self.world.area is None or read_text_state(f).kind != "none":
            return img
        out = Image.new("RGB", (OUT_W + 240, OUT_H), (24, 24, 24))
        out.paste(self.world.overlay(img), (0, 0))
        out.paste(self.world.map_picture((236, 716), labels=False), (OUT_W + 2, 2))
        return out

    # --- holding the world still -------------------------------------------------
    def pause(self) -> None:
        """Nothing moves while the model thinks, wherever we are: the whole game is stopped."""
        self.win.hold()

    def park(self) -> bool:
        """Leave the game with its main menu open, so that nothing happens to the hero after we are gone."""
        f = self.win.capture()
        if self.world.area is None or read_text_state(f).kind != "none" or not self._place(f):
            return False  # battle, cutscene, text or an unknown place: leave it alone
        self.win.tap("esc")
        if self._wait_cursor(self.MAIN, timeout=0.8) is not None:
            return True
        # Something opened that we cannot read (say, a colour scheme never seen before). Close it again:
        # left open, it would swallow the next keys.
        corner = np.s_[8:26, 6:88]
        if changed(f[corner], self.win.capture()[corner]) > 0.5:
            self.win.tap("esc")
            self.win.sleep(0.4)
        return False

    def compare_maps(self) -> None:
        """Have we been here before, on another map? Or does this map show two places, or steps on ground where nobody could count
        them? Takes a while, so it is done while the game is held."""
        f = self.win.capture()
        if self.world.area and read_text_state(f).kind == "none":
            if moved := self.world.separate():
                old, tiles, new = moved
                for s in self.saves.values():
                    if (place := s.get("place")) and place[0] == old and tuple(place[1]) in tiles:
                        s["place"] = [new, place[1]]
                self._write_saves()
            self.world.tidy_lawn()
            self._rejoin(f)

    def _rejoin(self, f: np.ndarray) -> None:
        w = self.world
        w.rejoin(self._view(f))
        if w.joined:  # the saves remember places by the number of their map, which the next new map will get
            for s in self.saves.values():
                if (place := s.get("place")) and place[0] in w.joined:
                    i, off = w.joined[place[0]]
                    s["place"] = [i, add(place[1], off)]
            w.joined.clear()
            self._write_saves()

    def resume(self, keep_menu: bool = False) -> None:
        """Let the game go on, and close the main menu unless the player wants to press more keys in it."""
        self.win.release()
        for _ in range(0 if keep_menu else 3):
            if self._cursor(self.MAIN) is None:
                return
            self.win.tap("esc")
            end = self.win.now() + 0.8
            while self.win.now() < end and read_text_state(self.win.capture()).kind != "none":
                self.win.sleep(0.04)

    # --- walking -------------------------------------------------------------
    @staticmethod
    def _along(start: Pos, p: Pos, d: Pos) -> int:
        """Steps from start to p, counted in direction d only."""
        return (p[0] - start[0]) * d[0] + (p[1] - start[1]) * d[1]

    def _on_line(self, v: np.ndarray, start: Pos, d: Pos, reach: range) -> tuple[float, Pos | None, Pos]:
        """Which tile are we on, walking from `start` in direction d? Somebody who walks into the hero pushes him one tile
        aside. Where the ground looks alike the tiles on the line still fit by 0.6 to 0.7 then, and all that is drawn from
        there on lies beside its true place; the tile he was pushed to fits by 0.98. The third value is the start of the
        line we are on now."""
        area = self.world.area
        assert area
        q, p = area.locate(v, [add(start, d, i) for i in reach])
        if q < KNOWN_AREA:
            # At the end of a bridge the game itself moved him 5 tiles aside, 3 of them after this walk had begun.
            lines = [add(start, (d[1], d[0]), j) for j in (-1, 1, -2, 2, -3, 3)]
            # He is pushed there at once: further on it would be the game walking him up some stairs.
            s, at = area.locate(v, [add(line, d, i) for line in lines for i in reach[:3]])
            if s >= KNOWN_AREA and at is not None:
                return s, at, next(line for line in lines if (at[0] - line[0]) * d[1] == (at[1] - line[1]) * d[0])
        return q, p, start

    def _let_go(self, seen: tuple[np.ndarray, Pos] | None) -> tuple[np.ndarray, Pos | None]:
        """The arrow is up. Wait 0.13 s, in which a step already begun finishes. Does the picture go on by half steps? Then the
        game moves the hero on by itself. Returns the last picture and the tile where that began, None if it did not.
        `seen`: the last picture that fitted a tile, and that tile."""
        self.win.sleep(0.13)  # half a step of a ride takes 0.1 s
        f = self.win.capture()
        for _ in range(3 if seen else 0):
            v = self._view(f)
            ride, on = self._ridden(seen, v)
            if ride:
                return f, ride
            if on == seen[1]:
                break
            seen = v, on  # a step too far. Did it take us onto something that moves?
            self.win.sleep(0.07)
            f = self.win.capture()
        return f, None

    @staticmethod
    def _ridden(seen: tuple[np.ndarray, Pos], v: np.ndarray) -> tuple[Pos | None, Pos]:
        """The tile where the game began to move the hero on by itself between `seen` and the picture v, None if it did not,
        and the tile he has come to. Three half steps are one of his own and the first half of the ride."""
        u, r = vision.slide(seen[0], v)
        on = add(seen[1], (int(u / 2), int(r / 2)))
        return on if u % 2 or r % 2 else None, on

    def _held(self, key: str, before: np.ndarray, f: np.ndarray) -> bool:
        """The arrow has not moved the hero from his tile. Does the story hold him? At an obstacle he turns to it. If he did not, he may
        have looked that way already, but not two ways at once."""
        w = self.world
        area, p, now = w.area, w.pos, f[HERO]
        assert area
        turned, in_view = differing(before[HERO], now).sum() >= TURNS, area.shows_hero(self._view(f), p)
        self._turns = self._turns or bool(turned and in_view)
        if turned or not in_view or not self._turns:
            self._numb = None
            return False
        if not self._numb or self._numb[0] is not area or self._numb[1] != p or differing(self._numb[2], now).sum() >= TURNS:
            self._numb = area, p, now.copy(), {}
        q, tried = add(p, DIRS[key]), self._numb[3]
        tried.setdefault(key, q not in area.blocked and (p, q) not in area.walls)
        if len(tried) < 2:
            return False
        for k, new in tried.items():
            if new:
                area.not_refused(p, DIRS[k])
                tried[k] = False
        return True

    def _run(self, key: str, n: int, wait: float = 0.0) -> tuple[int, str]:
        """Hold an arrow until n steps have scrolled by. Returns (steps, "ok"|"blocked"|"held"|"cut"|"text"|"plain"), "held": the hero
        does not obey the arrows now, "plain": stopped where the ground ahead looks the same everywhere. `wait`: so much later than
        usual the first step may come."""
        w, win = self.world, self.win
        area, start, d = w.area, w.pos, DIRS[key]
        assert area
        if self._edge and self._edge[0] is area and self._edge[1] == start and blind_ahead(self._edge[2], d):
            return 0, "plain"  # with the arrow down we would be a step further out each time
        k, bad, event = 0, 0, "ok"
        sure = start  # the last tile we were on without any doubt
        seen: tuple[np.ndarray, Pos] | None = None  # the last picture that fitted a tile, and that tile
        ride: Pos | None = None  # where the game began to move the hero on by itself
        before: np.ndarray | None = None  # the first picture: he turns 0.04 s after that at the earliest
        win.key_down(key)
        try:
            progress = win.now() + wait
            while k < n:
                f = win.capture()
                before = f if before is None else before
                if not area.id and in_battle(f):
                    return k, "cut"  # the throwaway map of walk_legs shows the battlefield itself, so that fits it for good
                v = self._view(f)
                q, p, line = self._on_line(v, start, d, range(max(0, k - 1), k + 5))
                if q >= KNOWN_AREA and p is not None:
                    seen = v, p
                elif seen and (ride := self._ridden(seen, v)[0]):
                    break
                if line != start:
                    if (i := self._along(start, p, d)) >= n:
                        break  # let go first, then look again below
                    win.sleep(0.06)  # look twice: a picture that scrolls by on its own (64 px a second) fits only for a moment
                    v = self._view(win.capture())
                    q, p = area.locate(v, [add(line, d, j) for j in range(max(0, i - 1), i + 5)])
                    if q >= KNOWN_AREA:
                        start, k, progress, sure = line, self._along(start, p, d), win.now(), p
                        w.stand(area, p, v, q, paint=False)
                elif q < SAME_PLACE or p is None:
                    bad += 1
                    if bad >= 3:
                        event = "cut"
                        break
                else:
                    bad = 0
                    sure = p if q >= KNOWN_AREA else sure
                    i = self._along(start, p, d)
                    if i > k:
                        for j in range(k + 1, i):
                            area.visited.add(add(start, d, j))
                        k, progress = i, win.now()
                        # Painting takes 0.05 to 0.1 s where the picture ripples or lava glows, 0.01 s elsewhere. Near the
                        # end the arrow would be let go too late, a step too far. The last tile is painted after that.
                        w.stand(area, p, v, q, paint=q > 0.8 and k < n - 1)
                        if k < n and blind_ahead(v, d):
                            event = "plain"
                            break
                if win.now() - progress > STEP_TIMEOUT:
                    event = "text" if read_text_state(f).kind != "none" else "blocked"
                    break
                win.sleep(0.01)
        finally:
            win.key_up(key)
        if ride is None:
            f, ride = self._let_go(seen if event in ("ok", "blocked", "plain") else None)
        if ride is not None:  # what lies on the way is no ground to walk on, and none of it the way out
            w.pos, w.last = ride, (area.id, ride)
            area.visited.add(ride)
            return max(0, self._along(start, ride, d)), "cut"
        v, near = self._view(f), 7 if event == "cut" else 4
        q, p, line = self._on_line(v, start, d, range(max(0, k - 1), k + near))
        if event == "cut":
            if q < SAME_PLACE or p is None:
                return k, event
            event = "ok"  # only lost track for a moment
        if read_text_state(f).kind != "none":
            return k, "text"
        if SAME_PLACE <= q < KNOWN_AREA or line != start:
            win.sleep(0.15)
            g = win.capture()
            if changed(f, g) > CARRIED or g.mean() < DIMMED * f.mean():
                # The game walks the hero on by itself, up a flight of stairs for example, and not from tile to tile: the
                # tiles found since were only alike (bricks). Steps to correct them would be taken for the way out. Or it has
                # done so and the scene is going dark: travel once took that for 4 steps across the stairs, and forgot them.
                w.pos, w.last = sure, (area.id, sure)
                return k, "cut"
        if q >= SAME_PLACE and p is not None:
            w.stand(area, p, v, q)
            start = line
            k = max(0, self._along(start, p, d))
            area.walked(start, d, k)
            if event != "blocked" or k:
                self._numb = None
            if event == "blocked" and not k and before is not None and self._held(key, before, f):
                event = "held"
            elif event == "blocked" and k < n:
                area.refused(p, d)
            elif event == "plain":
                self._edge = area, p, v
                event = "ok" if k >= n else event
        else:
            event = "cut"
        return k, event

    def _begin_walk(self) -> Report | None:
        """Make sure we stand on a map. A place we do not recognise becomes a new area."""
        f, end = self.sync(), self.win.now() + 8
        # In the middle of a round the battlefield shows no panels. Without a sign that the fight is over it is no new place.
        while self.world.area is None and not self.fight.ended and self.win.now() < end and not in_battle(f) and read_text_state(f).kind == "none":
            self.win.sleep(0.25)
            f = self.sync()
        if read_text_state(f).kind != "none":
            return self.read_dialogue("有文字开着，先读完了，没有走动。")
        if self.world.area is None:
            f = self.wait_still(0.4, 5.0)  # a fade or cutscene may still be running
            if read_text_state(f).kind != "none":
                return self.read_dialogue("出现了文字，先读完了，没有走动。")
            if in_battle(f):
                return Report("没有走动：正在战斗。")
            if f.max(2).mean() < 6:
                return Report("画面是黑的，等场景出现再走。")
            if not self._place(f):
                self.world.new_area(self._view(f))
                self._link()
        else:
            self._rejoin(f)
        for a in self.world.areas.values():  # whoever stood in the way last time has moved on, on other maps as well
            a.busy.clear()
            a.bumped.clear()
            a.held.clear()
        return None

    def _after_cut(self, key: str, at: Pos | None = None) -> Report:
        """The picture changed on the step from `at` (where we are, if not given) in direction `key`."""
        w = self.world
        assert w.area
        self._left, name = (w.area.id, at or w.pos, key), w.area.label
        i, p, _ = self._left
        self._behind = None
        w.save()
        w.lost()
        # Where a known exit leads we need not wait for the picture to rest: 0.5 s after the hero had come out of a house somebody
        # walked into him and pushed him back through the door. But he may still be on some stairs the game climbs for us: there
        # a picture fits a tile near the end for 0.06 to 0.13 s. So three in a row, 0.16 s in all, have to show the same tile.
        def arrived(g: np.ndarray, before: np.ndarray) -> bool:
            if fight_on(g, before):
                return True
            v = self._view(g)
            if not w.came_through(v, self._view(before)):
                return False
            self.win.sleep(0.06)
            return w.came_through(self._view(self.win.capture()), v)

        f = self.wait_still(0.5, 6.0, enough=arrived)
        took, way = self.ride
        # The leaf that carried us here lies where the last bit of the ride came from, whichever way we had stepped on it.
        # A bird does not wait for us where it has set us down.
        self._back = "" if self.flown else OPPOSITE[way] if way else None
        ride = f"，被游戏带着移动了约 {took:.0f} 秒" if way else ""
        tried: np.ndarray | None = None  # the last picture that was held against the maps
        for _ in range(6):  # the new scene may still be fading in, or somebody begins to speak: that took 0.7 s at most once it was still
            if read_text_state(f).kind != "none":
                # A story that walked the hero on into the new scene before anybody spoke: he does not stand at the door now. Of 9
                # new places entered with a story it did so in two, and only there the way back was somewhere else (9 steps and more
                # away). A leaf that carries us does not make it dark.
                if way and self.darkest < FADED * float(f.mean()):
                    self._back = ""
                self._look_behind(f)
                return self.read_dialogue(f"在{name}的 {self._left[1]} 向{CN[key]}走时换了场景，出现了文字。")
            faded = self.darkest < FADED * float(f.mean())
            again = tried is not None and changed(tried, f, ANOTHER_BY) <= ANOTHER
            tried = tried if again else f
            if not again and self._place(f, faded=faded):
                w.save()
                if w.area.id == i and w.area.exits.get(p) != (key, i, w.pos):  # _link found no passage from there to here
                    if not faded:
                        # We never left, a few pictures just did not fit (lava, 2 steps). Stairs the game climbs for us do not get
                        # dark either, but took us 5 steps and more in all recordings, so _link keeps them as a passage.
                        return Report(f"向{CN[key]}走时一时认不准位置，停了下来。这不是走出了{name}，人还在里面：现在在 {w.pos}，离最后认准的那一格 {dist(w.pos, p)} 步。")
                    # Out and in again, pushed by somebody for example.
                    return Report(f"向{CN[key]}走出了{name}，又回到了原处：现在在{w.area.label}的 {w.pos}，离走出去的那一格 {dist(w.pos, p)} 步。")
                return Report(f"向{CN[key]}走出了{name}{ride}，来到认识的地方{w.area.label}。")
            if in_battle(f):
                return Report(f"在{name}的 {self._left[1]} 向{CN[key]}走时进入了战斗。")
            self.win.sleep(0.25)
            f = self.win.capture()
        self._look_behind(f)
        return Report(f"在{name}的 {self._left[1]} 向{CN[key]}走时整个画面变了{ride}：到了新地方，或者是过场动画。")

    def _look_behind(self, f: np.ndarray) -> None:
        """Remember the picture for _led_on. A black one or a battlefield says nothing about where we came out."""
        self._behind = None if in_battle(f) or f.max(2).mean() < 6 else self._view(f)

    def walk_path_to(self, goal: Pos, walked_only: bool = False, better=None, most: int = 10**6, known: float = 1.0) -> tuple[str, Report]:
        """Returns (status, report); status "arrived" | "blocked" | "held" | "cut" | "text".
        `better` is asked after every bump: is there another way now that we know of this obstacle?
        `most`: give up when it takes more steps than this. `known`: see Area.path."""
        w, bumps, runs, steps, tries = self.world, 0, 0, 0, 0
        assert w.area
        start, area = w.pos, w.area
        past = None  # the step that took us too far, if the last run did: which way, from which tile
        look: list[str] = []  # steps to the other side, to see whether another floor crosses here
        left = 10**6  # the shortest way that was left since the last bump
        while w.pos != goal:
            enough = bumps > MAX_BUMPS  # no more feeling out. But an old obstacle on the straight way may be gone
            path = look or (None if enough else area.path(w.pos, goal, walked_only, known=known))
            if again := path is None and not walked_only and tries < DOOR_TRIES:
                path = area.path(w.pos, goal, again=True, retry=0.0 if enough else RETRY, known=known)
                if enough and path and not area.blocked & {add(w.pos, step) for step in _sums(path)}:
                    path = None
            if path is None and enough:
                return "blocked", Report(f"停在 {w.pos}，离 {goal} 还差 {dist(w.pos, goal)} 步：一路撞到 {bumps} 处障碍。")
            if path is None:
                why = "那一格走不上去" if goal in area.blocked | area.busy else "绕开已知的障碍后没有路了"
                return "blocked", Report(f"停在 {w.pos}，离 {goal} 还差 {dist(w.pos, goal)} 步：{why}。")
            if steps + len(path) > most:
                return "blocked", Report(f"停在 {w.pos}，离 {goal} 还差 {dist(w.pos, goal)} 步：中间隔着东西，要绕远路，没有接着走。")
            if not look and len(path) < left:
                left, runs = len(path), 0
            runs += 1
            if runs > MAX_RUNS:
                return "blocked", Report(f"停在 {w.pos}，离 {goal} 还差 {dist(w.pos, goal)} 步：来回修正太多次。")
            n = 1
            while n < len(path) and path[n] == path[0]:
                n += 1
            look = []
            k, event = self._run(path[0], n)
            steps += k
            if event == "cut":
                # Gone before the first step back: it was the step too far that led out, the picture just changes later.
                return "cut", self._after_cut(*(past if past and not k else (path[0], w.pos)))
            past = (path[0], add(w.pos, DIRS[path[0]], -1)) if k > n else None
            if event == "text":
                return "text", self.read_dialogue(f"走到 {w.pos} 时出现了文字。")
            if event == "held":
                w.save()
                return "held", Report(f"停在 {w.pos}，离 {goal} 还差 {dist(w.pos, goal)} 步：{HELD}")
            if event == "plain":
                w.save()
                return "blocked", Report(f"停在 {w.pos}，离 {goal} 还差 {dist(w.pos, goal)} 步：向{CN[path[0]]}{ALIKE_AHEAD}。")
            if event == "blocked":
                bumps += 1
                left = 10**6  # the way round it may be longer
                tries += again
                look = [OPPOSITE[path[0]]] * area.across(w.pos, DIRS[path[0]])
                if not look and better and better():
                    return "blocked", Report(f"停在 {w.pos}，离 {goal} 还差 {dist(w.pos, goal)} 步：一路撞到 {bumps} 处障碍。")
        w.save()
        return "arrived", Report(f"从 {start} 走到 {w.pos}" + (f"，绕过 {bumps} 处障碍。" if bumps else "。"))

    def walk_to(self, x: float, y: float) -> Report:
        if r := self._begin_walk():
            return r
        d = tile_at(x, y)
        if d == (0, 0):
            return Report("那就是你脚下的格子。")
        return self.walk_path_to(add(self.world.pos, d))[1]

    def walk_steps(self, key: str, n: int) -> Report:
        if r := self._begin_walk():
            return r
        n, w = max(1, min(40, n)), self.world
        k = 0
        while k < n:
            i, event = self._run(key, n - k)
            k += i
            if event != "ok" or not i:
                break
        if event == "cut":
            return self._after_cut(key)
        if event == "text":
            return self.read_dialogue(f"向{CN[key]}走了 {k} 步后出现了文字。")
        w.save()
        if event == "held":
            return Report(f"向{CN[key]}走了 {k} 步：{HELD}")
        return Report(f"向{CN[key]}走了 {k} 步" + ("，然后被挡住了。" if event == "blocked" else f"，停了下来：{ALIKE_AHEAD}。" if event == "plain" else "。"))

    def walk_legs(self, legs: list[tuple[str, int]]) -> Report:
        """Close the text on screen and walk at once, leg after leg, without waiting for the picture to rest or for a place
        we know. An enemy beside us attacks again about 9 s after a fight; under water the picture never rests, and
        _begin_walk used up all that time. Where the place is not recognised, the steps are counted on a throwaway map, unless we
        have just walked in there: then that map, and how we came there, would be lost to travel."""
        w, pages, wait = self.world, [], 0.0
        if not legs:
            return Report("没有走动：没有给出方向。", ok=False)
        if read_text_state(self.win.capture()).kind != "none":
            # Two boxes after a fight look like a choice. Anywhere else space would choose something.
            rep = self.read_dialogue(choices=self.fight.over, gone=0.0)
            if read_text_state(self.win.capture()).kind != "none":
                return Report(f"{rep.text}没有走动。", rep.pages, ok=False)
            pages, wait = rep.pages, DEAF
        f, end = self.win.capture(), self.win.now() + 4
        while f.max(2).mean() < 6 and self.win.now() < end:
            self.win.sleep(0.1)
            f = self.win.capture()
        if in_battle(f):
            return Report("没有走动：正在战斗。", pages, ok=False)
        known = self._place(f)
        # To search all maps takes a second. Four recorded fights began meanwhile: the arrows moved the wheel, and were reported as blocked.
        if not known and in_battle(f := self.win.capture()):
            self._place(f)  # the fight begins
            return Report("没有走动：正在战斗。", pages, ok=False)
        if not known and self._left and self.fight.over:  # no fight since we walked in here: a new place, and no enemy to run from
            if r := self._begin_walk():
                return Report(r.text, pages + r.pages, ok=False)
            known = True
        last = w.last
        done, total, event = [], 0, "ok"
        if not known:
            wait = DEAF
            w.stand(Area(0), (0, 0), self._view(f))
        try:
            for key, n in legs[:20]:
                n, k = max(1, min(40, n)), 0
                while k < n:
                    i, event = self._run(key, n - k, wait)
                    k, total = k + i, total + i
                    if event == "cut" and not known and not total and self.win.now() < end and not in_battle(f := self.win.capture()):
                        w.stand(Area(0), (0, 0), self._view(f))  # the map was still fading in
                        continue
                    wait = 0.0
                    if event != "ok" or not i:
                        break
                done.append(f"向{CN[key]}走了 {k} 步" + ("被挡住" if event == "blocked" else f"停下（{ALIKE_AHEAD}）" if event == "plain" else ""))
                if event in ("cut", "text", "held"):
                    break
        finally:
            if not known:
                w.lost()
                w.last = last
        if not known and total:  # a battlefield does not scroll. And we are no longer where we came in
            self.fight.over, self._left = True, None
        text = "，".join(done) + "。" + (HELD if event == "held" else "")
        if event == "cut" and known:
            rep = self._after_cut(key)
            return Report(text + rep.text, pages + rep.pages)
        if event == "text":
            rep = self.read_dialogue(text + "出现了文字。")
            return Report(rep.text, pages + rep.pages)
        if known:
            w.save()
        elif in_battle(self.wait_still(0.5, 3.0, enough=fight_on) if event == "cut" else self.win.capture()):
            text += "进入了战斗。"
        elif event == "cut":
            text += "整个画面变了。"
        return Report(text, pages, ok=total > 0)

    def _walk_known(self, goal: Pos, better=None) -> tuple[str, Report]:
        """Keep to ground walked before if that leads there; shortcuts through unknown ground often end in bushes."""
        w, start = self.world, self.world.pos
        assert w.area
        if w.area.path(start, goal, walked_only=True) is None:
            for p, key in w.area.shut_doors(start, goal)[:DOOR_TRIES]:
                status, rep = self.walk_path_to(p, True)
                if status in ("cut", "text", "held"):
                    return status, rep
                if status == "blocked":
                    break
                k, event = self._run(key, 2)
                if event == "cut":
                    return event, self._after_cut(key)
                if event == "text":
                    return event, self.read_dialogue(f"走到 {w.pos} 时出现了文字。")
                if event == "held":
                    return event, Report(f"停在 {w.pos}：{HELD}")
                if k:
                    break  # it is open now
        for _ in range(2):  # whoever stands on a known way may be gone in a moment
            aim = goal
            if w.area.path(w.pos, goal, walked_only=True) is None:  # marks are often set on a thing beside the way
                if goal in w.area.visited and goal not in w.area.busy:
                    break  # there is a gap in the walked ground. The nearest tile this side of it is often at a wall or a shore
                aim = w.area.nearest_known(w.pos, goal)
                if aim == w.pos or 2 * dist(aim, goal) > dist(w.pos, goal):
                    break
            status, rep = self.walk_path_to(aim, True, better)
            if status == "arrived" and aim != goal:
                status, rep = self.walk_path_to(goal)
                return status, Report(rep.text.replace(f"从 {aim} ", f"从 {start} ", 1), rep.pages)
            if status != "blocked" or (better and better()):
                return status, rep
            self.win.sleep(0.5)
            w.area.busy.clear()
        return self.walk_path_to(goal, better=better, known=KEEP if goal in w.area.visited else 1.0)

    def travel(self, place: str) -> Report:
        if r := self._begin_walk():
            return r
        w = self.world
        found = w.find_place(place)
        if not found:
            names = [n for a in w.areas.values() for n in (*a.marks, a.name or a.label)]
            return Report(f"没有叫“{place}”的地方。已知：{'、'.join(names) or '无'}。")
        return self._travel(place, *found)

    def walk_on_map(self, goal: Pos) -> Report:
        """Walk to a tile picked on the big map. Walked ground may lie on another floor: then the known stairs lead there. So they do
        if the tile was never walked but lies beside such ground: of 216 walks on the big map 6 went straight for a tile like
        that, one step from walked ground behind a gate or on another floor, and all of them ended at the wall between."""
        w, area = self.world, self.world.area
        assert area
        if goal in area.visited:
            return self._travel(str(goal), area, goal)
        beside = {p for p in area.visited if dist(p, goal) <= BESIDE}
        if beside and not beside & set(area._reach(w.pos)):
            near = min(beside, key=lambda p: dist(p, goal))
            if w.route(area.id, near):
                rep = self._travel(str(goal), area, near)
                return self.walk_path_to(goal)[1] if w.area is area and w.pos == near else rep
        return self._walk_known(goal)[1]

    def _travel(self, place: str, area: Area, tile: Pos | None) -> Report:
        w = self.world
        taken: dict[tuple[int, Pos], list[Pos]] = {}  # exit → where we were each time we set out for it
        for _ in range(20):
            assert w.area
            w.area.busy.clear()
            route = w.route(area.id, tile)
            if route is None:
                return Report(f"还不知道怎么从{w.area.label}去{area.label}，需要自己探路。")
            better = lambda: w.route(area.id, tile) not in (None, route)  # noqa: B023, E731 (used at once)
            if not route:
                if tile is None:
                    return Report(f"已经在{area.label}。")
                near = tile if tile not in area.blocked else _closest(area, tile)
                status, rep = self._walk_known(near, better)
                if status == "blocked" and better():
                    continue  # it is on another floor: there are stairs
                if status == "cut" and w.area and not rep.pages:
                    starts = taken.setdefault((area.id, near), [])
                    starts.append(w.pos)
                    if sum(dist(p, w.pos) <= 3 for p in starts) <= 2:
                        continue  # the picture went dark on the way, on a bridge for example, but nothing keeps us here
                return Report(f"前往{place}：{rep.text}", rep.pages)
            door = (w.area.id, route[0])
            starts = taken.setdefault(door, [])
            starts.append(w.pos)
            if len(starts) > 1 and door in w.astray:
                return Report(f"没走到{place}：{w.area.label}的 {route[0]} 那个出口现在通到别处，不知道还有什么别的路。")
            # Several flights of stairs on the way to one exit are no circle: each time we set out from somewhere else, 10 steps
            # on at the least. In a circle we come out of the same door again.
            if sum(dist(p, w.pos) <= 3 for p in starts) > 2:
                break
            key = w.area.exits[route[0]][0]
            status, rep = self._walk_known(route[0], better)
            if status == "blocked" and better():
                continue
            if status == "arrived":
                guess = route[0] in w.area.guesses
                k, event = self._run(key, AS_FAR if guess else OVER)
                late = event == "blocked" and not guess
                if late:
                    event = self._goes_on()
                if event == "text":
                    return self.read_dialogue("在出口处出现了文字。")
                if event == "held":
                    return Report(f"前往{place}：停在出口 {w.pos}：{HELD}")
                if event != "cut" and door not in w.shut:
                    w.shut.add(door)  # closed for now, or a wrong guess of ours: look for another way
                    if k >= OVER:
                        w.areas[door[0]].forget_exit(door[1])  # we walked right over it: there is no exit
                        w.save()
                    if better():
                        continue
                rep = self._after_cut(key, route[0] if late else None) if event == "cut" else Report(f"{route[0]} 的出口这次没有走通。")
                status = "cut" if event == "cut" else "blocked"
            if w.area is None or status != "cut" or rep.pages:
                return Report(f"前往{place}：{rep.text}", rep.pages)
        return Report(f"没走到{place}：总是在几处地方之间来回，请自己一段一段走。")

    def _goes_on(self) -> str:
        """We stand in an exit that has taken us on before, and cannot walk any further. Does it only need a moment, like a platform that
        goes down with us? Returns "cut" when it gets dark, "text", or "blocked" if nothing comes of it."""
        light, end = float(self.win.capture().mean()), self.win.now() + SINKS
        while self.win.now() < end:
            self.win.sleep(0.1)
            f = self.win.capture()
            if float(f.mean()) < FADED * light:
                return "cut"
            if read_text_state(f).kind != "none":
                return "text"
        return "blocked"

    # --- talking -------------------------------------------------------------
    def interact(self, direction: str | None) -> Report:
        """Face a direction, press space, read whatever comes up."""
        note = ""
        if direction:
            if r := self._begin_walk():
                return r
            k, event = self._run(direction, 1)
            if event == "cut":
                return self._after_cut(direction)
            if event == "text":
                return self.read_dialogue(f"向{CN[direction]}移动时出现了文字。")
            if event == "held":
                return Report(f"没有按空格：{HELD}")
            if event == "plain":
                return Report(f"没有转向{CN[direction]}，也没有按空格：{ALIKE_AHEAD}。")
            if k:
                note = f"{CN[direction]}紧邻的格子是空的，所以先往那边走了 {k} 步。"
        before = self.win.capture()
        self.win.tap("space")
        end, late = self.win.now() + 1.3, []
        while self.win.now() < end:
            self.win.sleep(0.08)
            f = self.win.capture()
            late += [f] if self.win.now() > end - 0.75 else []
            if read_text_state(f).kind != "none":
                return self.read_dialogue(note + "按了空格。")
            if changed(before, f) > 0.25:
                self.wait_still()
                return self._settled(note + "按了空格，画面变了。")
        near = np.s_[36:132, 104:216]  # around the hero: a door that opened, a chest, something taken
        if changed(before[near], f[near]) > 0.02:
            alive = np.any([differing(g[near], f[near]) for g in late], 0)
            if (differing(before[near], f[near]) & ~widened(alive, 2)).mean() > STAYS:
                return Report(note + "按了空格，没有文字，但身边的画面变了，看看是不是打开了什么。")
            return Report(note + "按了空格，没有文字。身边只有自己一直在动的地方在变（像火苗、水波），没看出打开了什么。")
        return Report(note + "按了空格，没有反应。")

    def talk_to(self, x: float, y: float) -> Report:
        """Walk up to whatever stands at (x, y), face it and press space. One action, so wandering people have less time to leave."""
        if r := self._begin_walk():
            return r
        w, area = self.world, self.world.area
        target = add(w.pos, tile_at(x, y))
        if target == w.pos:
            return Report("那就是你脚下的格子。")
        area.busy.add(target)  # walk around it, not through it
        away = dist(w.pos, target)
        most, routes = 2 * away + 10, []  # no wandering off
        for again in (False, True):  # old obstacles only if there is no other way
            for far in (1, 2):  # 2: across a counter
                for k, d in DIRS.items():
                    path = area.path(w.pos, stand := add(target, d, -far), again=again)
                    if path is not None and len(path) <= most:
                        routes.append((far, len(path), k, stand))
            if routes:
                break
        rep = Report("没有路能走到它旁边。")
        for far, _, k, stand in sorted(routes)[:4]:
            path = area.path(w.pos, stand, again=again)  # bumps on the way may have changed the picture
            if path is None or len(path) > most:
                continue
            if dist(w.pos, target) > away + 2:
                break  # the wall between us goes on and on
            status, rep = self.walk_path_to(stand, most=most)
            if status in ("cut", "text"):
                return rep
            if status == "held":
                return Report(f"没能走到它旁边。{rep.text}")
            if status == "arrived":
                r = self.interact(k)
                return Report(f"走到相隔 {far} 格处，面朝{CN[k]}。{r.text}", r.pages)
        # On the way we often stood right opposite, at a counter or the side of a boat, and went on looking for a way round it. When
        # the player pressed space there himself, he was answered. Only if all else failed: whoever stands between would answer too.
        text, tries = f"没能走到它旁边。{rep.text}", []
        for k, d in DIRS.items():
            if (stand := add(target, d, -2)) in area.visited and add(target, d, -1) not in area.visited:
                path = [] if stand == w.pos else area.path(w.pos, stand, walked_only=True)
                if path is not None and len(path) <= most:
                    tries.append((len(path), k, stand))
        for _, k, stand in sorted(tries)[:2]:
            if w.area is not area:
                break
            status, rep = self.walk_path_to(stand, True, most=most)
            if status in ("cut", "text", "held"):
                return Report(text + rep.text, rep.pages)
            if status == "arrived":
                r = self.interact(k)
                here = f"到 {stand}，和它隔着走不上去的一格，面朝{CN[k]}。{r.text}"
                if "没有反应" not in r.text and "没看出" not in r.text:
                    return Report(f"走不到它旁边。{here}", r.pages)
                text += here
        return Report(text)

    def _settled(self, text: str) -> Report:
        """End of an action that may have opened text."""
        if read_text_state(self.win.capture()).kind != "none":
            return self.read_dialogue(text)
        return Report(text)

    def _page(self, quiet: float = 1.2) -> tuple[np.ndarray, vision.TextState, bool]:
        """Wait for the current page to finish printing, or for the text to be gone for good (`quiet` seconds).
        The third value: the page has turned by itself, no key is needed."""
        win = self.win
        gone = still = None
        last, end = None, win.now() + 15
        whole = None  # the page as it last stood still, or as we first saw it
        while True:
            f = win.capture()
            st, now = read_text_state(f), win.now()
            if whole is not None and vision.text_lost(whole, f):
                return whole, vision.TextState("talk", True, vision.text_rows(whole)), True
            if st.kind == "none":
                self._follow(f)
                gone, still, last = gone or now, None, f
                if now - gone >= quiet:  # the next speaker can take a moment
                    return f, st, False
            else:
                gone = None
                same = last is not None and same_text(last, f)
                if st.complete and same:
                    return f, st, False
                still = (still or now) if same else None
                if (still and now - still > 1.5) or now > end:
                    if st.kind == "talk" and not st.complete:
                        st.rows = vision.text_rows(f)
                    return f, st, False
                # In a flashback and in the middle of a round pages have no ▼ and turn by themselves, 0.6 to 1 s after the last
                # letter. A cry of 0.4 to 0.9 s in all may be about to go when we come here: the first picture must do, until
                # there are two alike. If it is not finished yet, no harm is done: letters only come, and the page is taken
                # when they go.
                if st.kind == "talk" and (still or whole is None):
                    whole = f
                if not same:
                    last = f  # not every time: one more letter on a long page is too little to be noticed
            win.sleep(0.08)

    def read_dialogue(self, intro: str = "", max_pages: int = 60, choices: bool = True, gone: float = 1.2) -> Report:
        """Collect pages, pressing space once per page, until the text is gone (for `gone` seconds) or a choice opens."""
        pages: list[np.ndarray] = []
        intro = intro.strip()
        while len(pages) < max_pages:
            f, st, turned = self._page(gone)
            self.fight.notice_spoils(f)
            if st.kind == "none":
                self.sync(near=not gone)  # in a hurry: no time to search all maps
                return Report(f"{intro}读了 {len(pages)} 页文字，现在已关闭。", pages)
            if st.kind == "menu":
                return Report(f"{intro}菜单开着。" if not pages else f"{intro}读了 {len(pages)} 页文字，现在菜单开着。", pages)
            if st.kind == "choice" and choices:
                return Report(f"{intro}读了 {len(pages)} 页文字，现在有选项或列表开着，用 press_keys 选择。", pages)
            y0, y1 = st.rows
            pages.append(f[y0:y1].copy())
            if turned:
                continue
            for attempt in range(4):  # a tap can get lost while the game is busy
                self.win.tap("space")
                end, moved = self.win.now() + 1.0, False
                while self.win.now() < end and not moved:
                    self.win.sleep(0.06)
                    moved = not same_text(f[y0:y1], self.win.capture()[y0:y1])
                if moved:
                    break
            else:
                return Report(f"{intro}读了 {len(pages)} 页文字，再按空格画面不变了。", pages)
        return Report(f"{intro}读了 {len(pages)} 页文字，后面还有。", pages)

    # --- raw keys --------------------------------------------------------------
    def press(self, keys: list[str]) -> Report:
        lost = 0  # steps on ground we do not know
        # A cry of 0.4 s was gone before the picture had come to rest: speech is read as soon as it is seen.
        speech = lambda f, _=None: read_text_state(f).kind == "talk"  # noqa: E731
        for i, k in enumerate(keys, 1):
            quiet = k in DIRS and read_text_state(self.win.capture()).kind == "none"
            self.win.tap(k)
            end = self.win.now() + 0.35
            while (left := end - self.win.now()) > 0:
                self.win.sleep(min(0.1, left))
                if quiet and speech(self.win.capture()):  # somebody speaks while we walk: the other keys were not meant for that
                    rest = len(keys) - i
                    rep = self.read_dialogue(f"按了 {' '.join(keys[:i])}。" + (f"这时出现了文字，后面的 {rest} 个键没有按。" if rest else ""))
                    rep.stop = "按键途中出现了文字" if rest else ""
                    return rep
            if k in DIRS:
                # Follow every step: 5 steps away from the last place we knew it takes far more to be recognised, and with
                # a monster in the picture it was not.
                f = self.win.capture()
                self.fight.notice_spoils(f)
                if read_text_state(f).kind == "none" and not self._place(f, near=True) and self.fight.ended:
                    lost += 1
        if lost > 4:  # as in _link: too far from where we came in to say where the way out leads
            self._left = None
        self.wait_still(0.3, 2.5, enough=speech)
        return self._settled(f"按了 {' '.join(keys)}。")

    def wait(self, seconds: float) -> Report:
        seconds = max(0.2, min(MAX_WAIT, seconds))
        end = self.win.now() + seconds
        lost = "全员倒下，这一仗输了。画面停住后按 space，游戏会读回最近的存档。"
        red = is_defeat(self.win.capture())  # no news. The words of the defeat are there after 1.8 s, if the game goes on
        while self.win.now() < end:
            f = self.win.capture()
            if is_defeat(f):
                self._defeated()
                if not red:
                    return Report(lost)
            elif read_text_state(f).kind != "none":
                return self.read_dialogue("等待时出现了文字。")
            else:
                self._follow(f)
            self.win.sleep(0.15)
        return Report(f"等了 {seconds:g} 秒。" + (lost if is_defeat(self.win.capture()) else ""))

    def _no_fight(self) -> Report | None:
        """Orders for a fight that is over already would wait in vain for our turn."""
        for _ in range(2):
            if not self._place(self.win.capture()):
                return None
            self.win.sleep(0.3)
        return Report("没有下指令：现在在地图上，不在战斗中。", ok=False)

    def battle(self, key: str, rounds: int = 1) -> Report:
        """a: attack automatically to the end. r: repeat the last orders for some rounds."""
        if r := self._no_fight():
            return r
        lines, pages = [], []
        for _ in range(1 if key == "a" else max(1, min(5, rounds))):
            text, r = self.fight.auto(key)
            rep, end = self._after_round(text, r)
            lines.append(rep.text)
            pages += rep.pages
            if end != "turn" or self.fight.fallen:
                break
        return Report("\n".join(lines), pages, r is not None, rep.stop)

    def battle_orders(self, orders: list[dict]) -> Report:
        return self._no_fight() or self._after_round(*self.fight.orders(orders))[0]

    def _after_round(self, text: str, r: Round | None) -> tuple[Report, str]:
        """Read what comes up and see the round through. The second value: how it ended, "turn" if the same orders can simply
        be given again. Not so if somebody spoke, or if this is another fight already: the player should know first."""
        if r is None or r.end in ("turn", "lost", "list"):
            return Report(text, ok=r is not None), r.end if r else ""
        pages, spoken, stop, rounds = [], False, "", self.fight.history
        for _ in range(8):  # one round can bring several messages
            prompt = r.end in ("text", "speech")  # experience, money, level-ups, or somebody speaks
            spoken = spoken or r.end == "speech"
            if prompt:
                self.fight.notice_spoils(self.win.capture())
                # Any other message, such as "no effect", comes in the middle of the round. The next blow falls 1.2 s later.
                rep = self.read_dialogue(text + "。出现了提示。", choices=False, gone=1.2 if self.fight.won else 0.0)
                text = rep.text
                pages += rep.pages
            if not prompt or self.fight.ended:
                self.wait_still(0.3, 3.0, enough=fight_on)
            # A number may pop up 0.3 s after the words are gone, and stays for 0.5 s. To search 220 maps takes as long: we
            # would not see it. If this is a map far from the last place, all stands still later and we search then.
            if self._place(self.win.capture(), near=prompt and not self.fight.ended):
                return Report(text + "已回到地图。", pages), "map"
            if self.fight.history is not rounds:  # Battle.begin: an enemy beside us attacked 1 to 2 s after the spoils
                stop, rounds = "又进了一场新的战斗", self.fight.history
                text += "这一仗打完了，紧接着又进了一场新的战斗。"
            if not prompt or self.fight.ended:
                break
            more, r = self.fight.rest_of_round()
            text += more
            if r.end in ("turn", "lost"):
                break
        return Report(text, pages, stop=stop), "speech" if spoken else "next" if stop else r.end

    # --- saving ----------------------------------------------------------------
    # Text rows of the menus: (x0, x1, y centres) in native pixels.
    MAIN = (15, 50, (57, 75, 93, 112))  # 状态 仙术 物品 系统
    SYSTEM = (53, 117, (80, 98, 116, 134, 153))  # 储存进度 读取进度 音乐 音效 结束游戏
    SLOTS = (210, 259, (24, 63, 101, 139, 177))

    def _cursor(self, menu) -> int | None:
        """Which row is highlighted (yellow)? None if this menu is not on screen."""
        x0, x1, ys = menu
        f = vision.daylight(self.win.capture())
        if menu is self.MAIN and not vision.menu_page_open(f):
            return None  # a fire burning just where the first row would be; the menu always shows the money as well
        f = f.astype(np.int16)
        hot = (f[..., 0] > 185) & (f[..., 1] > 140) & (f[..., 0] - f[..., 2] > 80)
        n = [int(hot[y - 7 : y + 8, x0:x1].sum()) for y in ys]
        i = int(np.argmax(n))
        return i if n[i] >= 25 and sorted(n)[-2] < n[i] / 2 else None

    def _wait_cursor(self, menu, moved_from: int | None = None, timeout: float = 1.5) -> int | None:
        """Menus redraw ~0.3 s after a key press: wait for the cursor to appear, or to move."""
        end = self.win.now() + timeout
        while self.win.now() < end:
            at = self._cursor(menu)
            if at is not None and at != moved_from:
                return at
            self.win.sleep(0.05)
        return self._cursor(menu)

    def _choose(self, menu, row: int) -> bool:
        """Move the cursor to a row, checking the screen after every key. The game remembers old positions."""
        at = self._wait_cursor(menu)
        for _ in range(12):
            if at is None or at == row:
                break
            self.win.tap("down" if at < row else "up")
            at = self._wait_cursor(menu, moved_from=at)
        return at == row

    def _close_menus(self) -> None:
        for _ in range(4):
            f = self.win.capture()
            if vision.title_open(f):  # esc would begin a new story there
                return
            if self._cursor(self.MAIN) is None and read_text_state(f).kind not in ("choice", "menu"):
                return
            self.win.tap("esc")
            self.win.sleep(0.4)

    def _slot_menu(self, row: int) -> bool:
        self._close_menus()  # an open list would take the esc for itself
        # While the map is still fading in after a battle (up to 1.4 s, too faint for wait_still) the game ignores esc.
        for _ in range(4):  # an even number: a menu we cannot read is closed again
            if vision.title_open(self.win.capture()):  # has a menu of its own; esc would begin a new story
                if row != 1 or not self._choose(vision.TITLE, 1):
                    return False
                self.win.tap("enter")
                return True
            self.win.tap("esc")
            self.win.sleep(0.4)
            if self._wait_cursor(self.MAIN, timeout=0.6) is not None:
                break
            f = self.win.capture()
            if in_battle(f) or read_text_state(f).kind != "none":
                return False
        if not self._choose(self.MAIN, 3):
            return False
        self.win.tap("enter")
        if not self._choose(self.SYSTEM, row):
            return False
        self.win.tap("enter")
        return True

    def _write_saves(self) -> None:
        if self.saves_path:
            self.saves_path.write_text(json.dumps(self.saves, ensure_ascii=False, indent=1), encoding="utf-8")

    def save_game(self, label: str, journal: dict[str, str]) -> Report:
        """Slots 2-5 in turn; slot 1 belongs to the user."""
        place = [self.world.area.id, self.world.pos] if self.world.area else None
        slot = min((2, 3, 4, 5), key=lambda s: self.saves.get(str(s), {}).get("time", 0))
        if not (self._slot_menu(0) and self._choose(self.SLOTS, slot - 1)):
            self._close_menus()
            return Report("存档失败：菜单没打开（只有在地图上走动时才能存，战斗和对话中不行）。", ok=False)
        self.win.tap("enter")
        self.win.sleep(0.8)
        self._close_menus()
        self.saves[str(slot)] = {"time": time.time(), "label": label, "journal": journal, "place": place}
        self._write_saves()
        return Report(f"已存到进度 {slot}（{label}）。")

    def load_game(self, slot: int) -> tuple[bool, Report]:
        if str(slot) not in self.saves:  # the other slots belong to someone else's game
            return False, Report(f"进度 {slot} 不是这一局的存档。可读的有：{self.list_saves()}。")
        if not (self._slot_menu(1) and self._choose(self.SLOTS, slot - 1)):
            self._close_menus()
            at_title = vision.title_open(self.win.capture())
            return False, Report("读档失败：" + ("进度列表没打开，现在在标题画面。" if at_title else "菜单没打开。"))
        self.win.tap("enter")
        self._left = None
        self.world.lost()
        self._expect(self.saves[str(slot)])
        self.saves[str(slot)]["loaded"] = time.time()
        self._write_saves()
        self.win.sleep(1.0)
        f, end = self.wait_still(0.6, 6.0), self.win.now() + 5
        while f.max(2).mean() < 6 and self.win.now() < end:  # it was dark for 2 s between the title screen and the first scene
            f = self.wait_still(0.6, 6.0)
        self._place(f)
        return True, Report(f"已读取进度 {slot}（{self.saves[str(slot)]['label']}）。")

    def list_saves(self) -> str:
        rows = [f"进度{s}：{v['label']} ({time.strftime('%m-%d %H:%M', time.localtime(v['time']))})" for s, v in sorted(self.saves.items())]
        return "；".join(rows) or "无"


def fight_on(f: np.ndarray, before: np.ndarray) -> bool:
    """For wait_still: a fight has begun and waits for our orders. Some enemies never stand still (0.02 to 0.26 of the picture
    changes), so 298 of 1060 walks that ended in a fight waited more than 2 s for nothing, mostly 6. In 1202 recorded actions
    (scene changes, fights begun on a walk, fights won) two pictures in a row with panels were never anything but a fight."""
    return in_battle(f) and in_battle(before)


def _sums(path: list[str]) -> list[Pos]:
    """The tiles of a path, as offsets from where it begins."""
    out = [(0, 0)]
    for k in path:
        out.append(add(out[-1], DIRS[k]))
    return out[1:]


def _closest(area, tile: Pos) -> Pos:
    return min(area.visited, key=lambda p: dist(p, tile), default=tile)
