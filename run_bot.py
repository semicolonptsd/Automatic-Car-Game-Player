#!/usr/bin/env python3
"""
Plays the 3-lane dodge game on your phone from your Mac.

  phone ==USB== scrcpy server on the phone --H.264--> touch.py (decode) --> brain.py
                     ^                                                         |
                     +---------------- exact touch events <--------------------+

Usage:
  python3 run_bot.py               # play one game
  python3 run_bot.py --loop 10     # play 10 games, tapping PLAY AGAIN by itself
  python3 run_bot.py --calibrate   # save calib.png showing what it detects
  python3 run_bot.py --dry-run     # watch & print decisions, never touch the phone

Fallbacks: --video window (grab the scrcpy window, needs ./start_mirror.sh),
--input mouse / --input adb (older, less reliable input paths).
Stop with Ctrl+C. After each game it saves crash.gif + crash_log.txt (last 8 s).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque

import numpy as np

from brain import Brain, Config, Geometry, overlay_fraction

CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib.json")



# ------------------------------------------------------------------ window
def find_scrcpy_window():
    from Quartz import (CGWindowListCopyWindowInfo, kCGWindowListOptionOnScreenOnly,
                        kCGNullWindowID)
    wins = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, kCGNullWindowID) or []
    found = []
    for w in wins:
        owner = str(w.get("kCGWindowOwnerName", "") or "")
        name = str(w.get("kCGWindowName", "") or "")
        b = w.get("kCGWindowBounds", {})
        bw, bh = int(b.get("Width", 0)), int(b.get("Height", 0))
        # any layer: --always-on-top puts scrcpy on the floating layer, not layer 0
        if ("scrcpy" in owner.lower() or "scrcpy" in name.lower()) and bw > 100 and bh > 100:
            found.append((bw * bh, int(b["X"]), int(b["Y"]), bw, bh,
                          int(w.get("kCGWindowOwnerPID", 0))))
    if found:
        return max(found)[1:]
    print("Windows I can see (owner | title | size):")
    for w in wins:
        b = w.get("kCGWindowBounds", {})
        if int(b.get("Width", 0)) > 100:
            print(f"  {w.get('kCGWindowOwnerName')} | {w.get('kCGWindowName')} | "
                  f"{int(b.get('Width', 0))}x{int(b.get('Height', 0))}")
    sys.exit("No scrcpy window found. Is ./start_mirror.sh running? "
             "If the list above is nearly empty, give Terminal Screen Recording permission "
             "(System Settings > Privacy & Security) and restart Terminal.")


def device_size():
    out = subprocess.run(["adb", "shell", "wm", "size"], capture_output=True, text=True).stdout
    sizes = [l.split(":")[1].strip() for l in out.splitlines() if ":" in l]
    if not sizes:
        sys.exit("adb can't see the phone. Run `adb devices` and accept the prompt on the phone.")
    w, h = map(int, sizes[-1].split("x"))  # last line = override size if any
    return w, h


class Screen:
    """Grabs the phone picture out of the scrcpy window (title bar cropped off)."""

    def __init__(self, max_width=480):
        try:
            import mss
        except ImportError:
            sys.exit("pip3 install mss pyobjc-framework-Quartz   (needed for --video window)")
        self.sct = (getattr(mss, "MSS", None) or mss.mss)()
        x, y, w, h, self.pid = find_scrcpy_window()
        dw, dh = device_size()
        aspect = dh / dw
        content_h = round(w * aspect)
        title = max(0, h - content_h)       # 0 when scrcpy runs --window-borderless
        self.box = {"left": x, "top": y + title, "width": w, "height": min(h - title, content_h)}
        self.step = 1
        probe = self.grab()
        self.step = max(1, probe.shape[1] // max_width)  # downsample retina pixels for speed

    def grab(self):
        raw = np.asarray(self.sct.grab(self.box))           # BGRA, retina-scaled
        return np.ascontiguousarray(raw[::self.step, ::self.step, 2::-1])  # -> RGB

    # points (for mouse events) of a relative position inside the phone picture
    def point(self, fx, fy):
        return (self.box["left"] + fx * self.box["width"], self.box["top"] + fy * self.box["height"])


# ------------------------------------------------------------------ input
def bring_to_front(pid):
    """Make scrcpy the active app. On macOS the first click on an inactive window only
    activates it and is NOT passed to the phone - that silently ate the bot's swipes."""
    try:
        from AppKit import (NSWorkspace, NSRunningApplication,
                            NSApplicationActivateIgnoringOtherApps)
        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is not None and front.processIdentifier() == pid:
            return True
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if app is not None:
            app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
            time.sleep(0.08)
        return False
    except Exception as e:  # AppKit missing: pip3 install pyobjc-framework-Cocoa
        print("could not activate scrcpy window:", e)
        return False


# gesture start/end as a fraction of the screen width, per direction (see MouseSwiper.swipe)
SIDE = {"R": (0.62, 0.80), "L": (0.38, 0.20)}   # stays clear of the screen edges


class MouseSwiper:
    """Fast: drag the mouse across the scrcpy window; scrcpy injects it as a touch swipe."""

    # ~60 ms, 30% of the window wide: a 25 ms flick was sometimes read as a tap and ignored
    def __init__(self, screen, y_frac=0.55, span=0.30, steps=6, step_s=0.010):
        from Quartz import (CGEventCreateMouseEvent, CGEventPost, kCGHIDEventTap,
                            kCGEventLeftMouseDown, kCGEventLeftMouseDragged,
                            kCGEventLeftMouseUp, kCGEventMouseMoved, kCGMouseButtonLeft,
                            CGWarpMouseCursorPosition)
        self.Q = dict(create=CGEventCreateMouseEvent, post=CGEventPost, tap=kCGHIDEventTap,
                      down=kCGEventLeftMouseDown, drag=kCGEventLeftMouseDragged,
                      up=kCGEventLeftMouseUp, move=kCGEventMouseMoved, btn=kCGMouseButtonLeft,
                      warp=CGWarpMouseCursorPosition)
        self.s, self.y, self.span, self.steps, self.step_s = screen, y_frac, span, steps, step_s
        self.tap = False

    def _goto(self, x, y):
        self.Q["warp"]((x, y))
        for dx in (-2, 0):                 # a couple of real motion events at the spot
            self._ev("move", x + dx, y)
            time.sleep(0.008)
        time.sleep(0.012)

    def _ev(self, kind, x, y):
        q = self.Q
        q["post"](q["tap"], q["create"](None, q[kind], (x, y), q["btn"]))

    def tap_at(self, xf, yf):
        x, y = self.s.point(xf, yf)
        self._goto(x, y)
        self._ev("down", x, y)
        time.sleep(0.06)
        self._ev("up", x, y)

    def swipe(self, d):
        bring_to_front(self.s.pid)   # cheap check; only re-activates if something stole focus
        # The game reacts to WHICH SIDE you touch (left half = left, right half = right),
        # so keep the whole gesture on the correct side AND moving the correct way:
        # R = 65% -> 85% of the width, L = 35% -> 15%. Works for tap- and swipe-controls.
        x0f, x1f = SIDE[d]
        x0, y = self.s.point(x0f, self.y)
        x1, _ = self.s.point(x1f, self.y)
        if self.tap:
            # plain tap on the correct half: no drag, so Android can't cancel it as "moved"
            xt, _ = self.s.point((x0f + x1f) / 2, self.y)
            self._goto(xt, y)
            self._ev("down", xt, y)
            time.sleep(0.03)
            self._ev("up", xt, y)
            return
        # Put the cursor on the start point FIRST and let scrcpy see it. Without this the
        # press registered where the previous swipe ended (other side of the screen), so
        # every change of direction was read as the old direction and "missed".
        self._goto(x0, y)
        self._ev("down", x0, y)
        for i in range(1, self.steps + 1):
            time.sleep(self.step_s)
            self._ev("drag", x0 + (x1 - x0) * i / self.steps, y)
        self._ev("up", x1, y)


class AdbSwiper:
    """Fallback: a persistent adb shell running `input swipe`. Adds ~100-250 ms per swipe."""

    def tap_at(self, xf, yf):
        self.p.stdin.write(f"input tap {int(self.w * xf)} {int(self.h * yf)} &\n")
        self.p.stdin.flush()

    def __init__(self, y_frac=0.55, span=0.25, ms=40):
        self.w, self.h = device_size()
        self.p = subprocess.Popen(["adb", "shell"], stdin=subprocess.PIPE, text=True)
        self.y, self.span, self.ms = int(self.h * y_frac), span, ms
        self.tap = True

    def swipe(self, d):
        x0f, x1f = SIDE[d]
        x0, x1 = int(self.w * x0f), int(self.w * x1f)
        if self.tap:
            xt = (x0 + x1) // 2
            self.p.stdin.write(f"input tap {xt} {self.y} &\n")
        else:
            self.p.stdin.write(f"input swipe {x0} {self.y} {x1} {self.y} {self.ms} &\n")
        self.p.stdin.flush()


# ------------------------------------------------------------------ main
class WindowSource:
    """Frames grabbed from the scrcpy window on the Mac."""
    name = "scrcpy window"

    def __init__(self, screen):
        self.screen = screen

    def next(self, timeout=None):
        return self.screen.grab(), time.perf_counter()


class DirectSource:
    """Frames decoded straight from the phone's video stream (no window, no screen grab)."""
    name = "direct from phone"

    def __init__(self, touch):
        self.touch = touch
        self.gain, self.lut, self._cand, self._n = 1.0, None, None, 0

    # Some phones darken the captured video: on a Motorola edge 50 fusion every pixel came
    # through at ~0.5x the screenshot's brightness (border 65,30,5 instead of 133,61,18), so
    # the bot never found the road and sat in "waiting for a clean road frame" while the
    # car crashed unsteered. The orange road border is always on screen with a known colour
    # (red ~135): measure it and scale the picture back up.
    BORDER_R = 135.0

    def _estimate_gain(self, img):
        h = img.shape[0]
        px = np.concatenate([img[int(0.3 * h):int(0.7 * h):4, 1:9],
                             img[int(0.3 * h):int(0.7 * h):4, -9:-1]]).reshape(-1, 3).astype(np.int16)
        r, g, b = px[:, 0], px[:, 1], px[:, 2]
        orange = (r > g) & (g >= b) & (r > 2 * b + 10) & (r > 25)
        if orange.mean() < 0.6:
            return None                  # no plain border visible (menu, card, transition)
        est = self.BORDER_R / float(np.median(r[orange]))
        return est if 0.8 < est < 3.0 else None

    def _correct(self, img):
        self._n += 1
        if self._n <= 60 or self._n % 30 == 0:
            est = self._estimate_gain(img)
            if est is not None:
                if self._cand is not None and abs(est / self._cand - 1) < 0.1:
                    new = est if self.lut is None and self.gain == 1.0 else 0.8 * self.gain + 0.2 * est
                    if abs(new / self.gain - 1) < 0.3 or self.gain == 1.0:
                        self._set_gain(new)
                self._cand = est
        return self.lut[img] if self.lut is not None else img

    def _set_gain(self, gain):
        first = self.gain == 1.0 and self.lut is None
        self.gain = gain
        if gain < 1.12:
            self.lut = None              # close enough (OnePlus 12): no per-frame cost
        else:
            self.lut = np.clip(np.arange(256) * gain, 0, 255).astype(np.uint8)
            if first:
                print(f"video is darker than the screen (x{1 / gain:.2f}) - brightening "
                      f"every frame x{gain:.2f}")

    def next(self, timeout=None):
        """Newest frame; with a timeout, None if nothing new arrived in time."""
        r = self._next(timeout)
        return None if r is None else (self._correct(r[0]), r[1])

    def _next(self, timeout=None):
        r = self.touch.next_frame(timeout=2.0 if timeout is None else timeout)
        if r is None:
            if timeout is not None:
                return None
            # scrcpy only sends a frame when the screen CHANGES: once the game-over card has
            # settled, no new frame may ever come (and the last one decoded can be from
            # before the card was fully drawn). That ended a --loop run with "no video for
            # 2 s" and no crash log (2026-11-02 game 2). Take a screenshot instead.
            img = self.screenshot()
            if img is None:
                raise RuntimeError("no video from the phone for 2 s (and no screenshot)")
            print("no new video for 2 s (static screen?) - using a screenshot")
            return img, time.perf_counter()
        return r[0], r[1]

    def screenshot(self):
        try:
            from PIL import Image
            import io
            png = subprocess.run(["adb", "exec-out", "screencap", "-p"], capture_output=True,
                                 timeout=5).stdout
            im = Image.open(io.BytesIO(png)).convert("RGB")
            w, h = self.touch.w, self.touch.h
            return np.asarray(im.resize((w, h)))
        except Exception as e:
            print(f"screenshot failed: {e}")
            return None


def find_play_again(img):
    """Centre of the yellow PLAY AGAIN button on the game-over card, as width/height fractions."""
    r, g, b = (img[..., i].astype(np.int16) for i in range(3))
    yel = (r > 200) & (g > 150) & (b < 120) & (r - b > 100)
    h, w = yel.shape
    rows = np.where(yel[h // 3:].mean(axis=1) > 0.3)[0] + h // 3
    if len(rows) < max(4, h // 80):
        return None
    band = rows[rows < rows[0] + h // 12]          # the first (topmost) yellow bar
    cols = np.where(yel[band].mean(axis=0) > 0.5)[0]
    if len(cols) < 0.3 * w:
        return None
    return float(cols.mean()) / w, float(band.mean()) / h


def make_config(a):
    cfg = Config()
    if a.latency is not None: cfg.latency_s = a.latency
    if a.margin is not None: cfg.margin_frac = a.margin
    if a.latency_min is not None: cfg.latency_min_s = a.latency_min
    if a.swipe_gap is not None:
        cfg.min_swipe_gap_s = a.swipe_gap
        cfg.auto_probe = False
    if a.no_probe: cfg.auto_probe = False
    if a.quick_swipes: cfg.try_quick_gesture = True
    if a.no_warmup: cfg.warmup_taps = False
    if a.rear_margin is not None: cfg.rear_margin_frac = a.rear_margin
    if a.no_middle: cfg.prefer_middle = False
    for k in ("road_left", "road_right", "top_limit", "car_top", "car_bottom"):
        if getattr(a, k) is not None:
            setattr(cfg, k, getattr(a, k))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true", help="save calib.png and exit")
    ap.add_argument("--dry-run", action="store_true", help="decide but don't swipe")
    ap.add_argument("--input", choices=["scrcpy", "mouse", "adb"], default="scrcpy",
                    help="scrcpy = touches sent straight to the phone (default, most reliable); "
                         "mouse = drag the scrcpy window; adb = `input swipe` (slow)")
    ap.add_argument("--video", choices=["auto", "direct", "window"], default="auto",
                    help="direct = decode the phone's screen ourselves (fastest, needs "
                         "`pip3 install av`); window = grab the scrcpy window")
    ap.add_argument("--loop", type=int, default=0, metavar="N",
                    help="play N games in a row, tapping PLAY AGAIN automatically")
    ap.add_argument("--gesture", choices=["tap", "swipe"], default="swipe",
                    help="swipe on the correct half (default; the game ignores plain taps)")
    ap.add_argument("--latency", type=float, default=None, help="seconds, see brain.Config")
    ap.add_argument("--margin", type=float, default=None, help="fraction of screen height")
    ap.add_argument("--swipe-gap", type=float, default=None,
                    help="fix the minimum seconds between two swipes (skips the automatic test)")
    ap.add_argument("--no-probe", action="store_true",
                    help="don't run the automatic double-swipe test at the start")
    ap.add_argument("--no-warmup", action="store_true",
                    help="don't send the harmless keep-awake taps while the car is idle")
    ap.add_argument("--quick-swipes", action="store_true",
                    help="test (and use, if the game takes them 3/3) 20 ms swipes instead of 50 ms")
    ap.add_argument("--latency-min", type=float, default=None,
                    help="fastest a swipe can land (s); planner stays safe for anything in between")
    ap.add_argument("--rear-margin", type=float, default=None,
                    help="gap behind a passing block before re-entering its lane (fraction of height)")
    ap.add_argument("--no-middle", action="store_true", help="don't drift back to the middle lane")
    ap.add_argument("--road-left", type=int); ap.add_argument("--road-right", type=int)
    ap.add_argument("--top-limit", type=int)
    ap.add_argument("--car-top", type=int); ap.add_argument("--car-bottom", type=int)
    ap.add_argument("--start-delay", type=float, default=0.0,
                    help="seconds to wait after Enter before playing (e.g. 3 for the countdown)")
    a = ap.parse_args()
    print(f"{VERSION} - running from {os.path.dirname(os.path.abspath(__file__))}")
    cfg = make_config(a)

    # ---- input (touches) and video (what the bot sees) ----
    touch = None
    if a.input == "scrcpy":
        try:
            from touch import ScrcpyTouch
            touch = ScrcpyTouch(SIDE, video=(a.video != "window"))
        except Exception as e:
            print(f"direct touch failed ({e}) - falling back to the mouse")
            a.input = "mouse"
    if touch is not None and touch.want_video:
        source = DirectSource(touch)
    else:
        if a.video == "direct":
            print("direct video unavailable - using the scrcpy window")
        source = WindowSource(Screen())
    print(f"video: {source.name}")
    swiper = None
    if not a.dry_run:
        if touch is not None:
            swiper = touch
        elif a.input == "mouse":
            swiper = MouseSwiper(source.screen)
        else:
            swiper = AdbSwiper()
        swiper.tap = a.gesture == "tap"

    brain = Brain(cfg)
    if a.calibrate:
        from PIL import Image
        img, _ = source.next()
        Image.fromarray(img).save("raw.png")
        print(f"captured {img.shape[1]}x{img.shape[0]} -> raw.png")
        print(f"mean colour {img.reshape(-1, 3).mean(0).round()}  (all ~0 = blank capture = permission issue)")
        try:
            g = brain.calibrate(img)
        except RuntimeError as e:
            print("CALIBRATION FAILED:", e)
            print("Send raw.png and the lines above to Claude.")
            return
        Image.fromarray(brain.annotate(img)).save("calib.png")
        bad = g.problems()
        if bad:
            print("CALIBRATION LOOKS WRONG:", "; ".join(bad))
            print("Get the normal road on screen (car visible, no menu/countdown) and run again.")
        else:
            with open(CALIB_FILE, "w") as f:
                json.dump(g.to_dict(), f, indent=1)
            print(f"saved -> {CALIB_FILE} (normal runs reuse this)")
        print(f"image {g.w}x{g.h}  road {g.road_left}-{g.road_right}  lanes {g.lane_centers}")
        print(f"hidden behind boxes (rows) {g.occl}  car {g.car_top}-{g.car_bottom}")
        print("Open calib.png: green = road edges, cyan = lane strips, yellow = scan start, "
              "red = rows hidden behind the score boxes, magenta = car.")
        return

    input("Tap Play on the phone, then press Enter here (any time - it waits out the 3-2-1 itself)... ")
    if a.start_delay:
        time.sleep(a.start_delay)
    load_learned(brain)
    g = calibrate_live(brain, source)
    print(f"road {g.road_left}-{g.road_right}, car y {g.car_top}-{g.car_bottom}, "
          f"hidden rows {g.occl}. Playing - Ctrl+C to stop.")
    if isinstance(swiper, MouseSwiper):
        bring_to_front(source.screen.pid)
        print("scrcpy window activated (so the first swipe isn't swallowed)")

    games, counter, t_start = [], {"frames": 0}, time.perf_counter()
    try:
        for game_no in range(1, max(1, a.loop) + 1):
            if game_no > 1:
                learned = (cfg.latency_s, cfg.latency_min_s, cfg.verify_s, cfg.min_swipe_gap_s)
                brain = Brain(cfg)
                brain.set_geometry(g)
                brain.probe_done = not cfg.auto_probe or bool(games and games[-1]["probed"])
                brain.gesture_fast, brain.fast_result = games[-1]["gesture"]
                brain.lat_samples, brain.normal_lat = prev.lat_samples, prev.normal_lat
                brain.idle_lat = prev.idle_lat
                brain.lat_typ = prev.lat_typ
                cfg.latency_s, cfg.latency_min_s, cfg.verify_s, cfg.min_swipe_gap_s = learned
            res = play_one(brain, source, swiper, a, game_no, counter)
            prev = brain
            save_learned(brain)
            games.append(res)
            print(f"=== game {game_no}: {res['secs']:.1f} s, swipes {res['stats']['sent']} sent / "
                  f"{res['stats']['landed']} landed / {res['stats']['missed']} missed")
            if res["end"] != "gameover" or game_no >= max(1, a.loop):
                break
            if not restart_game(source, swiper):
                print("couldn't find PLAY AGAIN - stopping")
                break
    except KeyboardInterrupt:
        pass
    el = time.perf_counter() - t_start
    print(f"{counter['frames']} frames in {el:.1f}s = {counter['frames'] / max(el, 1e-9):.0f} fps")
    if len(games) > 1:
        best = max(games, key=lambda r: r["secs"])
        print(f"{len(games)} games, longest {best['secs']:.1f} s (game {games.index(best) + 1})")
    print("learned about this phone/game:")
    if brain.lat_samples:
        ls = sorted(brain.lat_samples)
        print(f"  swipe -> car moves : {ls[len(ls) // 2] * 1000:.0f} ms median over {len(ls)} swipes "
              f"(plans with {cfg.latency_s * 1000:.0f} ms)")
    print(f"  lane change        : {cfg.lane_change_s * 1000:.0f} ms")
    print(f"  swipe gesture      : {'quick (20 ms)' if brain.gesture_fast else 'normal (50 ms)'}"
          f"{'' if brain.fast_result is not None else ' (not tested yet)'}")
    print(f"  double-swipe gap   : {cfg.min_swipe_gap_s * 1000:.0f} ms"
          f"{'' if brain.probe_done else ' (not tested yet)'}")


LEARNED_FILE = "learned.json"


def load_learned(brain):
    """What earlier runs measured about this phone + game (swipe delay, double-swipe spacing,
    gesture) - so a game that speeds up before the tests can run still starts well tuned."""
    try:
        with open(LEARNED_FILE) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return
    cfg = brain.cfg
    if d.get("probe_done") and cfg.auto_probe:
        cfg.min_swipe_gap_s = float(d.get("min_swipe_gap_s", cfg.min_swipe_gap_s))
        brain.probe_done = True
    if d.get("lat_samples"):
        brain.lat_samples = [float(x) for x in d["lat_samples"]][-15:]
        brain._recompute_latency()
    if d.get("idle_lat"):
        brain.idle_lat = [float(x) for x in d["idle_lat"]][-20:]
    if d.get("fast_result") is False:
        brain.fast_result = False
    print(f"using what earlier runs learned ({LEARNED_FILE}): swipe spacing "
          f"{cfg.min_swipe_gap_s * 1000:.0f} ms, swipe delay ~{brain.lat_typ * 1000:.0f} ms")


def save_learned(brain):
    try:
        d = {"min_swipe_gap_s": brain.cfg.min_swipe_gap_s, "probe_done": bool(brain.probe_done),
             "lat_samples": [round(x, 4) for x in brain.lat_samples[-30:]],
             "idle_lat": [round(x, 4) for x in brain.idle_lat[-20:]],
             "fast_result": brain.fast_result if not brain.gesture_fast else None}
        with open(LEARNED_FILE, "w") as f:
            json.dump(d, f, indent=1)
    except OSError:
        pass


def calibrate_live(brain, source):
    img, _ = source.next()
    g = None
    if os.path.exists(CALIB_FILE):
        try:
            with open(CALIB_FILE) as f:
                d = json.load(f)
            g = Geometry(**d) if d.get("version") == 2 else None
        except Exception:
            g = None
        if g is not None and (g.w, g.h) != (img.shape[1], img.shape[0]):
            print(f"calib.json is for a {g.w}x{g.h} picture but this one is "
                  f"{img.shape[1]}x{img.shape[0]} - recalibrating live.")
            g = None
        if g is not None:
            brain.set_geometry(g)
            print("using saved calib.json")
    if g is None:
        # calibrate only on the plain road: no countdown light or fading menu card, and the
        # same answer on 6 frames in a row (once it calibrated on a frame where the start
        # card was still fading out, got the car's look wrong and swiped into a block)
        print("waiting for a clean road frame to calibrate on...")
        streak, last = 0, None
        while True:
            try:
                img = source.next()[0]
                g = brain.calibrate(img)
                ok = not g.problems() and overlay_fraction(img, g) < 0.12
            except RuntimeError:
                ok = False
            key = (g.road_left, g.road_right, g.car_top, g.car_bottom, g.start_lane) if ok else None
            if ok and last is not None and all(abs(a - b) <= 2 for a, b in zip(key, last)):
                streak += 1
            else:
                streak = 1 if ok else 0
            last = key
            if streak >= 6:
                break
    return g


def play_one(brain, source, swiper, a, game_no, counter=None):
    """Play until game over (or Ctrl+C). Returns a summary dict."""
    blackbox = deque()
    frames, t0, end = 0, time.perf_counter(), "stopped"
    counter = counter if counter is not None else {}
    frozen_since, last_blobs = None, None
    try:
        last_small = None
        while True:
            # a timed swipe (brain.scheduled) goes out at its moment unless a newer frame
            # arrives first - then the brain re-plans with the fresh picture
            sch = brain.scheduled if (swiper and not a.dry_run) else None
            r = None
            if sch is not None:
                wait = sch[0] - time.perf_counter()
                if wait > 0.0005:
                    r = source.next(timeout=wait)
                if r is None:
                    fired = brain.fire_scheduled(time.perf_counter())
                    for m in fired:
                        if hasattr(swiper, "fast"):
                            swiper.fast = brain.use_fast_gesture
                        swiper.swipe(m)
                        tn = time.perf_counter() - t0
                        print(f"{tn:7.2f}s  swipe {m}  -> lane {brain.lane}  "
                              f"scroll speed {brain.speed:5.0f}px/s  (timed)")
                        if last_small is not None:
                            blackbox.append((tn, last_small, dict(brain.dbg, timed=True), [m]))
                    continue
            else:
                r = source.next()
            img, t = r
            moves = brain.step(img, t, now=time.perf_counter())
            frames += 1
            counter["frames"] = counter.get("frames", 0) + 1
            # crash = the road stops moving. Stop recording right there so crash.gif always
            # shows the run-up to the crash (not 8 s of the game-over screen).
            blobs = brain.dbg.get("blobs")
            if blobs is not None and blobs == last_blobs:
                frozen_since = frozen_since or t
            else:
                frozen_since = None
            last_blobs = blobs
            recording = frozen_since is None or t - frozen_since < 0.4
            for e in brain.events:
                print(f"{t - t0:7.2f}s  {e}")
            brain.events.clear()
            if recording and (frames % 2 == 0 or moves or brain.scheduled):
                last_small = img[::2, ::2].copy()
                blackbox.append((t - t0, last_small, dict(brain.dbg),
                                 moves if isinstance(moves, list) else []))
                while blackbox and blackbox[0][0] < t - t0 - 8.0:
                    blackbox.popleft()
            if moves == "GAMEOVER":
                print("GAME OVER detected.")
                end = "gameover"
                break
            if a.dry_run and moves:
                # nothing actually moved the car, so don't let the brain believe it did
                print(f"{t - t0:7.2f}s  would swipe {''.join(moves)}  (car in lane {brain.prev_lane})")
                brain.lane = brain.prev_lane
                brain.busy_until = t
                continue
            for m in moves:
                if swiper:
                    if hasattr(swiper, "fast"):
                        swiper.fast = brain.use_fast_gesture
                    swiper.swipe(m)
                print(f"{t - t0:7.2f}s  swipe {m}  -> lane {brain.lane}  "
                      f"scroll speed {brain.speed:5.0f}px/s")
            # idle: a harmless tap below the car keeps the touch path awake (the first swipe
            # after a 2 s pause used to register ~50 ms late - fatal for last-moment escapes)
            if not moves and swiper is not None and hasattr(swiper, "poke") and \
                    brain.should_poke(time.perf_counter()):
                swiper.poke(0.5, 0.93)
                brain.note_touch(time.perf_counter())
                brain.stats["warmups"] = brain.stats.get("warmups", 0) + 1
    except KeyboardInterrupt:
        end = "stopped"
        dump_blackbox(blackbox, brain, game_no, "stopped")
        raise
    except Exception as e:
        print(f"game loop failed: {e!r}")
        end = "error"
    finally:
        pass
    dump_blackbox(blackbox, brain, game_no, end)
    probed = brain.probe_done
    return {"secs": time.perf_counter() - t0 - 0.0, "frames": frames, "stats": dict(brain.stats),
            "end": end, "probed": probed, "gesture": (brain.gesture_fast, brain.fast_result)}


def restart_game(source, swiper, wait=8.0):
    """Tap PLAY AGAIN on the game-over card (needs direct touch or the mouse)."""
    if swiper is None or not hasattr(swiper, "tap_at"):
        return False
    t_end = time.perf_counter() + wait
    time.sleep(1.0)                                  # let the game-over card settle
    while time.perf_counter() < t_end:
        img, _ = source.next()
        pos = find_play_again(img)
        if pos:
            swiper.tap_at(*pos)
            print(f"tapped PLAY AGAIN at {pos[0]:.2f}, {pos[1]:.2f} - next game")
            time.sleep(1.0)
            return True
        time.sleep(0.2)
    return False


VERSION = "lanebot7"


def dump_blackbox(blackbox, brain, game_no=1, end=""):
    """Save the last seconds before the end as crash.gif + crash_log.txt (always the latest
    game) and a dated copy of both in crashes/ (so a --loop session keeps every crash)."""
    if not blackbox:
        return
    from PIL import Image, ImageDraw
    g = brain.geo
    pics, lines = [], []
    for ts, small, dbg, moves in blackbox:
        im = Image.fromarray(small)
        d = ImageDraw.Draw(im)
        lane = dbg.get("lane", -1)
        if g and lane >= 0:   # box where the bot THINKS the car is
            cx = g.lane_centers[lane] // 2
            d.rectangle([cx - 14, g.car_top // 2, cx + 14, g.car_bottom // 2], outline=(0, 255, 0), width=2)
        d.text((4, small.shape[0] - 30), f"{ts:6.2f}s lane{lane} {''.join(moves)}", fill=(255, 255, 0))
        if moves:
            d.rectangle([0, 0, small.shape[1] - 1, small.shape[0] - 1], outline=(255, 0, 0), width=4)
        pics.append(im)
        lines.append(f"{ts:7.3f}s moves={''.join(moves) or '-':3s} {dbg}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    cfg = brain.cfg
    head = (f"# {VERSION}  {time.strftime('%Y-%m-%d %H:%M:%S')}  game {game_no}  end={end}  "
            f"swipes {brain.stats}  latency plan {cfg.latency_s * 1000:.0f} ms "
            f"(min {cfg.latency_min_s * 1000:.0f}, typical {brain.lat_typ * 1000:.0f})  "
            f"gap {cfg.min_swipe_gap_s * 1000:.0f} ms  quick={brain.gesture_fast}  "
            f"after-pause responses {[round(x * 1000) for x in brain.idle_lat[-7:]]} ms")
    os.makedirs("crashes", exist_ok=True)
    for gif, log in (("crash.gif", "crash_log.txt"),
                     (f"crashes/{stamp}-game{game_no}.gif", f"crashes/{stamp}-game{game_no}.txt")):
        pics[0].save(gif, save_all=True, append_images=pics[1:], duration=40, loop=0)
        with open(log, "w") as f:
            f.write(head + "\n" + "\n".join(lines))
    print(f"saved crash.gif + crash_log.txt (last ~8 s) - copies in "
          f"{os.path.abspath('crashes')}/{stamp}-game{game_no}.*")


if __name__ == "__main__":
    main()
