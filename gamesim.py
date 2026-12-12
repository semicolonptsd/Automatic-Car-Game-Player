#!/usr/bin/env python3
"""
A simulator of the real game, calibrated from the bot's own crash logs on the OnePlus 12:

  screen        343 x 755 (the scrcpy capture), road x 13..330, 3 lanes
  car           y 544..630, slides one lane in ~0.10 s
  blocks        46 x 46 px, 65% of rows have 1 block, 35% have 2 (never 3)
  row spacing   340..480 px between consecutive rows (measured on screen)
  speed         ~380 px/s at the start, ~700 px/s after ~70 s (ramp, capped)
  occlusion     status bar on top; the "score" / "BEST" boxes (y 55..93) and the pause
                button are drawn OVER the blocks - blocks are visible above the boxes
  delays        swipe -> game ~0.12 s, game -> bot's eyes ~0.06 s (measured total ~0.21 s)
  wall          swiping toward the wall from an edge lane = Android back gesture = game over

Unknown real-game detail, simulated three ways (`second`):
  "queue"    a swipe arriving mid-slide is executed when the slide ends
  "redirect" a swipe arriving mid-slide immediately retargets the car
  "drop"     a swipe arriving mid-slide (or within `dead` s of the last) is ignored

    python3 gamesim.py --games 20                # benchmark the bot
"""
import argparse
import random
import time

import numpy as np

W, H = 343, 755
ROAD_L, ROAD_R = 13, 330
LANE_W = (ROAD_R - ROAD_L) / 3
CAR_Y0, CAR_Y1 = 544, 630
CAR_W = 34
BLOCK = 46
COLORS = [(232, 72, 64), (240, 205, 70), (232, 222, 196), (52, 98, 200), (60, 200, 215)]
CREAM = (233, 224, 196)


def lane_x(l):
    return ROAD_L + LANE_W * (l + 0.5)


_rng = np.random.default_rng(7)
ROAD = []
for _ in range(6):
    base = _rng.integers(28, 62, size=(H, W, 1)).astype(np.uint8).repeat(3, 2)
    base[:, :ROAD_L] = (120, 62, 30)
    base[:, ROAD_R:] = (120, 62, 30)
    base[:, :ROAD_L:3] = (150, 88, 44)          # textured orange border
    base[:, ROAD_R::3] = (150, 88, 44)
    ROAD.append(base)


def render(st, i):
    img = ROAD[i % len(ROAD)].copy()
    off = int(st["scroll"]) % 70
    for k in (1, 2):
        x = int(ROAD_L + LANE_W * k)
        for y in range(-70 + off, H, 70):
            img[max(0, y):max(0, y + 34), x - 2:x + 3] = (215, 205, 180)
    for b in st["blocks"]:
        x = int(lane_x(b["lane"]))
        y0, y1 = int(b["y"]), int(b["y"] + BLOCK)
        if y1 > 0 and y0 < H:
            img[max(0, y0):min(H, y1), x - BLOCK // 2:x + BLOCK // 2] = b["c"]
    # car: red body, white stripes, dark windscreen/rear window (gives it a row pattern)
    cx = int(st["car_x"])
    img[CAR_Y0:CAR_Y1, cx - CAR_W // 2:cx + CAR_W // 2] = (205, 45, 60)
    img[CAR_Y0:CAR_Y1, cx - 6:cx - 2] = 245
    img[CAR_Y0:CAR_Y1, cx + 2:cx + 6] = 245
    img[CAR_Y0 + 29:CAR_Y0 + 42, cx - CAR_W // 2 + 3:cx + CAR_W // 2 - 3] = (25, 20, 25)
    img[CAR_Y0 + 63:CAR_Y0 + 80, cx - CAR_W // 2 + 3:cx + CAR_W // 2 - 3] = (25, 20, 25)
    # UI drawn OVER the road and blocks
    img[0:24] = (16, 16, 18)
    img[12:22, 22:60] = 230                                   # clock
    img[12:22, 230:320] = 210                                 # status icons
    img[55:94, 18:152] = CREAM                                # score box
    img[55:94, 205:326] = CREAM                               # BEST box
    img[108:141, 287:317] = CREAM                             # pause button
    img[118:131, 296:300] = 30
    img[118:131, 304:308] = 30
    if st["dead"]:
        img[90:690, 25:318] = (238, 228, 200)     # cream game-over card (like the real one)
    return img


class Game:
    def __init__(self, seed, v0=380.0, accel=4.6, vmax=900.0, game_lat=0.12, eye_lat=0.06,
                 slide=0.10, second="queue", dead=0.0, gap_px=(340, 480), p_two=0.35,
                 fast_ok=True, gesture_s=0.03, lat_jitter=0.0, stall_p=0.0, stall_s=0.06,
                 hit_half=(BLOCK + CAR_W) / 2 - 2, gap_table=None, gap_jitter=6.0,
                 idle_extra=0.0, idle_after=2.0, pokes_warm=True, tail_p=0.0, tail_s=(0.04, 0.12)):
        self.rnd = random.Random(seed)
        self.v0, self.accel, self.vmax = v0, accel, vmax
        self.game_lat, self.eye_lat, self.slide = game_lat, eye_lat, slide
        self.second, self.dead_time = second, dead
        self.gap_px, self.p_two = gap_px, p_two
        # game_lat includes a normal ~50 ms swipe gesture; a quick ~20 ms one lands gesture_s
        # sooner - unless this game only accepts slower swipes (fast_ok=False)
        self.fast_ok, self.gesture_s = fast_ok, gesture_s
        # real-world noise: swipe delay varies by +-lat_jitter s; the video occasionally
        # hiccups (stall_p chance per frame of a stall_s s freeze)
        self.lat_jitter, self.stall_p, self.stall_s = lat_jitter, stall_p, stall_s
        self.jit = random.Random(seed * 7 + 1)
        # occasional slow swipe (seen on the phone: ~5% of swipes land 70-120 ms late)
        self.tail_p, self.tail_s = tail_p, tail_s
        # collision: car centre within hit_half px of a block's centre (38 = upright car;
        # ~48 = car tilted while turning, a stricter game)
        self.hit_half = hit_half
        # row spacing as a function of speed, measured on the phone: ~396 px at 575 px/s,
        # ~366 at 675, ~350 at 775 and a fixed ~313 px at the top speed (860 px/s)
        self.gap_table, self.gap_jitter = gap_table, gap_jitter
        # the phone: the first touch after `idle_after` s of no touches lands idle_extra later
        # (pokes_warm: whether a harmless tap counts as a touch for this)
        self.idle_extra, self.idle_after, self.pokes_warm = idle_extra, idle_after, pokes_warm
        self.last_touch = -9.0
        self.t = 0.0
        self.st = {"blocks": [], "car_lane": 1, "car_x": lane_x(1), "scroll": 0.0,
                   "dead": False}
        self.inputs = []            # (arrival time at game, direction)
        self.slide_from = self.slide_to = lane_x(1)
        self.slide_t0 = -9.0
        self.queued = []
        self.last_accept = -9.0
        self.last_row = None
        self.next_gap = 0.0
        self.cause = ""
        self.frames = []            # (time visible to the bot, image)

    def speed(self):
        return min(self.vmax, self.v0 + self.accel * self.t)

    def swipe(self, d, t_send, fast=False):
        if fast and not self.fast_ok:
            return
        j = self.jit.uniform(-self.lat_jitter, self.lat_jitter) if self.lat_jitter else 0.0
        if self.idle_extra and t_send - self.last_touch > self.idle_after:
            j += self.idle_extra * self.jit.uniform(0.6, 1.4)
        if self.tail_p and self.jit.random() < self.tail_p:
            j += self.jit.uniform(*self.tail_s)
        self.last_touch = t_send
        self.inputs.append((t_send + self.game_lat + j - (self.gesture_s if fast else 0.0), d))

    def _start_move(self, d):
        lane = self.st["car_lane"]
        nl = lane + (1 if d == "R" else -1)
        if nl < 0 or nl > 2:
            self.st["dead"] = True
            self.cause = "wall (back gesture)"
            return
        self.st["car_lane"] = nl
        self.slide_from = self.st["car_x"]
        self.slide_to = lane_x(nl)
        self.slide_t0 = self.t

    def _sliding(self):
        return self.t < self.slide_t0 + self.slide

    def step(self, dt):
        self.t += dt
        v = self.speed()
        # spawn rows at the measured spacing (distance travelled since the last row)
        if self.last_row is None or self.last_row["y"] - (-BLOCK - 2.0) >= self.next_gap:
            n = 2 if self.rnd.random() < self.p_two else 1
            for l in self.rnd.sample(range(3), n):
                b = {"lane": l, "y": -BLOCK - 2.0, "c": self.rnd.choice(COLORS)}
                self.st["blocks"].append(b)
            self.last_row = b
            # first row comes after a short warm-up
            if self.gap_table:
                vs, gs = zip(*self.gap_table)
                self.next_gap = float(np.interp(v, vs, gs)) + self.rnd.uniform(-self.gap_jitter, self.gap_jitter)
            else:
                self.next_gap = self.rnd.uniform(*self.gap_px)
        for b in self.st["blocks"]:
            b["y"] += v * dt
        self.st["blocks"] = [b for b in self.st["blocks"] if b["y"] < H]
        self.st["scroll"] += v * dt
        # inputs
        for inp in [i for i in self.inputs if i[0] <= self.t]:
            self.inputs.remove(inp)
            d = inp[1]
            if self.second == "drop" and (self._sliding() or
                                          self.t - self.last_accept < self.dead_time):
                continue
            if self.second == "queue" and self._sliding():
                self.queued.append(d)
                continue
            self.last_accept = self.t
            self._start_move(d)
        if self.queued and not self._sliding():
            self.last_accept = self.t
            self._start_move(self.queued.pop(0))
        # car motion
        if self._sliding():
            f = (self.t - self.slide_t0) / self.slide
            self.st["car_x"] = self.slide_from + (self.slide_to - self.slide_from) * f
        else:
            self.st["car_x"] = self.slide_to
        # collision
        for b in self.st["blocks"]:
            if abs(lane_x(b["lane"]) - self.st["car_x"]) < self.hit_half and \
                    b["y"] + BLOCK > CAR_Y0 + 3 and b["y"] < CAR_Y1 - 3:
                self.st["dead"] = True
                self.cause = self.cause or "hit block"
        return self.st["dead"]


def play(seed, make_brain, seconds=120.0, fps=60, phys_dt=1 / 240, gif=None, **game_kw):
    """Run one game with the bot in the loop. Returns (survival s, brain, game)."""
    g = Game(seed, **game_kw)
    brain = make_brain()
    import inspect
    new_api = "now" in inspect.signature(brain.step).parameters
    frame_dt = 1.0 / fps
    next_frame = 0.0
    pending = []        # frames rendered but not yet visible to the bot
    i = 0
    calibrated = False
    while g.t < seconds:
        dead = g.step(phys_dt)
        if g.t >= next_frame:
            delay = g.eye_lat
            if g.stall_p and g.jit.random() < g.stall_p:
                delay += g.stall_s                   # this frame (and the ones behind it) arrive late
            pending.append((max(g.t + delay, pending[-1][0] if pending else 0.0), render(g.st, i), g.t))
            i += 1
            next_frame += frame_dt
        if pending and pending[0][0] <= g.t:
            # like the real bot: take the newest frame that has arrived, skip older ones
            due = [p for p in pending if p[0] <= g.t]
            pending = pending[len(due):]
            _, img, t_render = due[-1]
            if gif is not None and i % 4 == 0:
                gif.append(img[::2, ::2].copy())
            if not calibrated:
                brain.calibrate(img)
                calibrated = True
            # frame time = the phone's capture timestamp mapped to our clock (+ the usual,
            # minimum delay); "now" = when the bot decides
            if new_api:
                mv = brain.step(img, t_render + g.eye_lat, now=g.t)
            else:
                mv = brain.step(img, g.t)
            if mv == "GAMEOVER":
                return g.t, brain, g
            for d in mv:
                g.swipe(d, g.t, fast=getattr(brain, "use_fast_gesture", False))
        if new_api and hasattr(brain, "should_poke") and brain.should_poke(g.t):
            brain.note_touch(g.t)
            if g.pokes_warm:
                g.last_touch = g.t
        # a timed swipe whose moment has come before a newer frame arrived
        if new_api and brain.scheduled is not None and g.t >= brain.scheduled[0]:
            for d in brain.fire_scheduled(g.t):
                g.swipe(d, g.t, fast=getattr(brain, "use_fast_gesture", False))
        if dead:
            return g.t, brain, g
    return g.t, brain, g


if __name__ == "__main__":
    import brain as B
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--second", default="queue", choices=["queue", "redirect", "drop"])
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    res = []
    for s in range(a.games):
        t0 = time.time()
        gif = [] if (a.gif and s == 0) else None
        t, b, g = play(s, lambda: B.Brain(B.Config()), seconds=a.seconds, second=a.second, gif=gif)
        res.append(t)
        print(f"game {s}: {t:6.1f}s  ({g.cause or 'survived'})  speed at end {g.speed():.0f}px/s  "
              f"swipes {b.stats}  [{time.time() - t0:.0f}s wall]", flush=True)
        if gif:
            from PIL import Image
            fr = [Image.fromarray(f) for f in gif]
            fr[0].save("gamesim.gif", save_all=True, append_images=fr[1:], duration=66, loop=0)
    print(f"mean {np.mean(res):.1f}s  median {np.median(res):.1f}s  (cap {a.seconds:.0f}s)")
