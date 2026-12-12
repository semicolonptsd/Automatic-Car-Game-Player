"""
Vision + decision logic for the 3-lane dodge game.

Input : an RGB numpy image (H x W x 3, uint8) of the phone screen.
Output: a list of moves, each 'L' or 'R', or the string 'GAMEOVER'.

No device / OS code in here, so it can be tested offline (see gamesim.py).
"""
from __future__ import annotations  # lets this run on macOS's stock Python 3.9

from dataclasses import dataclass, field
import numpy as np

BIG = 10**6  # "no obstacle in this lane"


@dataclass
class Config:
    # how long from "frame captured" to "car actually starts moving" (seconds).
    # capture + decide + inject + scrcpy round-trip. Raise it if the bot reacts late.
    latency_s: float = 0.24      # measured ~0.21 s with direct touch on a OnePlus 12; auto-tuned
    # fastest a swipe can possibly land. The planner assumes the car may move anywhere
    # between latency_min_s and latency_s after a swipe, and only picks moves that are
    # safe for the whole range (fixes "swerved back into the block it just dodged")
    latency_min_s: float = 0.16
    # this long after a swipe, the car must have started leaving its lane - else it missed
    verify_s: float = 0.40
    # same, for the first swipe of a game or after a pause (those can land ~0.4 s late)
    verify_idle_s: float = 0.55
    # how long the car takes to slide one lane (seconds). Measured by tracking the car's
    # position frame by frame in 19 real swipes from crash.gif: median 0.132 s (0.12-0.14).
    lane_change_s: float = 0.13
    learn_slide: bool = False
    # extra safety margin around every block, as a fraction of screen height
    margin_frac: float = 0.01
    # extra gap required *behind* a block that is passing the car before moving into its lane
    rear_margin_frac: float = 0.025
    # scroll speed to assume before the bot has measured it (fraction of screen height / s)
    default_speed_frac: float = 0.5
    # planner time step (seconds) - the planner uses ~5 ms at top speed, never more than this
    plan_dt: float = 0.012
    # how a lane change occupies lanes (fractions of the slide): the old lane stays blocked
    # for the first leave_frac, the new one from enter_frac on. Fitted to real crossings on
    # the phone (a 2-lane escape that worked with ~25 ms to spare under 0.55/0.45 is only
    # possible if the game lets go of the old lane early); the bot also adds margins.
    leave_frac: float = 0.40
    enter_frac: float = 0.55
    # minimum time between two swipes
    cooldown_s: float = 0.06
    # minimum time between two swipes. At top speed EVERY row is ~313 px (0.36 s) after the
    # previous one, so "two blocked lanes, free lane on the far side" has to be escaped with
    # a quick double swipe inside that gap - impossible with a long spacing. The OnePlus 12
    # took a 2nd swipe 60 ms after the 1st in every test, so start at 0.10 s; the test at the
    # start of each game (auto_probe) confirms it (and the value is remembered between runs)
    min_swipe_gap_s: float = 0.10
    auto_probe: bool = True
    # The first swipe after the car has sat still for a while registers later: on the
    # OnePlus 12 swipes sent >2 s after the previous one took ~50 ms longer (up to ~90 ms)
    # than swipes in quick succession - and that's exactly when the last-moment escapes in
    # 4 real crashes came too late. The planner adds this delay for such swipes (learned
    # live from those swipes; this is the starting value), and the bot sends a harmless tap
    # every ~0.7 s while idle to keep the touch path awake (`warmup_taps`).
    idle_after_s: float = 1.5
    idle_extra_s: float = 0.08
    warmup_taps: bool = True
    # test early in the game whether a quick (~20 ms) swipe registers; it lands ~30 ms sooner
    # than the normal 50 ms one if the game reacts when the finger lifts. OFF by default: on
    # the OnePlus 12 the 5 ms version was ignored, and once looked like it worked and then
    # wasn't (2 lost swipes = game over). A swipe that only *sometimes* registers is worse
    # than one that is 30 ms slower. Turn on with run_bot.py --quick-swipes.
    try_quick_gesture: bool = False
    probe_gaps: tuple = (0.06, 0.10, 0.15)
    # block height as a fraction of the screen (46 px of 755 on the phone); refined live
    block_frac: float = 0.061
    # drift back to the middle lane when everything is calm (2 escape routes instead of 1)
    prefer_middle: bool = True
    # actively return to the middle whenever it's safe: from there every lane is ONE swipe
    # away when the next row (not visible yet) appears - from an edge it can take two
    # middle lane, both sides free: the bot holds for the next row, but only until the
    # swipe still has this much slack (s). Real swipe delays jitter by up to ~+80-120 ms
    # (crashes/20261101-*: 3/3 games lost to a last-moment hold with 30 ms slack).
    hold_margin_s: float = 0.10   # sim with late-swipe tail: 0.03->108 s, 0.09-0.12->147 s mean
    seek_middle: bool = False      # benchmarked: slightly worse (moving exposes the car to
                                   # rows that aren't visible yet), so off by default
    # optional manual overrides (pixels in the processed image); None = auto
    road_left: int | None = None
    road_right: int | None = None
    top_limit: int | None = None
    car_top: int | None = None
    car_bottom: int | None = None


@dataclass
class Geometry:
    h: int
    w: int
    road_left: int
    road_right: int
    lane_centers: list
    strip_half: int
    top_limit: int          # deepest scan start (right lane, under the pause button)
    car_top: int
    car_bottom: int
    start_lane: int
    lane_tops: list = None  # where scanning starts in each lane
    borders_found: bool = True
    car_profile: list = None  # which rows of the car band are "bright" for the car sprite
    narrow_until: int = None  # right lane: above this row, sample only the strip's left part
                              # (beside the pause button) instead of ignoring those rows
    narrow_from: int = None   # ...starting at this row
    occl: list = None         # per lane: [a, b] rows hidden behind the score/BEST box, or None
    version: int = 2

    def __post_init__(self):
        if self.occl is None:
            self.occl = [None, None, None]

    def problems(self):
        """Sanity checks - a frame from a menu/transition gives nonsense geometry."""
        out = []
        if not self.borders_found:
            out.append("road borders not found")
        ch = self.car_bottom - self.car_top
        if not (0.06 * self.h <= ch <= 0.17 * self.h):
            out.append(f"car height {ch}px looks wrong")
        if not (0.6 * self.h <= self.car_top <= 0.85 * self.h):
            out.append(f"car top at y={self.car_top} looks wrong")
        return out

    def to_dict(self):
        def conv(v):
            if v is None:
                return None
            if isinstance(v, (list, tuple)):
                return [conv(x) for x in v]
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
            return int(v)
        return {k: conv(v) for k, v in self.__dict__.items()}


def object_mask(img):
    """True where a pixel is a bright/saturated thing (block, car, UI) vs dark asphalt.
    (Channel-wise max/min: ~4x faster than img.max(axis=2), which matters for latency.)"""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    return (mx > 150) | (((mx.astype(np.int16) - mn) > 80) & (mx > 110))


def orange_mask(img):
    """Orange/brown road border. Measured on a OnePlus 12 via scrcpy: about (139, 81, 38)."""
    r, g, b = (img[..., i].astype(np.int16) for i in range(3))
    return (r > 95) & (r - b > 55) & (g * 100 > r * 35) & (g * 100 < r * 75) & (b * 100 < r * 50)


def runs(bool_1d, min_len=1):
    """Return list of (start, end_inclusive) runs of True."""
    a = np.concatenate([[0], bool_1d.astype(np.int8), [0]])
    d = np.diff(a)
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0] - 1
    return [(s, e) for s, e in zip(starts, ends) if e - s + 1 >= min_len]


def find_box(rowfrac, y0, h):
    """The score/BEST box in a side lane's strip: (top row, bottom row) or None.
    rowfrac = fraction of bright pixels per row, starting at row y0."""
    merged = []                         # the box's lettering splits it into pieces
    for r0, r1 in runs(rowfrac > 0.3, min_len=2):
        if y0 + r0 > 0.13 * h:
            break                            # below the box (pause button etc.)
        if merged and r0 - merged[-1][1] <= int(0.02 * h):
            merged[-1][1] = r1
        else:
            merged.append([r0, r1])
    cand = [r for r in merged if r[1] - r[0] >= h // 100
            and y0 + r[1] > 0.10 * h and y0 + r[0] < 0.11 * h]
    if not cand:
        return None
    bs, be = y0 + cand[0][0], y0 + cand[0][1]
    bs = max(bs, be - int(0.062 * h))     # a block touching the box would make it look taller
    return bs, be


def find_car(lane_rowfrac, h):
    """The car = the lowest car-sized object near the bottom of the road. Returns
    (top, bottom, lane) or None. Its dark windows split it into pieces, so pieces are glued
    together from the bottom up - but only up to a real car's height, so a block passing
    just above the car can't get glued on (that broke recognition on the phone)."""
    y0, y1 = int(0.55 * h), int(0.96 * h)
    gap, cap = int(0.03 * h), int(0.13 * h)
    cands = []
    for lane in range(3):
        pieces = runs(lane_rowfrac(lane, y0, y1) > 0.2, min_len=2)
        i = len(pieces) - 1
        while i >= 0:
            s_, e_ = pieces[i]
            j = i - 1
            while j >= 0 and s_ - pieces[j][1] <= gap and e_ - pieces[j][0] <= cap:
                s_ = pieces[j][0]
                j -= 1
            cands.append((e_ - s_ >= 0.06 * h, e_, y0 + s_, y0 + e_, lane))
            i = j
    if not cands:
        return None
    _, _, ct, cb, lane = max(cands)
    return ct, cb, lane


def overlay_fraction(img, g):
    """Share of the road above the car covered by "stuff". Blocks are small; the 3-2-1
    countdown light or a menu card covers a lot."""
    y0, y1 = min(g.lane_tops), g.car_top - int(0.03 * g.h)
    return float(object_mask(img[y0:y1:2, g.road_left:g.road_right:2]).mean())


def calibrate(img, cfg: Config) -> Geometry:
    h, w, _ = img.shape

    # --- road edges from the orange borders ---
    om = orange_mask(img[int(0.3 * h):int(0.7 * h)])
    colfrac = om.mean(axis=0)
    edge = max(4, int(0.15 * w))          # borders live in the outer 15% on each side
    left_cols = np.where(colfrac[:edge] > 0.3)[0]
    right_cols = np.where(colfrac[w - edge:] > 0.3)[0] + (w - edge)
    borders_found = True
    if cfg.road_left is not None and cfg.road_right is not None:
        left, right = cfg.road_left, cfg.road_right
    elif len(left_cols) and len(right_cols):
        left, right = int(left_cols.max()) + 1, int(right_cols.min()) - 1
    else:
        # fallback: the road fills nearly the whole width in this game
        left, right = int(0.035 * w), int(0.965 * w)
        borders_found = False

    lane_w = (right - left) / 3.0
    centers = [int(left + lane_w * (i + 0.5)) for i in range(3)]
    half = max(2, int(lane_w * 0.28))  # sample the middle ~56% of each lane, away from the dashes
    obj = object_mask(img)

    def lane_rowfrac(lane, y0, y1):
        c = centers[lane]
        return obj[y0:y1, c - half:c + half].mean(axis=1)

    # --- top limit: bottom of the pause button (sits in the right-lane strip near the top) ---
    if cfg.top_limit is not None:
        top = cfg.top_limit
    else:
        y0, y1 = int(0.06 * h), int(0.26 * h)
        rr = runs(lane_rowfrac(2, y0, y1) > 0.12, min_len=max(2, h // 200))
        top = (y0 + rr[-1][1] + int(0.012 * h)) if rr else int(0.21 * h)
        # the pause button isn't drawn during the countdown, so never start scanning above
        # where it sits in a running game (~0.19 of the screen height on a OnePlus 12)
        top = min(max(top, int(0.21 * h)), int(0.26 * h))

    # --- what's in the way near the top of each lane ---
    # Blocks are drawn UNDER the "score" box (left lane), the "BEST" box and pause button
    # (right lane), but they are visible ABOVE those boxes. So every lane is scanned from
    # just under the status bar, and the box rows are treated as a see-through gap
    # (perceive() rebuilds blocks that are half hidden behind a box).
    scan_top = int(0.035 * h)
    occl = [None, None, None]
    box_bottoms = [None, None, None]
    for lane in (0, 2):
        box = find_box(lane_rowfrac(lane, int(0.03 * h), int(0.22 * h)), int(0.03 * h), h)
        if box:
            occl[lane] = [box[0] - 3, box[1] + 4]
            box_bottoms[lane] = box[1]
    # left/right lane scan start below the box (used if no box was found -> old behaviour)
    top01 = (box_bottoms[0] + int(0.012 * h)) if box_bottoms[0] else int(0.15 * h)
    top01 = min(max(top01, int(0.10 * h)), top)
    if cfg.top_limit is not None:
        lane_tops = [top, top, top]
        occl = [None, None, None]
    else:
        lane_tops = [scan_top if occl[0] else top01, scan_top,
                     scan_top if occl[2] else top01]
    narrow_from = occl[2][1] if occl[2] else top01

    # --- car: the lowest sizeable object near the bottom of the road
    #     (blocks of the same size can be on screen too, but the car sits lowest) ---
    if cfg.car_top is not None and cfg.car_bottom is not None:
        ct, cb, lane = cfg.car_top, cfg.car_bottom, 1
    else:
        found = find_car(lane_rowfrac, h)
        if found is None:
            ct, cb, lane = int(0.79 * h), int(0.88 * h), 1
        else:
            ct, cb, lane = found
    profile = [int(x) for x in (lane_rowfrac(lane, ct, cb + 1) > 0.35)]
    return Geometry(h, w, left, right, centers, half, top, ct, cb, lane, lane_tops, borders_found,
                    profile, top, narrow_from, occl)

@dataclass
class Brain:
    cfg: Config = field(default_factory=Config)
    geo: Geometry | None = None
    lane: int = 1               # lane the car is in / heading to
    speed: float = 0.0          # px / s, obstacle scroll speed estimate
    last_t: float | None = None
    last_move_t: float = -1e9
    busy_until: float = -1e9    # time the last commanded lane change should be finished
    busy_typ: float = -1e9      # ...same, with the typical (median) swipe response
    lat_typ: float = 0.0        # median measured swipe response (0 = not measured yet)
    idle_lat: list = field(default_factory=list)   # responses of swipes sent after a pause
    last_touch_t: float = -1e9  # last swipe or warm-up tap
    _speed_t: float = 0.0
    now: float = 0.0            # clock time of this decision (a frame can be older than "now")
    scheduled: tuple | None = None   # (clock time, move): swipe on a timer unless a newer frame
    car_found: bool = False          # car recognised (and lane synced) since the game started
    _frozen: tuple = (None, 0.0)     # (blobs, since when) - the road stops moving after a crash
    _sched: tuple | None = None      # comes in first (see Brain.fire_scheduled)
    prev_lane: int = 1
    prev_blobs: list = field(default_factory=lambda: [[], [], []])
    speed_hist: list = field(default_factory=list)   # (t, blobs) over the last ~0.5 s
    seen_lane: int = -1         # lane vision currently reports for the car
    seen_since: float = 0.0     # ...and since when
    last_seen_t: float = -1e9   # last frame where vision found the car in a lane
    lat_samples: list = field(default_factory=list)  # measured swipe -> car-moves delays
    slide_samples: list = field(default_factory=list)  # measured lane-change durations
    checks: list = field(default_factory=list)   # swipes waiting to be confirmed by vision
    stats: dict = field(default_factory=lambda: {"sent": 0, "landed": 0, "missed": 0})
    events: list = field(default_factory=list)   # notable things to print (lane re-syncs)
    dbg: dict = field(default_factory=dict)      # last frame's internals, for the crash log
    last_dir: str = ""
    overlay_t: float = -1e9     # last time a big overlay (3-2-1 countdown light) was on screen
    block_h: float = 0.0        # learned block height (px)
    _bh_samples: list = field(default_factory=list)
    play_start: float | None = None   # first frame after the countdown
    probe: dict | None = None         # swipe-gap probe in progress
    probe_results: dict = field(default_factory=dict)  # gap -> [successes, failures]
    probe_done: bool = False
    probe_prep_t: float = -1e9
    _box_samples: list = field(default_factory=lambda: [[], [], []])
    _car_samples: list = field(default_factory=list)   # (top, bottom, lane, row pattern)
    car_fixed: bool = False
    gesture_fast: bool = False        # use the quick (~20 ms) gesture for real moves (once verified)
    quick_ok: int = 0                 # quick-gesture test swipes that landed
    quick_lat: list = field(default_factory=list)    # their swipe -> car-moves delays
    normal_lat: list = field(default_factory=list)   # delays measured with the normal gesture
    fast_result: bool | None = None   # None = untested, True/False = tested
    use_fast_gesture: bool = False    # gesture for the move(s) returned by this step()
    car_seen_t: float | None = None   # last time the car was positively recognised
    tracks: list = field(default_factory=list)   # remembered blocks: [lane, bottom, t_seen]
    log: list = field(default_factory=list)

    def calibrate(self, img):
        self.geo = calibrate(img, self.cfg)
        self.lane = self.prev_lane = self.geo.start_lane
        return self.geo

    def set_geometry(self, geo: Geometry, lane: int = 1):
        """Use a saved calibration. The car's lane gets corrected from vision on the fly."""
        self.geo = geo
        self.lane = self.prev_lane = lane

    # ---------- perception ----------
    def perceive(self, img):
        """Per lane: blocks as (top, bottom) rows - half-hidden ones rebuilt to full size.

        Returns (blobs, band_match, speed_blobs):
          blobs        every block/blob per lane, with edges hidden behind a box (or above
                       the scan start) filled in from the known block height
          band_match   how well each lane's car rows match the car sprite (where's the car)
          speed_blobs  only blobs whose bottom edge is really visible (for speed measuring)"""
        g = self.geo
        y1 = min(g.h, g.car_bottom + int(0.03 * g.h))
        y0 = min(g.lane_tops)
        min_len = max(2, g.h // 120)
        bh = self.block_h or self.cfg.block_frac * g.h
        blobs, band_occ, speed_blobs = [], [], []
        for lane, c in enumerate(g.lane_centers):
            ly0 = g.lane_tops[lane]
            obj = object_mask(img[ly0:y1, c - g.strip_half:c + g.strip_half])
            rf = obj.mean(axis=1)
            if lane == 2 and g.narrow_until and (g.narrow_from or ly0) < g.narrow_until:
                # beside the pause button: left part of the strip only (a block covers it)
                a0 = max(ly0, g.narrow_from or ly0)
                rf[a0 - ly0:g.narrow_until - ly0] = obj[a0 - ly0:g.narrow_until - ly0,
                                                        :g.strip_half + 2].mean(axis=1)
            oc = g.occl[lane] if g.occl else None
            if oc:
                rf[max(0, oc[0] - ly0):max(0, oc[1] - ly0)] = 0.0    # hidden behind the box
            raw = [(ly0 + s_, ly0 + e_) for s_, e_ in runs(rf > 0.35, min_len)]
            lane_blobs, lane_speed = [], []
            for top, bot in raw:
                top_hidden = top <= ly0 + 1 or (oc is not None and oc[1] - 1 <= top <= oc[1] + 1)
                bot_hidden = oc is not None and oc[0] - 2 <= bot <= oc[0]
                if bot_hidden:
                    # bottom is behind the box: if we can see the top, bottom = top + height;
                    # if not, assume the worst (lowest) it can be
                    bot = max(bot, int((ly0 if top_hidden else top) + bh))
                elif top_hidden:
                    top = min(top, int(bot - bh))
                    lane_speed.append((top, bot))
                else:
                    lane_speed.append((top, bot))
                    if (bot - top) > 0.6 * bh and bot < g.car_top - 0.02 * g.h:
                        self._bh_samples.append(bot - top)
                lane_blobs.append((top, bot))
            # glue the two halves of a block that straddles a box
            lane_blobs.sort()
            merged = []
            for b in lane_blobs:
                if merged and b[0] <= merged[-1][1] + 4:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b[1]))
                else:
                    merged.append(b)
            blobs.append(merged)
            speed_blobs.append(lane_speed)
            band = rf[g.car_top - ly0:g.car_bottom - ly0 + 1] > 0.35
            if g.car_profile and len(g.car_profile) == len(band):
                # how well this lane matches the car's own row pattern (stripes, windows);
                # ~1.0 only where the car actually is, blocks give a different pattern
                band_occ.append(float((band == np.array(g.car_profile, bool)).mean()))
            else:
                band_occ.append(float(band.mean()))
        if len(self._bh_samples) >= 15:
            self.block_h = float(np.median(self._bh_samples[-60:]))
        return blobs, band_occ, speed_blobs

    def is_car(self, lane, top, bot, t):
        """Is this blob the player's car (so not an obstacle)?"""
        g = self.geo
        pad = int(0.015 * g.h)
        in_band = top >= g.car_top - pad and bot <= g.car_bottom + pad
        if not in_band:
            return False
        if lane == self.lane:
            return True
        # while sliding between lanes the car shows up in the lane it is leaving too
        car_h = g.car_bottom - g.car_top
        return t < self.busy_until + 0.05 and lane in (self.prev_lane, self.lane) \
            and (bot - top) > 0.7 * car_h

    def remember(self, blobs, t):
        """Object permanence: a block that slides behind a score box (or is briefly lost)
        is kept at its predicted position instead of being forgotten. A block can be almost
        completely hidden by a box for a moment - without this the bot swerved into one."""
        g = self.geo
        v = self.speed if self.speed > 0 else self.cfg.default_speed_frac * g.h
        bh = self.block_h or self.cfg.block_frac * g.h
        car_zone = g.car_top - int(0.015 * g.h)
        tol = 0.07 * g.h
        out = [list(b) for b in blobs]
        alive = []
        matched = set()
        for lane, bot, ts in self.tracks:
            pred = bot + v * (t - ts)
            hit = None
            for i, (top, b) in enumerate(blobs[lane]):
                if (lane, i) not in matched and abs(b - pred) < tol and top < car_zone:
                    hit = i
                    break
            if hit is not None:
                matched.add((lane, hit))
                alive.append([lane, blobs[lane][hit][1], t])
                continue
            oc = g.occl[lane] if g.occl else None
            top_pred = pred - bh
            behind_box = oc is not None and top_pred < oc[1] + 4 and pred > oc[0] - 4
            if behind_box and t - ts < 0.6:
                out[lane].append((int(top_pred), int(pred)))     # still there, just hidden
                alive.append([lane, bot, ts])
        for lane in range(3):
            for i, (top, b) in enumerate(blobs[lane]):
                if (lane, i) not in matched and top < car_zone:
                    alive.append([lane, b, t])
        self.tracks = alive
        for lane in range(3):
            out[lane].sort()
        return out

    def update_speed(self, blobs, t):
        """Scroll speed = how far blocks moved over a fixed ~0.12 s window.

        (Measuring between consecutive "changed" frames was badly wrong on the phone:
        flicker elsewhere on screen reset the clock, so a 13 px step got divided by
        ~0.017 s and the bot believed blocks moved ~4x faster than they did.)"""
        g = self.geo
        self.speed_hist.append((t, blobs))
        while self.speed_hist and self.speed_hist[0][0] < t - 0.5:
            self.speed_hist.pop(0)
        old = None
        for th, bh in self.speed_hist:            # newest frame at least 0.10 s old
            if th <= t - 0.10:
                old = (th, bh)
        if old is None:
            return
        dt = t - old[0]
        car_zone = g.car_top - int(0.015 * g.h)
        lim = 0.45 * g.h
        samples = []
        for lane in range(3):
            for top, bot in blobs[lane]:
                if top >= car_zone:
                    continue                      # the car itself, or something beside it
                cands = [bot - pb for (pt, pb) in old[1][lane] if pt < car_zone and 0 < bot - pb < lim]
                if cands:
                    samples.append(min(cands) / dt)
        if samples:
            s = float(np.median(samples))
            if 0.05 * g.h < s < 2.5 * g.h:
                # heavily smoothed, by TIME (the video runs at 60-120 fps): the true speed only
                # ramps slowly, so one odd frame may move it at most ~6%. (A per-frame filter at
                # 120 fps let a glitch drag 787 -> 657 px/s in 0.1 s; planning with 15% too slow
                # a road swiped ~30 ms late and crashed.)
                if self.speed == 0 or self.play_start is None or t - self.play_start < 1.5:
                    self.speed = s if self.speed == 0 else 0.7 * self.speed + 0.3 * s
                else:
                    s = min(max(s, 0.94 * self.speed), 1.06 * self.speed)
                    a = 1.0 - float(np.exp(-max(0.0, t - self._speed_t) / 0.25))
                    self.speed += a * (s - self.speed)
                self._speed_t = t

    def learn_slide(self, sample):
        """Measured lane-change duration (the car is unrecognisable while sliding)."""
        if not (0.03 < sample < 0.3):
            return
        self.slide_samples.append(sample)
        # NOTE: measured only for the log. Tested in the simulator, this measurement can't
        # be trusted (true 100 ms and 130 ms slides both measured ~67 ms at 60 fps), and
        # an underestimate makes the planner attempt escapes that are too tight.
        if self.cfg.learn_slide and len(self.slide_samples) >= 3:
            rec = sorted(self.slide_samples[-15:])
            est = rec[int(0.75 * (len(rec) - 1))] + 0.01
            self.cfg.lane_change_s = float(min(0.18, max(0.07, est)))
        if self.cfg.learn_slide and len(self.slide_samples) in (3, 10):
            self.events.append(f"measured lane change: {self.cfg.lane_change_s * 1000:.0f} ms")

    def idle_extra(self):
        """Extra delay to expect for a swipe sent now (0 unless the car has been still)."""
        if self.now - self.last_move_t <= self.cfg.idle_after_s:
            return 0.0
        base = self.lat_typ or self.cfg.latency_s
        if len(self.idle_lat) >= 2:
            rec = sorted(self.idle_lat[-7:])
            return float(min(0.15, max(0.0, rec[len(rec) // 2] - base + 0.015)))
        return self.cfg.idle_extra_s

    def should_poke(self, now):
        """True if the main loop should send a warm-up tap now: idle, nothing planned soon."""
        if not self.cfg.warmup_taps or self.probe is not None or self.scheduled is not None:
            return False
        if now - max(self.last_move_t, self.last_touch_t) < 0.7:
            return False
        return "go" not in (self.dbg.get("plan") or {})

    def note_touch(self, now):
        self.last_touch_t = max(self.last_touch_t, now)

    def learn_latency(self, sample, idle=False):
        """Fold one measured swipe->movement delay into the timing model."""
        if not (0.02 < sample < 0.6):
            return
        # we only notice the car leaving once it has slid part of the way (~30% of a lane
        # change); the car really started moving that much earlier. Planning with the raw
        # number made the car arrive early - right into blocks that were still passing.
        sample -= 0.3 * self.cfg.lane_change_s
        if idle:                       # after a pause: its own (slower) model, see idle_extra
            self.idle_lat.append(sample)
            self.idle_lat = self.idle_lat[-20:]
            return
        self.lat_samples.append(sample)
        self._recompute_latency(announce=True)

    def _recompute_latency(self, announce=False):
        if not self.lat_samples:
            return
        recent = sorted(self.lat_samples[-15:])
        med = recent[len(recent) // 2]
        hi = recent[int(0.85 * (len(recent) - 1))]
        lo = recent[0]
        if len(recent) >= 3:
            self.lat_typ = med
            self.cfg.latency_s = min(0.45, hi + 0.01)        # plan for the slow end
            self.cfg.latency_min_s = max(0.02, lo - 0.02)    # ...but stay safe if it's fast
            self.cfg.verify_s = min(0.7, hi + 0.15)          # don't call a slow swipe "missed"
        if announce and len(self.lat_samples) in (3, 10, 30):
            self.events.append(f"measured swipe response: median {med * 1000:.0f} ms, "
                               f"slow end {hi * 1000:.0f} ms -> planning with "
                               f"{self.cfg.latency_s * 1000:.0f} ms")

    # ---------- planning ----------
    def plan(self, blobs, t):
        """Plan cautiously first (unknown swipe delay, bigger gap behind passing blocks).
        If no cautious plan survives, fall back to the nominal timing instead of freezing."""
        blobs = self.with_hidden_twins(blobs)
        mv = self._plan(blobs, t, robust=True)
        if self._plan_ok:
            return self._timed(mv)
        mv = self._plan(blobs, t, robust=False)
        if self._plan_ok:
            return self._timed(mv)
        # LAST CHANCE. Nothing survives with cautious or nominal timing - typically half way
        # through a tight 2-lane escape, when re-planning a frame later shaves off the one step
        # of margin it had. Doing nothing is certain death, so plan with the typical (median)
        # timing and the car's real outline instead of the padded one and go for the best shot.
        # (Before this the bot froze in the middle lane and got hit - seen in the simulator
        # exactly like the real crashes: "swipe R -> lane 1", then nothing, then game over.)
        return self._timed(self._plan(blobs, t, robust=False, optimistic=True))

    def _reveal_step(self, blobs, t, v, dt):
        """Planner step (from this frame) by which the NEXT row - not visible yet - will have
        shown up at the top of the screen (+ a frame to see it), or None if it may appear any
        moment. Rows follow each other at a spacing that shrinks with speed: ~396 px at
        575 px/s down to a fixed ~313 px at the top speed (measured on the phone)."""
        g = self.geo
        tops = [top for lane in range(3) for top, bot in blobs[lane]
                if bot < g.car_top - 0.015 * g.h]
        if not tops:
            return None
        sc = 760.0 / g.h
        gap = float(np.interp(v * sc, [360, 575, 675, 775, 860], [420, 396, 366, 350, 313])) / sc
        bh = self.block_h or self.cfg.block_frac * g.h
        next_bot = min(tops) - 0.96 * gap + bh            # earliest the next row can be
        dist = (min(g.lane_tops) + 0.012 * g.h) - next_bot
        if dist <= 0:
            return None
        return int(np.ceil((dist / v + 0.02) / dt))

    def _timed(self, mv):
        if mv is None and self._sched is not None:
            self.scheduled = self._sched
        return mv

    def with_hidden_twins(self, blobs):
        """The middle lane is visible from near the top of the screen, the side lanes only
        from under the score box. A block seen up there in the middle lane may have a twin
        in a side lane (rows can block two lanes) that we simply can't see yet. Until the
        side lane's view reaches that height, assume the twin might be there - otherwise
        the bot dodges straight into the hidden half of the row (seen on the phone)."""
        g = self.geo
        out = [list(b) for b in blobs]
        for top, bot in blobs[1]:
            for side in (0, 2):
                if g.lane_tops[side] <= g.lane_tops[1] + 8:
                    continue                           # this side lane sees as high as the middle
                if bot < g.lane_tops[side] + 8:        # side lane can't see this height yet
                    out[side].append((top, bot))
        return out

    def _plan(self, blobs, t, robust=True, optimistic=False):
        """Look-ahead search over swipe timings on a fine (~5 ms) time grid.

        Every visible block becomes a time window during which its lane is unsafe at the
        car's rows (exact, not rounded to coarse steps). A dynamic program over
        (time step, lane) scores every way of driving by (how long it survives, how much
        clearance its tightest moment has). A lane change keeps the old lane occupied for the
        first `leave_frac` of the slide and the new one from `enter_frac` of it.
        Returns 'L'/'R' to swipe now or None; may leave a timed swipe in self._sched when
        the best moment is a little later than this frame."""
        g, cfg = self.geo, self.cfg
        self._sched = None
        v = self.speed if self.speed > 0.1 * g.h else cfg.default_speed_frac * g.h
        dt = min(0.012, max(0.004, 0.0045 * g.h / v))       # ~5 ms at top speed
        S = cfg.lane_change_s
        fl, fe = cfg.leave_frac, cfg.enter_frac
        if optimistic:
            fl, fe = fl - 0.07, fe + 0.07
        front = 0.0 if optimistic else cfg.margin_frac * g.h
        rear = cfg.rear_margin_frac * g.h if robust else (0.0 if optimistic else cfg.margin_frac * g.h)
        lat = (self.lat_typ or cfg.latency_s) if optimistic else cfg.latency_s
        # timing uncertainty: the car might start sliding this much sooner than planned
        # a swipe after a pause lands later; but plan for "it might not" in the robust tier
        idle_x = self.idle_extra()
        lat += idle_x
        early = max(0.0, cfg.latency_s - cfg.latency_min_s) + idle_x if robust else 0.0

        K = int(((g.car_bottom - min(g.lane_tops)) / v + 0.15) / dt) + 1
        m = max(1, int(round(S / dt)))                        # steps a lane change takes
        lv = max(1, int(round(fl * S / dt)))                  # old lane occupied this long
        en = int(round((fe * S - early) / dt))                # new lane occupied from here
        gp = max(m, int(round(cfg.min_swipe_gap_s / dt)))     # earliest next lane change
        T = K + gp + 2
        C = int(1.0 / dt)                                     # clearance beyond this = plenty
        SCALE = 4 * C + 4

        # unsafe cells (cell k = [k*dt, (k+1)*dt) after this frame was taken)
        U = []
        for lane in range(3):
            row = [False] * (T + 1)
            for top, bot in blobs[lane]:
                if self.is_car(lane, top, bot, t):
                    continue
                if lane == self.lane and top >= g.car_top - 0.015 * g.h:
                    continue  # merged with our own car blob
                t_in = (g.car_top - front - bot) / v
                t_out = (g.car_bottom + rear - top) / v
                if t_out <= 0:
                    continue
                k0 = max(0, int(np.floor(t_in / dt)))
                k1 = min(T + 1, int(np.ceil(t_out / dt)))
                if k1 > k0:
                    row[k0:k1] = [True] * (k1 - k0)
            U.append(row)
        # per lane: first unsafe cell at/after k, distance to the nearest unsafe cell, and a
        # sparse table for "smallest distance over a range of cells" in O(1)
        pos = np.arange(T + 1)
        NU, D, ST = [], [], []
        for lane in range(3):
            arr = np.array(U[lane], bool)
            nxt = np.where(arr, pos, 10 ** 6)
            nxt = np.minimum.accumulate(nxt[::-1])[::-1]
            lst = np.maximum.accumulate(np.where(arr, pos, -10 ** 6))
            d = np.minimum(np.minimum(pos - lst, nxt - pos), C)
            NU.append(np.minimum(nxt, T + 1).tolist() + [T + 1])
            D.append(d.tolist())
            st = [d]
            j = 1
            while (1 << j) <= T + 1:
                h = 1 << (j - 1)
                st.append(np.minimum(st[-1][:-h], st[-1][h:]))
                j += 1
            ST.append([x.tolist() for x in st])

        def rmin(lane, a, b):                 # min distance over cells [a, b)
            if b <= a:
                return C
            j = (b - a).bit_length() - 1
            tb = ST[lane][j]
            x, y = tb[a], tb[b - (1 << j)]
            return x if x < y else y

        val = [[0, 0, 0] for _ in range(T + 1)]
        for k in range(K, T + 1):
            for l in range(3):
                # small bonus for ending the horizon in the middle lane (2 escape routes)
                val[k][l] = K * SCALE + 2 * C + (1 if (l == 1 or not cfg.prefer_middle) else 0)

        def move_val(k, l, nl):
            a1 = k + lv
            if a1 > T:
                a1 = T
            hit = NU[l][k]
            if hit < a1:
                return hit * SCALE
            b0 = k + en
            if b0 < 0:
                b0 = 0
            b1 = k + gp
            if b1 > T:
                b1 = T
            hit = NU[nl][b0]
            if hit < b1:
                return hit * SCALE
            r = rmin(l, k, a1)
            r2 = rmin(nl, b0, b1)
            rob = 2 * (r if r < r2 else r2) + 1
            nx = val[k + gp if k + gp < K else K][nl]
            c2 = nx % SCALE
            return (nx - c2) + (rob if rob < c2 else c2)

        for k in range(K - 1, -1, -1):
            vk, vk1 = val[k], val[k + 1]
            for l in range(3):
                if U[l][k]:
                    vk[l] = k * SCALE
                    continue
                nx = vk1[l]
                c2 = nx % SCALE
                r = 2 * D[l][k] + 1
                best = (nx - c2) + (r if r < c2 else c2)
                if l > 0:
                    x = move_val(k, l, l - 1)
                    if x > best:
                        best = x
                if l < 2:
                    x = move_val(k, l, l + 1)
                    if x > best:
                        best = x
                vk[l] = best

        # everything below is counted from the moment this frame was captured: a swipe sent
        # now lands `lat` after now, and now may be a bit later than the frame
        age = max(0.0, self.now - t)
        send_wait = max(0.0, self.last_move_t + cfg.min_swipe_gap_s - self.now)
        busy = min(self.busy_until, self.busy_typ) if optimistic else self.busy_until
        start = min(K, int(np.ceil(max(age + lat + send_wait, busy - t) / dt)))
        cur = self.lane
        self._plan_ok = False
        # mid-slide, a block passing in the lane we're *heading into* before we get there
        # is not a threat (the move that's in flight was already checked against it)
        arrive = 0
        if t < busy:
            arrive = min(start, int(np.ceil((busy - t) / dt)))
        if NU[cur][arrive] < start:
            return None  # nothing we do now lands in time
        pre = 2 * rmin(cur, arrive, start) + 1 if start > arrive else 2 * C + 1

        def with_pre(x, p):
            c2 = x % SCALE
            return (x - c2) + (p if p < c2 else c2)

        def R(sec):                       # a duration in clearance units (2 per step)
            return 2.0 * sec / dt

        nx = val[start + 1][cur]
        stay = with_pre(start * SCALE if U[cur][start] else
                        (nx // SCALE) * SCALE + min(2 * D[cur][start] + 1, nx % SCALE), pre)
        dirs = [(d, nl) for d, nl in (("L", cur - 1), ("R", cur + 1)) if 0 <= nl < 3]
        opts = {d: with_pre(move_val(start, cur, nl), pre) for d, nl in dirs}
        self._last_plan = (stay, opts)
        tier = "last-chance" if optimistic else ("robust" if robust else "nominal")
        self.dbg["plan"] = {"tier": tier, "dt": round(dt * 1000, 1), "stay": [int(stay // SCALE), int(stay % SCALE)],
                            **{k: [int(o // SCALE), int(o % SCALE)] for k, o in opts.items()},
                            "K": K}
        self._plan_ok = max([stay] + list(opts.values())) // SCALE >= K
        if not opts:
            return None
        hit_cur = NU[cur][start]
        cur_threatened = hit_cur < K

        if cur_threatened:
            # We have to leave this lane before step hit_cur. Value every moment from now
            # until then, both ways, and go at the best one: now, or on a timer between
            # frames (aimed at the safest moment, and still sent if the video stutters).
            cands = []
            for d, nl in dirs:
                p = pre
                for k in range(start, min(K, hit_cur)):
                    cands.append((with_pre(move_val(k, cur, nl), p), k, d))
                    p = min(p, 2 * D[cur][k] + 1)
            if not cands:
                return None
            xbest = max(c[0] for c in cands)
            sbest, cbest = xbest // SCALE, xbest % SCALE
            if sbest < K and sbest <= hit_cur:
                return None   # every move dies no later than staying: don't swipe blind
            if cur == 1 and sbest >= K and \
                    all(any(c[0] // SCALE >= K for c in cands if c[2] == d) for d, _ in dirs):
                # middle lane, both sides work: keep both open as long as it stays comfortable
                # (the next row, not visible yet, decides which side is right)
                # (at top speed rows come every 313 px, so the next one shows up ~40 ms before
                # the last moment to leave - waiting for it picked the right side in the exact
                # spot where two real games were lost)
                need = min(cbest, R(cfg.hold_margin_s))
                ok = [c for c in cands if c[0] // SCALE >= K and c[0] % SCALE >= need]
                k_last = max(c[1] for c in ok)
                k_rev = self._reveal_step(blobs, t, v, dt)
                if k_rev is not None and k_rev > k_last:
                    # the next row can't show up before the last good moment: waiting buys
                    # nothing, it only makes the swipe later - go at the safest moment
                    pick = min((c for c in cands if c[0] == xbest), key=lambda c: c[1])
                else:
                    pick = max((c for c in ok if c[1] == k_last), key=lambda c: c[0])
            else:
                pick = min((c for c in cands if c[0] == xbest), key=lambda c: c[1])
            x, k, d = pick
            self.dbg["plan"]["go"] = [d, k - start]
            if k == start:
                return d
            self._sched = (t + k * dt - lat, d)
            return None

        d = max(opts, key=lambda k: opts[k])
        surv_stay, surv_d = stay // SCALE, opts[d] // SCALE
        nl = cur + (1 if d == "R" else -1)
        # no flip-flopping: undoing the last swipe within 0.6 s is only allowed when it
        # clearly survives longer
        if self.last_dir and d != self.last_dir and t - self.last_move_t < 0.6 and surv_d <= surv_stay:
            return None
        if surv_d > surv_stay:
            return d                      # it survives longer: always worth it
        if opts[d] > stay:
            # same survival, a bit more clearance: only worth giving up the current lane
            # for a real gain - and leaving the middle (2 escape routes) for an edge lane
            # (1 escape route) needs a big one: new rows keep appearing at the top
            gain = opts[d] % SCALE - stay % SCALE
            need = R(0.125) if nl in (0, 2) else R(0.05)
            if gain >= need:
                return d
        # return to the middle when calm (see Config.seek_middle)
        if cfg.seek_middle and cur != 1:
            d_mid = "R" if cur == 0 else "L"
            o = opts.get(d_mid)
            if o is not None and o // SCALE >= surv_stay and o % SCALE >= R(0.15):
                return d_mid
        return None

    # ---------- main entry ----------
    def step(self, img, t, now=None):
        """t   = when this frame was captured (the phone's own timestamp, mapped to our clock)
           now = when we're deciding / would swipe. Normally ~t; after a video hiccup the
                 frame can be tens of ms old, and the plan must allow for that."""
        self.now = t if now is None else max(now, t)
        self.scheduled = None              # a newer frame: re-plan instead of the old timer
        if self.geo is None:
            self.calibrate(img)
        g = self.geo

        # game over: the real game shows a big CREAM card (~230, 211, 165); also accept white
        sub = img[::4, ::4].astype(np.int16)
        r, gg, b = sub[..., 0], sub[..., 1], sub[..., 2]
        cream = (r > 200) & (gg > 180) & (b > 120) & (r - b < 90)
        if cream.mean() > 0.30 or (np.minimum(np.minimum(r, gg), b) > 200).mean() > 0.35:
            return "GAMEOVER"

        # 3-2-1 countdown: a huge traffic light covers the road. Blocks are small, so if a
        # big share of the road above the car is "stuff", it's an overlay - wait it out,
        # and stay idle a little after it disappears (the digit can linger).
        busy_frac = overlay_fraction(img, g)
        # only before play has started: mid-game a big overlay is a banner (call, SMS), not
        # the countdown - waiting it out let the car crash unsteered (crashes/20261102-1701*)
        if busy_frac > 0.15 and self.play_start is None:
            self.overlay_t = t
        if t - self.overlay_t < 0.6:
            self.last_t = None
            self.prev_blobs = [[], [], []]
            self.speed_hist = []
            return []

        if self.play_start is None:
            self.play_start = t
        if len(self._box_samples[0]) + len(self._box_samples[2]) < 80:
            self.refine_boxes(img)
        self.watch_middle_box(img)
        if not self.car_fixed:
            self.refine_car(img)
        blobs, band, speed_blobs = self.perceive(img)
        blobs = self.drop_static(blobs, t)
        self.update_speed(speed_blobs, t)
        blobs = self.remember(blobs, t)

        # re-sync which lane the car is in - but only when vision has been unambiguous and
        # stable for a while and no slide can still be in progress (a half-finished slide
        # must not be mistaken for "the swipe didn't happen")
        if self.geo.car_profile:
            best = int(np.argmax(band))
            others = max(b for i, b in enumerate(band) if i != best)
            seen = best if band[best] >= 0.85 and others < 0.8 else -1
        else:
            occ = [b > 0.55 for b in band]
            seen = occ.index(True) if sum(occ) == 1 else -1
        if seen != self.seen_lane:
            self.seen_lane, self.seen_since = seen, t
        if seen >= 0:
            self.last_seen_t = t
        # never play blind silently: if the car hasn't been recognised for 2 s (and isn't
        # just sliding), say so and re-measure what the car looks like
        if seen >= 0 or self.car_seen_t is None:
            self.car_seen_t = t
        elif t - self.car_seen_t > 2.0 and t > self.busy_until + 0.3:
            self.events.append("can't recognise the car for 2 s - re-measuring it")
            self.car_fixed = False
            self._car_samples = []
            self.car_seen_t = t

        # did the last swipe actually land? If the car is still sitting squarely in the lane
        # it was swiped out of, the swipe was lost: say so, fix our lane, replan right away
        # learn the real response time: swipe -> moment the car starts leaving its lane
        for i, chk in enumerate(self.checks):
            t_s, frm, was_there, timed = chk[:4]
            if was_there and not timed and band[frm] < 0.85:
                chk[3] = True                     # the car has started leaving `frm`
                chk[4] = t
                if i == 0:
                    self.learn_latency(t - t_s, idle=bool(chk[7]) if len(chk) > 7 else False)
            # slide time: left `frm` -> recognised in the target lane (only for single moves)
            if chk[4] is not None and seen == chk[5] and len(self.checks) == 1:
                self.learn_slide(t - chk[4])
                chk[4] = None
        # the first swipe of a game / after a pause can take ~0.4 s to land (crashes/
        # 20261101-194259-game1): calling it "missed" at 0.25 s and retrying sent the car two
        # lanes when both landed. Wait longer before retrying such a swipe.
        vfy = self.cfg.verify_s
        if self.checks and len(self.checks[0]) > 7 and self.checks[0][7]:
            vfy = max(vfy, self.cfg.verify_idle_s)
        if self.checks and self.now > self.checks[0][0] + vfy:
            t_s, frm = self.checks[0][0], self.checks[0][1]
            left_lane = self.checks[0][3]          # did we ever see the car leave `frm`?
            if seen == frm and not left_lane and self.checks[0][2]:
                self.stats["missed"] += len(self.checks)
                self.events.append(f"a swipe did NOT land (car still in lane {frm} after "
                                   f"{t - t_s:.2f}s) - correcting and retrying")
                if self.checks[0][6] and self.gesture_fast:
                    self._use_quick(False, "a quick swipe was missed - back to normal (50 ms) "
                                           "swipes for good")
                self.lane = self.prev_lane = frm
                self.busy_until = t
                self.last_move_t = -1e9
                self.checks.clear()
            elif seen >= 0 or left_lane or t > t_s + max(0.6, vfy):   # it moved: it landed
                self.checks.pop(0)
                self.stats["landed"] += 1

        if (seen >= 0 and seen != self.lane and t > self.busy_until + 0.1
                and t - self.seen_since > 0.05):
            self.events.append(f"car is really in lane {seen}, not {self.lane} "
                               f"(a swipe didn't land) - correcting")
            self.lane = self.prev_lane = seen
        self.dbg = {"lane": self.lane, "seen": seen, "band": [round(b, 2) for b in band],
                    "speed": int(self.speed),
                    "blobs": [[(int(a), int(b)) for a, b in bl] for bl in blobs]}

        # never act before the car has been recognised and the scroll speed measured (the
        # bot once swiped on its first frame after the 3-2-1 from a wrong idea of its lane,
        # straight into a block)
        if seen >= 0 and t - self.seen_since > 0.05 and self.lane == seen:
            self.car_found = True
        if not self.car_found or self.speed <= 0:
            return []
        # the road freezes when the car crashes: stop swiping (a swipe toward the wall on the
        # game-over animation would trigger Android's back gesture)
        sig = [[b for b in bl if b[0] < g.car_top - 10] for bl in self.dbg["blobs"]]
        if sig != self._frozen[0] or not any(sig):
            self._frozen = (sig, t)
        elif t - self._frozen[1] > 0.25:
            return []

        # the car has vanished and no slide explains it: something covers the game (an
        # incoming call did, crashes/20261101-200831-game1, and the bot kept swiping blind
        # on the call screen - a swipe there can answer/decline the call). Don't touch.
        if self.screen_covered(t):
            self.scheduled = None
            return []

        pr = self.probe_step(blobs, band, seen, t)
        if pr is not None:
            return pr

        min_gap = max(self.cfg.cooldown_s, self.cfg.min_swipe_gap_s)
        cooling = self.now - self.last_move_t < min_gap - 0.01
        mv = self.plan(blobs, t)
        if mv is None:
            return []
        if cooling:
            # e.g. the 2nd swipe of a double: send it the moment it's allowed (on a timer),
            # not on whichever frame arrives after that (up to a frame later)
            self.scheduled = (self.last_move_t + min_gap - 0.005, mv)
            return []
        # HARD GUARD: swiping toward the wall from an edge lane triggers Android's back
        # gesture and quits the game. Trust our eyes over our bookkeeping here.
        where = seen if seen >= 0 else self.lane
        if (mv == "R" and where == 2) or (mv == "L" and where == 0) or \
                (mv == "R" and self.lane == 2) or (mv == "L" and self.lane == 0):
            # re-sync our bookkeeping only if no swipe can still be on its way: right after a
            # swipe the car is still where it was, and "correcting" the lane then made the bot
            # swipe the same way again -> 2 lanes -> into the wall (seen in the simulator)
            if seen >= 0 and seen != self.lane and t > self.busy_until + 0.1:
                self.lane = self.prev_lane = seen
            self.events.append(f"blocked a {mv} swipe toward the wall (car in lane {where})")
            return []
        self.use_fast_gesture = self.gesture_fast
        self._record_move(mv, t)
        return [mv]

    def screen_covered(self, t):
        """True if the car hasn't been seen for a while and no swipe in flight explains it."""
        return t - self.last_seen_t > 0.25 and t > self.busy_until + 0.05

    def fire_scheduled(self, now):
        """The main loop calls this when a timed swipe is due and no newer frame has come in.
        Returns the move(s) to send now (same safety checks as a normal swipe)."""
        sch, self.scheduled = self.scheduled, None
        if sch is None or self.geo is None:
            return []
        mv = sch[1]
        self.now = max(now, self.now)
        if self.screen_covered(self.now):
            return []
        if self.now - self.last_move_t < max(self.cfg.cooldown_s, self.cfg.min_swipe_gap_s) - 0.012:
            return []
        where = self.seen_lane if self.seen_lane >= 0 else self.lane
        if (mv == "R" and (where == 2 or self.lane == 2)) or (mv == "L" and (where == 0 or self.lane == 0)):
            return []                       # never toward the wall (Android back gesture)
        self.use_fast_gesture = self.gesture_fast
        self._record_move(mv, self.now)
        self.stats["timed"] = self.stats.get("timed", 0) + 1
        return [mv]

    def drop_static(self, blobs, t):
        """Blocks always scroll; things that sit still while the road moves are drawn ON TOP
        of the game (an incoming-call banner across all three lanes did, crashes/
        20261102-174603-game4 and -174624-game5: the bot saw a row of blocks that never came
        and swiped back and forth). Drop any blob that has stayed at the same rows (+-2 px)
        for 0.3 s while other things on screen kept moving. The car's own rows are exempt."""
        g = self.geo
        old = getattr(self, "_static_hist", [[], [], []])
        new, out, moving = [[], [], []], [[], [], []], False
        for lane in range(3):
            for top, bot in blobs[lane]:
                since = t
                for ot, ob, os_ in old[lane]:
                    if abs(ot - top) <= 2 and abs(ob - bot) <= 2:
                        since = os_
                        break
                if since == t:
                    moving = True
                new[lane].append((top, bot, since))
        if moving:
            self._motion_t = t
        self._static_hist = new
        alive = t - getattr(self, "_motion_t", -1e9) < 0.15
        dropped = 0
        for lane in range(3):
            for top, bot, since in new[lane]:
                if alive and t - since >= 0.3 and bot < g.car_top - 0.02 * g.h:
                    dropped += 1
                    continue
                out[lane].append((top, bot))
        if dropped and not getattr(self, "_static_warned", False):
            self._static_warned = True
            self.events.append(f"ignoring {dropped} thing(s) that sit still on the road "
                               f"(a banner or overlay, not blocks)")
        return out

    def watch_middle_box(self, img):
        """The score and BEST boxes grow with the numbers in them. With a 5-digit BEST they
        reach into the middle lane's strip, and the bot saw a block frozen at rows ~58-95
        there for a whole game: every plan looked doomed, it swiped erratically and died at
        22 s (crashes/20261102-151533-game1). A box never moves, a block always does: if the
        same thing sits at the same rows in the middle strip on 18 of the last 20
        frames, treat those rows like a box (see-through gap)."""
        g = self.geo
        if g.occl is None or self.cfg.top_limit is not None:
            return
        self._mid_n = getattr(self, "_mid_n", 0) + 1
        y0, y1 = int(0.03 * g.h), int(0.22 * g.h)
        c = g.lane_centers[1]
        rf = object_mask(img[y0:y1, c - g.strip_half:c + g.strip_half]).mean(axis=1)
        hist = self._box_samples[1]
        hist.append(find_box(rf, y0, g.h))
        del hist[:-20]
        if len(hist) < 20:
            return
        found = [b for b in hist if b]
        if len(found) >= 18 and max(b[0] for b in found) - min(b[0] for b in found) <= 4:
            new = [int(np.median([b[0] for b in found])) - 3,
                   int(np.median([b[1] for b in found])) + 4]
            if g.occl[1] != new:
                g.occl[1] = new
                self.events.append(f"middle lane: score boxes reach into it at rows "
                                   f"{new[0]}-{new[1]} - treating them as a box")
        elif len(found) <= 2 and g.occl[1] is not None:
            g.occl[1] = None

    def refine_boxes(self, img):
        """The boxes never move but blocks do: measure the boxes on ~40 frames and keep the
        median, so one frame with a block touching a box can't skew where the bot looks."""
        g = self.geo
        if g.occl is None or self.cfg.top_limit is not None:
            return
        y0, y1 = int(0.03 * g.h), int(0.22 * g.h)
        for lane in (0, 2):
            c = g.lane_centers[lane]
            rf = object_mask(img[y0:y1, c - g.strip_half:c + g.strip_half]).mean(axis=1)
            box = find_box(rf, y0, g.h)
            if box:
                self._box_samples[lane].append(box)
            smp = self._box_samples[lane]
            if len(smp) >= 9 and len(smp) % 10 == 9:
                bs = int(np.median([b[0] for b in smp]))
                be = int(np.median([b[1] for b in smp]))
                new = [bs - 3, be + 4]
                if g.occl[lane] != new:
                    g.occl[lane] = new
                    g.lane_tops[lane] = int(0.035 * g.h)
                    if lane == 2:
                        g.narrow_from = new[1]

    def refine_car(self, img):
        """Re-measure the car's outline and its row pattern ("fingerprint") on ~40 frames and
        keep the consensus. The car is always at the same height; a block that happened to be
        next to it when calibrating can't skew it any more."""
        g, cfg = self.geo, self.cfg
        if cfg.car_top is not None:
            self.car_fixed = True
            return
        lanes = []
        y0, y1 = int(0.55 * g.h), int(0.96 * g.h)
        sub = img[y0:y1]
        rows = [object_mask(sub[:, c - g.strip_half:c + g.strip_half]).mean(axis=1)
                for c in g.lane_centers]

        def lrf(lane, a, b):
            return rows[lane][a - y0:b - y0]
        found = find_car(lrf, g.h)
        if found is None:
            return
        ct, cb, lane = found
        self._car_samples.append((ct, cb, lane, rows[lane]))
        n = len(self._car_samples)
        if n >= 15 and n % 5 == 0:
            tops = [x[0] for x in self._car_samples]
            bots = [x[1] for x in self._car_samples]
            ct, cb = int(np.median(tops)), int(np.median(bots))
            good = [x for x in self._car_samples
                    if abs(x[0] - ct) <= 3 and abs(x[1] - cb) <= 3]
            if len(good) >= 10:
                # fingerprint = majority vote of each row over the frames where the car
                # was found exactly there
                stack = np.array([x[3][ct - y0:cb - y0 + 1] > 0.35 for x in good])
                prof = [int(v) for v in (stack.mean(axis=0) > 0.5)]
                changed = (g.car_top, g.car_bottom) != (ct, cb) or g.car_profile != prof
                g.car_top, g.car_bottom, g.car_profile = ct, cb, prof
                self.car_fixed = True
                if changed:
                    self.events.append(f"car outline re-measured: rows {ct}-{cb}")
            elif n >= 60:
                self.car_fixed = True       # give up, keep calibration

    # ---------- swipe-gap probe ----------
    def _record_move(self, mv, t, check=True):
        t = self.now                     # the swipe goes out now, not when the frame was taken
        idle = t - self.last_move_t > self.cfg.idle_after_s
        self.prev_lane = self.lane
        self.lane += 1 if mv == "R" else -1
        self.last_move_t = t
        self.last_dir = mv
        # a 2nd swipe sent mid-slide waits for the 1st slide to finish
        self.busy_until = max(t + self.cfg.latency_s, self.busy_until) + self.cfg.lane_change_s
        lt = self.lat_typ or self.cfg.latency_s
        self.busy_typ = max(t + lt, min(self.busy_typ, self.busy_until)) + self.cfg.lane_change_s
        if check:
            was_there = self.seen_lane == self.prev_lane
            self.checks.append([t, self.prev_lane, was_there, False, None, self.lane,
                                self.use_fast_gesture, idle])
            self.stats["sent"] += 1
        else:
            self.stats["test"] = self.stats.get("test", 0) + 1
        self.log.append((round(t, 3), self.prev_lane, self.lane, int(self.speed)))

    def _next_probe_gap(self):
        for gap in sorted(self.cfg.probe_gaps):
            ok, bad = self.probe_results.get(gap, [0, 0])
            if bad:
                continue
            if ok >= 2:
                return ("accept", gap)
            return ("test", gap)
        return ("give_up", None)

    def _finish_probe(self, gap=None, why=""):
        self.probe_done = True
        self.probe = None
        if gap is not None:
            self.cfg.min_swipe_gap_s = gap + 0.03
            self.events.append(f"double-swipe test: the game takes a 2nd swipe {gap * 1000:.0f} ms "
                               f"after the 1st -> swipe spacing now {self.cfg.min_swipe_gap_s * 1000:.0f} ms")
        else:
            if "drops" in why:
                self.cfg.min_swipe_gap_s = 0.22     # the game ignores quick 2nd swipes
            self.events.append(f"double-swipe test: keeping spacing "
                               f"{self.cfg.min_swipe_gap_s * 1000:.0f} ms {why}")

    def _use_quick(self, on, why):
        """Switch the swipe gesture (and the swipe-delay model that goes with it)."""
        if self.gesture_fast and not on and self.normal_lat:
            self.lat_samples = list(self.normal_lat)          # back to the normal-swipe timing
            self._recompute_latency()
        if on and not self.gesture_fast:
            self.normal_lat = list(self.lat_samples)
            if len(self.quick_lat) >= 3:
                self.lat_samples = list(self.quick_lat)       # quick swipes land sooner
                self._recompute_latency()
            else:                                             # not measured: widen the window
                self.cfg.latency_min_s = max(0.02, self.cfg.latency_min_s - 0.035)
        self.gesture_fast = on
        self.fast_result = on
        self.events.append(why)

    def probe_step(self, blobs, band, seen, t):
        """Early in the game, while the road is empty, run two kinds of test swipes:
          1. a quick (~20 ms) swipe out and a normal one back, 3 times: if the game takes
             quick swipes, every swipe from then on lands ~30 ms sooner
          2. two swipes in quick succession: finds the fastest double swipe the game accepts
             (which decides whether 2-lane escapes are possible at high speed)
        Returns moves to send, [] to wait, or None when no test is running."""
        cfg, g = self.cfg, self.geo
        if not cfg.auto_probe or self.probe_done:
            return None
        v = self.speed
        p = self.probe
        if p is None:
            if self.play_start is None or t - self.play_start < 1.0 or v <= 0:
                return None
            if v > 0.85 * g.h or self.stats["sent"] > 40:
                if self.fast_result is None:
                    self.fast_result = False
                self._finish_probe(why="(game already fast)")
                return None
            if self.checks or t < self.busy_until + 0.25 or seen < 0 or seen != self.lane:
                return None
            if t - self.last_move_t < 0.4:
                return None

            def clear(lane, test_len):
                # the lanes a test uses must stay clear for the whole test AND long enough
                # afterwards for the planner to react to whatever comes next
                reach = g.car_top - v * (test_len + cfg.latency_s + cfg.lane_change_s + 0.45)
                return not any(bot > reach and top < g.car_bottom
                               for top, bot in blobs[lane] if not self.is_car(lane, top, bot, t))

            if self.fast_result is None and not cfg.try_quick_gesture:
                self.fast_result = False
            if self.fast_result is None:
                test_len = cfg.latency_s + 0.35 + cfg.latency_s + 2 * cfg.lane_change_s
                dirs = ["L", "R"] if seen == 1 else (["R"] if seen == 0 else ["L"])
                pick = next((d for d in dirs
                             if clear(seen, test_len) and clear(seen + (1 if d == "R" else -1), test_len)),
                            None)
                if pick is None:
                    return None
                tgt = seen + (1 if pick == "R" else -1)
                self.probe = {"kind": "gesture", "t0": self.now, "start": seen, "target": tgt,
                              "back": "L" if pick == "R" else "R", "moved_t": None,
                              "back_t": None, "lanes": (seen, tgt)}
                self.use_fast_gesture = True
                self._record_move(pick, t, check=False)
                return [pick]

            what, gap = self._next_probe_gap()
            if what != "test":
                self._finish_probe(gap if what == "accept" else None,
                                   "" if what == "accept" else "(game drops quick 2nd swipes)")
                return None
            test_len = gap + cfg.latency_s + 2 * cfg.lane_change_s + 0.1
            if seen == 1:
                options = [("L", "R", 1, (0, 1)), ("R", "L", 1, (1, 2))]   # out and back
            else:
                inward, back = ("R", "L") if seen == 0 else ("L", "R")
                options = [(inward, inward, 2 - seen, (0, 1, 2)),          # edge to edge
                           (inward, back, seen, (seen, 1))]                # out and back
            pick = next((o for o in options if all(clear(l, test_len) for l in o[3])), None)
            if pick is None:
                return None
            d1, d2, expect, used = pick
            self.probe = {"kind": "gap", "gap": gap, "t0": self.now, "d1": d1, "d2": d2, "start": seen,
                          "expect": expect, "sent2": False, "moved_t": None, "lanes": used}
            self.use_fast_gesture = self.gesture_fast
            self._record_move(d1, t, check=False)
            return [d1]

        # a test is running
        if p["moved_t"] is None and band[p["start"]] < 0.85:
            p["moved_t"] = t
            if p["kind"] == "gap":
                self.learn_latency(t - p["t0"])
        danger = [bot for lane in p["lanes"] for top, bot in blobs[lane]
                  if not self.is_car(lane, top, bot, t) and top < g.car_top - 0.015 * g.h]
        if any(bot > g.car_top - v * (cfg.latency_s + cfg.lane_change_s + 0.3) for bot in danger):
            # something is coming after all: stop testing, let the planner drive
            self.probe = None
            self.lane = self.prev_lane = seen if seen >= 0 else self.lane
            self.busy_until = t + 0.15
            return None

        if p["kind"] == "gesture":
            if p["back_t"] is None:
                if seen == p["target"] and t - self.seen_since > 0.03:
                    # the quick swipe landed: note its delay, come back with a normal swipe
                    if p["moved_t"] is not None:
                        self.quick_lat.append(p["moved_t"] - p["t0"] - 0.3 * cfg.lane_change_s)
                    p["back_t"] = t
                    self.use_fast_gesture = False
                    self._record_move(p["back"], t, check=False)
                    return [p["back"]]
                if t > p["t0"] + cfg.latency_s + 0.35 and seen == p["start"] and \
                        t - self.seen_since > 0.2:
                    # still sitting where it was: the game ignored the quick swipe
                    self.lane = self.prev_lane = seen
                    self.busy_until, self.last_move_t, self.probe = t, t - 1.0, None
                    self._use_quick(False, "quick (20 ms) swipes don't register in this game - "
                                           "using normal (50 ms) swipes")
                    return []
                if t > p["t0"] + 1.2:                    # unclear what happened: no verdict
                    self.lane = self.prev_lane = seen if seen >= 0 else self.lane
                    self.busy_until, self.last_move_t, self.probe = t, t - 1.0, None
                return []
            if (seen == p["start"] and t - self.seen_since > 0.03) or t > p["back_t"] + 0.9:
                self.lane = self.prev_lane = seen if seen >= 0 else self.lane
                self.busy_until, self.last_move_t, self.probe = t, t - 1.0, None
                self.quick_ok += 1
                if self.quick_ok >= 3:
                    ms = 1000 * float(np.median(self.quick_lat)) if self.quick_lat else 0
                    self._use_quick(True, f"quick (20 ms) swipes work in this game (3 of 3"
                                          f"{f', car moves after {ms:.0f} ms' if ms else ''})"
                                          f" - using them")
            return []

        if not p["sent2"]:
            if self.now >= p["t0"] + p["gap"] - 0.005:
                p["sent2"] = True
                self.use_fast_gesture = self.gesture_fast
                self._record_move(p["d2"], t, check=False)
                return [p["d2"]]
            return []
        # judge as soon as the car has settled where the 2nd swipe would (or wouldn't) put it
        t_eval = p["t0"] + p["gap"] + cfg.latency_s + 2 * cfg.lane_change_s + 0.04
        settled = seen >= 0 and t - self.seen_since > 0.05
        if t < t_eval or (not settled and t < t_eval + 0.4):
            return []
        if p["moved_t"] is None and seen == p["start"]:
            # not even the 1st swipe moved the car: no verdict on the gap
            self.lane = self.prev_lane = seen
            self.busy_until, self.last_move_t, self.probe = t, t - 1.0, None
            return []
        res = self.probe_results.setdefault(p["gap"], [0, 0])
        if seen == p["expect"]:
            res[0] += 1
        else:
            res[1] += 1
        self.events.append(f"double-swipe test {p['gap'] * 1000:.0f} ms apart: "
                           f"{'both landed' if seen == p['expect'] else 'second one ignored'}")
        self.lane = self.prev_lane = seen if seen >= 0 else self.lane
        self.busy_until, self.last_move_t, self.probe = t, t - 1.0, None
        return []

    # ---------- debug ----------
    def annotate(self, img):
        """Return a copy of img with the detected geometry drawn on it (for calib.png)."""
        g = self.geo
        out = img.copy()
        out[:, max(0, g.road_left - 1):g.road_left + 1] = (0, 255, 0)
        out[:, g.road_right:g.road_right + 2] = (0, 255, 0)
        lw = (g.road_right - g.road_left) / 3
        if g.narrow_until:
            c = g.lane_centers[2]
            out[g.lane_tops[2]:g.narrow_until, c + 2] = (255, 255, 0)
        for lane, ty in enumerate(g.lane_tops):
            x0 = int(g.road_left + lw * lane); x1 = int(g.road_left + lw * (lane + 1))
            out[ty:ty + 2, x0:x1] = (255, 255, 0)
        for lane, oc in enumerate(g.occl or []):
            if oc:
                c = g.lane_centers[lane]
                out[oc[0]:oc[1], c - g.strip_half:c - g.strip_half + 4] = (255, 40, 40)
                out[oc[0]:oc[1], c + g.strip_half - 4:c + g.strip_half] = (255, 40, 40)
        out[g.car_top:g.car_top + 2, :] = (255, 0, 255)
        out[g.car_bottom:g.car_bottom + 2, :] = (255, 0, 255)
        for c in g.lane_centers:
            out[:, c - g.strip_half] = (0, 220, 255)
            out[:, c + g.strip_half] = (0, 220, 255)
        return out
