# Automatic Car Game Player

A bot that plays a 3-lane "dodge the blocks" car game on a real Android phone, with no
human input. It reads the phone's screen over USB, finds the lanes, blocks and car, plans
its swipes, and sends touch events straight back to the phone.

The game was a limited-time event in a mobile app (the event is over now). The bot's best
run lasted **83 minutes: 6,768 swipes, 0 missed, score 114,579**. That put it #1 on the
event leaderboard and past the 100,000 target.

<p align="center"><img src="media/sim-demo.gif" alt="the bot playing the built-in simulator" width="260"></p>
<p align="center"><sub>The bot playing <code>gamesim.py</code>, the built-in simulator calibrated from real crash logs.</sub></p>

```
phone ══USB══ scrcpy server on the phone ──H.264 video──▶ run_bot.py (decode → brain.py)
                     ▲                                                        │
                     └────────────── exact touch events ◀─────────────────────┘
```

## How it works

Every crash we analysed came from **timing and input delivery, not from the decisions
themselves**. So most of the work went into seeing the screen fast and getting each swipe
to land exactly when planned.

### 1. A direct link to the phone (`touch.py`)
- Pushes scrcpy's own server to the phone and connects to it directly. The Mac mouse,
  window focus and screen grabbing are all out of the loop.
- Decodes the phone's H.264 stream itself with PyAV, at up to 120 fps with the phone's
  encoder in low-latency mode. Every frame carries the phone's capture timestamp, so a
  stale frame after a USB hiccup is treated as stale.
- Injects touches with scrcpy's control protocol. The game reads *which half of the screen*
  is touched, not the swipe's direction, so presses land on the correct side.

### 2. Vision (`brain.py`)
- Finds the road from its orange borders and splits it into 3 lanes.
- The score / BEST boxes and the pause button cover the side lanes near the top, and blocks
  slide under them. Those boxes are treated as see-through gaps: a half-hidden block is
  rebuilt from its known size, and a fully hidden one is tracked at its predicted position.
- Ignores things that don't scroll, such as notification and call banners, and UI that
  grows (a 5-digit BEST box).
- Measures the scroll speed over fixed windows. The game speeds up from ~380 to over 700 px/s.
- If the video comes through dimmed (as on some Motorola phones), it brightens it through
  a lookup table.

### 3. Planning
- Every visible block becomes a time window when its lane is dangerous at the car's rows.
  A search over all swipe sequences picks the one that survives longest with the most
  clearance. It accounts for swipe delay, lane-change time and the minimum gap between
  swipes. Its time step shrinks as the game speeds up, never more than ~15 px of road.
- **Stays central:** prefers the middle lane, where it has the most options.
- **Waits for the next row before choosing a side.** When left and right both look fine,
  it holds until the next row appears, then picks the side that row leaves open.
- **Wall guard:** never swipes toward the wall from an edge lane, because that's Android's
  back gesture and it quits the game.
- **Precise two-lane escapes:** both swipes are planned on a ~5 ms grid and sent on a timer,
  not on the next frame.
- **Last chance:** if nothing is safe under cautious timing, it re-plans with typical timing
  and goes for the best shot instead of freezing.

### 4. Self-calibration
The bot measures its own timing as it plays: swipe → car-moves delay, lane-change time, and
how close together the game accepts two swipes (tested at the start of each game, while the
road is clear). It saves these to `learned.json`, so the next game starts tuned.
It also found that on the OnePlus 12, a swipe sent after 2+ seconds of no input registers
50–90 ms late. The planner allows for that, and the bot sends harmless "warm-up" taps
while idle to keep the touch path awake.

### 5. Simulator (`gamesim.py`)
An offline copy of the game, calibrated from real crash logs: screen layout and occlusion,
block size, row patterns and spacing, the speed ramp, swipe delays including late outliers,
and the wall rule. Every fix was checked on the simulator before it went to the phone.

```bash
python3 gamesim.py --games 20 --seconds 200    # benchmark the bot
python3 gamesim.py --games 1 --gif             # also save gamesim.gif
```

## Results

| version | what changed | best |
|---|---|---|
| early | mouse swipes through the scrcpy window | double digits |
| | swipes on the correct screen half, fixed dropped swipes | 1,124 → 1,346 |
| | direct touch + video decode, self-measured latency | 7,623 |
| | idle-delay model, warm-up taps, see-through UI boxes | 25,964 |
| final | hold margin, banner/overlay handling, screenshot fallback | **114,579** (83 min, 0 missed swipes) |

The full crash-by-crash record, with the cause and the fix for each, is in
[`docs/DEV_LOG.md`](docs/DEV_LOG.md).

### Why not reinforcement learning?
We considered it and decided against it. Every failure was in input delivery, which an RL
agent would share. The decision problem is small enough that an exhaustive planner is
already close to optimal. Training on the phone would take weeks of play, and training in
the simulator risks learning its inaccuracies. The one thing that really needed learning
was the phone's timing, and the bot learns that live.

## Running it

Built for macOS with an Android phone over USB. Tested on a OnePlus 12 and a Motorola edge 50 fusion.

**Phone:** enable Developer options (tap *Build number* 7 times), turn on **USB debugging**,
connect with a data cable and accept the prompt. Turn on **Do Not Disturb** and **Stay awake**:
notification banners and calls end runs.

**Mac:**
```bash
brew install scrcpy android-platform-tools
pip3 install -r requirements.txt
adb devices                     # phone should show as "device"
```

**Play:** open the game on the phone, then
```bash
python3 run_bot.py              # one game
python3 run_bot.py --loop 10    # 10 games back to back, taps PLAY AGAIN itself
./start_mirror.sh               # optional, in another terminal: watch on the Mac
```

After each game it saves `crash.gif` and `crash_log.txt` (the last 8 s), plus dated copies
in `crashes/`.

To start from a known phone's timings, copy its profile into place:
`cp profiles/oneplus12.json learned.json`. Delete `learned.json` to measure from scratch.

### Options

| option | effect |
|---|---|
| `--loop N` | play N games back to back |
| `--dry-run` | watch and print decisions, never touch the phone |
| `--calibrate` | save `calib.png` showing what it detects (lanes, boxes, car) |
| `--no-probe` / `--swipe-gap 0.15` | skip the double-swipe test / set the spacing yourself |
| `--quick-swipes` | test 20 ms swipes and use them if the game accepts all 3 tries |
| `--no-warmup` | no idle warm-up taps |
| `--latency 0.25` | starting swipe delay (it measures and adjusts anyway) |
| `--video window` | grab the scrcpy window instead of decoding directly (needs `./start_mirror.sh`) |
| `--input mouse` / `--input adb` | older input paths, fallbacks only |

## Files

| file | what |
|---|---|
| `run_bot.py` | main program: game loop, video sources, crash logging |
| `touch.py` | phone link: scrcpy server, touch injection, H.264 decode |
| `brain.py` | vision and planning, no device code, so it's testable offline |
| `gamesim.py` | calibrated game simulator and benchmark |
| `start_mirror.sh` | optional low-latency scrcpy window |
| `profiles/` | measured timing profiles for the two phones |
| `docs/DEV_LOG.md` | crash-by-crash development log |

## Disclaimer
This is a personal engineering project. It was built to explore real-time vision,
planning and input latency on a phone. The game and the event it belonged to are no
longer running.

## License
[MIT](LICENSE)
