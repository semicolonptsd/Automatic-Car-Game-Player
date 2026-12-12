# Development log

Every crash the bot had in its final stretch, what caused it, and the fix. Written while running the bot in an autonomous run → analyse crash → fix → rerun loop.

## 2026-11-01 — crashes/20261101-144615-game1, -144740-game2, -145424-game3

**Cause (same in all 3):** car in the middle lane with a block coming, left and right both
free. The middle-lane "wait for the next row" hold waited until the last step that still had
30 ms of slack (`go L 0`), then swiped. That swipe was slower than the planned latency
(109–119 ms): about 220 ms / 111 ms timed / 188 ms timed from the frame to visible
departure, against ~140–150 ms normally. The car was still in lane 1 when the block arrived.
Across all logged swipes the delay varies from ~60 to ~260 ms. Occasional +70–120 ms
outliers swallow a 30 ms slack.

**Fix:** `Config.hold_margin_s` (brain.py). The hold now stops while the swipe still has
100 ms of slack (was hard-coded 30 ms). The bot gives up a little of the "see the next row
first" benefit at top speed.

**Evidence (gamesim, 40 games × 200 s, ±30 ms jitter + 6 % of swipes 40–120 ms late, the
new `tail_p` option in gamesim.py):** mean survival per margin: 0.03 → 108 s, 0.06 → 131 s,
0.09 → 147 s, 0.12 → 147 s, 0.15 → 143 s, 0.20 → 138 s, 0.30 → 141 s. Without late
outliers, 0.12–0.15 matched or beat 0.03 (24/30 and 20/30 vs 21/30 games survived).

**Not verified on the phone yet:** the phone was not connected (`adb devices` empty), so
`run_bot.py --loop 5` could not start.

## 2026-11-01 19:42 — crashes/20261101-194259-game1 (3.8 s)

**Cause:** the bot attached to a game already in progress, with the car in lane 2. Its first
swipe (L at 0.14 s) took ~0.4 s to land, about 4× the normal delay (first touch of the game).
At 0.40 s the bot decided it had "NOT landed" (verify window ~0.27 s) and swiped L again.
Then both landed: lane 2 → 1 → 0, straight into a block in lane 0.
The loop then stopped ("couldn't find PLAY AGAIN") because the phone's notification
shade was pulled down over the game-over card, around the time a notification arrived.
Do Not Disturb was apparently off.

**Fix:** `Config.verify_idle_s = 0.55` (brain.py). A swipe that is the first of the game or
comes after a pause (>1.5 s) is only declared missed after 0.55 s, so a slow-but-real swipe
isn't doubled by a retry. Sim check (20 games, late-swipe tail on): mean 139 s, in line
with the earlier 0.09–0.12 margin runs (147 s over 40 games).

## 2026-11-01 20:08 — crashes/20261101-200831-game1 (1171 s, 1532 swipes, 1 missed)

Longest game so far (previous best ~390 s). Planner median swipe response 98 ms.

**Cause:** an incoming phone call covered the game. Not a planning error. The last log
frames show the car gone (`seen -1`) and stray shapes everywhere. The bot kept swiping
"last-chance" moves for ~0.3 s on the call screen, where a swipe could answer or decline
the call. Afterwards a Truecaller overlay sat over the game-over card, so PLAY AGAIN
couldn't be found and the loop stopped. Do Not Disturb read as off (`zen_mode 0`).

**Fix:** `Brain.screen_covered()` (brain.py). If the car hasn't been seen for 0.25 s and no
swipe in flight explains it, the bot sends no swipes (frame-driven or timed). The sim result
is identical to before (138.7 s mean, same seeds), so it doesn't fire in normal play.

## 2026-11-02 15:15 — crashes/20261102-151533-game1 (22 s) + game 2 (video lost)

**Cause:** BEST is now 25,964. The wider 5-digit BEST box plus the score box cover ~60 %
of the middle lane's sampling strip at rows ~58–95. Vision reported a block frozen there
in the middle lane the whole game (`[(58, 95)]` in every frame). `with_hidden_twins` copied
it into both side lanes too, so every plan fell to the "last-chance" tier. The bot swiped
back and forth erratically and drove into a block at 22 s. Game 2 ended with "no video from
the phone for 2 s", meaning the USB/video link dropped (phone disconnected), not a bot bug.

**Fix:** `Brain.watch_middle_box()` (brain.py), run every frame. If the same object sits at
the same rows (±4 px) in the middle strip near the top on 18 of the last 20 frames, it's
UI, not a block. Those rows become a see-through box gap like the side lanes'. It's removed
again if the object goes away. Sim with the boxes drawn wide: before the faster detection,
one of 6 games died at 2 s. After: 6/6 survive 60 s, and normal boxes are unaffected (6/6).

## 2026-11-02 ~15:16 — game 2 of that batch: "no video from the phone for 2 s"

**Cause (partly confirmed):** the phone ended on the game-over card (score 39, seen in a
screenshot afterwards), but the bot never detected GAME OVER. The detector itself works on
that card (48 % card colour vs a 30 % threshold, tested on the real screenshot). scrcpy only
sends a frame when the screen changes, so once the card settled no new frame arrived. The last
decoded frame was from before the card was fully drawn. After 2 s with no frame,
`DirectSource.next` raised and the run died. That exception path also skipped
`dump_blackbox`, so there is no crash log or gif. **Why the car crashed in that game is
unknown.**

**Fix (run_bot.py):** when no frame arrives for 2 s, `DirectSource.next` takes an
`adb exec-out screencap` screenshot instead. On a settled game-over card that screenshot is
the card, so GAME OVER is detected and PLAY AGAIN is tapped as usual. `play_one` also catches
any other exception, ends the game as `end=error` and still saves the crash log and gif.

## 2026-11-02 15:37–17:02 — batch results: TARGET REACHED (114,579)

- Game 1 (crashes/20261102-153720-game1): 1095 s, 1414 swipes, 0 missed.
- **Game 2 (crashes/20261102-170047-game2): 5006 s (83 min), 6768 swipes, 0 missed. Score
  114,579 (the leaderboard's new #1, read from the game-over card). Goal of 100,000 met.
  Loop stopped here.** Cause of its final crash not analysed.
- Games 3–5 (12–18 s, 0 swipes each): the bot never acted. Every logged frame has an empty
  debug dict, meaning `step()` returned in the countdown/overlay branch. A Truecaller SMS
  banner (17:00) was over the top of the screen when checked afterwards. Likely cause: the
  banner covered enough of the road for `overlay_fraction` > 0.15, so the bot "waited out
  the countdown" until the car crashed. **Not fixed** (stopped at the goal). Possible fix:
  treat a long-lasting "overlay" (> 4 s, the countdown is ~3 s) as a covered screen and
  warn, or block notifications from Truecaller during play.
- Minor: the middle-lane box event prints every time its median row flips 99↔100 (log
  noise only).

## 2026-11-02 17:29–17:37 — new phone: Motorola edge 50 fusion (1080×2400), bot never started

`learned.json` (OnePlus 12 timings) moved to `learned.oneplus12.json` so the new phone is
measured from scratch. Screen-off timeout (60 s) locked the phone mid-run once. Fixed by
the user turning on Stay awake.

**Cause:** the bot sat at "waiting for a clean road frame to calibrate on" forever, and two
games ended unsteered (scores 139 and 30). On this phone the scrcpy video comes through at
~0.52× the real brightness, uniformly (score box 227,209,168 → 114,107,84; border
133,61,18 → 65,30,5; display brightness was 0.43, so probably Motorola's software dimming at
low brightness). `orange_mask` never found the road borders and the car looked 8–32 px tall,
so `Geometry.problems()` rejected every frame. adb screenshots are not dimmed, which is why
calibration passed on them.

**Fix:** `DirectSource` (run_bot.py) measures the orange border (known red ≈ 135) on the first
60 frames, then every 30. It takes two agreeing estimates within 10 %, smooths the result and
ignores jumps >30 % (game-over dimming). If the video is >12 % too dark, every frame is
brightened through a 256-entry LUT. On the 5 captured Motorola frames: gain 1.93, and
calibration passes with car rows 557–629 (screenshot: 556–628). At gain < 1.12 (OnePlus
brightness) nothing is applied, so there's no extra per-frame cost there.

## 2026-11-02 17:39–17:41 — Motorola, first steered games

- **Game 1 (crashes/20261102-173944-game1, 57.7 s, 31 swipes, 0 missed):** two two-block
  rows in a row (lanes 1+2 blocked, then 0+1) at 665 px/s. Every route the planner found
  had ~27 ms slack (clearance 11 at dt 5.1 ms). The bot dipped R into lane 1 between blocks,
  and the R swipe landed ~170 ms after sending (plan 143 ms). The return L to lane 0 was then
  ~50 ms late and the block in lane 1 hit the car. Root issue: this phone's swipe response is
  slower and more variable than the OnePlus (median 128 ms, after-pause ~145 ms, up to ~185 ms,
  vs ~100 ms). The display was also locked at 60 Hz (`peak_refresh_rate 60`), video 50 fps vs
  106 on the OnePlus. **Not fixed in code yet.** Suggested raising the refresh rate to 120 Hz.
- **Game 2 (crashes/20261102-174010-game2, end=error):** at 10.7 s the screen changed to
  something that wasn't the road (blobs frozen, car gone). `screen_covered()` correctly stopped
  all swipes. Then the USB link dropped (the screenshot fallback got no image, and the phone
  reappeared later with a new adb transport id). Flaky cable/port. Not a bot bug.

## 2026-11-02 17:41–17:46 — Motorola batch: 1.7 / 112 / 97 / 38 / 18 s

- **Games 4 and 5 (crashes/20261102-174603-game4, -174624-game5): an incoming-call banner.**
  Its Decline/Answer buttons showed up as a "block" at rows 106–133 in all three lanes, static
  for the rest of the game (gif frame shows the call banner). Every plan looked doomed, so the
  bot ran the last-chance tier and swiped back and forth (70 swipes in 18 s). Do Not Disturb
  was off. **Fix:** `Brain.drop_static()` drops any blob that stays at the same rows (±2 px) for
  0.3 s while something else on screen moved in the last 0.15 s (blocks always scroll). The
  car's rows are exempt. **Second fix:** the "3-2-1 countdown" wait (`overlay_fraction` >
  0.15) now applies only before play has started. Mid-game a big overlay is a banner, and
  waiting it out let the car crash unsteered (also explains the 3 zero-swipe games
  crashes/20261102-1701*–1701* on the OnePlus with the Truecaller banner). Sim with a
  call-style banner from 10 s: before 11–12 s (6/6 died), after 60 s (6/6, small and large
  banner). No banner: unchanged 6/6.
- **Games 2 and 3 (106 s, 91 s):** forced escapes from an edge lane with 5–9 clearance units
  (~12–20 ms) at ~710–735 px/s. Same slow-phone timing problem as game 1 of the previous
  batch. Not fixed yet.
- **Game 1 (1.7 s):** started on a frame where calibration put the left box at rows 56–110
  (right 45–82) and the speed was still 183 px/s. Swiped once during the start and died. Not
  analysed further.

## 2026-11-02 17:51–17:59 — Motorola batch: 63 / 247 / 137 / 71 s (+ USB drop)

All four crashes are the same shape (crashes/20261102-175133-game1, -175542-game2,
-175802-game3, -175915-game4). At ~700–720 px/s the car is in an edge lane and rows block
two lanes each, alternating sides every ~0.44 s. Every plan had 3–13 clearance units
(~7–30 ms of slack), and the bot thrashed. Game 3 went 2→1→0, 0→1, back 1→0 (last-chance),
then 0→1→2 within 0.9 s. A plan that looked safe on one frame looked doomed on the next. The
last double R landed too late and the car slid into the lane-1 block. With this phone's
swipe response (median 135 ms, plan 146 ms) + 130 ms slide + 90 ms swipe gap, these patterns
are close to impossible. On the OnePlus (~100 ms) they were survivable.

The "ignoring N thing(s) that sit still" messages came after each crash (frozen road while
the crash animation plays). Not a cause.

Game 5: USB dropped again (2.9 s, no screenshot possible).

**Next:** cut the swipe delay. Try `--quick-swipes` (20 ms gesture; the bot checks 3/3
before using it) and a 120 Hz display. Code change not made yet.
