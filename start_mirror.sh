#!/bin/bash
# Mirror + control the phone over USB with low latency.
# Small window = faster capture; borderless = no title bar to crop.
# let the very first click on the window through to the phone (macOS normally eats it)
export SDL_MOUSE_FOCUS_CLICKTHROUGH=1
scrcpy \
  --max-size 1024 \
  --max-fps 90 \
  --video-bit-rate 8M \
  --no-audio \
  --stay-awake \
  --always-on-top \
  --window-borderless \
  --window-x 40 --window-y 60 \
  "$@"
