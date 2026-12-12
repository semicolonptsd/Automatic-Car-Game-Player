"""
Direct touch injection through scrcpy's own on-phone server - no Mac mouse involved.

The mouse route (Python -> macOS cursor -> scrcpy window -> phone) lost ~15% of swipes
to cursor/focus/event-ordering problems on the Mac. Here we start a *second* copy of the
scrcpy server on the phone (the one that ships with your Homebrew scrcpy), connect to its
control socket over adb, and send exact touch events ourselves.

Your normal scrcpy window keeps running for the picture; this one only carries touches
(its video stream is a tiny low-fps one that we read and throw away - the server needs
an active video stream to map touch coordinates).
"""
import atexit
import glob
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import threading
import time

REMOTE_JAR = "/data/local/tmp/lanebot-scrcpy-server.jar"

# scrcpy control message: INJECT_TOUCH_EVENT
TYPE_INJECT_TOUCH = 2
ACTION_DOWN, ACTION_UP, ACTION_MOVE = 0, 1, 2
POINTER_ID = 0x1D  # any non-negative id = a finger (-1/-2 are scrcpy's mouse/generic ids)


def pack_touch(action, x, y, w, h, pressure=1.0):
    """32-byte INJECT_TOUCH_EVENT (scrcpy >= 2.0 wire format)."""
    p = 0 if action == ACTION_UP else min(0xFFFF, int(pressure * 0xFFFF))
    return struct.pack(">BBqiiHHHII", TYPE_INJECT_TOUCH, action, POINTER_ID,
                       int(x), int(y), int(w), int(h), p, 0, 0)


def find_server():
    cands = [os.environ.get("SCRCPY_SERVER_PATH", "")]
    brew = shutil.which("brew")
    if brew:
        try:
            pre = subprocess.run([brew, "--prefix", "scrcpy"], capture_output=True,
                                 text=True, timeout=10).stdout.strip()
            if pre:
                cands.append(os.path.join(pre, "share", "scrcpy", "scrcpy-server"))
        except Exception:
            pass
    cands += ["/opt/homebrew/share/scrcpy/scrcpy-server",
              "/usr/local/share/scrcpy/scrcpy-server"]
    cands += glob.glob("/opt/homebrew/Cellar/scrcpy/*/share/scrcpy/scrcpy-server")
    cands += glob.glob("/usr/local/Cellar/scrcpy/*/share/scrcpy/scrcpy-server")
    for c in cands:
        if c and os.path.isfile(c):
            return c
    raise RuntimeError("couldn't find scrcpy-server (set SCRCPY_SERVER_PATH)")


def scrcpy_version():
    out = subprocess.run(["scrcpy", "--version"], capture_output=True, text=True).stdout
    m = re.search(r"scrcpy\s+v?(\d+\.\d+(?:\.\d+)?)", out)
    if not m:
        raise RuntimeError(f"couldn't read scrcpy version from: {out[:80]!r}")
    return m.group(1)


class ScrcpyTouch:
    """Same interface as MouseSwiper: .swipe('L'|'R'), .tap flag."""

    def __init__(self, side, y_frac=0.55, verbose=True, video=False, start=True):
        """video=True: also decode the phone's screen from this connection (needs PyAV,
        `pip3 install av`) - the bot then sees the game without going through the scrcpy
        window and a screen grab, which takes ~30-50 ms off every reaction."""
        self.side = side            # {"L": (x0, x1), "R": (x0, x1)} as width fractions
        self.fast = False           # ~20 ms gesture instead of ~50 ms (enabled once verified)
        self.y_frac = y_frac
        self.want_video = video
        self.decoder = None
        self.frame = None           # latest decoded RGB frame
        self.frame_t = 0.0          # when it was captured on the phone, on our clock
        self.frame_age = 0.0        # how much later than usual it was decoded (video hiccup)
        self._pts_off = None        # our clock - phone's clock (minimum seen = fastest delivery)
        self._pts_last = (-1, 0.0)
        self.frame_seq = 0
        self.frame_cv = threading.Condition()
        self.decode_errors = 0
        self.tap = False
        self.verbose = verbose
        self.proc = None
        self.port = None
        self.video = self.ctrl = None
        self.w = self.h = None
        self.lock = threading.Lock()
        if self.want_video:
            try:
                import av  # noqa: F401
            except ImportError:
                print("direct video needs PyAV:  pip3 install av   (using the scrcpy window instead)")
                self.want_video = False
        if start:
            self._start()
            atexit.register(self.close)

    # ---------------------------------------------------------------- setup
    def _start(self):
        try:
            self._start_server(low_latency=True)
        except RuntimeError as e:
            if not self.want_video:
                raise
            print(f"phone didn't accept the low-latency video settings ({e}) - retrying plain")
            self.close()
            self._start_server(low_latency=False)

    def _start_server(self, low_latency):
        server = find_server()
        ver = scrcpy_version()
        subprocess.run(["adb", "push", server, REMOTE_JAR], check=True,
                       capture_output=True, timeout=30)
        scid = f"{random.randint(1, 0x7FFFFFFF):08x}"
        args = (f"CLASSPATH={REMOTE_JAR} app_process / com.genymobile.scrcpy.Server {ver} "
                f"scid={scid} log_level=info audio=false control=true tunnel_forward=true "
                f"send_device_meta=false cleanup=false "
                + (("max_size=760 max_fps=120 video_bit_rate=8000000 "
                    # MediaCodec: realtime priority, no frame buffering in the encoder
                    + ("video_codec_options=priority:int=0,latency:int=0 " if low_latency else ""))
                   if self.want_video else "max_size=640 max_fps=15 video_bit_rate=800000 "))
        self.proc = subprocess.Popen(["adb", "shell", args], stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._server_log, daemon=True).start()

        self.port = random.randint(27300, 27999)
        subprocess.run(["adb", "forward", f"tcp:{self.port}", f"localabstract:scrcpy_{scid}"],
                       check=True, capture_output=True, timeout=10)
        self._connect("127.0.0.1", self.port)
        if self.verbose:
            print(f"direct touch ready: scrcpy {ver} server, touch space {self.w}x{self.h}")
        if self.want_video and self.new_format and self.next_frame(timeout=4.0) is not None:
            if self.verbose:
                print(f"direct video ready: {self.frame.shape[1]}x{self.frame.shape[0]} "
                      f"straight from the phone" + (" (low-latency encoder)" if low_latency else ""))
        elif self.want_video:
            if low_latency:
                raise RuntimeError("no video frames")
            print("direct video didn't start - using the scrcpy window instead")
            self.want_video = False

    def _connect(self, host, port, timeout=8.0):
        """Video socket first (gets the dummy byte), then control socket."""
        t_end = time.time() + timeout
        while True:
            try:
                s = socket.create_connection((host, port), timeout=1.0)
                s.settimeout(1.0)
                b = s.recv(1)                 # dummy byte = server really is listening
                if b:
                    self.video = s
                    break
                s.close()
            except OSError:
                pass
            if time.time() > t_end:
                raise RuntimeError("scrcpy server didn't come up (see server log above)")
            time.sleep(0.1)
        self.ctrl = socket.create_connection((host, port), timeout=2.0)
        self.ctrl.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # Stream start: codec id (u32). Then either
        #   old scrcpy (<4): width, height (u32 each), then 12-byte frame headers
        #   new scrcpy: 12-byte "session" header = flags(u32, top bit set), width, height
        # The phone ignores touches whose (w, h) doesn't match its current video size,
        # so we must know - and keep tracking - that size exactly.
        self.video.settimeout(10.0)
        codec = struct.unpack(">I", self._recv_exact(self.video, 4))[0]
        if codec in (0, 1):
            raise RuntimeError("phone refused to start the video stream")
        v = struct.unpack(">I", self._recv_exact(self.video, 4))[0]
        if v & 0x80000000:
            self.w, self.h = struct.unpack(">II", self._recv_exact(self.video, 8))
            self.new_format = True
        else:
            self.w = v
            self.h = struct.unpack(">I", self._recv_exact(self.video, 4))[0]
            self.new_format = False
        self.video.settimeout(None)
        threading.Thread(target=self._read_video, daemon=True).start()
        threading.Thread(target=self._drain, args=(self.ctrl,), daemon=True).start()

    @staticmethod
    def _recv_exact(s, n):
        buf = b""
        while len(buf) < n:
            chunk = s.recv(n - len(buf))
            if not chunk:
                raise RuntimeError("scrcpy server closed the connection")
            buf += chunk
        return buf

    def _read_video(self):
        """Follow size changes; with video=True also decode every frame (H.264)."""
        try:
            if not self.new_format:
                self._drain(self.video)
                return
            config = b""
            while True:
                hdr = self._recv_exact(self.video, 12)
                if hdr[0] & 0x80:                        # session packet: new size
                    _, w, h = struct.unpack(">III", hdr)
                    with self.lock:
                        self.w, self.h = w, h
                    continue
                pts_flags = struct.unpack(">Q", hdr[:8])[0]
                size = struct.unpack(">I", hdr[8:12])[0]
                if not self.want_video:
                    left = size
                    while left:
                        chunk = self.video.recv(min(65536, left))
                        if not chunk:
                            return
                        left -= len(chunk)
                    continue
                payload = self._recv_exact(self.video, size)
                if pts_flags & (1 << 62):                # codec config (SPS/PPS)
                    config = payload
                    continue
                self._decode(config + payload, pts_flags & ((1 << 61) - 1))
                config = b""
        except (OSError, RuntimeError):
            pass

    def _capture_time(self, pts_us, t_dec):
        """The phone stamps every frame with its capture time. Map that onto our clock using
        the fastest delivery seen so far (allowed to creep 50 ppm for clock drift). A frame
        that sat in a buffer during a USB/encoder hiccup then shows up as OLD instead of
        being mistaken for a fresh one - the planner allows for its age."""
        last_pts, last_t = self._pts_last
        if pts_us <= last_pts:                    # no usable timestamps: use decode time
            return t_dec
        self._pts_last = (pts_us, t_dec)
        sample = t_dec - pts_us / 1e6
        if self._pts_off is None:
            self._pts_off = sample
        else:
            self._pts_off = min(sample, self._pts_off + 5e-5 * max(0.0, t_dec - last_t))
        return min(t_dec, pts_us / 1e6 + self._pts_off)

    def _decode(self, data, pts_us=-1):
        import av
        if self.decoder is None:
            self.decoder = av.CodecContext.create("h264", "r")
            self.decoder.thread_type = "SLICE"   # frame threading would add frames of delay
            self.decoder.options = {"flags": "low_delay"}
        try:
            frames = self.decoder.decode(av.Packet(data))
        except Exception:
            self.decode_errors += 1
            return
        for fr in frames:
            img = fr.to_ndarray(format="rgb24")
            t_dec = time.perf_counter()
            t_cap = self._capture_time(pts_us, t_dec)
            with self.frame_cv:
                self.frame = img
                self.frame_t = t_cap
                self.frame_age = t_dec - t_cap
                self.frame_seq += 1
                self.frame_cv.notify_all()

    def next_frame(self, after=None, timeout=1.0):
        """Newest frame newer than sequence number `after` (default: the last one handed out).
        Returns (img, t_captured, seq) or None on timeout."""
        with self.frame_cv:
            want = self._handed if after is None else after
            if not self.frame_cv.wait_for(lambda: self.frame_seq > want, timeout=timeout):
                return None
            self._handed = self.frame_seq
            return self.frame, self.frame_t, self.frame_seq

    _handed = 0

    @staticmethod
    def _drain(s):
        try:
            while s.recv(65536):
                pass
        except OSError:
            pass

    def _server_log(self):
        for line in self.proc.stdout:
            line = line.rstrip()
            if line and ("ERROR" in line or "WARN" in line or "Exception" in line):
                print("[phone scrcpy]", line)

    # ---------------------------------------------------------------- touch
    def _send(self, action, xf, yf):
        with self.lock:
            msg = pack_touch(action, xf * (self.w - 1), yf * (self.h - 1), self.w, self.h)
            self.ctrl.sendall(msg)

    def tap_at(self, xf, yf):
        """Tap at a position given as fractions of the screen (e.g. a button)."""
        self._send(ACTION_DOWN, xf, yf)
        time.sleep(0.06)
        self._send(ACTION_UP, xf, yf)

    def poke(self, xf, yf):
        """Quick harmless tap (the game ignores taps): keeps the phone's touch path awake so
        the next real swipe isn't the slow "first touch after a pause"."""
        self._send(ACTION_DOWN, xf, yf)
        time.sleep(0.012)
        self._send(ACTION_UP, xf, yf)

    def swipe(self, d, steps=5, step_s=0.010):
        x0f, x1f = self.side[d]
        y = self.y_frac
        if self.fast and not self.tap:
            # quick ~20 ms gesture: down, two moves ~7 ms apart, up. Long enough to span
            # 2+ game frames (a 5 ms one fell between frames and was lost). Only used after
            # the bot has checked on this phone that the game takes it (Brain.probe_step).
            self._send(ACTION_DOWN, x0f, y)
            time.sleep(0.007)
            self._send(ACTION_MOVE, (x0f + x1f) / 2, y)
            time.sleep(0.007)
            self._send(ACTION_MOVE, x1f, y)
            time.sleep(0.006)
            self._send(ACTION_UP, x1f, y)
            return
        if self.tap:
            xm = (x0f + x1f) / 2
            self._send(ACTION_DOWN, xm, y)
            time.sleep(0.03)
            self._send(ACTION_UP, xm, y)
            return
        self._send(ACTION_DOWN, x0f, y)
        for i in range(1, steps + 1):
            time.sleep(step_s)
            self._send(ACTION_MOVE, x0f + (x1f - x0f) * i / steps, y)
        self._send(ACTION_UP, x1f, y)

    def close(self):
        self.decoder = None
        for s in (self.ctrl, self.video):
            try:
                s and s.close()
            except OSError:
                pass
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        if self.port:
            subprocess.run(["adb", "forward", "--remove", f"tcp:{self.port}"],
                           capture_output=True)
            self.port = None
