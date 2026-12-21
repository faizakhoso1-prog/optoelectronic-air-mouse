"""
Smooth Air Mouse - hand gesture PC control

pip install opencv-python mediapipe pyautogui numpy

GESTURES
  Move cursor ........ just move your hand (tracked point = index knuckle)
  Left click / drag .. pinch THUMB + INDEX  (hold the pinch to drag)
  Right click ........ pinch THUMB + MIDDLE
  Scroll ............. peace sign (index+middle up, ring+pinky down), move hand up/down
  Clutch / pause ..... closed fist (cursor freezes so you can reposition your hand)
  Hand out of view ... your real mouse works normally again
  Quit ............... 'q' or ESC in the preview window (or Ctrl+C)
"""
import math
import os
import sys
import threading
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ----------------------------------------------------------------------------
# CONFIG - tune these
# ----------------------------------------------------------------------------
CAM_INDEX = 0
CAM_W, CAM_H, CAM_FPS = 640, 480, 60

# Active region of the camera image that maps to the WHOLE screen (fractions).
# Smaller box = less hand travel needed.
REGION_X = (0.10, 0.90)
REGION_Y = (0.10, 0.90)

# One Euro filter (the standard filter for pointer smoothing)
#   MIN_CUTOFF: lower = smoother when moving slowly / holding still (less jitter)
#   BETA:       higher = less lag when moving fast
MIN_CUTOFF = 1.2
BETA = 0.025

# Cursor glide time constant in seconds (runs at ~200 Hz, independent of camera FPS)
# lower = snappier, higher = floatier
CURSOR_TAU = 0.025

# Pinch thresholds, relative to hand size (so it works at any distance from camera)
PINCH_ON = 0.28    # closer than this -> pinch
PINCH_OFF = 0.45   # farther than this -> release (hysteresis prevents flicker)

SCROLL_GAIN = 3000  # bigger = faster scrolling (Windows uses 120 units per notch)
SHOW_PREVIEW = True

# ----------------------------------------------------------------------------
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.0
pyautogui.MINIMUM_DURATION = 0.0

IS_WIN = sys.platform == "win32"
if IS_WIN:
    import ctypes
    ctypes.windll.winmm.timeBeginPeriod(1)  # 1 ms sleep resolution (default is ~15 ms!)
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

    def move_cursor(x, y):
        ctypes.windll.user32.SetCursorPos(int(x), int(y))
else:
    def move_cursor(x, y):
        pyautogui.moveTo(int(x), int(y), _pause=False)

screen_w, screen_h = pyautogui.size()


# ----------------------------------------------------------------------------
# One Euro Filter
# ----------------------------------------------------------------------------
class OneEuro:
    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = 0.0

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x, 0.0, t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


# ----------------------------------------------------------------------------
# Threaded camera reader (always gives the newest frame, no buffer lag)
# ----------------------------------------------------------------------------
class Camera:
    def __init__(self, index, w, h, fps):
        backend = cv2.CAP_DSHOW if IS_WIN else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.count, self.running = None, 0, True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                self.frame = f
                self.count += 1

    def release(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()


# ----------------------------------------------------------------------------
# High-rate cursor thread: glides the real cursor toward the filtered target
# ----------------------------------------------------------------------------
class CursorMover:
    def __init__(self):
        self.target = pyautogui.position()
        self.active = False
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        cx, cy = pyautogui.position()
        last_t = time.perf_counter()
        last_i = (-1, -1)
        while self.running:
            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            if not self.active:
                cx, cy = pyautogui.position()   # let the physical mouse work
            else:
                tx, ty = self.target
                a = 1.0 - math.exp(-dt / CURSOR_TAU)
                cx += (tx - cx) * a
                cy += (ty - cy) * a
                i = (int(round(cx)), int(round(cy)))
                if i != last_i:
                    move_cursor(*i)
                    last_i = i
            time.sleep(0.004)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task", model_path)

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,      # tracks between frames = steadier landmarks
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
)
detector = vision.HandLandmarker.create_from_options(options)


def main():
    cam = Camera(CAM_INDEX, CAM_W, CAM_H, CAM_FPS)
    mover = CursorMover()
    fx = OneEuro(MIN_CUTOFF, BETA)
    fy = OneEuro(MIN_CUTOFF, BETA)

    pressed = False        # left button held
    right_armed = True
    last_scroll_y = None
    last_count = 0
    last_ts = 0
    status = "Searching hand..."

    print("Air Mouse running. Press 'q' / ESC in the window or Ctrl+C to quit.")
    try:
        while True:
            if cam.count == last_count or cam.frame is None:
                time.sleep(0.001)
                continue
            last_count = cam.count
            img = cv2.flip(cam.frame, 1)
            h, w, _ = img.shape

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ts = int(time.perf_counter() * 1000)
            ts = max(ts, last_ts + 1)
            last_ts = ts
            res = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            if res.hand_landmarks:
                lm = res.hand_landmarks[0]
                P = lambda i: np.array([lm[i].x * w, lm[i].y * h])
                dist = lambda a, b: float(np.linalg.norm(P(a) - P(b)))

                size = dist(0, 9)                      # wrist -> middle knuckle
                if size < 1:
                    continue
                l_ratio = dist(4, 8) / size            # thumb-index
                r_ratio = dist(4, 12) / size           # thumb-middle

                def reach(tip, mcp):                   # how straight a finger is
                    return dist(tip, 0) / max(dist(mcp, 0), 1e-6)
                idx_up, mid_up = reach(8, 5) > 1.6, reach(12, 9) > 1.6
                rng_dn, pky_dn = reach(16, 13) < 1.3, reach(20, 17) < 1.3
                idx_dn, mid_dn = reach(8, 5) < 1.3, reach(12, 9) < 1.3

                scroll_mode = (idx_up and mid_up and rng_dn and pky_dn
                               and l_ratio > 0.5 and r_ratio > 0.5)
                fist = (idx_dn and mid_dn and rng_dn and pky_dn
                        and not pressed and l_ratio > 0.4 and r_ratio > 0.4)

                # anchor = index knuckle: barely moves while you pinch => no click drift
                ax, ay = lm[5].x, lm[5].y
                now = time.perf_counter()

                if fist:
                    status = "PAUSED (fist)"
                    mover.active = True                # hold cursor in place
                    fx.reset(); fy.reset()
                    last_scroll_y = None
                elif scroll_mode:
                    status = "SCROLL"
                    if last_scroll_y is not None:
                        amt = int(-(ay - last_scroll_y) * SCROLL_GAIN)
                        if amt:
                            pyautogui.scroll(amt)
                    last_scroll_y = ay
                else:
                    last_scroll_y = None
                    raw_x = float(np.interp(ax, REGION_X, (0, screen_w - 1)))
                    raw_y = float(np.interp(ay, REGION_Y, (0, screen_h - 1)))
                    mover.target = (fx(raw_x, now), fy(raw_y, now))
                    mover.active = True
                    status = "DRAGGING" if pressed else "Cursor active"

                # ---- clicks (hysteresis => stable, supports drag) ----
                if not scroll_mode and not fist:
                    if not pressed and l_ratio < PINCH_ON and l_ratio < r_ratio:
                        pyautogui.mouseDown(button="left")
                        pressed = True
                    elif pressed and l_ratio > PINCH_OFF:
                        pyautogui.mouseUp(button="left")
                        pressed = False

                    if right_armed and r_ratio < PINCH_ON and r_ratio < l_ratio and not pressed:
                        pyautogui.click(button="right")
                        right_armed = False
                        status = "RIGHT CLICK"
                    elif r_ratio > PINCH_OFF:
                        right_armed = True

                if SHOW_PREVIEW:
                    for i in (0, 4, 5, 8, 12):
                        cv2.circle(img, (int(lm[i].x * w), int(lm[i].y * h)), 5, (0, 255, 0), -1)
            else:
                # hand lost: release everything, give the physical mouse back
                if pressed:
                    pyautogui.mouseUp(button="left")
                    pressed = False
                mover.active = False
                fx.reset(); fy.reset()
                last_scroll_y = None
                right_armed = True
                status = "Searching hand..."

            if SHOW_PREVIEW:
                x0, x1 = int(REGION_X[0] * w), int(REGION_X[1] * w)
                y0, y1 = int(REGION_Y[0] * h), int(REGION_Y[1] * h)
                cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 0), 2)
                cv2.putText(img, status, (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2)
                cv2.imshow("Air Mouse", img)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if pressed:
            pyautogui.mouseUp(button="left")
        mover.running = False
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()