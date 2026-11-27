import cv2
import mediapipe as mp
import numpy as np
import math
import time
import ctypes
import os
import threading
from collections import deque
from datetime import datetime
from PIL import ImageGrab

# ============================================================
# CONFIG  (everything you may want to tune lives here)
# ============================================================

# ---- Camera ----
CAM_W, CAM_H, CAM_FPS = 640, 480, 60
INFER_SCALE = 1.0               # lower to 0.6 / 0.5 if your CPU struggles

# ---- Cursor ----
ACTIVE_X = (0.13, 0.87)         # part of the camera frame mapped to the full screen
ACTIVE_Y = (0.135, 0.865)
EURO_MIN_CUTOFF = 1.2           # lower = steadier when slow, higher = snappier
EURO_BETA = 0.012               # higher = less lag when moving fast
GLIDE_TIME = 0.10               # seconds the cursor eases back to the finger after a click

# ---- Click (thumb + index pinch, relative to hand size) ----
PINCH_ON = 0.30                 # pinch counts as closed below this
PINCH_OFF = 0.42                # must open above this before the next click
PINCH_AIM_ZONE = 0.44           # cursor locks while fingers close in (keep > PINCH_OFF)
PINCH_CONFIRM_FRAMES = 2        # frames the pinch must hold -> filters noise
CLICK_LOOKBACK = 0.14           # click lands where the cursor was this many seconds ago
ALLOW_DOUBLE_CLICK = False      # False = two pinches can never become a double-click,
                                #         so no accidental word / line text selection

# ---- Scroll (relative to hand size) ----
SCROLL_DEADZONE = 0.15
SCROLL_FULL = 0.80
SCROLL_MIN_NOTCHES = 1.0        # notches per second just outside the deadzone
SCROLL_MAX_NOTCHES = 22.0       # notches per second at full deflection

# ---- Screenshot ----
HOLD_TO_ARM = 0.6
CAPTURE_DELAY = 2.0

# ============================================================
# WINDOWS NATIVE INPUT
# ============================================================
kernel32 = ctypes.windll.kernel32
user32 = ctypes.windll.user32
user32.SetProcessDPIAware()     # so screen size and cursor coordinates match

SetCursorPos = user32.SetCursorPos
mouse_event = user32.mouse_event

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_WHEEL = 0x0800
WHEEL_DELTA = 120
HIGH_PRIORITY_CLASS = 0x00000080

kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), HIGH_PRIORITY_CLASS)

screen_w = user32.GetSystemMetrics(0)
screen_h = user32.GetSystemMetrics(1)

# Windows treats two clicks closer than this as a double-click (-> text selection)
DOUBLE_CLICK_SECONDS = user32.GetDoubleClickTime() / 1000.0
CLICK_COOLDOWN = 0.25 if ALLOW_DOUBLE_CLICK else DOUBLE_CLICK_SECONDS + 0.05

WINDOW_TITLE = "AI Gesture Controller"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCREENSHOT_DIR = os.path.join(PROJECT_ROOT, "screenshots")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# Poses
MOUSE, SCROLL, SCREENSHOT, IDLE = "MOUSE", "SCROLL", "SCREENSHOT", "IDLE"


# ============================================================
# ONE EURO FILTER  (steady when slow, responsive when fast)
# ============================================================
class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        a = self._alpha(self.min_cutoff + self.beta * abs(dx_hat), dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


# ============================================================
# CAMERA THREAD  (always keeps only the newest frame)
# ============================================================
class ThreadedCamera:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.frame = None
        self.frame_id = 0
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame
                    self.frame_id += 1

    def read(self):
        with self.lock:
            return self.frame_id, self.frame

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


# ============================================================
# CONTROLLER
# ============================================================
class HandGestureController:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.draw_landmarks = True
        self.fps = 0.0
        self.last_frame_time = time.perf_counter()

        # Pose
        self.pose_history = deque(maxlen=3)
        self.last_pose = IDLE

        # Cursor
        self.fx = OneEuro(EURO_MIN_CUTOFF, EURO_BETA)
        self.fy = OneEuro(EURO_MIN_CUTOFF, EURO_BETA)
        self.last_pos = (-1, -1)
        self.history = deque(maxlen=40)         # (time, x, y) for click look-back
        self.offset = (0.0, 0.0)                # glide back to the finger after a click

        # Click
        self.pinching = False
        self.pinch_frames = 0
        self.pinch_ratio = 1.0
        self.clicked_this_pinch = False
        self.pinch_label = ""
        self.last_click_time = 0.0
        self.freeze_pos = None

        # Scroll
        self.scroll_anchor_y = None
        self.scroll_y = 0.0
        self.scroll_acc = 0.0

        # Screenshot
        self.gesture_hold_start = None
        self.capture_target_time = None
        self.banner_until = 0.0
        self.saved_filename = ""

    # ---------- small helpers ----------
    @staticmethod
    def get_dist(p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    @staticmethod
    def native_scroll(delta):
        mouse_event(MOUSEEVENTF_WHEEL, 0, 0, int(delta), 0)

    def _click_at(self, pos):
        SetCursorPos(*pos)
        self.last_pos = pos
        mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def _move(self, x, y, now):
        xi = min(max(int(round(x)), 0), screen_w - 1)
        yi = min(max(int(round(y)), 0), screen_h - 1)
        if (xi, yi) != self.last_pos:
            SetCursorPos(xi, yi)
            self.last_pos = (xi, yi)
        self.history.append((now, xi, yi))

    def _position_at(self, t, fallback):
        for ht, hx, hy in reversed(self.history):
            if ht <= t:
                return hx, hy
        if self.history:
            return self.history[0][1], self.history[0][2]
        return fallback

    def reset_mouse(self):
        self.pinching = False
        self.pinch_frames = 0
        self.clicked_this_pinch = False
        self.freeze_pos = None
        self.offset = (0.0, 0.0)
        self.history.clear()
        self.fx.reset()
        self.fy.reset()

    def reset_scroll(self):
        self.scroll_anchor_y = None
        self.scroll_acc = 0.0

    # ---------- pose ----------
    def _update_pinch(self, can_start):
        """Pinch state with hysteresis and frame confirmation."""
        if self.pinching:
            if self.pinch_ratio > PINCH_OFF:
                self.pinching = False
                self.pinch_frames = 0
                self.clicked_this_pinch = False
        elif self.pinch_ratio < PINCH_ON and can_start:
            self.pinch_frames += 1
            if self.pinch_frames >= PINCH_CONFIRM_FRAMES:
                self.pinching = True
        else:
            self.pinch_frames = 0

    def classify_pose(self, lm):
        wrist = lm[0]
        # larger of palm length / palm width -> stable when the hand tilts
        palm = max(self.get_dist(wrist, lm[9]), self.get_dist(lm[5], lm[17]), 1.0)

        def up(tip, pip):
            return self.get_dist(lm[tip], wrist) > self.get_dist(lm[pip], wrist)

        index_up, middle_up, ring_up, pinky_up = up(8, 6), up(12, 10), up(16, 14), up(20, 18)
        others_down = not (middle_up or ring_up or pinky_up)

        # A pinch can only START from a pointing hand, so a closed fist never clicks
        self.pinch_ratio = self.get_dist(lm[4], lm[8]) / palm
        self._update_pinch(can_start=index_up and others_down)

        # Once in mouse mode, tolerate the index dipping while the fingers close in
        index_ok = (index_up or self.pinching or
                    (self.last_pose == MOUSE and self.pinch_ratio < PINCH_AIM_ZONE))

        if index_up and pinky_up and not middle_up and not ring_up and not self.pinching:
            raw = SCREENSHOT
        elif index_up and middle_up and not ring_up and not pinky_up and not self.pinching:
            raw = SCROLL
        elif index_ok and others_down:
            raw = MOUSE
        else:
            raw = IDLE

        self.pose_history.append(raw)
        pose = max(set(self.pose_history), key=self.pose_history.count)
        self.last_pose = pose
        return pose, palm

    # ---------- mouse / click ----------
    def handle_mouse(self, lm, now, dt, frame):
        h, w = frame.shape[:2]
        x0, x1 = ACTIVE_X[0] * w, ACTIVE_X[1] * w
        y0, y1 = ACTIVE_Y[0] * h, ACTIVE_Y[1] * h
        cv2.rectangle(frame, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 0), 1)

        # map to screen (np.interp clamps, so every edge and corner is reachable)
        sx = self.fx(np.interp(lm[8][0], (x0, x1), (0, screen_w - 1)), now)
        sy = self.fy(np.interp(lm[8][1], (y0, y1), (0, screen_h - 1)), now)

        tip = (int(lm[8][0]), int(lm[8][1]))
        thumb = (int(lm[4][0]), int(lm[4][1]))
        cv2.line(frame, thumb, tip, (0, 255, 0) if self.pinching else (180, 180, 180), 2)

        # 1. Pinch closed: exactly one click per pinch, cursor stays frozen
        if self.pinching:
            if self.freeze_pos is None:
                self.freeze_pos = self._position_at(now - CLICK_LOOKBACK, (int(sx), int(sy)))

            if not self.clicked_this_pinch:
                self.clicked_this_pinch = True       # one decision per pinch, never delayed
                if now - self.last_click_time >= CLICK_COOLDOWN:
                    self._click_at(self.freeze_pos)
                    self.last_click_time = now
                    self.pinch_label = "Clicked"
                else:
                    self.pinch_label = "Too fast"    # swallowed: would have been a double-click

            colour = (0, 255, 0) if self.pinch_label == "Clicked" else (0, 140, 255)
            cv2.circle(frame, tip, 13, colour, cv2.FILLED)
            return f"{self.pinch_label} ({self.pinch_ratio:.2f})"

        # 2. Fingers closing in: lock the aim so the cursor can't drift off target
        if self.pinch_ratio < PINCH_AIM_ZONE:
            if self.freeze_pos is None:
                self.freeze_pos = self._position_at(now - CLICK_LOOKBACK, (int(sx), int(sy)))
            cv2.circle(frame, tip, 10, (0, 215, 255), 2)
            return f"Aim locked ({self.pinch_ratio:.2f})"

        # 3. Normal movement (ease back to the finger if we were frozen)
        if self.freeze_pos is not None:
            self.offset = (self.freeze_pos[0] - sx, self.freeze_pos[1] - sy)
            self.freeze_pos = None
        k = math.exp(-dt / GLIDE_TIME)
        self.offset = (self.offset[0] * k, self.offset[1] * k)
        self._move(sx + self.offset[0], sy + self.offset[1], now)

        cv2.circle(frame, tip, 8, (255, 255, 0), cv2.FILLED)
        return f"Mouse ({self.pinch_ratio:.2f})"

    # ---------- scroll ----------
    def handle_scroll(self, lm, palm, dt, frame):
        cam_w = frame.shape[1]
        y = (lm[8][1] + lm[12][1]) / 2.0

        if self.scroll_anchor_y is None:
            self.scroll_anchor_y = y
            self.scroll_y = y
            self.scroll_acc = 0.0

        self.scroll_y += 0.5 * (y - self.scroll_y)
        offset = (self.scroll_y - self.scroll_anchor_y) / palm    # < 0 = hand moved up
        mag = abs(offset)

        cv2.line(frame, (cam_w // 2 - 80, int(self.scroll_anchor_y)),
                 (cam_w // 2 + 80, int(self.scroll_anchor_y)), (0, 255, 255), 2)
        cv2.circle(frame, (cam_w // 2, int(self.scroll_y)), 8, (0, 165, 255), cv2.FILLED)

        if mag <= SCROLL_DEADZONE:
            self.scroll_acc = 0.0
            return "Scroll: neutral"

        t = min(1.0, (mag - SCROLL_DEADZONE) / (SCROLL_FULL - SCROLL_DEADZONE))
        notches_per_sec = SCROLL_MIN_NOTCHES + (t ** 1.6) * (SCROLL_MAX_NOTCHES - SCROLL_MIN_NOTCHES)
        direction = 1 if offset < 0 else -1

        # accumulate fractional notches -> smooth and frame-rate independent
        self.scroll_acc += direction * notches_per_sec * dt
        delta = int(self.scroll_acc * WHEEL_DELTA)
        if delta != 0:
            self.native_scroll(delta)
            self.scroll_acc -= delta / WHEEL_DELTA

        return f"Scroll {'UP' if direction > 0 else 'DOWN'} ({notches_per_sec:.0f}/s)"

    # ---------- screenshot ----------
    def _save_screenshot_worker(self, filepath, filename):
        ImageGrab.grab(all_screens=True).save(filepath, "PNG")
        self.saved_filename = filename
        self.banner_until = time.perf_counter() + 2.0
        print(f"[SAVED] Screenshot stored at: {filepath}")

    def _trigger_screenshot(self):
        filename = f"GestureShot_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.png"
        filepath = os.path.join(SCREENSHOT_DIR, filename)
        threading.Thread(target=self._save_screenshot_worker,
                         args=(filepath, filename), daemon=True).start()

    def _arm_screenshot(self, lm, now, frame):
        if self.gesture_hold_start is None:
            self.gesture_hold_start = now

        elapsed = now - self.gesture_hold_start
        progress = min(1.0, elapsed / HOLD_TO_ARM)

        tx, ty = int(lm[8][0]), int(lm[8][1])
        cv2.rectangle(frame, (tx - 80, ty - 40),
                      (tx - 80 + int(160 * progress), ty - 25), (0, 255, 0), cv2.FILLED)
        cv2.rectangle(frame, (tx - 80, ty - 40), (tx + 80, ty - 25), (255, 255, 255), 2)

        if elapsed >= HOLD_TO_ARM:
            self.capture_target_time = now + CAPTURE_DELAY
            self.gesture_hold_start = None
        return f"Arming screenshot ({int(progress * 100)}%)"

    # ---------- drawing ----------
    def _draw_banner(self, frame, now):
        if now >= self.banner_until:
            return
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        cv2.rectangle(frame, (cx - 230, cy - 40), (cx + 230, cy + 40), (0, 0, 0), cv2.FILLED)
        cv2.rectangle(frame, (cx - 230, cy - 40), (cx + 230, cy + 40), (0, 255, 0), 2)
        cv2.putText(frame, "SCREENSHOT SAVED!", (cx - 165, cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
        cv2.putText(frame, self.saved_filename, (cx - 205, cy + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)

    def _draw_hud(self, frame, mode):
        w = frame.shape[1]
        cv2.rectangle(frame, (0, 0), (w, 34), (25, 25, 25), cv2.FILLED)
        cv2.putText(frame, mode, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(frame, f"{self.fps:.0f} FPS", (w - 100, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # ---------- main frame ----------
    def process_frame(self, frame):
        frame = cv2.flip(frame, 1)
        cam_h, cam_w = frame.shape[:2]
        now = time.perf_counter()
        dt = min(now - self.last_frame_time, 0.1)
        self.last_frame_time = now

        small = frame if INFER_SCALE == 1.0 else cv2.resize(
            frame, None, fx=INFER_SCALE, fy=INFER_SCALE, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)

        mode = "Idle"

        if self.capture_target_time is not None and now >= self.capture_target_time:
            self._trigger_screenshot()
            self.capture_target_time = None

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            if self.draw_landmarks:
                self.mp_draw.draw_landmarks(frame, hand, self.mp_hands.HAND_CONNECTIONS)

            lm = [(p.x * cam_w, p.y * cam_h) for p in hand.landmark]
            pose, palm = self.classify_pose(lm)

            if pose != MOUSE:
                self.reset_mouse()
            if pose != SCROLL:
                self.reset_scroll()

            if pose == SCREENSHOT:
                if self.capture_target_time is None:
                    mode = self._arm_screenshot(lm, now, frame)
            else:
                self.gesture_hold_start = None

            if pose == SCROLL:
                mode = self.handle_scroll(lm, palm, dt, frame)
            elif pose == MOUSE:
                mode = self.handle_mouse(lm, now, dt, frame)
        else:
            self.pose_history.clear()
            self.last_pose = IDLE
            self.reset_mouse()
            self.reset_scroll()
            self.gesture_hold_start = None

        self._draw_banner(frame, now)
        self._draw_hud(frame, mode)
        return frame


def main():
    print(f"[INFO] Screenshots will be saved to: {SCREENSHOT_DIR}")
    print("[INFO] q = quit | d = toggle landmark drawing")
    cam = ThreadedCamera(0)
    controller = HandGestureController()

    last_id = -1
    frames, t0 = 0, time.perf_counter()

    try:
        while True:
            fid, frame = cam.read()
            if frame is None or fid == last_id:      # no new frame yet
                time.sleep(0.001)
                continue
            last_id = fid

            out = controller.process_frame(frame)

            frames += 1
            elapsed = time.perf_counter() - t0
            if elapsed >= 1.0:
                controller.fps = frames / elapsed
                frames, t0 = 0, time.perf_counter()

            cv2.imshow(WINDOW_TITLE, out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                controller.draw_landmarks = not controller.draw_landmarks
    finally:
        controller.reset_mouse()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()