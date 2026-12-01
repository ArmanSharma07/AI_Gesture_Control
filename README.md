# AI Gesture Control

A real-time, touchless Windows desktop controller powered by **OpenCV**, **MediaPipe Hands**, and **Windows native input APIs**. Using a standard webcam, the application tracks 21 hand landmarks in real time to move the mouse cursor, perform anti-drift left clicks, scroll smoothly, and capture full-screen screenshots with hand gestures.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Implementation Steps](#implementation-steps)
- [Gestures & Controls](#gestures--controls)
- [How to Run](#how-to-run)
- [Screenshots](#screenshots)
- [Key Concepts & Learning Outcomes](#key-concepts--learning-outcomes)

---

## Project Overview

Controlling a desktop cursor with a webcam typically suffers from jitter, accidental clicks, and cursor drift during a pinch gesture. **AI Gesture Control** (`src/master_controller.py`) solves these issues using:

- **One Euro adaptive filtering** to keep the cursor steady during slow precision pointing while staying responsive during fast hand movement.
- **Aim locking + look-back clicking** to freeze the cursor before the fingers close and land clicks at the pre-pinch target position.
- **Palm-normalized geometry** so gesture thresholds remain consistent regardless of how close or far your hand is from the camera.
- **Threaded frame capture & background screenshot I/O** to maintain smooth real-time performance.

---

## Project Structure

```text
AI_Gesture_Control/
├── src/
│   ├── webcam_test.py         # Step 1: Basic OpenCV webcam feed verification
│   ├── hand_tracking.py       # Step 2: MediaPipe 21-point hand landmark visualization
│   ├── finger_counter.py      # Step 3: Multi-hand finger extension & counting logic
│   └── master_controller.py   # Step 4: Full desktop mouse, scroll & screenshot controller
├── screenshots/               # Saved full-screen captures (GestureShot_YYYY-MM-DD_HH-MM-SS.png)
└── .gitignore
```

---

## Implementation Steps

The project was built incrementally across four stages, visible in `src/`:

### 1. Webcam Feed Setup (`src/webcam_test.py`)
- Opened the default camera (`cv2.VideoCapture(0)`), verified frame capture, and flipped frames horizontally (`cv2.flip(frame, 1)`) for natural mirror interaction.

### 2. Hand Landmark Detection (`src/hand_tracking.py`)
- Integrated `mediapipe.solutions.hands` (`mp.solutions.hands.Hands`) to detect hands in BGR-to-RGB converted frames and render all 21 hand landmarks and connections.

### 3. Finger State Classification (`src/finger_counter.py`)
- Implemented Euclidean distance (`math.hypot`) comparisons between fingertip-to-wrist and knuckle (PIP)-to-wrist landmarks for the four fingers, and thumb-tip vs. thumb-joint distance to the pinky MCP (`landmark 17`) for thumb extension.

### 4. Production Gesture Controller (`src/master_controller.py`)
- **Threaded Camera (`ThreadedCamera`)**: Captures `640x480` MJPG frames at up to `60 FPS` via Windows DirectShow (`cv2.CAP_DSHOW`) in a daemon thread with `CAP_PROP_BUFFERSIZE = 1` so inference always runs on the latest frame.
- **Scale-Invariant Pose Classification (`classify_pose`)**: Normalizes distances by palm size (`max(dist(wrist, lm[9]), dist(lm[5], lm[17]), 1.0)`) and smooths pose transitions with a 3-frame majority vote across `MOUSE`, `SCROLL`, `SCREENSHOT`, and `IDLE`.
- **Precision Cursor & Pinch Click (`OneEuro`, `handle_mouse`)**:
  - Maps an active camera zone (`ACTIVE_X = (0.13, 0.87)`, `ACTIVE_Y = (0.135, 0.865)`) to full DPI-aware Windows screen coordinates.
  - Smooths motion using a `OneEuro` filter (`EURO_MIN_CUTOFF = 1.2`, `EURO_BETA = 0.012`).
  - Locks aim inside `PINCH_AIM_ZONE = 0.44`, requires `PINCH_CONFIRM_FRAMES = 2` below `PINCH_ON = 0.30` (with hysteresis release above `PINCH_OFF = 0.42`), looks back `CLICK_LOOKBACK = 0.14s` so the click lands where the user aimed before pinching, suppresses accidental double-clicks (`ALLOW_DOUBLE_CLICK = False`), and glides smoothly back (`GLIDE_TIME = 0.10s`) after release.
- **Proportional Scrolling (`handle_scroll`)**: Sets a vertical anchor on pose entry, applies a neutral deadzone (`SCROLL_DEADZONE = 0.15`), scales speed nonlinearly from `1.0` to `22.0` notches/sec up to `SCROLL_FULL = 0.80`, and accumulates fractional `WHEEL_DELTA` (`120`) steps.
- **Asynchronous Screenshot Capture (`_arm_screenshot`, `_trigger_screenshot`)**: Arms when holding the screenshot pose for `HOLD_TO_ARM = 0.6s`, waits `CAPTURE_DELAY = 2.0s`, captures all monitors via `PIL.ImageGrab.grab(all_screens=True)` in a background thread, and displays an on-screen `"SCREENSHOT SAVED!"` HUD banner.

---

## Gestures & Controls

| Pose / Action | Hand Gesture | Behavior |
| :--- | :--- | :--- |
| **Move Cursor (`MOUSE`)** | Index finger up (middle, ring, pinky down) | Moves the Windows cursor mapped from the active frame box |
| **Left Click** | Pinch **thumb + index finger** while in Mouse mode | Performs one left-click at the locked pre-pinch cursor position |
| **Scroll (`SCROLL`)** | Index + middle fingers up (ring, pinky down) | Move hand up/down from the yellow anchor line to scroll proportionally |
| **Screenshot (`SCREENSHOT`)** | Index + pinky fingers up (middle, ring down) | Hold ~0.6s to arm; captures all screens after a 2s delay into `screenshots/` |
| **Idle (`IDLE`)** | Any other pose (e.g., open palm or closed fist) | Resets mouse/scroll state without moving the cursor |

### Keyboard Shortcuts
With the **`AI Gesture Controller`** window focused:
- **`q`** — Quit the application
- **`d`** — Toggle drawing MediaPipe hand landmarks on/off

---

## How to Run

### Prerequisites
- **OS:** Windows (required for `cv2.CAP_DSHOW`, `ctypes.windll.user32`, and `kernel32` native input)
- **Hardware:** Working webcam
- **Python:** Python 3.11 (tested with Python `3.11.9`)

### Setup (Fresh Clone)

```powershell
git clone https://github.com/ArmanSharma07/AI_Gesture_Control.git
cd AI_Gesture_Control

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install opencv-python mediapipe==0.10.9 numpy pillow
```

### Run the Main Application

If you already have the local `venv` set up:

```powershell
.\venv\Scripts\python.exe src\master_controller.py
```

*(Or activate the virtual environment first with `.\venv\Scripts\Activate.ps1` and run `python src\master_controller.py`.)*

### Run Individual Demo / Test Scripts

```powershell
.\venv\Scripts\python.exe src\webcam_test.py      # Test webcam feed
.\venv\Scripts\python.exe src\hand_tracking.py    # Test hand landmark overlay
.\venv\Scripts\python.exe src\finger_counter.py   # Test multi-hand finger counter
```

---

## Screenshots

Live HUD window showing active mode, FPS counter, and terminal output after saving a gesture-triggered screenshot:

![AI Gesture Controller HUD and VS Code Terminal](screenshots/GestureShot_2026-11-26_17-35-23.png)

Gesture Controller running alongside the Windows desktop:

![AI Gesture Controller running on Windows Desktop](screenshots/GestureShot_2026-11-26_17-38-16.png)

Screenshot capture confirmation logged in the terminal (`[SAVED] Screenshot stored at: ...`):

![AI Gesture Controller Terminal Capture Log](screenshots/GestureShot_2026-11-26_16-46-04.png)

---

## Key Concepts & Learning Outcomes

1. **Computer Vision & Pose Estimation**
   - Learned how to capture, mirror, and convert webcam frames (`BGR` → `RGB`) with OpenCV and run real-time 21-landmark hand inference using MediaPipe Hands.
2. **Scale-Invariant Geometric Classification**
   - Learned why raw pixel thresholds fail at varying distances from the camera and solved it by normalizing landmark distances against palm dimensions, combined with temporal majority voting (`deque`) to reduce flicker.
3. **Signal Processing & Human-Computer Interaction (HCI)**
   - Implemented the **One Euro Filter** to balance low-speed jitter suppression with high-speed responsiveness.
   - Applied **hysteresis** (`PINCH_ON` / `PINCH_OFF`), **frame confirmation**, **aim locking**, and **temporal click look-back** to prevent cursor drift during pinch clicks.
   - Designed a **deadzone + nonlinear response curve** with fractional notch accumulation for smooth, frame-rate-independent scrolling.
4. **Concurrency & Low-Latency Systems Programming**
   - Built a lock-synchronized `ThreadedCamera` producer-consumer pattern to decouple camera I/O from inference latency, and offloaded disk screenshot encoding to background threads so the UI never freezes.
5. **Windows Native OS Integration**
   - Used `ctypes.windll.user32` and `kernel32` (`SetProcessDPIAware`, `GetSystemMetrics`, `SetCursorPos`, `mouse_event`, `GetDoubleClickTime`, `SetPriorityClass`) to bridge computer vision outputs directly to OS-level cursor and scroll events.
