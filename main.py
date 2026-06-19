# -*- coding: utf-8 -*-
"""
Gesture-Based Volume Control
=============================
Control your Windows system volume by pinching your thumb and index finger.

Features
--------
* Real-time hand tracking via MediaPipe
* Smooth volume control via Pycaw
* Visual volume bar, percentage, and FPS overlay
* Gesture lock: only controls volume when *exactly* thumb + index are raised
* Calibration mode: press 'c' to calibrate min/max finger distance
* Multi-hand awareness: shows count of detected hands

Controls
--------
  q / ESC   - Quit
  c         - Enter calibration mode
  m         - Toggle mute / unmute
  r         - Reset calibration to defaults

Author: Gesture Volume Control Project
"""

import cv2
import sys
import time
import numpy as np

from hand_detector import HandDetector
from volume_controller import VolumeController


# ----------------------------------------------------------------
# Configuration Constants
# ----------------------------------------------------------------

CAMERA_INDEX = 0             # Webcam device index
FRAME_WIDTH = 960            # Capture width
FRAME_HEIGHT = 540           # Capture height

# Default finger-distance range (pixels) mapped to 0->100 % volume
DEFAULT_MIN_DIST = 30
DEFAULT_MAX_DIST = 250

# UI layout
BAR_X, BAR_Y = 50, 150      # Volume bar top-left corner
BAR_W, BAR_H = 40, 300      # Volume bar size

# Colours (BGR)
COLOR_ACCENT = (255, 120, 50)     # Bright orange-blue
COLOR_LINE = (50, 255, 50)        # Green connection line
COLOR_THUMB = (255, 0, 128)       # Magenta thumb circle
COLOR_INDEX = (0, 200, 255)       # Cyan index circle
COLOR_BAR_BG = (60, 60, 60)      # Dark grey bar background
COLOR_BAR_FG = (50, 220, 100)    # Green bar fill
COLOR_TEXT = (255, 255, 255)      # White text
COLOR_MUTE = (0, 0, 255)         # Red for mute state
COLOR_LOCKED = (100, 100, 100)   # Grey when gesture-locked
COLOR_CALIBRATE = (0, 255, 255)  # Yellow for calibration prompts


# ----------------------------------------------------------------
# Drawing Helpers
# ----------------------------------------------------------------

def draw_volume_bar(frame, volume_percent: float, is_muted: bool) -> None:
    """Render the vertical volume bar and percentage label on *frame*."""
    bar_color = COLOR_MUTE if is_muted else COLOR_BAR_FG

    # Background rectangle
    cv2.rectangle(
        frame,
        (BAR_X, BAR_Y),
        (BAR_X + BAR_W, BAR_Y + BAR_H),
        COLOR_BAR_BG,
        cv2.FILLED,
    )
    # Thin border
    cv2.rectangle(
        frame,
        (BAR_X, BAR_Y),
        (BAR_X + BAR_W, BAR_Y + BAR_H),
        COLOR_TEXT,
        2,
    )

    # Filled portion (grows from bottom to top)
    fill_h = int(BAR_H * volume_percent / 100)
    cv2.rectangle(
        frame,
        (BAR_X, BAR_Y + BAR_H - fill_h),
        (BAR_X + BAR_W, BAR_Y + BAR_H),
        bar_color,
        cv2.FILLED,
    )

    # Percentage text
    label = "MUTED" if is_muted else f"{int(volume_percent)} %"
    cv2.putText(
        frame, label,
        (BAR_X - 10, BAR_Y + BAR_H + 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75, bar_color, 2,
    )

    # "VOL" label on top
    cv2.putText(
        frame, "VOL",
        (BAR_X + 2, BAR_Y - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2,
    )


def draw_finger_overlay(
    frame, thumb, index, distance, active: bool
) -> None:
    """Draw circles on fingertips, a connecting line, and distance text."""
    line_color = COLOR_LINE if active else COLOR_LOCKED

    # Line between thumb and index
    cv2.line(frame, thumb, index, line_color, 3)

    # Finger-tip circles
    cv2.circle(frame, thumb, 14, COLOR_THUMB, cv2.FILLED)
    cv2.circle(frame, index, 14, COLOR_INDEX, cv2.FILLED)

    # Small white dot in the centre of each tip
    cv2.circle(frame, thumb, 5, COLOR_TEXT, cv2.FILLED)
    cv2.circle(frame, index, 5, COLOR_TEXT, cv2.FILLED)

    # Midpoint + distance label
    mid = ((thumb[0] + index[0]) // 2, (thumb[1] + index[1]) // 2)
    cv2.circle(frame, mid, 8, line_color, cv2.FILLED)
    cv2.putText(
        frame, f"{int(distance)} px",
        (mid[0] + 15, mid[1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, line_color, 2,
    )


def draw_hud(
    frame, fps: float, hand_count: int, gesture_active: bool,
    calibrating: bool
) -> None:
    """Render the heads-up display (FPS, hand count, status)."""
    h, w, _ = frame.shape

    # FPS counter (top-right)
    fps_color = COLOR_BAR_FG if fps >= 20 else COLOR_MUTE
    cv2.putText(
        frame, f"FPS: {int(fps)}",
        (w - 160, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75, fps_color, 2,
    )

    # Hand count
    cv2.putText(
        frame, f"Hands: {hand_count}",
        (w - 160, 70),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2,
    )

    # Gesture status
    if calibrating:
        status_text, status_color = "CALIBRATING", COLOR_CALIBRATE
    elif gesture_active:
        status_text, status_color = "ACTIVE", COLOR_BAR_FG
    else:
        status_text, status_color = "LOCKED", COLOR_LOCKED

    cv2.putText(
        frame, status_text,
        (w - 160, 105),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2,
    )

    # Keybindings footer
    keys = "Q:Quit  C:Calibrate  M:Mute  R:Reset"
    cv2.putText(
        frame, keys,
        (10, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1,
    )


# ----------------------------------------------------------------
# Calibration Mode
# ----------------------------------------------------------------

def run_calibration(cap, detector) -> tuple:
    """
    Interactive calibration: collect min and max finger distances.

    The user is asked to pinch fingers together (min) then spread them
    apart (max). Press SPACE to capture each sample.

    Returns:
        (min_dist, max_dist) based on captured samples.
    """
    samples = {"min": [], "max": []}
    phase = "min"  # Start by collecting the pinched (close) distance

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        frame = detector.detect(frame)
        tips = detector.get_finger_tips(frame)

        prompt = (
            "PINCH fingers together, press SPACE"
            if phase == "min"
            else "SPREAD fingers apart, press SPACE"
        )
        cv2.putText(
            frame, prompt,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_CALIBRATE, 2,
        )

        if tips:
            thumb, index = tips
            dist = HandDetector.calculate_distance(thumb, index)
            draw_finger_overlay(frame, thumb, index, dist, active=True)
            cv2.putText(
                frame, f"Distance: {int(dist)} px",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_TEXT, 2,
            )

        cv2.imshow("Gesture Volume Control", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" ") and tips:
            if phase == "min":
                samples["min"].append(dist)
                if len(samples["min"]) >= 3:
                    phase = "max"
            else:
                samples["max"].append(dist)
                if len(samples["max"]) >= 3:
                    break
        elif key == 27 or key == ord("q"):
            # Abort calibration -- return defaults
            return DEFAULT_MIN_DIST, DEFAULT_MAX_DIST

    avg_min = int(np.mean(samples["min"]))
    avg_max = int(np.mean(samples["max"]))

    # Sanity check
    if avg_max <= avg_min:
        avg_min, avg_max = DEFAULT_MIN_DIST, DEFAULT_MAX_DIST

    return avg_min, avg_max


# ----------------------------------------------------------------
# Main Application Loop
# ----------------------------------------------------------------

def _open_camera(camera_index: int, width: int, height: int):
    """
    Try to open the webcam with multiple backends.

    Attempts DirectShow first (fastest on Windows), then MSMF, then the
    default backend.  Falls back to camera indices 0-3 if the requested
    index fails.

    Returns:
        An opened cv2.VideoCapture, or None if every attempt failed.
    """
    backends = [
        ("DSHOW", cv2.CAP_DSHOW),
        ("MSMF", cv2.CAP_MSMF),
        ("DEFAULT", cv2.CAP_ANY),
    ]
    indices = [camera_index] + [i for i in range(4) if i != camera_index]

    for idx in indices:
        for name, backend in backends:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"[INFO] Camera opened: index={idx}, backend={name}")
                    return cap
                cap.release()
            else:
                cap.release()

    return None


def main() -> None:
    """Entry point - sets up camera, detector, controller, and runs the loop."""

    # -- Initialise modules ------------------------------------
    detector = HandDetector(
        max_hands=2,
        detection_conf=0.7, tracking_conf=0.7,
    )
    vol_ctrl = VolumeController(smoothing_factor=0.35)

    # -- Open camera with robust retry logic -------------------
    print("[INFO] Opening camera...")
    cap = _open_camera(CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT)

    if cap is None:
        print("[ERROR] Cannot open webcam on any index/backend.")
        print("        Make sure no other app is using the camera,")
        print("        then try again.")
        sys.exit(1)

    # Distance -> volume mapping range
    min_dist = DEFAULT_MIN_DIST
    max_dist = DEFAULT_MAX_DIST

    # FPS tracking
    prev_time = time.time()
    fps = 0.0

    # Current volume percentage for display
    vol_percent = vol_ctrl.get_current_volume_percent()

    # -- Create window before main loop so it appears immediately --
    cv2.namedWindow("Gesture Volume Control", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Gesture Volume Control", FRAME_WIDTH, FRAME_HEIGHT)

    print("+================================================+")
    print("|   Gesture Volume Control - Running              |")
    print("|   Press Q to quit, C to calibrate, M to mute   |")
    print("+================================================+")

    frame_fail_count = 0

    while True:
        success, frame = cap.read()
        if not success:
            frame_fail_count += 1
            if frame_fail_count > 30:
                print("[ERROR] Too many consecutive frame failures. Exiting.")
                break
            print(f"[WARN] Frame grab failed ({frame_fail_count}/30) - retrying...")
            time.sleep(0.05)
            continue
        frame_fail_count = 0

        # Mirror for natural interaction
        frame = cv2.flip(frame, 1)

        # -- Hand detection ------------------------------------
        frame = detector.detect(frame, draw=True)
        tips = detector.get_finger_tips(frame, hand_index=0)

        gesture_active = False

        if tips:
            thumb, index = tips
            distance = HandDetector.calculate_distance(thumb, index)

            # -- Gesture lock check ----------------------------
            # Only control volume when *exactly* thumb + index are raised
            fingers = detector.fingers_up()
            if len(fingers) == 5:
                gesture_active = (
                    fingers[0] == 1
                    and fingers[1] == 1
                    and fingers[2] == 0
                    and fingers[3] == 0
                    and fingers[4] == 0
                )

            # -- Map distance -> volume -----------------------
            if gesture_active:
                raw_percent = np.interp(
                    distance, [min_dist, max_dist], [0, 100]
                )
                vol_percent = vol_ctrl.set_volume_from_percentage(raw_percent)

            # -- Draw finger overlay --------------------------
            draw_finger_overlay(frame, thumb, index, distance, gesture_active)

        # -- FPS calculation ----------------------------------
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time + 1e-9)
        prev_time = current_time

        # -- Draw UI ------------------------------------------
        draw_volume_bar(frame, vol_percent, vol_ctrl.is_muted)
        draw_hud(
            frame, fps,
            hand_count=detector.hand_count,
            gesture_active=gesture_active,
            calibrating=False,
        )

        cv2.imshow("Gesture Volume Control", frame)

        # -- Keyboard input -----------------------------------
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break
        elif key == ord("c"):
            min_dist, max_dist = run_calibration(cap, detector)
            print(f"[CAL] New range: {min_dist} - {max_dist} px")
        elif key == ord("m"):
            if vol_ctrl.is_muted:
                vol_ctrl.unmute()
                print("[INFO] Unmuted")
            else:
                vol_ctrl.mute()
                print("[INFO] Muted")
        elif key == ord("r"):
            min_dist, max_dist = DEFAULT_MIN_DIST, DEFAULT_MAX_DIST
            print("[INFO] Calibration reset to defaults")

    # -- Cleanup -----------------------------------------------
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Application closed.")


if __name__ == "__main__":
    main()
