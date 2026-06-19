# -*- coding: utf-8 -*-
"""
Hand Detector Module
====================
Encapsulates MediaPipe Tasks hand-tracking logic including detection,
landmark extraction, and finger-state analysis.

Uses the new MediaPipe Tasks Vision API (0.10.30+).
"""

import cv2
import math
import os
import urllib.request
from typing import List, Tuple, Optional

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


# URL for the hand landmarker model
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


def _ensure_model():
    """Download the hand landmarker model if it does not exist locally."""
    if not os.path.exists(MODEL_PATH):
        print("[INFO] Downloading hand landmarker model (~10 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Model downloaded successfully.")


# Hand connection pairs for drawing (same as the old MediaPipe HAND_CONNECTIONS)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),# Ring
    (0, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (5, 9), (9, 13), (13, 17),            # Palm
]


class HandDetector:
    """
    Detects hands in a video frame using the MediaPipe Tasks Hand Landmarker
    and provides utility methods for extracting landmark positions and
    finger states.

    Attributes:
        max_hands (int): Maximum number of hands to detect.
        detection_conf (float): Minimum detection confidence threshold.
        tracking_conf (float): Minimum tracking confidence threshold.
    """

    # MediaPipe landmark indices for fingertips
    TIP_IDS = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky

    def __init__(
        self,
        max_hands=2,
        detection_conf=0.7,
        tracking_conf=0.7,
    ):
        _ensure_model()

        base_options = mp_python.BaseOptions(
            model_asset_path=MODEL_PATH
        )
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_conf,
            min_hand_presence_confidence=tracking_conf,
            min_tracking_confidence=tracking_conf,
            running_mode=mp_vision.RunningMode.VIDEO,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)

        # Cached results from the most recent detection
        self._results = None
        self._frame_ts = 0  # monotonic timestamp in ms
        self.landmark_list: List[Tuple[int, int, int]] = []
        self._handedness: str = "Right"  # "Left" or "Right"

    def detect(self, frame, draw=True):
        """
        Run hand detection on the given BGR frame.

        Args:
            frame: BGR image (numpy array) from OpenCV.
            draw: If True, draw landmarks and connections on the frame.

        Returns:
            The annotated frame.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._frame_ts += 33  # ~30 fps increment
        self._results = self.landmarker.detect_for_video(
            mp_image, self._frame_ts
        )

        if draw and self._results.hand_landmarks:
            h, w, _ = frame.shape
            for hand_lms in self._results.hand_landmarks:
                # Convert normalized landmarks to pixel coords
                points = [
                    (int(lm.x * w), int(lm.y * h)) for lm in hand_lms
                ]
                # Draw connections
                for start_idx, end_idx in HAND_CONNECTIONS:
                    cv2.line(
                        frame, points[start_idx], points[end_idx],
                        (0, 200, 0), 2
                    )
                # Draw landmark dots
                for px, py in points:
                    cv2.circle(frame, (px, py), 5, (0, 0, 255), cv2.FILLED)

        return frame

    def get_landmark_positions(self, frame, hand_index=0):
        """
        Extract pixel-coordinate positions [id, x, y] for every landmark
        of a specific detected hand.

        Args:
            frame: The current video frame (used for dimension reference).
            hand_index: Which detected hand to use (0-based).

        Returns:
            A list of (landmark_id, x_pixel, y_pixel) tuples.
        """
        self.landmark_list = []

        if (
            self._results
            and self._results.hand_landmarks
            and hand_index < len(self._results.hand_landmarks)
        ):
            hand = self._results.hand_landmarks[hand_index]
            h, w, _ = frame.shape

            # Cache handedness for this hand (used by fingers_up)
            if (
                self._results.handedness
                and hand_index < len(self._results.handedness)
            ):
                self._handedness = (
                    self._results.handedness[hand_index][0].category_name
                )

            for idx, lm in enumerate(hand):
                cx, cy = int(lm.x * w), int(lm.y * h)
                self.landmark_list.append((idx, cx, cy))

        return self.landmark_list

    def get_finger_tips(self, frame, hand_index=0):
        """
        Return the (x, y) positions of the thumb tip and index-finger tip.

        Args:
            frame: The current video frame.
            hand_index: Which detected hand to use.

        Returns:
            A tuple ((thumb_x, thumb_y), (index_x, index_y)) or None if
            no hand is detected.
        """
        positions = self.get_landmark_positions(frame, hand_index)

        if not positions:
            return None

        # Landmark 4 = thumb tip, Landmark 8 = index tip
        thumb_tip = (positions[4][1], positions[4][2])
        index_tip = (positions[8][1], positions[8][2])

        return thumb_tip, index_tip

    def fingers_up(self):
        """
        Determine which fingers are extended (1) or folded (0).

        Uses the cached landmark list from the most recent
        ``get_landmark_positions`` call.

        Returns:
            A list of 5 ints: [thumb, index, middle, ring, pinky].
            Returns an empty list if no landmarks are cached.
        """
        if len(self.landmark_list) < 21:
            return []

        fingers = []

        # Thumb: compare x-position of tip vs. IP joint.
        # Direction depends on handedness.
        # NOTE: MediaPipe reports handedness of the *actual* hand,
        # but the webcam frame is mirrored, so the x-axis is flipped:
        #   - "Right" hand (mirrored) → thumb tip LEFT of IP joint
        #   - "Left"  hand (mirrored) → thumb tip RIGHT of IP joint
        if self._handedness == "Right":
            thumb_open = self.landmark_list[4][1] < self.landmark_list[3][1]
        else:
            thumb_open = self.landmark_list[4][1] > self.landmark_list[3][1]
        fingers.append(1 if thumb_open else 0)

        # Other four fingers: tip above PIP joint means extended
        for tip_id in self.TIP_IDS[1:]:
            if self.landmark_list[tip_id][2] < self.landmark_list[tip_id - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    @staticmethod
    def calculate_distance(pt1, pt2):
        """Return the Euclidean distance between two 2-D points."""
        return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

    @property
    def hand_count(self):
        """Number of hands currently detected."""
        if self._results and self._results.hand_landmarks:
            return len(self._results.hand_landmarks)
        return 0
