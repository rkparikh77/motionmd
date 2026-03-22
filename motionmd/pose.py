"""MediaPipe Pose estimation wrapper — keypoint extraction per frame (Tasks API)."""

import urllib.request
from pathlib import Path
from dataclasses import dataclass, field

import mediapipe as mp
import numpy as np

# ── Model management ──────────────────────────────────────────────────────────

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
_DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "configs" / "pose_landmarker_full.task"


def ensure_model(model_path: Path = _DEFAULT_MODEL_PATH) -> Path:
    """Download the pose landmarker model if not already present."""
    if not model_path.exists():
        print(f"Downloading pose model to {model_path} ...")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_MODEL_URL, model_path)
        print("Download complete.")
    return model_path


# ── Landmark index map (MediaPipe 33-point body model) ────────────────────────

LANDMARK_INDEX = {
    "NOSE": 0, "LEFT_EYE_INNER": 1, "LEFT_EYE": 2, "LEFT_EYE_OUTER": 3,
    "RIGHT_EYE_INNER": 4, "RIGHT_EYE": 5, "RIGHT_EYE_OUTER": 6,
    "LEFT_EAR": 7, "RIGHT_EAR": 8, "MOUTH_LEFT": 9, "MOUTH_RIGHT": 10,
    "LEFT_SHOULDER": 11, "RIGHT_SHOULDER": 12,
    "LEFT_ELBOW": 13, "RIGHT_ELBOW": 14,
    "LEFT_WRIST": 15, "RIGHT_WRIST": 16,
    "LEFT_PINKY": 17, "RIGHT_PINKY": 18,
    "LEFT_INDEX": 19, "RIGHT_INDEX": 20,
    "LEFT_THUMB": 21, "RIGHT_THUMB": 22,
    "LEFT_HIP": 23, "RIGHT_HIP": 24,
    "LEFT_KNEE": 25, "RIGHT_KNEE": 26,
    "LEFT_ANKLE": 27, "RIGHT_ANKLE": 28,
    "LEFT_HEEL": 29, "RIGHT_HEEL": 30,
    "LEFT_FOOT_INDEX": 31, "RIGHT_FOOT_INDEX": 32,
}

# Skeleton edges for drawing
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]


def landmark_index(name: str) -> int:
    """Return the landmark index for a named joint (e.g. 'LEFT_KNEE')."""
    return LANDMARK_INDEX[name]


# ── Data container ────────────────────────────────────────────────────────────

@dataclass
class PoseFrame:
    """Pose keypoints for a single frame."""
    frame_idx: int
    timestamp_s: float
    # Shape (33, 4): x, y, z, visibility — x/y normalized [0, 1]
    landmarks: np.ndarray = field(default_factory=lambda: np.zeros((33, 4)))
    detected: bool = False


# ── Estimator ─────────────────────────────────────────────────────────────────

class PoseEstimator:
    """Wraps MediaPipe PoseLandmarker (Tasks API) for frame-by-frame inference.

    Example:
        with PoseEstimator() as estimator:
            for i, frame in enumerate(iter_frames("walk.mp4")):
                pose = estimator.process(frame, frame_idx=i, timestamp_s=i/30)
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: Path | None = None,
    ):
        model_path = ensure_model(model_path or _DEFAULT_MODEL_PATH)
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            min_pose_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    def process(self, bgr_frame: np.ndarray, frame_idx: int, timestamp_s: float) -> PoseFrame:
        """Run pose estimation on a single BGR frame.

        Args:
            bgr_frame: BGR numpy array from OpenCV.
            frame_idx: Frame index (used for logging).
            timestamp_s: Frame timestamp in seconds.

        Returns:
            PoseFrame with landmarks populated if a person is detected.
        """
        import cv2
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(timestamp_s * 1000)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        pose = PoseFrame(frame_idx=frame_idx, timestamp_s=timestamp_s)
        if result.pose_landmarks:
            pose.detected = True
            lms = result.pose_landmarks[0]  # first detected person
            pose.landmarks = np.array(
                [[lm.x, lm.y, lm.z, lm.visibility or 0.0] for lm in lms]
            )
        return pose

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
