"""
Face detection module with YuNet (Deep Learning) and Haar Cascade (Offline Fallback).
"""
from __future__ import annotations
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    YUNET_MODEL_FILE,
    HAAR_CASCADE_FILE,
    DETECTION_THRESHOLD,
    NMS_THRESHOLD,
    TOP_K,
)
from core.model_downloader import ensure_haar_cascade_available


@dataclass
class FaceDetectionResult:
    """Represents a detected face with bounding box, landmarks, and score."""
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    score: float
    landmarks: Optional[np.ndarray] = None  # 5 facial landmark points
    raw_face_record: Optional[np.ndarray] = None  # Full raw vector from YuNet for SFace alignCrop


class BaseFaceDetector(ABC):
    """Abstract interface for face detectors."""

    @abstractmethod
    def detect(self, image: np.ndarray) -> List[FaceDetectionResult]:
        """Detect faces in a BGR image."""
        pass


class YuNetFaceDetector(BaseFaceDetector):
    """Deep learning face detector based on OpenCV Zoo YuNet ONNX model."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        score_threshold: float = DETECTION_THRESHOLD,
        nms_threshold: float = NMS_THRESHOLD,
        top_k: int = TOP_K,
    ):
        self.model_path = Path(model_path or YUNET_MODEL_FILE)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YuNet model not found at {self.model_path}")

        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self._input_size = (320, 320)

        # Initialize detector
        self.detector = cv2.FaceDetectorYN.create(
            model=str(self.model_path),
            config="",
            input_size=self._input_size,
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
            top_k=self.top_k,
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU,
        )

    def detect(self, image: np.ndarray) -> List[FaceDetectionResult]:
        if image is None or image.size == 0:
            return []

        h, w = image.shape[:2]
        if (w, h) != self._input_size:
            self._input_size = (w, h)
            self.detector.setInputSize((w, h))

        _, faces = self.detector.detect(image)
        if faces is None or len(faces) == 0:
            return []

        results: List[FaceDetectionResult] = []
        for face in faces:
            # face format: [x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rcm, y_rcm, x_lcm, y_lcm, score]
            box = face[:4].astype(int)
            x, y, bw, bh = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            # Clamp to frame boundaries
            x = max(0, x)
            y = max(0, y)
            bw = min(w - x, bw)
            bh = min(h - y, bh)

            score = float(face[14]) if len(face) > 14 else 1.0

            # 5 landmarks: right eye, left eye, nose tip, right mouth corner, left mouth corner
            landmarks = face[4:14].reshape((5, 2)) if len(face) >= 14 else None

            results.append(
                FaceDetectionResult(
                    bbox=(x, y, bw, bh),
                    score=score,
                    landmarks=landmarks,
                    raw_face_record=face,
                )
            )

        return results


class HaarCascadeFaceDetector(BaseFaceDetector):
    """Classic Haar Cascade face detector fallback."""

    def __init__(self, cascade_path: Optional[Path] = None):
        self.cascade_path = Path(cascade_path or ensure_haar_cascade_available())
        if not self.cascade_path.exists():
            ensure_haar_cascade_available()

        self.classifier = cv2.CascadeClassifier(str(self.cascade_path))

    def detect(self, image: np.ndarray) -> List[FaceDetectionResult]:
        if image is None or image.size == 0:
            return []

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.classifier.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        results: List[FaceDetectionResult] = []
        for (x, y, w, h) in faces:
            results.append(
                FaceDetectionResult(
                    bbox=(int(x), int(y), int(w), int(h)),
                    score=0.9,
                    landmarks=None,
                    raw_face_record=None,
                )
            )
        return results


def get_face_detector(prefer_yunet: bool = True) -> BaseFaceDetector:
    """Factory function returning the best available detector."""
    if prefer_yunet and YUNET_MODEL_FILE.exists() and YUNET_MODEL_FILE.stat().st_size > 100000:
        try:
            return YuNetFaceDetector()
        except Exception as e:
            print(f"Failed to initialize YuNet detector: {e}. Falling back to Haar Cascade.")

    return HaarCascadeFaceDetector()
