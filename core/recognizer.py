"""
Facial feature extraction and identity matching using SFace (Deep Learning) & LBPH (Classic).
"""
from __future__ import annotations
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import cv2
import numpy as np

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    SFACE_MODEL_FILE,
    COSINE_DISTANCE_THRESHOLD,
    L2_DISTANCE_THRESHOLD,
    LBPH_MODEL_FILE,
)


@dataclass
class RecognitionMatch:
    """Represents the recognition match outcome for a face."""
    person_id: Optional[int]
    person_code: str
    name: str
    department: str
    confidence: float  # 0.0 to 1.0
    distance: float
    is_match: bool


class BaseFaceRecognizer(ABC):
    """Abstract interface for face feature extractors and recognizers."""

    @abstractmethod
    def extract_feature(self, image: np.ndarray, raw_face_record: Optional[np.ndarray] = None, bbox: Optional[Tuple[int, int, int, int]] = None) -> Optional[np.ndarray]:
        """Extract a facial feature vector from an image."""
        pass

    @abstractmethod
    def match(self, feature: np.ndarray, enrolled_embeddings: List[Dict[str, Any]]) -> RecognitionMatch:
        """Match an extracted feature vector against a list of enrolled embeddings."""
        pass


class SFaceRecognizer(BaseFaceRecognizer):
    """Deep learning face recognizer based on OpenCV Zoo SFace ONNX model (128D embeddings)."""

    def __init__(self, model_path: Optional[Path] = None, cosine_threshold: float = COSINE_DISTANCE_THRESHOLD):
        self.model_path = Path(model_path or SFACE_MODEL_FILE)
        if not self.model_path.exists():
            raise FileNotFoundError(f"SFace model not found at {self.model_path}")

        self.cosine_threshold = cosine_threshold
        self.recognizer = cv2.FaceRecognizerSF.create(
            model=str(self.model_path),
            config="",
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU,
        )

    def extract_feature(
        self,
        image: np.ndarray,
        raw_face_record: Optional[np.ndarray] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[np.ndarray]:
        if image is None or image.size == 0:
            return None

        try:
            # Optimal path: YuNet aligned face crop using 5 landmarks
            if raw_face_record is not None:
                aligned_face = self.recognizer.alignCrop(image, raw_face_record)
                feat = self.recognizer.feature(aligned_face)
                return feat.copy().flatten().astype(np.float32)

            # Fallback path: Bounding box crop & resize to standard (112, 112) SFace input
            if bbox is not None:
                x, y, w, h = bbox
                ih, iw = image.shape[:2]
                x = max(0, min(iw - 1, x))
                y = max(0, min(ih - 1, y))
                w = max(1, min(iw - x, w))
                h = max(1, min(ih - y, h))

                face_crop = image[y : y + h, x : x + w]
                if face_crop.size == 0:
                    return None
                aligned_face = cv2.resize(face_crop, (112, 112))
                feat = self.recognizer.feature(aligned_face)
                return feat.copy().flatten().astype(np.float32)

        except Exception as e:
            print(f"Error in SFace feature extraction: {e}")

        return None

    def match(
        self,
        feature: np.ndarray,
        enrolled_embeddings: List[Dict[str, Any]],
    ) -> RecognitionMatch:
        """
        Compare feature vector against all enrolled embeddings.
        Returns the closest matching candidate.
        """
        if feature is None or len(enrolled_embeddings) == 0:
            return RecognitionMatch(
                person_id=None,
                person_code="",
                name="Unknown",
                department="",
                confidence=0.0,
                distance=1.0,
                is_match=False,
            )

        best_score = -1.0
        best_candidate: Optional[Dict[str, Any]] = None

        feat_2d = feature.reshape(1, -1)

        for candidate in enrolled_embeddings:
            cand_emb = candidate["embedding"].reshape(1, -1)
            # OpenCV SFace FR_COSINE returns cosine similarity (higher is more similar, up to 1.0)
            cosine_sim = float(self.recognizer.match(feat_2d, cand_emb, cv2.FaceRecognizerSF_FR_COSINE))

            if cosine_sim > best_score:
                best_score = cosine_sim
                best_candidate = candidate

        is_match = (best_candidate is not None) and (best_score >= self.cosine_threshold)

        if is_match and best_candidate:
            # Calibrate confidence score: score >= 0.363 is a match
            confidence = max(0.0, min(1.0, best_score))
            return RecognitionMatch(
                person_id=best_candidate["person_id"],
                person_code=best_candidate["person_code"],
                name=best_candidate["name"],
                department=best_candidate.get("department", ""),
                confidence=confidence,
                distance=max(0.0, 1.0 - best_score),
                is_match=True,
            )

        return RecognitionMatch(
            person_id=None,
            person_code="",
            name="Unknown",
            department="",
            confidence=0.0,
            distance=max(0.0, 1.0 - best_score),
            is_match=False,
        )


def get_face_recognizer() -> BaseFaceRecognizer:
    """Factory returning the configured face recognizer."""
    if SFACE_MODEL_FILE.exists() and SFACE_MODEL_FILE.stat().st_size > 1000000:
        return SFaceRecognizer()
    raise RuntimeError(
        f"SFace model not found at {SFACE_MODEL_FILE}. Run core/model_downloader.py first."
    )
