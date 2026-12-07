"""
Unit tests for AI Models (YuNet Face Detector & SFace Face Recognizer).
"""
import unittest
import numpy as np
import cv2

from core.detector import get_face_detector
from core.recognizer import get_face_recognizer, SFaceRecognizer


class TestRecognitionPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = get_face_detector(prefer_yunet=True)
        cls.recognizer = get_face_recognizer()

    def test_detector_on_blank_image(self):
        """Detector should return empty list on blank image without crashing."""
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        results = self.detector.detect(blank)
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 0)

    def test_recognizer_match_logic(self):
        """Test SFace cosine matching with known synthetic embeddings."""
        # Create a unit normalized random feature vector (128D)
        v1 = np.random.randn(128).astype(np.float32)
        v1 /= np.linalg.norm(v1)

        enrolled = [
            {
                "person_id": 1,
                "person_code": "P1",
                "name": "Target Person",
                "department": "AI",
                "embedding": v1.copy(),
            }
        ]

        # 1. Matching identical vector should be an exact match
        match = self.recognizer.match(v1, enrolled)
        self.assertTrue(match.is_match)
        self.assertEqual(match.name, "Target Person")
        self.assertLess(match.distance, 0.05)
        self.assertGreater(match.confidence, 0.90)

        # 2. Matching an opposing/distant vector should be Unknown
        v2 = -v1.copy()  # Opposite direction (max distance)
        match_unknown = self.recognizer.match(v2, enrolled)
        self.assertFalse(match_unknown.is_match)
        self.assertEqual(match_unknown.name, "Unknown")


if __name__ == "__main__":
    unittest.main()
