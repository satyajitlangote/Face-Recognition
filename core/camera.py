"""
Threaded camera stream wrapper for low-latency frame acquisition and fallback support.
"""
from __future__ import annotations
import sys
import threading
import time
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT


class CameraStream:
    """
    Asynchronous camera stream that continuously reads frames in a background thread
    to eliminate frame buffer lag and keep UI responsive.
    """

    def __init__(
        self,
        src: int = CAMERA_INDEX,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
    ):
        self.src = src
        self.width = width
        self.height = height

        self.stream: Optional[cv2.VideoCapture] = None
        self.grabbed: bool = False
        self.frame: Optional[np.ndarray] = None
        self.stopped: bool = True
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.is_synthetic: bool = False

    def start(self) -> "CameraStream":
        """Initialize camera and start worker thread."""
        if not self.stopped:
            return self

        # Try to open hardware webcam
        # Use CAP_DSHOW on Windows for fast device startup
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self.stream = cv2.VideoCapture(self.src, backend)

        if not self.stream.isOpened():
            # Try generic backend
            self.stream = cv2.VideoCapture(self.src)

        if self.stream.isOpened():
            self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.grabbed, self.frame = self.stream.read()
            self.is_synthetic = False
        else:
            print(f"[CameraStream] Warning: Could not open camera {self.src}. Entering synthetic/demo mode.")
            self.is_synthetic = True
            self.frame = self._generate_placeholder_frame()
            self.grabbed = True

        self.stopped = False
        self._thread = threading.Thread(target=self._update, daemon=True, name="CameraWorker")
        self._thread.start()
        return self

    def _update(self) -> None:
        """Background thread loop that pulls latest frames from device."""
        while not self.stopped:
            if not self.is_synthetic and self.stream and self.stream.isOpened():
                grabbed, frame = self.stream.read()
                if grabbed and frame is not None:
                    with self._lock:
                        self.grabbed = grabbed
                        self.frame = frame
                else:
                    time.sleep(0.01)
            else:
                # Synthetic animation frame for demonstration when camera is disconnected
                time.sleep(0.033)
                with self._lock:
                    self.frame = self._generate_placeholder_frame()
                    self.grabbed = True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return the latest frame."""
        with self._lock:
            if self.frame is not None:
                return self.grabbed, self.frame.copy()
            return False, None

    def stop(self) -> None:
        """Stop worker thread and release hardware resources."""
        self.stopped = True
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.stream and self.stream.isOpened():
            self.stream.release()
            self.stream = None

    def _generate_placeholder_frame(self) -> np.ndarray:
        """Generate animated placeholder frame when no physical webcam is attached."""
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Gradient background
        for y in range(self.height):
            c = int(25 + (y / self.height) * 40)
            frame[y, :] = (c, c + 10, c + 25)

        t = time.strftime("%H:%M:%S")
        cv2.putText(
            frame,
            "Face Recognition System",
            (40, 60),
            cv2.FONT_HERSHEY_DUPLEX,
            0.9,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Camera Stream Active [Webcam Standby]",
            (40, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"System Clock: {t}",
            (40, self.height - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 100),
            1,
            cv2.LINE_AA,
        )
        # Target alignment box
        cx, cy = self.width // 2, self.height // 2
        cv2.rectangle(frame, (cx - 110, cy - 130), (cx + 110, cy + 130), (70, 70, 70), 2)
        cv2.putText(
            frame,
            "Align Face Here",
            (cx - 75, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (120, 120, 120),
            1,
            cv2.LINE_AA,
        )
        return frame
