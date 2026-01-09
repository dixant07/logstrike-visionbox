"""
VisionBox Frame Source

Handles frame ingestion from various video sources.
Supports RTSP, HTTP, USB cameras, and file inputs.
"""

import asyncio
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional, Tuple, List
from abc import ABC, abstractmethod
import threading
import queue
import structlog
import numpy as np

logger = structlog.get_logger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class Frame:
    """A single video frame."""
    frame_id: str
    timestamp: datetime
    data: np.ndarray  # BGR image
    width: int
    height: int
    camera_id: Optional[str] = None
    source_fps: float = 0.0
    
    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.data.shape


class SourceType(str, Enum):
    RTSP = "rtsp"
    HTTP = "http"
    USB = "usb"
    FILE = "file"


# =============================================================================
# FRAME SOURCE
# =============================================================================

class FrameSource:
    """
    Manages frame ingestion from video sources.
    
    Supports:
    - RTSP streams (IP cameras)
    - HTTP/MJPEG streams
    - USB cameras (V4L2)
    - Video files
    
    Features:
    - Async frame retrieval
    - Frame rate limiting
    - Resolution scaling
    - Reconnection handling
    """
    
    def __init__(
        self,
        source_type: str = "rtsp",
        uri: Optional[str] = None,
        camera_id: Optional[str] = None,
        fps: int = 15,
        resolution: Optional[List[int]] = None,
        buffer_size: int = 10,
    ):
        self.source_type = SourceType(source_type)
        self.uri = uri
        self.camera_id = camera_id
        self.target_fps = fps
        self.resolution = tuple(resolution) if resolution else None
        self.buffer_size = buffer_size
        
        # Runtime state
        self._running = False
        self._capture = None
        self._frame_queue: asyncio.Queue = None
        self._capture_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._frame_count = 0
        self._last_frame_time = 0.0
        
        # Stats
        self._frames_captured = 0
        self._frames_dropped = 0
        self._reconnect_count = 0
        
        logger.debug(
            "FrameSource created",
            source_type=source_type,
            uri=uri[:50] + "..." if uri and len(uri) > 50 else uri,
            fps=fps,
        )
    
    async def start(self) -> bool:
        """Start capturing frames."""
        if self._running:
            return True
        
        try:
            # Initialize capture
            self._capture = self._create_capture()
            
            if self._capture is None or not self._capture.isOpened():
                logger.error("Failed to open video capture", uri=self.uri)
                return False
            
            # Set capture properties
            self._configure_capture()
            
            # Initialize frame queue
            self._frame_queue = asyncio.Queue(maxsize=self.buffer_size)
            
            # Start capture thread
            self._stop_event.clear()
            self._capture_thread = threading.Thread(
                target=self._capture_loop,
                daemon=True,
            )
            self._capture_thread.start()
            
            self._running = True
            logger.info("FrameSource started", uri=self.uri)
            return True
            
        except Exception as e:
            logger.error("Failed to start FrameSource", error=str(e))
            return False
    
    async def stop(self) -> bool:
        """Stop capturing frames."""
        if not self._running:
            return True
        
        self._stop_event.set()
        
        if self._capture_thread:
            self._capture_thread.join(timeout=5.0)
        
        if self._capture:
            self._capture.release()
            self._capture = None
        
        self._running = False
        logger.info("FrameSource stopped")
        return True
    
    async def get_frame(self, timeout: float = 1.0) -> Optional[Frame]:
        """Get the next frame from the queue."""
        if not self._running or self._frame_queue is None:
            return None
        
        try:
            frame = await asyncio.wait_for(
                self._frame_queue.get(),
                timeout=timeout,
            )
            return frame
        except asyncio.TimeoutError:
            return None
    
    def _create_capture(self):
        """Create the appropriate video capture."""
        try:
            import cv2
        except ImportError:
            logger.error("OpenCV not installed. Install with: pip install opencv-python")
            return None
        
        if self.source_type == SourceType.RTSP:
            # RTSP with FFMPEG backend
            capture = cv2.VideoCapture(self.uri, cv2.CAP_FFMPEG)
            # Set buffer size to reduce latency
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return capture
        
        elif self.source_type == SourceType.HTTP:
            return cv2.VideoCapture(self.uri)
        
        elif self.source_type == SourceType.USB:
            # USB camera index (e.g., 0, 1, 2)
            device_id = int(self.uri) if self.uri and self.uri.isdigit() else 0
            return cv2.VideoCapture(device_id)
        
        elif self.source_type == SourceType.FILE:
            return cv2.VideoCapture(self.uri)
        
        return None
    
    def _configure_capture(self):
        """Configure capture properties."""
        try:
            import cv2
        except ImportError:
            return
        
        if self._capture is None:
            return
        
        # Set FPS
        self._capture.set(cv2.CAP_PROP_FPS, self.target_fps)
        
        # Set resolution if specified
        if self.resolution:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
    
    def _capture_loop(self):
        """Main capture loop running in separate thread."""
        try:
            import cv2
        except ImportError:
            logger.error("OpenCV not available")
            return
        
        frame_interval = 1.0 / self.target_fps
        
        while not self._stop_event.is_set():
            try:
                # Rate limiting
                now = time.time()
                elapsed = now - self._last_frame_time
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
                    continue
                
                # Capture frame
                ret, frame_data = self._capture.read()
                
                if not ret or frame_data is None:
                    # Reconnect if stream fails
                    if self.source_type in (SourceType.RTSP, SourceType.HTTP):
                        self._reconnect()
                    continue
                
                self._last_frame_time = time.time()
                self._frames_captured += 1
                
                # Resize if needed
                if self.resolution:
                    h, w = frame_data.shape[:2]
                    if (w, h) != self.resolution:
                        frame_data = cv2.resize(
                            frame_data,
                            self.resolution,
                            interpolation=cv2.INTER_LINEAR,
                        )
                
                # Create Frame object
                frame = Frame(
                    frame_id=f"f-{self._frame_count:08d}",
                    timestamp=datetime.utcnow(),
                    data=frame_data,
                    width=frame_data.shape[1],
                    height=frame_data.shape[0],
                    camera_id=self.camera_id,
                    source_fps=self.target_fps,
                )
                self._frame_count += 1
                
                # Add to queue (non-blocking)
                try:
                    # Use thread-safe approach
                    loop = asyncio.new_event_loop()
                    loop.run_until_complete(
                        self._enqueue_frame(frame)
                    )
                    loop.close()
                except Exception:
                    self._frames_dropped += 1
                    
            except Exception as e:
                logger.error("Capture error", error=str(e))
                time.sleep(1.0)
    
    async def _enqueue_frame(self, frame: Frame):
        """Enqueue frame, dropping oldest if full."""
        try:
            self._frame_queue.put_nowait(frame)
        except asyncio.QueueFull:
            # Drop oldest frame
            try:
                self._frame_queue.get_nowait()
                self._frames_dropped += 1
            except asyncio.QueueEmpty:
                pass
            self._frame_queue.put_nowait(frame)
    
    def _reconnect(self):
        """Attempt to reconnect to the stream."""
        logger.warning("Attempting to reconnect", uri=self.uri)
        self._reconnect_count += 1
        
        if self._capture:
            self._capture.release()
        
        time.sleep(2.0)  # Wait before reconnecting
        
        self._capture = self._create_capture()
        if self._capture and self._capture.isOpened():
            self._configure_capture()
            logger.info("Reconnected successfully")
        else:
            logger.error("Reconnection failed")
    
    @property
    def is_running(self) -> bool:
        return self._running
    
    @property
    def stats(self) -> dict:
        return {
            "frames_captured": self._frames_captured,
            "frames_dropped": self._frames_dropped,
            "reconnect_count": self._reconnect_count,
            "queue_size": self._frame_queue.qsize() if self._frame_queue else 0,
        }
