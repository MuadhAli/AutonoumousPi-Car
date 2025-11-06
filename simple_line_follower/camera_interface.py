"""
Camera Interface Module

Handles USB camera capture functionality with error handling and configuration.
Designed to work with standard USB cameras on Raspberry Pi 4.
"""

import cv2
import logging
import time
from typing import Optional, Tuple
import numpy as np


class CameraInterface:
    """
    Handles camera capture and configuration for line detection system.
    
    Provides a simple interface for capturing frames from USB cameras
    with proper error handling and configuration management.
    """
    
    def __init__(self, device_id: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        """
        Initialize camera interface.
        
        Args:
            device_id: Camera device ID (usually 0 for first USB camera)
            width: Frame width in pixels
            height: Frame height in pixels
            fps: Target frames per second
        """
        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None
        self.is_opened = False
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
    def open_camera(self) -> bool:
        """
        Open and configure the camera with Windows compatibility.
        
        Returns:
            bool: True if camera opened successfully, False otherwise
        """
        try:
            self.logger.info(f"Opening camera device {self.device_id}")
            
            # Try DirectShow backend first (works better on Windows)
            self.cap = cv2.VideoCapture(self.device_id, cv2.CAP_DSHOW)
            
            if not self.cap.isOpened():
                self.logger.warning("DirectShow backend failed, trying default backend")
                self.cap = cv2.VideoCapture(self.device_id)
                
                if not self.cap.isOpened():
                    self.logger.error(f"Failed to open camera device {self.device_id}")
                    return False
            
            # Configure camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            # Verify settings
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            
            self.logger.info(f"Camera configured: {actual_width}x{actual_height} @ {actual_fps} FPS")
            
            # Test frame capture with multiple attempts
            test_success = False
            for attempt in range(3):
                ret, test_frame = self.cap.read()
                if ret and test_frame is not None:
                    test_success = True
                    break
                else:
                    self.logger.warning(f"Test frame capture attempt {attempt + 1} failed")
                    time.sleep(0.1)  # Brief delay before retry
            
            if not test_success:
                self.logger.error("Failed to capture test frame after 3 attempts")
                self.close_camera()
                return False
                
            self.is_opened = True
            self.logger.info("Camera opened successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error opening camera: {e}")
            return False
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """
        Capture a single frame from the camera.
        
        Returns:
            numpy.ndarray: BGR image frame, or None if capture failed
        """
        if not self.is_opened or self.cap is None:
            self.logger.warning("Camera not opened, cannot capture frame")
            return None
            
        try:
            ret, frame = self.cap.read()
            
            if not ret or frame is None:
                self.logger.warning("Failed to capture frame")
                return None
                
            # Validate frame data
            if frame.size == 0:
                self.logger.warning("Captured empty frame")
                return None
                
            return frame
            
        except Exception as e:
            self.logger.error(f"Error capturing frame: {e}")
            return None
    
    def get_camera_info(self) -> dict:
        """
        Get current camera configuration information.
        
        Returns:
            dict: Camera configuration details
        """
        if not self.is_opened or self.cap is None:
            return {
                'device_id': self.device_id,
                'status': 'closed',
                'width': self.width,
                'height': self.height,
                'fps': self.fps
            }
        
        try:
            return {
                'device_id': self.device_id,
                'status': 'open',
                'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'fps': self.cap.get(cv2.CAP_PROP_FPS),
                'backend': self.cap.getBackendName()
            }
        except Exception as e:
            self.logger.error(f"Error getting camera info: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def close_camera(self) -> None:
        """
        Close the camera and release resources.
        """
        if self.cap is not None:
            self.logger.info("Closing camera")
            self.cap.release()
            self.cap = None
            
        self.is_opened = False
        self.logger.info("Camera closed")
    
    def __enter__(self):
        """Context manager entry."""
        if self.open_camera():
            return self
        else:
            raise RuntimeError("Failed to open camera")
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close_camera()


def test_camera(device_id: int = 0, duration: int = 10) -> None:
    """
    Test camera functionality by capturing frames for a specified duration.
    
    Args:
        device_id: Camera device ID to test
        duration: Test duration in seconds
    """
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info(f"Testing camera {device_id} for {duration} seconds")
    
    try:
        with CameraInterface(device_id=device_id) as camera:
            info = camera.get_camera_info()
            logger.info(f"Camera info: {info}")
            
            start_time = time.time()
            frame_count = 0
            
            while time.time() - start_time < duration:
                frame = camera.capture_frame()
                
                if frame is not None:
                    frame_count += 1
                    
                    # Display frame (if display available)
                    try:
                        cv2.imshow('Camera Test', frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    except:
                        # No display available, continue without showing
                        pass
                else:
                    logger.warning("Failed to capture frame")
                
                time.sleep(0.1)  # Limit to ~10 FPS for testing
            
            elapsed_time = time.time() - start_time
            fps = frame_count / elapsed_time
            logger.info(f"Test completed: {frame_count} frames in {elapsed_time:.2f}s ({fps:.2f} FPS)")
            
    except Exception as e:
        logger.error(f"Camera test failed: {e}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Run camera test when module is executed directly
    test_camera()