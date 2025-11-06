"""
Unit tests for CameraInterface class.

Tests camera initialization, frame capture, and error handling.
"""

import unittest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from simple_line_follower import CameraInterface


class TestCameraInterface(unittest.TestCase):
    """Test cases for CameraInterface class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.camera = CameraInterface(device_id=0, width=640, height=480, fps=30)
    
    def test_initialization(self):
        """Test CameraInterface initialization."""
        # Test default initialization
        camera1 = CameraInterface()
        self.assertEqual(camera1.device_id, 0)
        self.assertEqual(camera1.width, 640)
        self.assertEqual(camera1.height, 480)
        self.assertEqual(camera1.fps, 30)
        self.assertFalse(camera1.is_opened)
        
        # Test custom initialization
        camera2 = CameraInterface(device_id=1, width=800, height=600, fps=25)
        self.assertEqual(camera2.device_id, 1)
        self.assertEqual(camera2.width, 800)
        self.assertEqual(camera2.height, 600)
        self.assertEqual(camera2.fps, 25)
    
    @patch('cv2.VideoCapture')
    def test_open_camera_success(self, mock_video_capture):
        """Test successful camera opening."""
        # Mock successful camera opening
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.side_effect = [640, 480, 30.0]  # width, height, fps
        mock_cap.read.return_value = (True, np.ones((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_cap
        
        success = self.camera.open_camera()
        
        self.assertTrue(success)
        self.assertTrue(self.camera.is_opened)
        self.assertIsNotNone(self.camera.cap)
        
        # Verify camera was configured
        mock_cap.set.assert_any_call(3, 640)  # CAP_PROP_FRAME_WIDTH
        mock_cap.set.assert_any_call(4, 480)  # CAP_PROP_FRAME_HEIGHT
        mock_cap.set.assert_any_call(5, 30)   # CAP_PROP_FPS
    
    @patch('cv2.VideoCapture')
    def test_open_camera_failure(self, mock_video_capture):
        """Test camera opening failure."""
        # Mock failed camera opening
        mock_cap = Mock()
        mock_cap.isOpened.return_value = False
        mock_video_capture.return_value = mock_cap
        
        success = self.camera.open_camera()
        
        self.assertFalse(success)
        self.assertFalse(self.camera.is_opened)
    
    @patch('cv2.VideoCapture')
    def test_open_camera_test_frame_failure(self, mock_video_capture):
        """Test camera opening with test frame failure."""
        # Mock camera that opens but fails test frame
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.side_effect = [640, 480, 30.0]
        mock_cap.read.return_value = (False, None)  # Test frame fails
        mock_video_capture.return_value = mock_cap
        
        success = self.camera.open_camera()
        
        self.assertFalse(success)
        self.assertFalse(self.camera.is_opened)
    
    def test_capture_frame_camera_not_opened(self):
        """Test frame capture when camera is not opened."""
        frame = self.camera.capture_frame()
        self.assertIsNone(frame)
    
    @patch('cv2.VideoCapture')
    def test_capture_frame_success(self, mock_video_capture):
        """Test successful frame capture."""
        # Setup mock camera
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.side_effect = [640, 480, 30.0]
        
        # Mock successful frame capture
        test_frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
        mock_cap.read.side_effect = [
            (True, test_frame),  # Test frame during open
            (True, test_frame)   # Actual frame capture
        ]
        mock_video_capture.return_value = mock_cap
        
        # Open camera and capture frame
        self.camera.open_camera()
        frame = self.camera.capture_frame()
        
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (480, 640, 3))
        np.testing.assert_array_equal(frame, test_frame)
    
    @patch('cv2.VideoCapture')
    def test_capture_frame_failure(self, mock_video_capture):
        """Test frame capture failure."""
        # Setup mock camera
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.side_effect = [640, 480, 30.0]
        mock_cap.read.side_effect = [
            (True, np.ones((480, 640, 3), dtype=np.uint8)),  # Test frame during open
            (False, None)  # Failed frame capture
        ]
        mock_video_capture.return_value = mock_cap
        
        # Open camera and try to capture frame
        self.camera.open_camera()
        frame = self.camera.capture_frame()
        
        self.assertIsNone(frame)
    
    @patch('cv2.VideoCapture')
    def test_capture_frame_empty_frame(self, mock_video_capture):
        """Test capture of empty frame."""
        # Setup mock camera
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.side_effect = [640, 480, 30.0]
        
        # Mock empty frame
        empty_frame = np.array([])
        mock_cap.read.side_effect = [
            (True, np.ones((480, 640, 3), dtype=np.uint8)),  # Test frame during open
            (True, empty_frame)  # Empty frame
        ]
        mock_video_capture.return_value = mock_cap
        
        # Open camera and capture frame
        self.camera.open_camera()
        frame = self.camera.capture_frame()
        
        self.assertIsNone(frame)
    
    @patch('cv2.VideoCapture')
    def test_get_camera_info_opened(self, mock_video_capture):
        """Test getting camera info when camera is opened."""
        # Setup mock camera
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.side_effect = [640, 480, 30.0, 640, 480, 30.0]  # Setup + info calls
        mock_cap.read.return_value = (True, np.ones((480, 640, 3), dtype=np.uint8))
        mock_cap.getBackendName.return_value = "V4L2"
        mock_video_capture.return_value = mock_cap
        
        # Open camera and get info
        self.camera.open_camera()
        info = self.camera.get_camera_info()
        
        self.assertEqual(info['device_id'], 0)
        self.assertEqual(info['status'], 'open')
        self.assertEqual(info['width'], 640)
        self.assertEqual(info['height'], 480)
        self.assertEqual(info['fps'], 30.0)
        self.assertEqual(info['backend'], 'V4L2')
    
    def test_get_camera_info_closed(self):
        """Test getting camera info when camera is closed."""
        info = self.camera.get_camera_info()
        
        self.assertEqual(info['device_id'], 0)
        self.assertEqual(info['status'], 'closed')
        self.assertEqual(info['width'], 640)
        self.assertEqual(info['height'], 480)
        self.assertEqual(info['fps'], 30)
    
    @patch('cv2.VideoCapture')
    def test_get_camera_info_error(self, mock_video_capture):
        """Test getting camera info with error."""
        # Setup mock camera that raises exception
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.side_effect = [640, 480, 30.0]  # Setup calls
        mock_cap.read.return_value = (True, np.ones((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_cap
        
        # Open camera
        self.camera.open_camera()
        
        # Make get() raise exception for info calls
        mock_cap.get.side_effect = Exception("Test error")
        
        info = self.camera.get_camera_info()
        
        self.assertEqual(info['status'], 'error')
        self.assertIn('error', info)
    
    @patch('cv2.VideoCapture')
    def test_close_camera(self, mock_video_capture):
        """Test camera closing."""
        # Setup and open mock camera
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.side_effect = [640, 480, 30.0]
        mock_cap.read.return_value = (True, np.ones((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_cap
        
        # Open and close camera
        self.camera.open_camera()
        self.assertTrue(self.camera.is_opened)
        
        self.camera.close_camera()
        
        self.assertFalse(self.camera.is_opened)
        self.assertIsNone(self.camera.cap)
        mock_cap.release.assert_called_once()
    
    def test_close_camera_not_opened(self):
        """Test closing camera when it's not opened."""
        # Should not raise exception
        self.camera.close_camera()
        self.assertFalse(self.camera.is_opened)
    
    @patch('cv2.VideoCapture')
    def test_context_manager_success(self, mock_video_capture):
        """Test using CameraInterface as context manager successfully."""
        # Setup mock camera
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.side_effect = [640, 480, 30.0]
        mock_cap.read.return_value = (True, np.ones((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_cap
        
        # Use as context manager
        with self.camera as cam:
            self.assertIs(cam, self.camera)
            self.assertTrue(self.camera.is_opened)
        
        # Should be closed after context
        self.assertFalse(self.camera.is_opened)
        mock_cap.release.assert_called_once()
    
    @patch('cv2.VideoCapture')
    def test_context_manager_failure(self, mock_video_capture):
        """Test context manager when camera opening fails."""
        # Setup mock camera that fails to open
        mock_cap = Mock()
        mock_cap.isOpened.return_value = False
        mock_video_capture.return_value = mock_cap
        
        # Should raise RuntimeError
        with self.assertRaises(RuntimeError):
            with self.camera as cam:
                pass
    
    @patch('cv2.VideoCapture')
    def test_capture_frame_exception_handling(self, mock_video_capture):
        """Test exception handling in frame capture."""
        # Setup mock camera
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.side_effect = [640, 480, 30.0]
        mock_cap.read.side_effect = [
            (True, np.ones((480, 640, 3), dtype=np.uint8)),  # Test frame during open
            Exception("Test exception")  # Exception during capture
        ]
        mock_video_capture.return_value = mock_cap
        
        # Open camera and try to capture frame
        self.camera.open_camera()
        frame = self.camera.capture_frame()
        
        self.assertIsNone(frame)
    
    @patch('cv2.VideoCapture')
    def test_open_camera_exception_handling(self, mock_video_capture):
        """Test exception handling in camera opening."""
        # Make VideoCapture raise exception
        mock_video_capture.side_effect = Exception("Test exception")
        
        success = self.camera.open_camera()
        
        self.assertFalse(success)
        self.assertFalse(self.camera.is_opened)


class TestCameraInterfaceIntegration(unittest.TestCase):
    """Integration tests for CameraInterface."""
    
    @patch('cv2.VideoCapture')
    def test_multiple_frame_capture(self, mock_video_capture):
        """Test capturing multiple frames in sequence."""
        # Setup mock camera
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        mock_cap.get.side_effect = [640, 480, 30.0]
        
        # Create different frames for each capture
        frames = [
            np.ones((480, 640, 3), dtype=np.uint8) * 100,
            np.ones((480, 640, 3), dtype=np.uint8) * 150,
            np.ones((480, 640, 3), dtype=np.uint8) * 200
        ]
        
        mock_cap.read.side_effect = [
            (True, frames[0]),  # Test frame during open
            (True, frames[0]),  # First capture
            (True, frames[1]),  # Second capture
            (True, frames[2])   # Third capture
        ]
        mock_video_capture.return_value = mock_cap
        
        camera = CameraInterface()
        
        # Open camera and capture multiple frames
        camera.open_camera()
        
        captured_frames = []
        for i in range(3):
            frame = camera.capture_frame()
            self.assertIsNotNone(frame)
            captured_frames.append(frame)
        
        # Verify frames are different
        self.assertFalse(np.array_equal(captured_frames[0], captured_frames[1]))
        self.assertFalse(np.array_equal(captured_frames[1], captured_frames[2]))
        
        camera.close_camera()
    
    @patch('cv2.VideoCapture')
    def test_camera_configuration_verification(self, mock_video_capture):
        """Test that camera configuration is properly applied."""
        # Setup mock camera with specific return values
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.set.return_value = True
        
        # Return different values than requested to test verification
        mock_cap.get.side_effect = [800, 600, 25.0]  # Different from requested 640x480@30
        mock_cap.read.return_value = (True, np.ones((600, 800, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_cap
        
        camera = CameraInterface(width=640, height=480, fps=30)
        camera.open_camera()
        
        info = camera.get_camera_info()
        
        # Should report actual camera values, not requested values
        self.assertEqual(info['width'], 800)
        self.assertEqual(info['height'], 600)
        self.assertEqual(info['fps'], 25.0)
        
        camera.close_camera()


if __name__ == '__main__':
    unittest.main()