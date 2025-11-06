"""
Unit tests for debug utilities.

Tests debug visualization, performance monitoring, and logging functionality.
"""

import unittest
import numpy as np
import tempfile
import os
import json
from unittest.mock import Mock, patch
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from simple_line_follower.debug_utils import DebugVisualizer, PerformanceMonitor, setup_logging


class TestDebugVisualizer(unittest.TestCase):
    """Test cases for DebugVisualizer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_config = {
            'debug': {
                'show_processed_image': True,
                'show_detected_line': True,
                'save_debug_frames': False,
                'debug_frame_interval': 1
            },
            'detection': {
                'roi_strategy': 'rectangular',
                'roi_height_ratio': 0.6
            }
        }
        
        self.visualizer = DebugVisualizer(self.test_config)
        
        # Create test frames
        self.test_frame = np.ones((480, 640, 3), dtype=np.uint8) * 255
        self.processed_frame = np.zeros((480, 640), dtype=np.uint8)
        
        # Create test detection result
        self.detection_result = {
            'line_detected': True,
            'angle': 15.5,
            'line_center': (320, 240),
            'confidence': 0.85
        }
        
        self.performance_info = {
            'processing_time_ms': 45.2,
            'fps': 22.1,
            'total_frames': 150
        }
    
    def test_initialization(self):
        """Test DebugVisualizer initialization."""
        self.assertIsNotNone(self.visualizer)
        self.assertTrue(self.visualizer.show_processed)
        self.assertTrue(self.visualizer.show_detected_line)
        self.assertFalse(self.visualizer.save_debug_frames)
        self.assertEqual(self.visualizer.debug_frame_interval, 1)
    
    def test_create_debug_frame(self):
        """Test debug frame creation."""
        debug_frame = self.visualizer.create_debug_frame(
            self.test_frame, self.processed_frame, 
            self.detection_result, self.performance_info
        )
        
        # Check output properties
        self.assertEqual(debug_frame.shape, self.test_frame.shape)
        self.assertEqual(debug_frame.dtype, np.uint8)
        
        # Frame should be modified (not identical to original)
        self.assertFalse(np.array_equal(debug_frame, self.test_frame))
    
    def test_create_debug_frame_no_line(self):
        """Test debug frame creation when no line is detected."""
        no_line_result = {
            'line_detected': False,
            'angle': 0.0,
            'line_center': None,
            'confidence': 0.0
        }
        
        debug_frame = self.visualizer.create_debug_frame(
            self.test_frame, self.processed_frame, 
            no_line_result, self.performance_info
        )
        
        self.assertEqual(debug_frame.shape, self.test_frame.shape)
        self.assertEqual(debug_frame.dtype, np.uint8)
    
    def test_draw_roi_boundary_rectangular(self):
        """Test drawing rectangular ROI boundary."""
        frame = self.test_frame.copy()
        self.visualizer._draw_roi_boundary(frame, 480, 640)
        
        # Frame should be modified
        self.assertFalse(np.array_equal(frame, self.test_frame))
    
    def test_draw_roi_boundary_trapezoidal(self):
        """Test drawing trapezoidal ROI boundary."""
        # Change config to trapezoidal
        self.visualizer.config['detection']['roi_strategy'] = 'trapezoidal'
        
        frame = self.test_frame.copy()
        self.visualizer._draw_roi_boundary(frame, 480, 640)
        
        # Frame should be modified
        self.assertFalse(np.array_equal(frame, self.test_frame))
    
    def test_draw_frame_center(self):
        """Test drawing frame center line."""
        frame = self.test_frame.copy()
        self.visualizer._draw_frame_center(frame, 640, 480)
        
        # Check that center line was drawn (should have some non-white pixels)
        center_x = 320
        center_column = frame[:, center_x, :]
        
        # Should have some non-white pixels in center column
        self.assertTrue(np.any(center_column < 255))
    
    def test_draw_line_detection(self):
        """Test drawing line detection visualization."""
        frame = self.test_frame.copy()
        self.visualizer._draw_line_detection(frame, self.detection_result)
        
        # Frame should be modified around line center
        line_center = self.detection_result['line_center']
        region = frame[line_center[1]-20:line_center[1]+20, 
                      line_center[0]-20:line_center[0]+20, :]
        
        # Should have some non-white pixels in the region
        self.assertTrue(np.any(region < 255))
    
    def test_draw_steering_visualization(self):
        """Test drawing steering angle visualization."""
        frame = self.test_frame.copy()
        self.visualizer._draw_steering_visualization(
            frame, self.detection_result, 640, 480
        )
        
        # Frame should be modified
        self.assertFalse(np.array_equal(frame, self.test_frame))
    
    def test_add_text_overlay(self):
        """Test adding text overlay."""
        frame = self.test_frame.copy()
        self.visualizer._add_text_overlay(
            frame, self.detection_result, self.performance_info
        )
        
        # Frame should be modified (text overlay added)
        self.assertFalse(np.array_equal(frame, self.test_frame))
        
        # Check that overlay region is darker (text background)
        overlay_region = frame[10:200, 10:300, :]
        self.assertTrue(np.any(overlay_region < 255))
    
    def test_create_multi_panel_view(self):
        """Test creating multi-panel view."""
        debug_frame = self.test_frame.copy()
        
        multi_panel = self.visualizer._create_multi_panel_view(
            debug_frame, self.processed_frame, self.detection_result
        )
        
        # Should return frame with same dimensions as original
        self.assertEqual(multi_panel.shape, self.test_frame.shape)
        self.assertEqual(multi_panel.dtype, np.uint8)
    
    def test_create_processing_steps_visualization(self):
        """Test creating processing steps visualization."""
        processing_steps = {
            'grayscale': np.ones((480, 640), dtype=np.uint8) * 128,
            'blurred': np.ones((480, 640), dtype=np.uint8) * 100,
            'binary': self.processed_frame,
            'cleaned': self.processed_frame,
            'roi_applied': self.processed_frame
        }
        
        steps_viz = self.visualizer.create_processing_steps_visualization(
            self.test_frame, processing_steps
        )
        
        # Should return frame with same dimensions as original
        self.assertEqual(steps_viz.shape, self.test_frame.shape)
        self.assertEqual(steps_viz.dtype, np.uint8)
    
    @patch('os.makedirs')
    @patch('cv2.imwrite')
    def test_save_debug_frame(self, mock_imwrite, mock_makedirs):
        """Test saving debug frames."""
        # Enable frame saving
        self.visualizer.save_debug_frames = True
        self.visualizer.debug_dir = "test_debug_dir"
        
        debug_frame = self.test_frame.copy()
        
        self.visualizer._save_debug_frame(debug_frame, self.detection_result)
        
        # Should have called imwrite
        mock_imwrite.assert_called()
    
    def test_color_definitions(self):
        """Test that color definitions are valid."""
        colors = self.visualizer.colors
        
        # Check that all colors are defined
        required_colors = ['line_center', 'steering_arrow', 'roi_boundary', 
                          'frame_center', 'text', 'background']
        
        for color_name in required_colors:
            self.assertIn(color_name, colors)
            
            # Check that color is valid BGR tuple
            color = colors[color_name]
            self.assertIsInstance(color, tuple)
            self.assertEqual(len(color), 3)
            
            # Check that values are in valid range
            for value in color:
                self.assertGreaterEqual(value, 0)
                self.assertLessEqual(value, 255)


class TestPerformanceMonitor(unittest.TestCase):
    """Test cases for PerformanceMonitor class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_config = {
            'performance': {
                'enable_profiling': True,
                'processing_timeout': 100
            }
        }
        
        self.monitor = PerformanceMonitor(self.test_config)
    
    def test_initialization(self):
        """Test PerformanceMonitor initialization."""
        self.assertIsNotNone(self.monitor)
        self.assertTrue(self.monitor.enable_profiling)
        self.assertEqual(self.monitor.perf_config['processing_timeout'], 100)
        self.assertEqual(self.monitor.total_frames, 0)
        self.assertEqual(self.monitor.detection_success_count, 0)
    
    def test_frame_timing(self):
        """Test frame timing functionality."""
        import time
        
        # Start timing
        start_time = self.monitor.start_frame_timing()
        self.assertIsInstance(start_time, float)
        
        # Simulate some processing time
        time.sleep(0.01)  # 10ms
        
        # End timing
        detection_result = {'line_detected': True}
        perf_info = self.monitor.end_frame_timing(start_time, detection_result)
        
        # Check performance info
        self.assertIn('processing_time_ms', perf_info)
        self.assertIn('fps', perf_info)
        self.assertIn('total_frames', perf_info)
        self.assertIn('detection_success_rate', perf_info)
        
        # Processing time should be reasonable
        self.assertGreater(perf_info['processing_time_ms'], 5)  # At least 5ms
        self.assertLess(perf_info['processing_time_ms'], 100)   # Less than 100ms
        
        # Counters should be updated
        self.assertEqual(self.monitor.total_frames, 1)
        self.assertEqual(self.monitor.detection_success_count, 1)
    
    def test_multiple_frame_timing(self):
        """Test timing multiple frames."""
        import time
        
        # Process multiple frames
        for i in range(5):
            start_time = self.monitor.start_frame_timing()
            time.sleep(0.005)  # 5ms
            
            detection_result = {'line_detected': i % 2 == 0}  # Alternate success/failure
            perf_info = self.monitor.end_frame_timing(start_time, detection_result)
        
        # Check final state
        self.assertEqual(self.monitor.total_frames, 5)
        self.assertEqual(self.monitor.detection_success_count, 3)  # 3 out of 5 successful
        
        # Check success rate
        final_perf = self.monitor.end_frame_timing(time.time(), {'line_detected': False})
        self.assertAlmostEqual(final_perf['detection_success_rate'], 3/6, places=2)
    
    def test_performance_summary(self):
        """Test performance summary generation."""
        import time
        
        # Process some frames first
        for i in range(3):
            start_time = self.monitor.start_frame_timing()
            time.sleep(0.01)
            detection_result = {'line_detected': True}
            self.monitor.end_frame_timing(start_time, detection_result)
        
        summary = self.monitor.get_performance_summary()
        
        # Check summary structure
        self.assertEqual(summary['status'], 'active')
        self.assertEqual(summary['total_frames'], 3)
        self.assertEqual(summary['detection_success_count'], 3)
        self.assertEqual(summary['detection_success_rate'], 1.0)
        
        self.assertIn('avg_processing_time_ms', summary)
        self.assertIn('min_processing_time_ms', summary)
        self.assertIn('max_processing_time_ms', summary)
        self.assertIn('avg_fps', summary)
        self.assertIn('uptime_seconds', summary)
    
    def test_performance_summary_no_data(self):
        """Test performance summary with no data."""
        summary = self.monitor.get_performance_summary()
        self.assertEqual(summary['status'], 'no_data')
    
    def test_processing_timeout_warning(self):
        """Test processing timeout warning."""
        import time
        
        # Simulate slow processing
        start_time = time.time() - 0.15  # 150ms ago (exceeds 100ms timeout)
        
        with patch.object(self.monitor.logger, 'warning') as mock_warning:
            detection_result = {'line_detected': True}
            perf_info = self.monitor.end_frame_timing(start_time, detection_result)
            
            # Should have logged warning
            mock_warning.assert_called()
            
            # Processing time should reflect the delay
            self.assertGreater(perf_info['processing_time_ms'], 100)
    
    def test_log_performance_summary(self):
        """Test logging performance summary."""
        import time
        
        # Process some frames
        for i in range(2):
            start_time = self.monitor.start_frame_timing()
            time.sleep(0.01)
            detection_result = {'line_detected': True}
            self.monitor.end_frame_timing(start_time, detection_result)
        
        # Test logging
        with patch.object(self.monitor.logger, 'info') as mock_info:
            self.monitor.log_performance_summary()
            mock_info.assert_called()


class TestDebugUtilityFunctions(unittest.TestCase):
    """Test utility functions in debug_utils module."""
    
    def test_setup_logging(self):
        """Test logging setup function."""
        test_config = {
            'debug': {
                'log_level': 'DEBUG'
            }
        }
        
        # Should not raise exception
        setup_logging(test_config)
        
        # Test with invalid log level
        invalid_config = {
            'debug': {
                'log_level': 'INVALID'
            }
        }
        
        # Should fall back to INFO level
        setup_logging(invalid_config)
    
    def test_create_debug_session(self):
        """Test debug session creation."""
        from simple_line_follower.debug_utils import create_debug_session
        
        test_config = {
            'debug': {
                'show_detected_line': True,
                'log_level': 'INFO'
            },
            'performance': {
                'enable_profiling': True
            }
        }
        
        visualizer, monitor = create_debug_session(test_config)
        
        self.assertIsInstance(visualizer, DebugVisualizer)
        self.assertIsInstance(monitor, PerformanceMonitor)


class TestDebugUtilsIntegration(unittest.TestCase):
    """Integration tests for debug utilities."""
    
    def test_full_debug_pipeline(self):
        """Test complete debug pipeline with visualizer and monitor."""
        config = {
            'debug': {
                'show_processed_image': True,
                'show_detected_line': True,
                'save_debug_frames': False
            },
            'detection': {
                'roi_strategy': 'trapezoidal',
                'roi_height_ratio': 0.6
            },
            'performance': {
                'enable_profiling': True,
                'processing_timeout': 100
            }
        }
        
        visualizer = DebugVisualizer(config)
        monitor = PerformanceMonitor(config)
        
        # Create test data
        test_frame = np.ones((480, 640, 3), dtype=np.uint8) * 255
        processed_frame = np.zeros((480, 640), dtype=np.uint8)
        
        # Simulate processing
        import time
        start_time = monitor.start_frame_timing()
        time.sleep(0.01)  # Simulate processing
        
        detection_result = {
            'line_detected': True,
            'angle': 12.5,
            'line_center': (320, 240),
            'confidence': 0.9
        }
        
        perf_info = monitor.end_frame_timing(start_time, detection_result)
        
        # Create debug visualization
        debug_frame = visualizer.create_debug_frame(
            test_frame, processed_frame, detection_result, perf_info
        )
        
        # Verify results
        self.assertIsNotNone(debug_frame)
        self.assertEqual(debug_frame.shape, test_frame.shape)
        self.assertGreater(perf_info['processing_time_ms'], 0)
        self.assertEqual(perf_info['total_frames'], 1)


if __name__ == '__main__':
    unittest.main()