"""
Unit tests for LineDetector class.

Tests core line detection functionality, angle calculation, and ROI processing.
"""

import unittest
import numpy as np
import cv2
import tempfile
import os
from unittest.mock import Mock, patch
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from simple_line_follower import LineDetector, ConfigManager


class TestLineDetector(unittest.TestCase):
    """Test cases for LineDetector class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create test configuration
        self.test_config = {
            'detection': {
                'blur_kernel_size': 5,
                'binary_threshold': 127,
                'min_contour_area': 100,
                'roi_height_ratio': 0.6,
                'roi_strategy': 'rectangular',
                'angle_smoothing_factor': 0.3
            },
            'debug': {
                'show_detected_line': False,
                'show_processed_image': False
            },
            'performance': {
                'enable_profiling': False
            }
        }
        
        # Create detector instance
        self.detector = LineDetector(self.test_config)
        
        # Create test images
        self.test_image_straight = self._create_test_image_straight_line()
        self.test_image_angled = self._create_test_image_angled_line()
        self.test_image_no_line = self._create_test_image_no_line()
    
    def _create_test_image_straight_line(self, width=640, height=480):
        """Create test image with straight vertical line."""
        image = np.ones((height, width, 3), dtype=np.uint8) * 255
        cv2.line(image, (width//2, 100), (width//2, height-100), (0, 0, 0), 8)
        return image
    
    def _create_test_image_angled_line(self, width=640, height=480, angle_deg=15):
        """Create test image with angled line."""
        image = np.ones((height, width, 3), dtype=np.uint8) * 255
        
        center_x, center_y = width // 2, height // 2
        length = min(width, height) // 3
        
        angle_rad = np.radians(angle_deg)
        dx = int(length * np.sin(angle_rad))
        dy = int(length * np.cos(angle_rad))
        
        start_point = (center_x - dx, center_y + dy)
        end_point = (center_x + dx, center_y - dy)
        
        cv2.line(image, start_point, end_point, (0, 0, 0), 8)
        return image
    
    def _create_test_image_no_line(self, width=640, height=480):
        """Create test image with no line."""
        image = np.ones((height, width, 3), dtype=np.uint8) * 255
        # Add some noise but no line
        cv2.circle(image, (width//4, height//4), 20, (128, 128, 128), -1)
        cv2.rectangle(image, (width//2, height//2), (width//2 + 50, height//2 + 50), (128, 128, 128), -1)
        return image
    
    def test_initialization(self):
        """Test LineDetector initialization."""
        # Test with dictionary config
        detector1 = LineDetector(self.test_config)
        self.assertIsNotNone(detector1)
        self.assertEqual(detector1.blur_kernel_size, 5)
        self.assertEqual(detector1.binary_threshold, 127)
        
        # Test with ConfigManager
        config_manager = ConfigManager()
        detector2 = LineDetector(config_manager)
        self.assertIsNotNone(detector2)
        
        # Test with None config (should use defaults)
        detector3 = LineDetector(None)
        self.assertIsNotNone(detector3)
    
    def test_frame_validation(self):
        """Test input frame validation."""
        # Valid frame
        valid_frame = np.ones((480, 640, 3), dtype=np.uint8) * 255
        self.assertTrue(self.detector._validate_frame(valid_frame))
        
        # Invalid frames
        self.assertFalse(self.detector._validate_frame(None))
        self.assertFalse(self.detector._validate_frame(np.array([])))
        self.assertFalse(self.detector._validate_frame(np.ones((480, 640), dtype=np.uint8)))  # Wrong dimensions
        self.assertFalse(self.detector._validate_frame("not an array"))
    
    def test_preprocess_frame(self):
        """Test frame preprocessing."""
        processed = self.detector.preprocess_frame(self.test_image_straight)
        
        # Check output properties
        self.assertEqual(len(processed.shape), 2)  # Should be grayscale
        self.assertEqual(processed.dtype, np.uint8)
        self.assertEqual(processed.shape[:2], self.test_image_straight.shape[:2])
        
        # Check that line pixels are white (255) in binary image
        # (since we use THRESH_BINARY_INV)
        center_x = processed.shape[1] // 2
        center_y = processed.shape[0] // 2
        
        # There should be some white pixels where the line is
        line_region = processed[center_y-50:center_y+50, center_x-10:center_x+10]
        self.assertGreater(np.sum(line_region == 255), 0)
    
    def test_roi_processing(self):
        """Test region of interest processing."""
        # Test rectangular ROI
        self.detector.roi_strategy = 'rectangular'
        roi_frame = self.detector._apply_roi(self.test_image_straight)
        
        # Check that top portion is masked out (should be black)
        height = roi_frame.shape[0]
        roi_top = int(height * (1 - self.detector.roi_height_ratio))
        
        # Top region should be mostly black
        top_region = roi_frame[:roi_top, :]
        self.assertLess(np.mean(top_region), 50)  # Should be mostly dark
        
        # Test trapezoidal ROI
        self.detector.roi_strategy = 'trapezoidal'
        trap_roi = self.detector._apply_trapezoidal_roi(self.test_image_straight)
        self.assertEqual(trap_roi.shape, self.test_image_straight.shape)
        
        # Test ROI mask creation
        mask = self.detector._create_roi_mask((480, 640), 'rectangular')
        self.assertEqual(mask.shape, (480, 640))
        self.assertEqual(mask.dtype, np.uint8)
    
    def test_angle_calculation_basic(self):
        """Test basic angle calculation method."""
        width, height = 640, 480
        
        # Test center line (should be 0 degrees)
        center_angle = self.detector._calculate_basic_angle(width//2, height//2, width, height)
        self.assertAlmostEqual(center_angle, 0.0, places=1)
        
        # Test right offset (should be positive angle)
        right_angle = self.detector._calculate_basic_angle(width//2 + 100, height//2, width, height)
        self.assertGreater(right_angle, 0)
        
        # Test left offset (should be negative angle)
        left_angle = self.detector._calculate_basic_angle(width//2 - 100, height//2, width, height)
        self.assertLess(left_angle, 0)
    
    def test_angle_calculation_perspective(self):
        """Test perspective-corrected angle calculation."""
        width, height = 640, 480
        
        # Test perspective correction
        perspective_angle = self.detector._calculate_perspective_corrected_angle(
            width//2 + 50, height//2, width, height
        )
        
        # Should return a reasonable angle
        self.assertGreater(perspective_angle, -90)
        self.assertLess(perspective_angle, 90)
    
    def test_angle_calculation_distance_weighted(self):
        """Test distance-weighted angle calculation."""
        width, height = 640, 480
        
        # Test distance weighting
        distance_angle = self.detector._calculate_distance_weighted_angle(
            width//2 + 50, height//2, width, height
        )
        
        # Should return a reasonable angle
        self.assertGreater(distance_angle, -90)
        self.assertLess(distance_angle, 90)
    
    def test_angle_combination(self):
        """Test angle combination method."""
        angle_basic = 10.0
        angle_perspective = 12.0
        angle_distance = 8.0
        
        combined = self.detector._combine_angle_calculations(
            angle_basic, angle_perspective, angle_distance
        )
        
        # Combined angle should be weighted average
        expected = 0.5 * angle_basic + 0.3 * angle_perspective + 0.2 * angle_distance
        self.assertAlmostEqual(combined, expected, places=2)
    
    def test_angle_smoothing(self):
        """Test angle smoothing."""
        # Set previous angle
        self.detector.last_valid_angle = 10.0
        
        # Test smoothing
        current_angle = 20.0
        smoothed = self.detector._apply_angle_smoothing(current_angle)
        
        # Smoothed angle should be between previous and current
        self.assertGreater(smoothed, 10.0)
        self.assertLess(smoothed, 20.0)
        
        # Test without previous angle
        self.detector.last_valid_angle = None
        smoothed_no_prev = self.detector._apply_angle_smoothing(current_angle)
        self.assertEqual(smoothed_no_prev, current_angle)
    
    def test_angle_validation(self):
        """Test angle range validation."""
        # Test normal angles
        self.assertEqual(self.detector._validate_angle_range(45.0), 45.0)
        self.assertEqual(self.detector._validate_angle_range(-30.0), -30.0)
        
        # Test clamping
        self.assertEqual(self.detector._validate_angle_range(100.0), 90.0)
        self.assertEqual(self.detector._validate_angle_range(-100.0), -90.0)
        
        # Test rounding
        self.assertEqual(self.detector._validate_angle_range(45.67), 45.7)
    
    def test_contour_detection(self):
        """Test contour-based line detection."""
        processed_frame = self.detector.preprocess_frame(self.test_image_straight)
        
        contour_result = self.detector._detect_line_by_contours(processed_frame)
        
        # Should detect line
        self.assertIsNotNone(contour_result[0])  # line_pixels
        self.assertIsNotNone(contour_result[1])  # line_center
        
        # Line center should be approximately in the middle
        line_center = contour_result[1]
        self.assertAlmostEqual(line_center[0], 320, delta=50)  # X coordinate
    
    def test_skeleton_detection(self):
        """Test skeleton-based line detection."""
        processed_frame = self.detector.preprocess_frame(self.test_image_straight)
        
        skeleton_result = self.detector._detect_line_by_skeleton(processed_frame)
        
        # May or may not detect depending on line thickness
        # Just test that it doesn't crash and returns proper format
        if skeleton_result[0] is not None:
            self.assertIsNotNone(skeleton_result[1])  # line_center
    
    def test_centroid_detection(self):
        """Test centroid-based line detection."""
        processed_frame = self.detector.preprocess_frame(self.test_image_straight)
        
        centroid_result = self.detector._detect_line_by_centroid(processed_frame)
        
        # Should detect line
        self.assertIsNotNone(centroid_result[0])  # line_pixels
        self.assertIsNotNone(centroid_result[1])  # line_center
    
    def test_hough_detection(self):
        """Test Hough line detection."""
        processed_frame = self.detector.preprocess_frame(self.test_image_straight)
        
        hough_result = self.detector._detect_line_by_hough(processed_frame)
        
        # Should detect line
        self.assertIsNotNone(hough_result[0])  # line_segments
        self.assertIsNotNone(hough_result[1])  # line_center
    
    def test_full_detection_straight_line(self):
        """Test full detection pipeline with straight line."""
        result = self.detector.detect_line_angle(self.test_image_straight)
        
        # Should detect line
        self.assertTrue(result['line_detected'])
        self.assertIsNotNone(result['line_center'])
        
        # Angle should be close to 0 for straight line
        self.assertAlmostEqual(result['angle'], 0.0, delta=5.0)
        
        # Confidence should be reasonable
        self.assertGreater(result['confidence'], 0.0)
        self.assertLessEqual(result['confidence'], 1.0)
    
    def test_full_detection_angled_line(self):
        """Test full detection pipeline with angled line."""
        result = self.detector.detect_line_angle(self.test_image_angled)
        
        # Should detect line
        self.assertTrue(result['line_detected'])
        self.assertIsNotNone(result['line_center'])
        
        # Angle should be positive (line angled to the right)
        self.assertGreater(result['angle'], 0)
        self.assertLess(result['angle'], 45)  # Should be reasonable
    
    def test_full_detection_no_line(self):
        """Test full detection pipeline with no line."""
        result = self.detector.detect_line_angle(self.test_image_no_line)
        
        # Should not detect line
        self.assertFalse(result['line_detected'])
        self.assertIsNone(result['line_center'])
        self.assertEqual(result['angle'], 0.0)
        self.assertEqual(result['confidence'], 0.0)
    
    def test_confidence_calculation(self):
        """Test confidence calculation."""
        # Create mock contour
        mock_contour = np.array([[100, 100], [100, 200], [200, 200], [200, 100]])
        
        confidence = self.detector._calculate_confidence(mock_contour)
        
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)
        
        # Test with None
        confidence_none = self.detector._calculate_confidence(None)
        self.assertEqual(confidence_none, 0.0)
    
    def test_error_handling(self):
        """Test error handling in detection pipeline."""
        # Test with invalid frame
        result = self.detector.detect_line_angle(None)
        self.assertIn('error', result)
        self.assertFalse(result['line_detected'])
        
        # Test with empty frame
        empty_frame = np.array([])
        result = self.detector.detect_line_angle(empty_frame)
        self.assertIn('error', result)
        self.assertFalse(result['line_detected'])
    
    def test_adaptive_roi_state_update(self):
        """Test adaptive ROI state management."""
        # Test state update
        test_center = (320, 240)
        self.detector._update_adaptive_roi_state(test_center)
        
        self.assertEqual(self.detector.last_line_center, test_center)
        self.assertIn(test_center, self.detector.line_center_history)
        
        # Test with None
        self.detector._update_adaptive_roi_state(None)
        # Should not change last_line_center
        self.assertEqual(self.detector.last_line_center, test_center)
    
    def test_roi_info(self):
        """Test ROI information retrieval."""
        info = self.detector._get_roi_info((480, 640))
        
        self.assertIn('strategy', info)
        self.assertIn('height_ratio', info)
        self.assertIn('frame_size', info)
        self.assertEqual(info['frame_size'], (640, 480))
    
    def test_create_error_result(self):
        """Test error result creation."""
        error_msg = "Test error"
        result = self.detector._create_error_result(error_msg)
        
        self.assertEqual(result['error'], error_msg)
        self.assertFalse(result['line_detected'])
        self.assertEqual(result['angle'], 0.0)
        self.assertEqual(result['confidence'], 0.0)
        self.assertIsNone(result['line_center'])


class TestLineDetectorIntegration(unittest.TestCase):
    """Integration tests for LineDetector with different configurations."""
    
    def setUp(self):
        """Set up integration test fixtures."""
        self.base_config = {
            'detection': {
                'blur_kernel_size': 5,
                'binary_threshold': 127,
                'min_contour_area': 100,
                'roi_height_ratio': 0.6
            },
            'debug': {'show_detected_line': False},
            'performance': {'enable_profiling': False}
        }
    
    def test_different_roi_strategies(self):
        """Test detection with different ROI strategies."""
        test_image = self._create_test_image()
        
        strategies = ['rectangular', 'trapezoidal', 'adaptive']
        
        for strategy in strategies:
            with self.subTest(strategy=strategy):
                config = self.base_config.copy()
                config['detection']['roi_strategy'] = strategy
                
                detector = LineDetector(config)
                result = detector.detect_line_angle(test_image)
                
                # Should detect line with any strategy
                self.assertTrue(result['line_detected'], f"Failed with {strategy} ROI")
    
    def test_different_thresholds(self):
        """Test detection with different binary thresholds."""
        test_image = self._create_test_image()
        
        thresholds = [100, 127, 150, 180]
        
        for threshold in thresholds:
            with self.subTest(threshold=threshold):
                config = self.base_config.copy()
                config['detection']['binary_threshold'] = threshold
                
                detector = LineDetector(config)
                result = detector.detect_line_angle(test_image)
                
                # Should detect line with reasonable thresholds
                if 100 <= threshold <= 180:
                    self.assertTrue(result['line_detected'], f"Failed with threshold {threshold}")
    
    def test_performance_monitoring_integration(self):
        """Test integration with performance monitoring."""
        config = self.base_config.copy()
        config['performance']['enable_profiling'] = True
        
        detector = LineDetector(config)
        test_image = self._create_test_image()
        
        result = detector.detect_line_angle(test_image)
        
        # Should have performance info when profiling enabled
        self.assertIn('performance', result)
        self.assertIn('processing_time_ms', result['performance'])
    
    def _create_test_image(self):
        """Create standard test image for integration tests."""
        image = np.ones((480, 640, 3), dtype=np.uint8) * 255
        cv2.line(image, (320, 100), (320, 400), (0, 0, 0), 8)
        return image


if __name__ == '__main__':
    unittest.main()