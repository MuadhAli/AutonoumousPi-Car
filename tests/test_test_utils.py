"""
Unit tests for testing and validation utilities.

Tests synthetic data generation, accuracy testing, and validation functionality.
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

from simple_line_follower.test_utils import SyntheticDataGenerator, AccuracyTester, ValidationSuite


class TestSyntheticDataGenerator(unittest.TestCase):
    """Test cases for SyntheticDataGenerator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = SyntheticDataGenerator(width=640, height=480)
    
    def test_initialization(self):
        """Test SyntheticDataGenerator initialization."""
        self.assertEqual(self.generator.width, 640)
        self.assertEqual(self.generator.height, 480)
        
        # Test custom dimensions
        custom_gen = SyntheticDataGenerator(800, 600)
        self.assertEqual(custom_gen.width, 800)
        self.assertEqual(custom_gen.height, 600)
    
    def test_create_straight_line(self):
        """Test straight line generation."""
        x_position = 320
        image = self.generator.create_straight_line(x_position)
        
        # Check image properties
        self.assertEqual(image.shape, (480, 640, 3))
        self.assertEqual(image.dtype, np.uint8)
        
        # Check that line exists at specified position
        center_y = 240
        line_pixel = image[center_y, x_position, :]
        background_pixel = image[center_y, x_position + 50, :]
        
        # Line should be darker than background
        self.assertLess(np.mean(line_pixel), np.mean(background_pixel))
    
    def test_create_angled_line(self):
        """Test angled line generation."""
        angle = 15.0
        image = self.generator.create_angled_line(angle)
        
        # Check image properties
        self.assertEqual(image.shape, (480, 640, 3))
        self.assertEqual(image.dtype, np.uint8)
        
        # Image should contain a line (some dark pixels)
        self.assertTrue(np.any(image < 200))
    
    def test_create_curved_line(self):
        """Test curved line generation."""
        curvature = 0.02
        image = self.generator.create_curved_line(curvature)
        
        # Check image properties
        self.assertEqual(image.shape, (480, 640, 3))
        self.assertEqual(image.dtype, np.uint8)
        
        # Image should contain a line
        self.assertTrue(np.any(image < 200))
    
    def test_create_broken_line(self):
        """Test broken line generation."""
        x_position = 320
        image = self.generator.create_broken_line(x_position, gap_size=30, segment_size=40)
        
        # Check image properties
        self.assertEqual(image.shape, (480, 640, 3))
        self.assertEqual(image.dtype, np.uint8)
        
        # Should have some dark pixels (line segments)
        self.assertTrue(np.any(image < 200))
    
    def test_create_noisy_line(self):
        """Test noisy line generation."""
        x_position = 320
        noise_level = 0.2
        image = self.generator.create_noisy_line(x_position, noise_level)
        
        # Check image properties
        self.assertEqual(image.shape, (480, 640, 3))
        self.assertEqual(image.dtype, np.uint8)
        
        # Should have noise (not all pixels are pure white or black)
        unique_values = len(np.unique(image))
        self.assertGreater(unique_values, 10)  # Should have variety due to noise
    
    def test_create_multiple_lines(self):
        """Test multiple lines generation."""
        x_positions = [200, 320, 440]
        image = self.generator.create_multiple_lines(x_positions)
        
        # Check image properties
        self.assertEqual(image.shape, (480, 640, 3))
        self.assertEqual(image.dtype, np.uint8)
        
        # Check that lines exist at specified positions
        center_y = 240
        for x_pos in x_positions:
            line_pixel = image[center_y, x_pos, :]
            self.assertLess(np.mean(line_pixel), 200)  # Should be dark
    
    def test_create_multiple_lines_with_widths(self):
        """Test multiple lines with different widths."""
        x_positions = [200, 320, 440]
        line_widths = [4, 8, 12]
        image = self.generator.create_multiple_lines(x_positions, line_widths)
        
        # Check image properties
        self.assertEqual(image.shape, (480, 640, 3))
        self.assertEqual(image.dtype, np.uint8)
    
    def test_line_parameters(self):
        """Test various line parameters."""
        # Test different line widths
        thin_line = self.generator.create_straight_line(320, line_width=2)
        thick_line = self.generator.create_straight_line(320, line_width=16)
        
        self.assertEqual(thin_line.shape, thick_line.shape)
        
        # Test different colors
        white_bg = self.generator.create_straight_line(320, background_color=255, line_color=0)
        black_bg = self.generator.create_straight_line(320, background_color=0, line_color=255)
        
        # Background colors should be different
        self.assertNotEqual(np.mean(white_bg), np.mean(black_bg))
    
    @patch('cv2.imwrite')
    @patch('os.makedirs')
    def test_create_test_dataset(self, mock_makedirs, mock_imwrite):
        """Test test dataset creation."""
        temp_dir = tempfile.mkdtemp()
        
        try:
            dataset = self.generator.create_test_dataset(temp_dir, num_samples_per_type=2)
            
            # Check dataset structure
            expected_categories = ['straight_lines', 'angled_lines', 'curved_lines', 
                                 'broken_lines', 'noisy_lines', 'multiple_lines', 'no_lines']
            
            for category in expected_categories:
                self.assertIn(category, dataset)
                self.assertEqual(len(dataset[category]), 2)  # 2 samples per type
            
            # Check sample structure
            sample = dataset['straight_lines'][0]
            self.assertIn('file', sample)
            self.assertIn('x_position', sample)
            self.assertIn('expected_angle', sample)
            self.assertIn('line_type', sample)
            
            # Should have called makedirs and imwrite
            mock_makedirs.assert_called()
            self.assertGreater(mock_imwrite.call_count, 0)
            
        finally:
            # Cleanup
            if os.path.exists(temp_dir):
                import shutil
                shutil.rmtree(temp_dir)


class TestAccuracyTester(unittest.TestCase):
    """Test cases for AccuracyTester class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create mock detector
        self.mock_detector = Mock()
        self.mock_detector.detect_line_angle.return_value = {
            'line_detected': True,
            'angle': 10.0,
            'confidence': 0.8,
            'line_center': (320, 240)
        }
        
        self.tester = AccuracyTester(self.mock_detector)
        
        # Create sample dataset
        self.sample_dataset = {
            'straight_lines': [
                {
                    'file': 'test_image1.jpg',
                    'x_position': 320,
                    'expected_angle': 0.0,
                    'line_type': 'straight'
                },
                {
                    'file': 'test_image2.jpg',
                    'x_position': 400,
                    'expected_angle': 15.0,
                    'line_type': 'straight'
                }
            ],
            'no_lines': [
                {
                    'file': 'no_line1.jpg',
                    'expected_detection': False,
                    'line_type': 'none'
                }
            ]
        }
    
    def test_initialization(self):
        """Test AccuracyTester initialization."""
        self.assertEqual(self.tester.detector, self.mock_detector)
        self.assertEqual(len(self.tester.test_results), 0)
    
    @patch('cv2.imread')
    def test_test_synthetic_dataset(self, mock_imread):
        """Test synthetic dataset testing."""
        # Mock image loading
        mock_imread.return_value = np.ones((480, 640, 3), dtype=np.uint8) * 255
        
        results = self.tester.test_synthetic_dataset(self.sample_dataset)
        
        # Check results structure
        self.assertIn('total_images', results)
        self.assertIn('total_detected', results)
        self.assertIn('category_results', results)
        self.assertIn('detection_accuracy', results)
        
        # Should have processed all images
        self.assertEqual(results['total_images'], 3)  # 2 straight + 1 no_line
        
        # Check category results
        self.assertIn('straight_lines', results['category_results'])
        self.assertIn('no_lines', results['category_results'])
    
    @patch('cv2.imread')
    def test_test_synthetic_dataset_with_failures(self, mock_imread):
        """Test synthetic dataset testing with detection failures."""
        # Mock image loading
        mock_imread.return_value = np.ones((480, 640, 3), dtype=np.uint8) * 255
        
        # Mock detector to return no detection
        self.mock_detector.detect_line_angle.return_value = {
            'line_detected': False,
            'angle': 0.0,
            'confidence': 0.0,
            'line_center': None
        }
        
        results = self.tester.test_synthetic_dataset(self.sample_dataset)
        
        # Should have low detection accuracy
        self.assertLess(results['detection_accuracy'], 0.5)
    
    @patch('os.path.exists')
    @patch('os.listdir')
    @patch('cv2.imread')
    def test_test_real_images(self, mock_imread, mock_listdir, mock_exists):
        """Test real image testing."""
        # Mock file system
        mock_exists.return_value = True
        mock_listdir.return_value = ['image1.jpg', 'image2.jpg']
        mock_imread.return_value = np.ones((480, 640, 3), dtype=np.uint8) * 255
        
        # Mock Path.glob
        with patch('pathlib.Path.glob') as mock_glob:
            mock_glob.return_value = [Mock(name='image1.jpg'), Mock(name='image2.jpg')]
            
            results = self.tester.test_real_images('test_dir')
            
            # Check results
            self.assertIn('total_images', results)
            self.assertIn('detected_count', results)
            self.assertIn('detection_rate', results)
    
    def test_test_real_images_no_images(self):
        """Test real image testing with no images found."""
        with patch('pathlib.Path.glob') as mock_glob:
            mock_glob.return_value = []
            
            results = self.tester.test_real_images('empty_dir')
            
            self.assertIn('error', results)
    
    @patch('builtins.open', create=True)
    def test_generate_test_report(self, mock_open):
        """Test test report generation."""
        mock_file = Mock()
        mock_open.return_value.__enter__.return_value = mock_file
        
        test_results = {
            'total_images': 100,
            'detection_accuracy': 0.85,
            'avg_processing_time': 45.2,
            'avg_angle_error': 2.5,
            'max_angle_error': 8.1,
            'angle_accuracy': 0.92
        }
        
        self.tester.generate_test_report(test_results, 'test_report.txt')
        
        # Should have opened file for writing
        mock_open.assert_called_with('test_report.txt', 'w')
        
        # Should have written content
        self.assertGreater(mock_file.write.call_count, 0)


class TestValidationSuite(unittest.TestCase):
    """Test cases for ValidationSuite class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create mock detector
        self.mock_detector = Mock()
        self.mock_detector.detect_line_angle.return_value = {
            'line_detected': True,
            'angle': 5.0,
            'confidence': 0.9,
            'line_center': (320, 240)
        }
        
        self.validation_suite = ValidationSuite(self.mock_detector)
    
    def test_initialization(self):
        """Test ValidationSuite initialization."""
        self.assertEqual(self.validation_suite.detector, self.mock_detector)
        self.assertIsInstance(self.validation_suite.data_generator, SyntheticDataGenerator)
        self.assertIsInstance(self.validation_suite.accuracy_tester, AccuracyTester)
    
    def test_run_performance_validation(self):
        """Test performance validation."""
        results = self.validation_suite._run_performance_validation()
        
        # Check results structure
        self.assertIn('num_iterations', results)
        self.assertIn('avg_processing_time', results)
        self.assertIn('min_processing_time', results)
        self.assertIn('max_processing_time', results)
        self.assertIn('estimated_fps', results)
        self.assertIn('performance_target_met', results)
        
        # Should have run multiple iterations
        self.assertGreater(results['num_iterations'], 0)
    
    def test_test_noise_tolerance(self):
        """Test noise tolerance testing."""
        results = self.validation_suite._test_noise_tolerance()
        
        # Check results structure
        self.assertIn('results', results)
        self.assertIn('tolerance_threshold', results)
        self.assertIn('max_noise_detected', results)
        
        # Should have tested multiple noise levels
        self.assertGreater(len(results['results']), 0)
    
    def test_test_lighting_variation(self):
        """Test lighting variation testing."""
        results = self.validation_suite._test_lighting_variation()
        
        # Check results structure
        self.assertIn('results', results)
        self.assertIn('overall_detection_rate', results)
        self.assertIn('lighting_robust', results)
        
        # Should have tested multiple brightness levels
        self.assertGreater(len(results['results']), 0)
    
    def test_test_resolution_scaling(self):
        """Test resolution scaling testing."""
        results = self.validation_suite._test_resolution_scaling()
        
        # Check results structure
        self.assertIn('results', results)
        self.assertIn('resolution_scalability', results)
        
        # Should have tested multiple resolutions
        self.assertGreater(len(results['results']), 0)
    
    def test_determine_overall_status(self):
        """Test overall validation status determination."""
        # Test passing results
        passing_results = {
            'synthetic_test_results': {'detection_accuracy': 0.9},
            'performance_validation': {'performance_target_met': True},
            'robustness_test': {'lighting_variation': {'lighting_robust': True}}
        }
        
        status = self.validation_suite._determine_overall_status(passing_results)
        self.assertTrue(status)
        
        # Test failing results
        failing_results = {
            'synthetic_test_results': {'detection_accuracy': 0.5},
            'performance_validation': {'performance_target_met': False},
            'robustness_test': {'lighting_variation': {'lighting_robust': False}}
        }
        
        status = self.validation_suite._determine_overall_status(failing_results)
        self.assertFalse(status)
    
    @patch('pathlib.Path.mkdir')
    @patch('builtins.open', create=True)
    @patch('json.dump')
    def test_run_full_validation(self, mock_json_dump, mock_open, mock_mkdir):
        """Test full validation suite execution."""
        # Mock file operations
        mock_file = Mock()
        mock_open.return_value.__enter__.return_value = mock_file
        
        # Mock dataset creation
        with patch.object(self.validation_suite.data_generator, 'create_test_dataset') as mock_create_dataset:
            mock_create_dataset.return_value = {'test_category': [{'file': 'test.jpg'}]}
            
            # Mock accuracy testing
            with patch.object(self.validation_suite.accuracy_tester, 'test_synthetic_dataset') as mock_test_dataset:
                mock_test_dataset.return_value = {'detection_accuracy': 0.9}
                
                results = self.validation_suite.run_full_validation('test_output')
                
                # Check results structure
                self.assertIn('timestamp', results)
                self.assertIn('synthetic_test_results', results)
                self.assertIn('performance_validation', results)
                self.assertIn('robustness_test', results)
                
                # Should have called dataset creation and testing
                mock_create_dataset.assert_called_once()
                mock_test_dataset.assert_called_once()


class TestTestUtilsIntegration(unittest.TestCase):
    """Integration tests for test utilities."""
    
    def test_synthetic_data_with_accuracy_testing(self):
        """Test integration between synthetic data generation and accuracy testing."""
        # Create generator and mock detector
        generator = SyntheticDataGenerator(320, 240)  # Smaller for faster testing
        
        mock_detector = Mock()
        mock_detector.detect_line_angle.return_value = {
            'line_detected': True,
            'angle': 0.0,
            'confidence': 1.0,
            'line_center': (160, 120)
        }
        
        tester = AccuracyTester(mock_detector)
        
        # Create simple dataset
        temp_dir = tempfile.mkdtemp()
        
        try:
            # Create test images
            straight_image = generator.create_straight_line(160)  # Center line
            angled_image = generator.create_angled_line(15.0)
            
            # Save images
            import cv2
            cv2.imwrite(os.path.join(temp_dir, 'straight.jpg'), straight_image)
            cv2.imwrite(os.path.join(temp_dir, 'angled.jpg'), angled_image)
            
            # Create dataset structure
            dataset = {
                'test_images': [
                    {
                        'file': os.path.join(temp_dir, 'straight.jpg'),
                        'expected_angle': 0.0,
                        'line_type': 'straight'
                    },
                    {
                        'file': os.path.join(temp_dir, 'angled.jpg'),
                        'expected_angle': 15.0,
                        'line_type': 'angled'
                    }
                ]
            }
            
            # Test the dataset
            results = tester.test_synthetic_dataset(dataset)
            
            # Should have processed both images
            self.assertEqual(results['total_images'], 2)
            self.assertGreater(results['detection_accuracy'], 0)
            
        finally:
            # Cleanup
            import shutil
            shutil.rmtree(temp_dir)


if __name__ == '__main__':
    unittest.main()