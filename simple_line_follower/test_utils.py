"""
Testing and Validation Utilities

Comprehensive testing framework for the Simple Line Follower system.
Includes synthetic data generation, accuracy testing, and validation utilities.
"""

import cv2
import numpy as np
import logging
import time
import json
import os
from typing import Dict, Any, List, Tuple, Optional, Union
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime


class SyntheticDataGenerator:
    """
    Generates synthetic test data for line detection validation.
    
    Creates various test scenarios with known ground truth for accuracy testing.
    """
    
    def __init__(self, width: int = 640, height: int = 480):
        """
        Initialize synthetic data generator.
        
        Args:
            width: Image width in pixels
            height: Image height in pixels
        """
        self.width = width
        self.height = height
        self.logger = logging.getLogger(__name__)
    
    def create_straight_line(self, x_position: int, line_width: int = 8, 
                           background_color: int = 255, line_color: int = 0) -> np.ndarray:
        """
        Create image with straight vertical line.
        
        Args:
            x_position: X coordinate of the line
            line_width: Width of the line in pixels
            background_color: Background color (0-255)
            line_color: Line color (0-255)
            
        Returns:
            numpy.ndarray: Generated test image
        """
        image = np.ones((self.height, self.width, 3), dtype=np.uint8) * background_color
        
        # Draw vertical line
        start_y = int(self.height * 0.2)  # Start from 20% down
        end_y = int(self.height * 0.9)    # End at 90% down
        
        cv2.line(image, (x_position, start_y), (x_position, end_y), 
                (line_color, line_color, line_color), line_width)
        
        return image
    
    def create_angled_line(self, angle_degrees: float, center_x: Optional[int] = None,
                          line_width: int = 8, background_color: int = 255, 
                          line_color: int = 0) -> np.ndarray:
        """
        Create image with angled line.
        
        Args:
            angle_degrees: Line angle in degrees (positive = right, negative = left)
            center_x: X coordinate where line crosses center Y (default: image center)
            line_width: Width of the line in pixels
            background_color: Background color (0-255)
            line_color: Line color (0-255)
            
        Returns:
            numpy.ndarray: Generated test image
        """
        image = np.ones((self.height, self.width, 3), dtype=np.uint8) * background_color
        
        if center_x is None:
            center_x = self.width // 2
        
        # Calculate line endpoints
        center_y = self.height // 2
        line_length = min(self.width, self.height) // 2
        
        angle_rad = np.radians(angle_degrees)
        
        # Calculate endpoints
        dx = int(line_length * np.sin(angle_rad))
        dy = int(line_length * np.cos(angle_rad))
        
        start_point = (center_x - dx, center_y + dy)
        end_point = (center_x + dx, center_y - dy)
        
        cv2.line(image, start_point, end_point, 
                (line_color, line_color, line_color), line_width)
        
        return image
    
    def create_curved_line(self, curvature: float = 0.02, center_x: Optional[int] = None,
                          line_width: int = 8, background_color: int = 255, 
                          line_color: int = 0) -> np.ndarray:
        """
        Create image with curved line.
        
        Args:
            curvature: Curvature factor (positive = curve right, negative = curve left)
            center_x: X coordinate at bottom of curve (default: image center)
            line_width: Width of the line in pixels
            background_color: Background color (0-255)
            line_color: Line color (0-255)
            
        Returns:
            numpy.ndarray: Generated test image
        """
        image = np.ones((self.height, self.width, 3), dtype=np.uint8) * background_color
        
        if center_x is None:
            center_x = self.width // 2
        
        # Generate curve points
        points = []
        start_y = int(self.height * 0.2)
        end_y = int(self.height * 0.9)
        
        for y in range(start_y, end_y, 5):
            # Quadratic curve
            normalized_y = (y - start_y) / (end_y - start_y)
            x_offset = int(curvature * (normalized_y ** 2) * self.width)
            x = center_x + x_offset
            
            # Clamp to image bounds
            x = max(0, min(self.width - 1, x))
            points.append((x, y))
        
        # Draw curve as connected line segments
        for i in range(len(points) - 1):
            cv2.line(image, points[i], points[i + 1], 
                    (line_color, line_color, line_color), line_width)
        
        return image
    
    def create_broken_line(self, x_position: int, gap_size: int = 30, segment_size: int = 40,
                          line_width: int = 8, background_color: int = 255, 
                          line_color: int = 0) -> np.ndarray:
        """
        Create image with broken/dashed line.
        
        Args:
            x_position: X coordinate of the line
            gap_size: Size of gaps between segments
            segment_size: Size of line segments
            line_width: Width of the line in pixels
            background_color: Background color (0-255)
            line_color: Line color (0-255)
            
        Returns:
            numpy.ndarray: Generated test image
        """
        image = np.ones((self.height, self.width, 3), dtype=np.uint8) * background_color
        
        start_y = int(self.height * 0.2)
        end_y = int(self.height * 0.9)
        
        # Draw broken line segments
        y = start_y
        while y < end_y:
            segment_end = min(y + segment_size, end_y)
            cv2.line(image, (x_position, y), (x_position, segment_end), 
                    (line_color, line_color, line_color), line_width)
            y = segment_end + gap_size
        
        return image
    
    def create_noisy_line(self, x_position: int, noise_level: float = 0.1,
                         line_width: int = 8, background_color: int = 255, 
                         line_color: int = 0) -> np.ndarray:
        """
        Create image with line and background noise.
        
        Args:
            x_position: X coordinate of the line
            noise_level: Noise level (0.0 to 1.0)
            line_width: Width of the line in pixels
            background_color: Background color (0-255)
            line_color: Line color (0-255)
            
        Returns:
            numpy.ndarray: Generated test image
        """
        # Start with clean line
        image = self.create_straight_line(x_position, line_width, background_color, line_color)
        
        # Add noise
        noise = np.random.randint(0, int(255 * noise_level), (self.height, self.width, 3), dtype=np.uint8)
        
        # Apply noise (darken background randomly)
        mask = np.random.random((self.height, self.width, 3)) < noise_level
        image[mask] = np.maximum(image[mask] - noise[mask], 0)
        
        return image
    
    def create_multiple_lines(self, x_positions: List[int], line_widths: Optional[List[int]] = None,
                             background_color: int = 255, line_color: int = 0) -> np.ndarray:
        """
        Create image with multiple lines.
        
        Args:
            x_positions: List of X coordinates for lines
            line_widths: List of line widths (default: all 8 pixels)
            background_color: Background color (0-255)
            line_color: Line color (0-255)
            
        Returns:
            numpy.ndarray: Generated test image
        """
        image = np.ones((self.height, self.width, 3), dtype=np.uint8) * background_color
        
        if line_widths is None:
            line_widths = [8] * len(x_positions)
        
        start_y = int(self.height * 0.2)
        end_y = int(self.height * 0.9)
        
        for x_pos, width in zip(x_positions, line_widths):
            cv2.line(image, (x_pos, start_y), (x_pos, end_y), 
                    (line_color, line_color, line_color), width)
        
        return image
    
    def create_test_dataset(self, output_dir: str, num_samples_per_type: int = 10) -> Dict[str, List[str]]:
        """
        Create comprehensive test dataset with various scenarios.
        
        Args:
            output_dir: Directory to save test images
            num_samples_per_type: Number of samples per test type
            
        Returns:
            dict: Dataset information with file paths and ground truth
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        dataset = {
            'straight_lines': [],
            'angled_lines': [],
            'curved_lines': [],
            'broken_lines': [],
            'noisy_lines': [],
            'multiple_lines': [],
            'no_lines': []
        }
        
        self.logger.info(f"Creating test dataset in: {output_dir}")
        
        # Generate straight lines at different positions
        for i in range(num_samples_per_type):
            x_pos = int(self.width * (0.2 + 0.6 * i / (num_samples_per_type - 1)))
            image = self.create_straight_line(x_pos)
            
            filename = f"straight_line_{i:03d}_x{x_pos}.jpg"
            filepath = output_path / filename
            cv2.imwrite(str(filepath), image)
            
            dataset['straight_lines'].append({
                'file': str(filepath),
                'x_position': x_pos,
                'expected_angle': 0.0,
                'line_type': 'straight'
            })
        
        # Generate angled lines
        for i in range(num_samples_per_type):
            angle = -45 + 90 * i / (num_samples_per_type - 1)  # -45 to +45 degrees
            image = self.create_angled_line(angle)
            
            filename = f"angled_line_{i:03d}_angle{angle:.1f}.jpg"
            filepath = output_path / filename
            cv2.imwrite(str(filepath), image)
            
            dataset['angled_lines'].append({
                'file': str(filepath),
                'angle': angle,
                'expected_angle': angle,
                'line_type': 'angled'
            })
        
        # Generate curved lines
        for i in range(num_samples_per_type):
            curvature = -0.05 + 0.1 * i / (num_samples_per_type - 1)  # -0.05 to +0.05
            image = self.create_curved_line(curvature)
            
            filename = f"curved_line_{i:03d}_curve{curvature:.3f}.jpg"
            filepath = output_path / filename
            cv2.imwrite(str(filepath), image)
            
            dataset['curved_lines'].append({
                'file': str(filepath),
                'curvature': curvature,
                'expected_angle': curvature * 100,  # Approximate
                'line_type': 'curved'
            })
        
        # Generate broken lines
        for i in range(num_samples_per_type):
            x_pos = int(self.width * (0.3 + 0.4 * i / (num_samples_per_type - 1)))
            gap_size = 20 + 40 * i // num_samples_per_type
            image = self.create_broken_line(x_pos, gap_size)
            
            filename = f"broken_line_{i:03d}_x{x_pos}_gap{gap_size}.jpg"
            filepath = output_path / filename
            cv2.imwrite(str(filepath), image)
            
            dataset['broken_lines'].append({
                'file': str(filepath),
                'x_position': x_pos,
                'gap_size': gap_size,
                'expected_angle': 0.0,
                'line_type': 'broken'
            })
        
        # Generate noisy lines
        for i in range(num_samples_per_type):
            x_pos = self.width // 2
            noise_level = 0.05 + 0.2 * i / (num_samples_per_type - 1)  # 5% to 25% noise
            image = self.create_noisy_line(x_pos, noise_level)
            
            filename = f"noisy_line_{i:03d}_noise{noise_level:.2f}.jpg"
            filepath = output_path / filename
            cv2.imwrite(str(filepath), image)
            
            dataset['noisy_lines'].append({
                'file': str(filepath),
                'x_position': x_pos,
                'noise_level': noise_level,
                'expected_angle': 0.0,
                'line_type': 'noisy'
            })
        
        # Generate multiple lines (should detect central one)
        for i in range(num_samples_per_type):
            center_x = self.width // 2
            offset = 50 + 100 * i // num_samples_per_type
            x_positions = [center_x - offset, center_x, center_x + offset]
            image = self.create_multiple_lines(x_positions)
            
            filename = f"multiple_lines_{i:03d}_offset{offset}.jpg"
            filepath = output_path / filename
            cv2.imwrite(str(filepath), image)
            
            dataset['multiple_lines'].append({
                'file': str(filepath),
                'x_positions': x_positions,
                'expected_angle': 0.0,
                'line_type': 'multiple'
            })
        
        # Generate images with no lines
        for i in range(num_samples_per_type):
            image = np.ones((self.height, self.width, 3), dtype=np.uint8) * 255
            
            # Add some random shapes/noise but no lines
            if i % 3 == 0:
                # Add circles
                cv2.circle(image, (np.random.randint(100, self.width-100), 
                                 np.random.randint(100, self.height-100)), 
                          np.random.randint(20, 50), (128, 128, 128), -1)
            elif i % 3 == 1:
                # Add rectangles
                pt1 = (np.random.randint(0, self.width//2), np.random.randint(0, self.height//2))
                pt2 = (pt1[0] + np.random.randint(50, 100), pt1[1] + np.random.randint(50, 100))
                cv2.rectangle(image, pt1, pt2, (128, 128, 128), -1)
            
            filename = f"no_line_{i:03d}.jpg"
            filepath = output_path / filename
            cv2.imwrite(str(filepath), image)
            
            dataset['no_lines'].append({
                'file': str(filepath),
                'expected_detection': False,
                'line_type': 'none'
            })
        
        # Save dataset metadata
        metadata_file = output_path / "dataset_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(dataset, f, indent=2, default=str)
        
        total_images = sum(len(category) for category in dataset.values())
        self.logger.info(f"Test dataset created: {total_images} images in {len(dataset)} categories")
        
        return dataset


class AccuracyTester:
    """
    Tests line detection accuracy using synthetic and real data.
    
    Provides comprehensive accuracy metrics and performance analysis.
    """
    
    def __init__(self, detector, config: Optional[Dict[str, Any]] = None):
        """
        Initialize accuracy tester.
        
        Args:
            detector: LineDetector instance to test
            config: Configuration dictionary
        """
        self.detector = detector
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Test results storage
        self.test_results = []
        self.performance_metrics = {}
    
    def test_synthetic_dataset(self, dataset: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """
        Test detector accuracy on synthetic dataset.
        
        Args:
            dataset: Dataset dictionary from SyntheticDataGenerator
            
        Returns:
            dict: Comprehensive test results
        """
        self.logger.info("Starting synthetic dataset accuracy test")
        
        results = {
            'total_images': 0,
            'total_detected': 0,
            'category_results': {},
            'angle_errors': [],
            'detection_accuracy': 0.0,
            'angle_accuracy': 0.0,
            'processing_times': []
        }
        
        for category, samples in dataset.items():
            self.logger.info(f"Testing category: {category} ({len(samples)} samples)")
            
            category_results = {
                'total': len(samples),
                'detected': 0,
                'angle_errors': [],
                'false_positives': 0,
                'false_negatives': 0,
                'processing_times': []
            }
            
            for sample in samples:
                # Load image
                image = cv2.imread(sample['file'])
                if image is None:
                    self.logger.warning(f"Failed to load image: {sample['file']}")
                    continue
                
                # Test detection
                start_time = time.time()
                result = self.detector.detect_line_angle(image)
                processing_time = (time.time() - start_time) * 1000  # Convert to ms
                
                category_results['processing_times'].append(processing_time)
                results['processing_times'].append(processing_time)
                
                # Analyze results
                detected = result.get('line_detected', False)
                angle = result.get('angle', 0.0)
                
                # Check detection accuracy
                expected_detection = sample.get('expected_detection', True)
                if category == 'no_lines':
                    expected_detection = False
                
                if detected and expected_detection:
                    category_results['detected'] += 1
                    results['total_detected'] += 1
                    
                    # Check angle accuracy if expected angle is provided
                    expected_angle = sample.get('expected_angle')
                    if expected_angle is not None:
                        angle_error = abs(angle - expected_angle)
                        category_results['angle_errors'].append(angle_error)
                        results['angle_errors'].append(angle_error)
                
                elif detected and not expected_detection:
                    category_results['false_positives'] += 1
                
                elif not detected and expected_detection:
                    category_results['false_negatives'] += 1
                
                results['total_images'] += 1
            
            # Calculate category statistics
            if category_results['total'] > 0:
                category_results['detection_rate'] = category_results['detected'] / category_results['total']
                
                if category_results['angle_errors']:
                    category_results['avg_angle_error'] = np.mean(category_results['angle_errors'])
                    category_results['max_angle_error'] = np.max(category_results['angle_errors'])
                    category_results['std_angle_error'] = np.std(category_results['angle_errors'])
                
                if category_results['processing_times']:
                    category_results['avg_processing_time'] = np.mean(category_results['processing_times'])
            
            results['category_results'][category] = category_results
        
        # Calculate overall statistics
        if results['total_images'] > 0:
            results['detection_accuracy'] = results['total_detected'] / results['total_images']
        
        if results['angle_errors']:
            results['avg_angle_error'] = np.mean(results['angle_errors'])
            results['max_angle_error'] = np.max(results['angle_errors'])
            results['std_angle_error'] = np.std(results['angle_errors'])
            results['angle_accuracy'] = np.mean([1.0 - min(1.0, err / 45.0) for err in results['angle_errors']])
        
        if results['processing_times']:
            results['avg_processing_time'] = np.mean(results['processing_times'])
            results['min_processing_time'] = np.min(results['processing_times'])
            results['max_processing_time'] = np.max(results['processing_times'])
        
        self.logger.info(f"Synthetic dataset test completed: {results['detection_accuracy']:.1%} detection accuracy")
        
        return results
    
    def test_real_images(self, image_dir: str, ground_truth_file: Optional[str] = None) -> Dict[str, Any]:
        """
        Test detector on real images with optional ground truth.
        
        Args:
            image_dir: Directory containing real test images
            ground_truth_file: Optional JSON file with ground truth data
            
        Returns:
            dict: Test results
        """
        self.logger.info(f"Testing on real images from: {image_dir}")
        
        image_path = Path(image_dir)
        image_files = list(image_path.glob("*.jpg")) + list(image_path.glob("*.png"))
        
        if not image_files:
            self.logger.error(f"No image files found in: {image_dir}")
            return {'error': 'No images found'}
        
        # Load ground truth if available
        ground_truth = {}
        if ground_truth_file and os.path.exists(ground_truth_file):
            with open(ground_truth_file, 'r') as f:
                ground_truth = json.load(f)
        
        results = {
            'total_images': len(image_files),
            'detected_count': 0,
            'processing_times': [],
            'detection_rate': 0.0,
            'images_with_ground_truth': 0,
            'angle_errors': []
        }
        
        for image_file in image_files:
            # Load and test image
            image = cv2.imread(str(image_file))
            if image is None:
                continue
            
            start_time = time.time()
            result = self.detector.detect_line_angle(image)
            processing_time = (time.time() - start_time) * 1000
            
            results['processing_times'].append(processing_time)
            
            if result.get('line_detected', False):
                results['detected_count'] += 1
                
                # Check against ground truth if available
                filename = image_file.name
                if filename in ground_truth:
                    gt_data = ground_truth[filename]
                    results['images_with_ground_truth'] += 1
                    
                    if 'expected_angle' in gt_data:
                        angle_error = abs(result['angle'] - gt_data['expected_angle'])
                        results['angle_errors'].append(angle_error)
        
        # Calculate statistics
        results['detection_rate'] = results['detected_count'] / results['total_images']
        
        if results['processing_times']:
            results['avg_processing_time'] = np.mean(results['processing_times'])
        
        if results['angle_errors']:
            results['avg_angle_error'] = np.mean(results['angle_errors'])
            results['angle_accuracy'] = np.mean([1.0 - min(1.0, err / 45.0) for err in results['angle_errors']])
        
        self.logger.info(f"Real image test completed: {results['detection_rate']:.1%} detection rate")
        
        return results
    
    def generate_test_report(self, results: Dict[str, Any], output_file: str) -> None:
        """
        Generate comprehensive test report.
        
        Args:
            results: Test results dictionary
            output_file: Output file path for report
        """
        report_lines = [
            "="*60,
            "SIMPLE LINE FOLLOWER - ACCURACY TEST REPORT",
            "="*60,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "OVERALL RESULTS:",
            f"  Total Images Tested: {results.get('total_images', 0)}",
            f"  Detection Accuracy: {results.get('detection_accuracy', 0):.1%}",
            f"  Average Processing Time: {results.get('avg_processing_time', 0):.1f} ms",
            ""
        ]
        
        # Add angle accuracy if available
        if 'avg_angle_error' in results:
            report_lines.extend([
                "ANGLE ACCURACY:",
                f"  Average Angle Error: {results['avg_angle_error']:.2f}°",
                f"  Maximum Angle Error: {results['max_angle_error']:.2f}°",
                f"  Angle Accuracy Score: {results.get('angle_accuracy', 0):.1%}",
                ""
            ])
        
        # Add category results if available
        if 'category_results' in results:
            report_lines.append("CATEGORY BREAKDOWN:")
            for category, cat_results in results['category_results'].items():
                report_lines.extend([
                    f"  {category.upper()}:",
                    f"    Detection Rate: {cat_results.get('detection_rate', 0):.1%}",
                    f"    Average Processing Time: {cat_results.get('avg_processing_time', 0):.1f} ms"
                ])
                
                if 'avg_angle_error' in cat_results:
                    report_lines.append(f"    Average Angle Error: {cat_results['avg_angle_error']:.2f}°")
                
                report_lines.append("")
        
        # Add performance summary
        if 'processing_times' in results and results['processing_times']:
            processing_times = results['processing_times']
            report_lines.extend([
                "PERFORMANCE SUMMARY:",
                f"  Average Processing Time: {np.mean(processing_times):.1f} ms",
                f"  Minimum Processing Time: {np.min(processing_times):.1f} ms",
                f"  Maximum Processing Time: {np.max(processing_times):.1f} ms",
                f"  Standard Deviation: {np.std(processing_times):.1f} ms",
                f"  Estimated FPS: {1000.0 / np.mean(processing_times):.1f}",
                ""
            ])
        
        report_lines.append("="*60)
        
        # Write report to file
        with open(output_file, 'w') as f:
            f.write('\n'.join(report_lines))
        
        # Also print to console
        for line in report_lines:
            print(line)
        
        self.logger.info(f"Test report saved to: {output_file}")


class ValidationSuite:
    """
    Comprehensive validation suite for the line detection system.
    
    Combines synthetic data generation, accuracy testing, and performance validation.
    """
    
    def __init__(self, detector, config: Optional[Dict[str, Any]] = None):
        """
        Initialize validation suite.
        
        Args:
            detector: LineDetector instance to validate
            config: Configuration dictionary
        """
        self.detector = detector
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        self.data_generator = SyntheticDataGenerator()
        self.accuracy_tester = AccuracyTester(detector, config)
    
    def run_full_validation(self, output_dir: str = "validation_results") -> Dict[str, Any]:
        """
        Run complete validation suite.
        
        Args:
            output_dir: Directory for validation outputs
            
        Returns:
            dict: Complete validation results
        """
        self.logger.info("Starting full validation suite")
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        validation_results = {
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'synthetic_test_results': None,
            'performance_validation': None,
            'robustness_test': None
        }
        
        try:
            # Step 1: Generate synthetic test dataset
            self.logger.info("Step 1: Generating synthetic test dataset")
            dataset_dir = output_path / "synthetic_dataset"
            dataset = self.data_generator.create_test_dataset(str(dataset_dir), num_samples_per_type=20)
            
            # Step 2: Run accuracy tests on synthetic data
            self.logger.info("Step 2: Running accuracy tests")
            synthetic_results = self.accuracy_tester.test_synthetic_dataset(dataset)
            validation_results['synthetic_test_results'] = synthetic_results
            
            # Step 3: Performance validation
            self.logger.info("Step 3: Running performance validation")
            performance_results = self._run_performance_validation()
            validation_results['performance_validation'] = performance_results
            
            # Step 4: Robustness testing
            self.logger.info("Step 4: Running robustness tests")
            robustness_results = self._run_robustness_tests(dataset_dir)
            validation_results['robustness_test'] = robustness_results
            
            # Step 5: Generate comprehensive report
            self.logger.info("Step 5: Generating validation report")
            report_file = output_path / "validation_report.txt"
            self._generate_validation_report(validation_results, str(report_file))
            
            # Save results as JSON
            results_file = output_path / "validation_results.json"
            with open(results_file, 'w') as f:
                json.dump(validation_results, f, indent=2, default=str)
            
            self.logger.info(f"Full validation completed. Results saved to: {output_dir}")
            
        except Exception as e:
            self.logger.error(f"Validation failed: {e}")
            validation_results['error'] = str(e)
        
        return validation_results
    
    def _run_performance_validation(self) -> Dict[str, Any]:
        """Run performance validation tests."""
        # Create test image for performance testing
        test_image = self.data_generator.create_straight_line(320)
        
        # Run multiple iterations to get stable performance metrics
        processing_times = []
        num_iterations = 100
        
        for _ in range(num_iterations):
            start_time = time.time()
            result = self.detector.detect_line_angle(test_image)
            processing_time = (time.time() - start_time) * 1000
            processing_times.append(processing_time)
        
        return {
            'num_iterations': num_iterations,
            'avg_processing_time': np.mean(processing_times),
            'min_processing_time': np.min(processing_times),
            'max_processing_time': np.max(processing_times),
            'std_processing_time': np.std(processing_times),
            'estimated_fps': 1000.0 / np.mean(processing_times),
            'performance_target_met': np.mean(processing_times) < 100.0  # 100ms target
        }
    
    def _run_robustness_tests(self, dataset_dir: str) -> Dict[str, Any]:
        """Run robustness tests with various challenging conditions."""
        robustness_results = {
            'noise_tolerance': self._test_noise_tolerance(),
            'lighting_variation': self._test_lighting_variation(),
            'resolution_scaling': self._test_resolution_scaling()
        }
        
        return robustness_results
    
    def _test_noise_tolerance(self) -> Dict[str, Any]:
        """Test tolerance to image noise."""
        noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        results = []
        
        for noise_level in noise_levels:
            noisy_image = self.data_generator.create_noisy_line(320, noise_level)
            result = self.detector.detect_line_angle(noisy_image)
            
            results.append({
                'noise_level': noise_level,
                'detected': result.get('line_detected', False),
                'angle': result.get('angle', 0.0),
                'confidence': result.get('confidence', 0.0)
            })
        
        # Calculate noise tolerance threshold
        detection_rates = [r['detected'] for r in results]
        tolerance_threshold = 0.0
        for i, detected in enumerate(detection_rates):
            if not detected:
                tolerance_threshold = noise_levels[max(0, i-1)]
                break
        else:
            tolerance_threshold = noise_levels[-1]
        
        return {
            'results': results,
            'tolerance_threshold': tolerance_threshold,
            'max_noise_detected': max(noise_levels[i] for i, r in enumerate(results) if r['detected'])
        }
    
    def _test_lighting_variation(self) -> Dict[str, Any]:
        """Test performance under different lighting conditions."""
        brightness_levels = [50, 100, 150, 200, 255]  # Background brightness
        results = []
        
        for brightness in brightness_levels:
            test_image = self.data_generator.create_straight_line(320, background_color=brightness)
            result = self.detector.detect_line_angle(test_image)
            
            results.append({
                'brightness': brightness,
                'detected': result.get('line_detected', False),
                'angle': result.get('angle', 0.0),
                'confidence': result.get('confidence', 0.0)
            })
        
        detection_rate = sum(r['detected'] for r in results) / len(results)
        
        return {
            'results': results,
            'overall_detection_rate': detection_rate,
            'lighting_robust': detection_rate >= 0.8
        }
    
    def _test_resolution_scaling(self) -> Dict[str, Any]:
        """Test performance at different image resolutions."""
        resolutions = [(320, 240), (640, 480), (800, 600), (1024, 768)]
        results = []
        
        for width, height in resolutions:
            # Create generator for this resolution
            generator = SyntheticDataGenerator(width, height)
            test_image = generator.create_straight_line(width // 2)
            
            start_time = time.time()
            result = self.detector.detect_line_angle(test_image)
            processing_time = (time.time() - start_time) * 1000
            
            results.append({
                'resolution': f"{width}x{height}",
                'width': width,
                'height': height,
                'detected': result.get('line_detected', False),
                'processing_time': processing_time,
                'pixels': width * height
            })
        
        return {
            'results': results,
            'resolution_scalability': all(r['detected'] for r in results)
        }
    
    def _generate_validation_report(self, results: Dict[str, Any], output_file: str) -> None:
        """Generate comprehensive validation report."""
        report_lines = [
            "="*80,
            "SIMPLE LINE FOLLOWER - COMPREHENSIVE VALIDATION REPORT",
            "="*80,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Validation Timestamp: {results['timestamp']}",
            "",
        ]
        
        # Synthetic test results
        if results['synthetic_test_results']:
            synthetic = results['synthetic_test_results']
            report_lines.extend([
                "SYNTHETIC DATA VALIDATION:",
                f"  Total Images Tested: {synthetic['total_images']}",
                f"  Overall Detection Accuracy: {synthetic['detection_accuracy']:.1%}",
                f"  Average Angle Error: {synthetic.get('avg_angle_error', 0):.2f}°",
                f"  Average Processing Time: {synthetic.get('avg_processing_time', 0):.1f} ms",
                ""
            ])
        
        # Performance validation
        if results['performance_validation']:
            perf = results['performance_validation']
            report_lines.extend([
                "PERFORMANCE VALIDATION:",
                f"  Average Processing Time: {perf['avg_processing_time']:.1f} ms",
                f"  Estimated FPS: {perf['estimated_fps']:.1f}",
                f"  Performance Target Met: {'YES' if perf['performance_target_met'] else 'NO'}",
                ""
            ])
        
        # Robustness tests
        if results['robustness_test']:
            robust = results['robustness_test']
            report_lines.extend([
                "ROBUSTNESS VALIDATION:",
                f"  Noise Tolerance Threshold: {robust['noise_tolerance']['tolerance_threshold']:.1f}",
                f"  Lighting Robustness: {'PASS' if robust['lighting_variation']['lighting_robust'] else 'FAIL'}",
                f"  Resolution Scalability: {'PASS' if robust['resolution_scaling']['resolution_scalability'] else 'FAIL'}",
                ""
            ])
        
        report_lines.extend([
            "VALIDATION SUMMARY:",
            f"  Overall Status: {'PASS' if self._determine_overall_status(results) else 'FAIL'}",
            "="*80
        ])
        
        # Write and display report
        with open(output_file, 'w') as f:
            f.write('\n'.join(report_lines))
        
        for line in report_lines:
            print(line)
    
    def _determine_overall_status(self, results: Dict[str, Any]) -> bool:
        """Determine overall validation status."""
        # Simple criteria for pass/fail
        synthetic_pass = (results.get('synthetic_test_results', {}).get('detection_accuracy', 0) >= 0.8)
        performance_pass = (results.get('performance_validation', {}).get('performance_target_met', False))
        robustness_pass = (results.get('robustness_test', {}).get('lighting_variation', {}).get('lighting_robust', False))
        
        return synthetic_pass and performance_pass and robustness_pass