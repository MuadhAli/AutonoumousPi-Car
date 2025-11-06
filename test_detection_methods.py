#!/usr/bin/env python3
"""
Test script for different line detection methods.

This script demonstrates and compares the various line detection algorithms:
1. Enhanced contour detection
2. Skeleton-based detection  
3. Centroid-based detection
4. Hough line detection
"""

import logging
import cv2
import numpy as np
import json
from simple_line_follower import LineDetector


def create_test_scenarios():
    """Create various test scenarios to challenge different detection methods."""
    scenarios = {}
    
    # Scenario 1: Clean straight line
    img1 = np.ones((480, 640, 3), dtype=np.uint8) * 255
    cv2.line(img1, (320, 100), (320, 400), (0, 0, 0), 8)
    scenarios['clean_straight'] = img1
    
    # Scenario 2: Angled line
    img2 = np.ones((480, 640, 3), dtype=np.uint8) * 255
    cv2.line(img2, (250, 100), (390, 400), (0, 0, 0), 8)
    scenarios['angled_line'] = img2
    
    # Scenario 3: Thick line
    img3 = np.ones((480, 640, 3), dtype=np.uint8) * 255
    cv2.line(img3, (320, 100), (320, 400), (0, 0, 0), 20)
    scenarios['thick_line'] = img3
    
    # Scenario 4: Thin line
    img4 = np.ones((480, 640, 3), dtype=np.uint8) * 255
    cv2.line(img4, (320, 100), (320, 400), (0, 0, 0), 2)
    scenarios['thin_line'] = img4
    
    # Scenario 5: Broken line
    img5 = np.ones((480, 640, 3), dtype=np.uint8) * 255
    cv2.line(img5, (320, 100), (320, 200), (0, 0, 0), 8)
    cv2.line(img5, (320, 250), (320, 350), (0, 0, 0), 8)
    cv2.line(img5, (320, 380), (320, 400), (0, 0, 0), 8)
    scenarios['broken_line'] = img5
    
    # Scenario 6: Noisy background
    img6 = np.ones((480, 640, 3), dtype=np.uint8) * 255
    # Add noise
    noise = np.random.randint(0, 50, (480, 640, 3), dtype=np.uint8)
    img6 = cv2.subtract(img6, noise)
    cv2.line(img6, (320, 100), (320, 400), (0, 0, 0), 8)
    scenarios['noisy_background'] = img6
    
    # Scenario 7: Multiple lines (should pick the central one)
    img7 = np.ones((480, 640, 3), dtype=np.uint8) * 255
    cv2.line(img7, (200, 100), (200, 400), (0, 0, 0), 6)  # Left line
    cv2.line(img7, (320, 100), (320, 400), (0, 0, 0), 8)  # Center line (should be picked)
    cv2.line(img7, (440, 100), (440, 400), (0, 0, 0), 6)  # Right line
    scenarios['multiple_lines'] = img7
    
    # Scenario 8: Curved line (challenging)
    img8 = np.ones((480, 640, 3), dtype=np.uint8) * 255
    points = []
    for y in range(100, 400, 10):
        x = int(320 + 50 * np.sin((y - 100) * 0.02))
        points.append((x, y))
    for i in range(len(points) - 1):
        cv2.line(img8, points[i], points[i + 1], (0, 0, 0), 8)
    scenarios['curved_line'] = img8
    
    return scenarios


def test_individual_detection_methods():
    """Test each detection method individually."""
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Load configuration
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
    except:
        config = {"detection": {}, "debug": {"show_detected_line": True}}
    
    # Create detector
    detector = LineDetector(config)
    
    # Create test scenarios
    scenarios = create_test_scenarios()
    
    logger.info("Testing individual detection methods...")
    
    for scenario_name, test_image in scenarios.items():
        logger.info(f"\n--- Testing scenario: {scenario_name} ---")
        
        # Preprocess the image
        processed_frame = detector.preprocess_frame(test_image)
        
        # Test each detection method individually
        methods = [
            ("Contour", detector._detect_line_by_contours),
            ("Skeleton", detector._detect_line_by_skeleton),
            ("Centroid", detector._detect_line_by_centroid),
            ("Hough", detector._detect_line_by_hough)
        ]
        
        results = {}
        for method_name, method_func in methods:
            try:
                line_data, center = method_func(processed_frame)
                if center is not None:
                    results[method_name] = {
                        'success': True,
                        'center': center,
                        'data_points': len(line_data) if hasattr(line_data, '__len__') else 1
                    }
                    logger.info(f"  {method_name}: SUCCESS - Center: {center}")
                else:
                    results[method_name] = {'success': False}
                    logger.info(f"  {method_name}: FAILED")
            except Exception as e:
                results[method_name] = {'success': False, 'error': str(e)}
                logger.info(f"  {method_name}: ERROR - {e}")
        
        # Test combined detection (normal flow)
        combined_result = detector.detect_line_angle(test_image)
        logger.info(f"  Combined: {'SUCCESS' if combined_result['line_detected'] else 'FAILED'} - "
                   f"Angle: {combined_result['angle']:.1f}°")
        
        # Show visualization if available
        if 'debug_frame' in combined_result:
            cv2.imshow(f'{scenario_name} - Combined Result', combined_result['debug_frame'])
            cv2.waitKey(1000)  # Show for 1 second
    
    cv2.destroyAllWindows()


def compare_detection_robustness():
    """Compare robustness of different detection methods."""
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Load configuration
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
    except:
        config = {"detection": {}, "debug": {"show_detected_line": True}}
    
    # Create detector
    detector = LineDetector(config)
    scenarios = create_test_scenarios()
    
    logger.info("\n=== DETECTION METHOD COMPARISON ===")
    
    # Track success rates
    method_stats = {
        'Contour': {'success': 0, 'total': 0},
        'Skeleton': {'success': 0, 'total': 0},
        'Centroid': {'success': 0, 'total': 0},
        'Hough': {'success': 0, 'total': 0},
        'Combined': {'success': 0, 'total': 0}
    }
    
    for scenario_name, test_image in scenarios.items():
        processed_frame = detector.preprocess_frame(test_image)
        
        # Test individual methods
        methods = [
            ("Contour", detector._detect_line_by_contours),
            ("Skeleton", detector._detect_line_by_skeleton),
            ("Centroid", detector._detect_line_by_centroid),
            ("Hough", detector._detect_line_by_hough)
        ]
        
        for method_name, method_func in methods:
            method_stats[method_name]['total'] += 1
            try:
                line_data, center = method_func(processed_frame)
                if center is not None:
                    method_stats[method_name]['success'] += 1
            except:
                pass
        
        # Test combined method
        method_stats['Combined']['total'] += 1
        combined_result = detector.detect_line_angle(test_image)
        if combined_result['line_detected']:
            method_stats['Combined']['success'] += 1
    
    # Print statistics
    logger.info("\nSUCCESS RATES:")
    for method_name, stats in method_stats.items():
        success_rate = (stats['success'] / stats['total']) * 100 if stats['total'] > 0 else 0
        logger.info(f"  {method_name:10}: {stats['success']}/{stats['total']} ({success_rate:.1f}%)")


def main():
    """Main test function."""
    print("Line Detection Methods Test")
    print("1. Test individual methods on various scenarios")
    print("2. Compare detection method robustness")
    print("3. Both tests")
    
    choice = input("Enter choice (1, 2, or 3): ").strip()
    
    if choice == "1":
        test_individual_detection_methods()
    elif choice == "2":
        compare_detection_robustness()
    elif choice == "3":
        test_individual_detection_methods()
        compare_detection_robustness()
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()