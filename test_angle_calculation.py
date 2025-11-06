#!/usr/bin/env python3
"""
Test script for steering angle calculation and ROI processing.

This script tests the enhanced angle calculation algorithms and different ROI strategies.
"""

import logging
import cv2
import numpy as np
import json
import matplotlib.pyplot as plt
from simple_line_follower import LineDetector


def create_angle_test_scenarios():
    """Create test scenarios with known expected angles."""
    scenarios = {}
    
    # Test different line positions and expected angles
    test_cases = [
        ("center_straight", 320, 0),      # Center line, 0° expected
        ("left_15deg", 250, -15),         # Left offset, ~-15° expected
        ("right_15deg", 390, 15),         # Right offset, ~+15° expected
        ("left_30deg", 200, -30),         # Larger left offset, ~-30° expected
        ("right_30deg", 440, 30),         # Larger right offset, ~+30° expected
        ("far_left", 100, -45),           # Far left, ~-45° expected
        ("far_right", 540, 45),           # Far right, ~+45° expected
    ]
    
    for name, line_x, expected_angle in test_cases:
        # Create test image
        img = np.ones((480, 640, 3), dtype=np.uint8) * 255
        
        # Draw vertical line at specified x position
        cv2.line(img, (line_x, 100), (line_x, 400), (0, 0, 0), 8)
        
        scenarios[name] = {
            'image': img,
            'expected_angle': expected_angle,
            'line_position': line_x
        }
    
    return scenarios


def test_angle_calculation_accuracy():
    """Test accuracy of angle calculation algorithms."""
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
    scenarios = create_angle_test_scenarios()
    
    logger.info("Testing angle calculation accuracy...")
    
    results = []
    
    for scenario_name, scenario_data in scenarios.items():
        test_image = scenario_data['image']
        expected_angle = scenario_data['expected_angle']
        line_position = scenario_data['line_position']
        
        # Detect line and calculate angle
        result = detector.detect_line_angle(test_image)
        
        if result['line_detected']:
            calculated_angle = result['angle']
            error = abs(calculated_angle - expected_angle)
            
            results.append({
                'scenario': scenario_name,
                'expected': expected_angle,
                'calculated': calculated_angle,
                'error': error,
                'line_position': line_position
            })
            
            logger.info(f"{scenario_name:15}: Expected={expected_angle:6.1f}°, "
                       f"Calculated={calculated_angle:6.1f}°, Error={error:5.1f}°")
        else:
            logger.warning(f"{scenario_name:15}: Line not detected!")
            results.append({
                'scenario': scenario_name,
                'expected': expected_angle,
                'calculated': None,
                'error': float('inf'),
                'line_position': line_position
            })
    
    # Calculate statistics
    valid_results = [r for r in results if r['calculated'] is not None]
    if valid_results:
        avg_error = sum(r['error'] for r in valid_results) / len(valid_results)
        max_error = max(r['error'] for r in valid_results)
        min_error = min(r['error'] for r in valid_results)
        
        logger.info(f"\nAngle Calculation Statistics:")
        logger.info(f"  Average Error: {avg_error:.2f}°")
        logger.info(f"  Maximum Error: {max_error:.2f}°")
        logger.info(f"  Minimum Error: {min_error:.2f}°")
        logger.info(f"  Success Rate: {len(valid_results)}/{len(results)} ({len(valid_results)/len(results)*100:.1f}%)")
    
    return results


def test_roi_strategies():
    """Test different ROI strategies."""
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Load configuration
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
    except:
        config = {"detection": {}, "debug": {"show_detected_line": True}}
    
    # Create test image with line
    test_image = np.ones((480, 640, 3), dtype=np.uint8) * 255
    cv2.line(test_image, (320, 100), (320, 400), (0, 0, 0), 8)
    
    # Test different ROI strategies
    roi_strategies = ['rectangular', 'trapezoidal', 'adaptive']
    
    logger.info("Testing different ROI strategies...")
    
    for strategy in roi_strategies:
        logger.info(f"\n--- Testing {strategy} ROI ---")
        
        # Update configuration for this strategy
        config['detection']['roi_strategy'] = strategy
        detector = LineDetector(config)
        
        # Process image
        result = detector.detect_line_angle(test_image)
        
        if result['line_detected']:
            logger.info(f"  Success: Angle={result['angle']:.1f}°, Confidence={result['confidence']:.2f}")
            
            # Get ROI information
            roi_info = detector._get_roi_info((480, 640))
            logger.info(f"  ROI Info: {roi_info}")
            
            # Show visualization if available
            if 'debug_frame' in result:
                cv2.imshow(f'ROI Strategy: {strategy}', result['debug_frame'])
                cv2.waitKey(1000)  # Show for 1 second
        else:
            logger.warning(f"  Failed to detect line with {strategy} ROI")
    
    cv2.destroyAllWindows()


def visualize_roi_masks():
    """Visualize different ROI mask types."""
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Load configuration
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
    except:
        config = {"detection": {}, "debug": {"show_detected_line": True}}
    
    detector = LineDetector(config)
    frame_shape = (480, 640)
    
    logger.info("Visualizing ROI masks...")
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    roi_types = ['rectangular', 'trapezoidal']
    
    for i, roi_type in enumerate(roi_types):
        mask = detector._create_roi_mask(frame_shape, roi_type)
        
        axes[i].imshow(mask, cmap='gray')
        axes[i].set_title(f'{roi_type.capitalize()} ROI')
        axes[i].set_xlabel('Width (pixels)')
        axes[i].set_ylabel('Height (pixels)')
        axes[i].grid(True, alpha=0.3)
    
    # Show combined comparison
    rect_mask = detector._create_roi_mask(frame_shape, 'rectangular')
    trap_mask = detector._create_roi_mask(frame_shape, 'trapezoidal')
    
    # Create RGB image showing both masks
    combined = np.zeros((frame_shape[0], frame_shape[1], 3), dtype=np.uint8)
    combined[:, :, 0] = rect_mask  # Red channel for rectangular
    combined[:, :, 1] = trap_mask  # Green channel for trapezoidal
    
    axes[2].imshow(combined)
    axes[2].set_title('Combined (Red=Rect, Green=Trap)')
    axes[2].set_xlabel('Width (pixels)')
    axes[2].set_ylabel('Height (pixels)')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('roi_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    logger.info("ROI visualization saved as 'roi_visualization.png'")


def test_angle_calculation_components():
    """Test individual components of angle calculation."""
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Load configuration
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
    except:
        config = {"detection": {}, "debug": {"show_detected_line": True}}
    
    detector = LineDetector(config)
    
    # Test with a specific line position
    line_x, line_y = 400, 350  # Right offset
    width, height = 640, 480
    
    logger.info(f"Testing angle calculation components for line at ({line_x}, {line_y})")
    
    # Test individual calculation methods
    basic_angle = detector._calculate_basic_angle(line_x, line_y, width, height)
    perspective_angle = detector._calculate_perspective_corrected_angle(line_x, line_y, width, height)
    distance_angle = detector._calculate_distance_weighted_angle(line_x, line_y, width, height)
    
    logger.info(f"  Basic angle: {basic_angle:.2f}°")
    logger.info(f"  Perspective-corrected angle: {perspective_angle:.2f}°")
    logger.info(f"  Distance-weighted angle: {distance_angle:.2f}°")
    
    # Test combined calculation
    combined_angle = detector._combine_angle_calculations(basic_angle, perspective_angle, distance_angle)
    logger.info(f"  Combined angle: {combined_angle:.2f}°")
    
    # Test smoothing (simulate previous angle)
    detector.last_valid_angle = 20.0  # Previous angle
    smoothed_angle = detector._apply_angle_smoothing(combined_angle)
    logger.info(f"  Smoothed angle (prev=20.0°): {smoothed_angle:.2f}°")
    
    # Test validation
    validated_angle = detector._validate_angle_range(smoothed_angle)
    logger.info(f"  Final validated angle: {validated_angle:.2f}°")


def main():
    """Main test function."""
    print("Steering Angle Calculation and ROI Processing Tests")
    print("1. Test angle calculation accuracy")
    print("2. Test ROI strategies")
    print("3. Visualize ROI masks")
    print("4. Test angle calculation components")
    print("5. Run all tests")
    
    choice = input("Enter choice (1-5): ").strip()
    
    if choice == "1":
        test_angle_calculation_accuracy()
    elif choice == "2":
        test_roi_strategies()
    elif choice == "3":
        visualize_roi_masks()
    elif choice == "4":
        test_angle_calculation_components()
    elif choice == "5":
        test_angle_calculation_accuracy()
        test_roi_strategies()
        visualize_roi_masks()
        test_angle_calculation_components()
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()