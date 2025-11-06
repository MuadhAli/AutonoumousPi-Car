#!/usr/bin/env python3
"""
Test script for line detection functionality.

This script tests the LineDetector class with camera input or test images.
"""

import logging
import sys
import time
import cv2
import numpy as np
from simple_line_follower import LineDetector, CameraInterface
import json


def create_test_image_with_line(width: int = 640, height: int = 480, 
                               line_angle: float = 0.0) -> np.ndarray:
    """
    Create a synthetic test image with a black line.
    
    Args:
        width: Image width
        height: Image height
        line_angle: Line angle in degrees (0 = vertical, positive = right)
        
    Returns:
        numpy.ndarray: Test image with line
    """
    # Create white background
    image = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # Calculate line endpoints
    center_x = width // 2
    center_y = height // 2
    
    # Line length
    line_length = min(width, height) // 2
    
    # Convert angle to radians
    angle_rad = np.radians(line_angle)
    
    # Calculate line endpoints
    dx = int(line_length * np.sin(angle_rad))
    dy = int(line_length * np.cos(angle_rad))
    
    start_point = (center_x - dx, center_y + dy)
    end_point = (center_x + dx, center_y - dy)
    
    # Draw black line
    cv2.line(image, start_point, end_point, (0, 0, 0), 8)
    
    return image


def test_with_synthetic_images():
    """Test line detection with synthetic images."""
    logger = logging.getLogger(__name__)
    logger.info("Testing with synthetic images")
    
    # Load configuration
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
    except:
        config = {"detection": {}, "debug": {"show_detected_line": True}}
    
    # Initialize detector
    detector = LineDetector(config)
    
    # Test different line angles
    test_angles = [-30, -15, 0, 15, 30]
    
    for angle in test_angles:
        logger.info(f"Testing with line angle: {angle}°")
        
        # Create test image
        test_image = create_test_image_with_line(640, 480, angle)
        
        # Detect line
        result = detector.detect_line_angle(test_image)
        
        # Print results
        logger.info(f"Expected angle: {angle}°, Detected angle: {result['angle']:.1f}°")
        logger.info(f"Line detected: {result['line_detected']}, Confidence: {result['confidence']:.2f}")
        
        # Show debug visualization if available
        if 'debug_frame' in result:
            cv2.imshow(f'Test Angle {angle}°', result['debug_frame'])
            cv2.waitKey(1000)  # Show for 1 second
    
    cv2.destroyAllWindows()


def test_with_camera():
    """Test line detection with live camera feed."""
    logger = logging.getLogger(__name__)
    logger.info("Testing with camera feed")
    
    # Load configuration
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
    except:
        config = {
            "camera": {"device_id": 0, "width": 640, "height": 480, "fps": 30},
            "detection": {},
            "debug": {"show_detected_line": True, "print_angle": True}
        }
    
    # Initialize camera and detector
    camera_config = config.get("camera", {})
    camera = CameraInterface(
        device_id=camera_config.get("device_id", 0),
        width=camera_config.get("width", 640),
        height=camera_config.get("height", 480),
        fps=camera_config.get("fps", 30)
    )
    
    detector = LineDetector(config)
    
    try:
        # Open camera
        if not camera.open_camera():
            logger.error("Failed to open camera")
            return False
        
        logger.info("Camera opened. Press 'q' to quit, 's' to save current frame")
        
        frame_count = 0
        while True:
            # Capture frame
            frame = camera.capture_frame()
            
            if frame is not None:
                frame_count += 1
                
                # Detect line
                result = detector.detect_line_angle(frame)
                
                # Print results periodically
                if frame_count % 30 == 0:  # Every 30 frames
                    logger.info(f"Frame {frame_count}: Angle={result['angle']:.1f}°, "
                              f"Detected={result['line_detected']}, Conf={result['confidence']:.2f}")
                
                # Show debug visualization
                if 'debug_frame' in result:
                    cv2.imshow('Line Detection Test', result['debug_frame'])
                else:
                    cv2.imshow('Line Detection Test', frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save current frame and result
                    cv2.imwrite(f'test_frame_{frame_count}.jpg', frame)
                    if 'debug_frame' in result:
                        cv2.imwrite(f'test_debug_{frame_count}.jpg', result['debug_frame'])
                    logger.info(f"Saved frame {frame_count}")
            
            else:
                logger.warning("Failed to capture frame")
                time.sleep(0.1)
    
    except KeyboardInterrupt:
        logger.info("Test interrupted by user")
    
    finally:
        camera.close_camera()
        cv2.destroyAllWindows()
    
    return True


def main():
    """Main test function."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    logger.info("Starting line detection tests")
    
    # Check command line arguments
    if len(sys.argv) > 1:
        test_mode = sys.argv[1].lower()
    else:
        test_mode = "synthetic"
    
    if test_mode == "camera":
        logger.info("Running camera test")
        success = test_with_camera()
    elif test_mode == "synthetic":
        logger.info("Running synthetic image test")
        test_with_synthetic_images()
        success = True
    else:
        logger.error(f"Unknown test mode: {test_mode}")
        logger.info("Usage: python test_line_detection.py [synthetic|camera]")
        success = False
    
    logger.info("Line detection tests completed")
    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)