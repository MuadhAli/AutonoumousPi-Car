#!/usr/bin/env python3
"""
Quick test script to verify the line follower works without needing a camera.
"""

import cv2
import numpy as np
from simple_line_follower import LineDetector, ConfigManager

def create_test_image():
    """Create a test image with a black line."""
    # Create white background
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    
    # Draw a black line at 15 degree angle
    center_x, center_y = 320, 400
    angle = 15  # degrees
    length = 200
    
    # Calculate line endpoints
    angle_rad = np.radians(angle)
    dx = int(length * np.sin(angle_rad))
    dy = int(length * np.cos(angle_rad))
    
    start = (center_x - dx, center_y + dy)
    end = (center_x + dx, center_y - dy)
    
    # Draw the line
    cv2.line(img, start, end, (0, 0, 0), 10)  # Black line, 10px thick
    
    return img

def main():
    print("Testing Simple Line Follower...")
    
    # Create test image
    test_image = create_test_image()
    
    # Initialize line detector
    config_manager = ConfigManager('config.json')
    detector = LineDetector(config_manager)
    
    # Detect line
    result = detector.detect_line_angle(test_image)
    
    # Print results
    print(f"Line detected: {result['line_detected']}")
    print(f"Steering angle: {result['angle']:.1f} degrees")
    print(f"Confidence: {result['confidence']:.2f}")
    
    # Show the image with detection overlay
    if 'debug_frame' in result:
        cv2.imshow('Line Detection Test', result['debug_frame'])
    else:
        cv2.imshow('Line Detection Test', test_image)
    
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("Test completed successfully!")

if __name__ == "__main__":
    main()