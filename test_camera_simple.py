#!/usr/bin/env python3
"""
Simple camera test to verify the improved camera interface works.
"""

import cv2
from simple_line_follower import CameraInterface

def test_camera_simple():
    """Test the improved camera interface."""
    print("Testing improved camera interface...")
    
    # Try to open camera
    camera = CameraInterface(device_id=0, width=640, height=480)
    
    if camera.open_camera():
        print("✅ Camera opened successfully!")
        
        # Get camera info
        info = camera.get_camera_info()
        print(f"Camera info: {info}")
        
        # Try to capture a few frames
        print("Capturing test frames...")
        for i in range(5):
            frame = camera.capture_frame()
            if frame is not None:
                print(f"  Frame {i+1}: {frame.shape} - ✅")
            else:
                print(f"  Frame {i+1}: Failed - ❌")
        
        camera.close_camera()
        print("✅ Camera test completed successfully!")
        return True
        
    else:
        print("❌ Failed to open camera")
        return False

if __name__ == "__main__":
    test_camera_simple()