#!/usr/bin/env python3
"""
Camera testing script to help diagnose camera issues on Windows.
"""

import cv2
import numpy as np

def test_camera_devices():
    """Test different camera device IDs to find working cameras."""
    print("Testing camera devices...")
    
    working_cameras = []
    
    for device_id in range(5):  # Test devices 0-4
        print(f"Testing camera device {device_id}...")
        
        try:
            cap = cv2.VideoCapture(device_id)
            
            if cap.isOpened():
                # Try to read a frame
                ret, frame = cap.read()
                
                if ret and frame is not None:
                    height, width = frame.shape[:2]
                    print(f"  ✓ Device {device_id}: Working! Resolution: {width}x{height}")
                    working_cameras.append(device_id)
                else:
                    print(f"  ✗ Device {device_id}: Can't capture frames")
            else:
                print(f"  ✗ Device {device_id}: Can't open")
            
            cap.release()
            
        except Exception as e:
            print(f"  ✗ Device {device_id}: Error - {e}")
    
    return working_cameras

def test_camera_backends():
    """Test different camera backends."""
    print("\nTesting camera backends...")
    
    backends = [
        (cv2.CAP_DSHOW, "DirectShow"),
        (cv2.CAP_MSMF, "Media Foundation"),
        (cv2.CAP_V4L2, "Video4Linux2"),
        (cv2.CAP_ANY, "Any")
    ]
    
    working_backends = []
    
    for backend_id, backend_name in backends:
        print(f"Testing {backend_name} backend...")
        
        try:
            cap = cv2.VideoCapture(0, backend_id)
            
            if cap.isOpened():
                ret, frame = cap.read()
                
                if ret and frame is not None:
                    print(f"  ✓ {backend_name}: Working!")
                    working_backends.append((backend_id, backend_name))
                else:
                    print(f"  ✗ {backend_name}: Can't capture frames")
            else:
                print(f"  ✗ {backend_name}: Can't open")
            
            cap.release()
            
        except Exception as e:
            print(f"  ✗ {backend_name}: Error - {e}")
    
    return working_backends

def test_camera_with_settings():
    """Test camera with different settings."""
    print("\nTesting camera with different settings...")
    
    # Try DirectShow backend (usually works better on Windows)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    if not cap.isOpened():
        print("Can't open camera with DirectShow backend")
        return False
    
    # Try different resolutions
    resolutions = [
        (640, 480),
        (320, 240),
        (1280, 720),
        (800, 600)
    ]
    
    for width, height in resolutions:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
        ret, frame = cap.read()
        
        if ret and frame is not None:
            actual_height, actual_width = frame.shape[:2]
            print(f"  ✓ Resolution {width}x{height}: Got {actual_width}x{actual_height}")
        else:
            print(f"  ✗ Resolution {width}x{height}: Failed")
    
    cap.release()
    return True

def main():
    print("Camera Diagnostic Tool")
    print("=" * 50)
    
    # Test 1: Find working camera devices
    working_cameras = test_camera_devices()
    
    if not working_cameras:
        print("\n❌ No working cameras found!")
        print("\nTroubleshooting tips:")
        print("1. Make sure your camera is connected")
        print("2. Close other applications using the camera (Skype, Teams, etc.)")
        print("3. Try a different USB port")
        print("4. Check Windows camera privacy settings")
        return
    
    print(f"\n✅ Found {len(working_cameras)} working camera(s): {working_cameras}")
    
    # Test 2: Test different backends
    working_backends = test_camera_backends()
    
    if working_backends:
        print(f"\n✅ Working backends: {[name for _, name in working_backends]}")
        
        # Recommend best backend
        if any(backend_id == cv2.CAP_DSHOW for backend_id, _ in working_backends):
            print("\n💡 Recommendation: Use DirectShow backend (cv2.CAP_DSHOW)")
        else:
            print(f"\n💡 Recommendation: Use {working_backends[0][1]} backend")
    
    # Test 3: Test with different settings
    test_camera_with_settings()
    
    print("\n" + "=" * 50)
    print("Diagnostic complete!")

if __name__ == "__main__":
    main()