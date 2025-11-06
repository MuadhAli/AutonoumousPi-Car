#!/usr/bin/env python3
"""
Demo of the line follower system without requiring a camera.
Uses synthetic images and video files to demonstrate functionality.
"""

import cv2
import numpy as np
import time
from simple_line_follower import LineDetector, ConfigManager
from simple_line_follower.performance_optimizer import PerformanceOptimizer

def create_test_images():
    """Create a series of test images with lines at different angles."""
    images = []
    angles = [-30, -15, 0, 15, 30, 45, -45]
    
    for angle in angles:
        # Create white background
        img = np.ones((480, 640, 3), dtype=np.uint8) * 255
        
        # Calculate line endpoints
        center_x, center_y = 320, 400
        length = 200
        angle_rad = np.radians(angle)
        
        dx = int(length * np.sin(angle_rad))
        dy = int(length * np.cos(angle_rad))
        
        start = (center_x - dx, center_y + dy)
        end = (center_x + dx, center_y - dy)
        
        # Draw the line
        cv2.line(img, start, end, (0, 0, 0), 12)  # Black line, 12px thick
        
        # Add some noise for realism
        noise = np.random.randint(0, 30, img.shape, dtype=np.uint8)
        img = cv2.subtract(img, noise)
        
        images.append((img, angle))
    
    return images

def demo_basic_detection():
    """Demo basic line detection without camera."""
    print("=== Basic Line Detection Demo ===")
    
    # Initialize components
    config_manager = ConfigManager('config.json')
    detector = LineDetector(config_manager)
    
    # Create test images
    test_images = create_test_images()
    
    print(f"Testing {len(test_images)} synthetic images...")
    
    for i, (image, expected_angle) in enumerate(test_images):
        # Detect line
        result = detector.detect_line_angle(image)
        
        detected_angle = result['angle']
        detected = result['line_detected']
        confidence = result['confidence']
        
        # Calculate error
        angle_error = abs(detected_angle - expected_angle) if detected else float('inf')
        
        print(f"Image {i+1}: Expected={expected_angle:+3.0f}°, "
              f"Detected={detected_angle:+6.1f}°, "
              f"Error={angle_error:5.1f}°, "
              f"Confidence={confidence:.2f}")
        
        # Show image with detection overlay
        if 'debug_frame' in result:
            cv2.imshow(f'Detection Demo - Image {i+1}', result['debug_frame'])
            cv2.waitKey(1000)  # Show for 1 second
        
    cv2.destroyAllWindows()
    print("Basic detection demo completed!\n")

def demo_performance_optimization():
    """Demo performance optimization features."""
    print("=== Performance Optimization Demo ===")
    
    # Initialize components with performance optimization
    config_manager = ConfigManager('config.json')
    detector = LineDetector(config_manager)
    optimizer = PerformanceOptimizer(config_manager.config)
    
    # Create test images
    test_images = create_test_images()
    
    print("Running performance optimization demo...")
    
    total_processing_time = 0
    frame_count = 0
    
    for i, (image, expected_angle) in enumerate(test_images):
        # Apply performance optimization
        start_time = time.time()
        optimized_frame, perf_metrics = optimizer.optimize_frame_processing(image)
        
        # Detect line
        result = detector.detect_line_angle(optimized_frame)
        
        processing_time = time.time() - start_time
        total_processing_time += processing_time
        frame_count += 1
        
        print(f"Frame {i+1}: "
              f"Angle={result['angle']:+6.1f}°, "
              f"Time={processing_time*1000:5.1f}ms, "
              f"FPS={perf_metrics['current_fps']:5.1f}, "
              f"Memory={perf_metrics['memory_mb']:5.1f}MB")
    
    # Show performance summary
    avg_processing_time = total_processing_time / frame_count
    avg_fps = 1.0 / avg_processing_time
    
    print(f"\nPerformance Summary:")
    print(f"  Average processing time: {avg_processing_time*1000:.1f} ms")
    print(f"  Average FPS: {avg_fps:.1f}")
    
    # Get optimization status
    status = optimizer.get_optimization_status()
    print(f"  Memory usage: {status['memory_stats']['rss_mb']:.1f} MB")
    print(f"  Recommended FPS: {status['recommended_fps']}")
    
    # Cleanup
    optimizer.cleanup()
    print("Performance optimization demo completed!\n")

def demo_interactive_simulation():
    """Demo interactive simulation with synthetic video."""
    print("=== Interactive Simulation Demo ===")
    print("Press 'q' to quit, 'p' for performance stats")
    
    # Initialize components
    config_manager = ConfigManager('config.json')
    detector = LineDetector(config_manager)
    optimizer = PerformanceOptimizer(config_manager.config)
    
    # Create a sequence of images simulating a curved path
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            # Generate dynamic line angle (simulating a curved path)
            t = time.time() - start_time
            angle = 30 * np.sin(t * 0.5)  # Oscillating between -30 and +30 degrees
            
            # Create synthetic frame
            img = np.ones((480, 640, 3), dtype=np.uint8) * 255
            
            center_x, center_y = 320, 400
            length = 200
            angle_rad = np.radians(angle)
            
            dx = int(length * np.sin(angle_rad))
            dy = int(length * np.cos(angle_rad))
            
            start = (center_x - dx, center_y + dy)
            end = (center_x + dx, center_y - dy)
            
            cv2.line(img, start, end, (0, 0, 0), 12)
            
            # Add some random noise
            if frame_count % 10 == 0:  # Add noise every 10 frames
                noise_x = np.random.randint(-20, 21)
                noise_y = np.random.randint(-10, 11)
                start = (start[0] + noise_x, start[1] + noise_y)
                end = (end[0] + noise_x, end[1] + noise_y)
                cv2.line(img, start, end, (128, 128, 128), 4)  # Gray noise line
            
            # Process with optimization
            optimized_frame, perf_metrics = optimizer.optimize_frame_processing(img)
            result = detector.detect_line_angle(optimized_frame)
            
            frame_count += 1
            
            # Display results
            if frame_count % 30 == 0:  # Print every 30 frames
                elapsed = time.time() - start_time
                fps = frame_count / elapsed
                print(f"Frame {frame_count:4d}: "
                      f"Expected={angle:+6.1f}°, "
                      f"Detected={result['angle']:+6.1f}°, "
                      f"FPS={fps:5.1f}")
            
            # Show frame
            if 'debug_frame' in result:
                display_frame = result['debug_frame']
            else:
                display_frame = optimized_frame
            
            # Add text overlay
            cv2.putText(display_frame, f"Expected: {angle:+5.1f}°", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, f"Detected: {result['angle']:+5.1f}°", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(display_frame, f"FPS: {perf_metrics['current_fps']:4.1f}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            cv2.imshow('Interactive Simulation', display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(30) & 0xFF  # ~30 FPS
            if key == ord('q'):
                break
            elif key == ord('p'):
                status = optimizer.get_optimization_status()
                print(f"\nPerformance Status:")
                print(f"  Current FPS: {status['current_fps']:.1f}")
                print(f"  Memory: {status['memory_stats']['rss_mb']:.1f} MB")
                print(f"  Recommended FPS: {status['recommended_fps']}")
    
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user")
    
    finally:
        cv2.destroyAllWindows()
        optimizer.cleanup()
        
        # Final stats
        elapsed = time.time() - start_time
        fps = frame_count / elapsed
        print(f"\nSimulation completed:")
        print(f"  Total frames: {frame_count}")
        print(f"  Total time: {elapsed:.1f} seconds")
        print(f"  Average FPS: {fps:.1f}")

def main():
    """Run all demos."""
    print("Simple Line Follower - Camera-Free Demo")
    print("=" * 50)
    
    try:
        # Run demos
        demo_basic_detection()
        demo_performance_optimization()
        demo_interactive_simulation()
        
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"Demo error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\nAll demos completed!")

if __name__ == "__main__":
    main()