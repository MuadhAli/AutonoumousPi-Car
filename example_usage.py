#!/usr/bin/env python3
"""
Example usage of the Simple Line Follower system.

This script demonstrates basic usage of the line detection system
with different configuration options and use cases.
"""

import cv2
import time
import logging
from simple_line_follower import LineDetector, CameraInterface, ConfigManager

def basic_example():
    """Basic line detection example."""
    print("=== Basic Line Detection Example ===")
    
    # Initialize components
    config_manager = ConfigManager('config.json')
    camera = CameraInterface(device_id=0, width=640, height=480)
    detector = LineDetector(config_manager)
    
    # Open camera
    if not camera.open_camera():
        print("Error: Could not open camera")
        return
    
    print("Camera opened successfully")
    print("Press 'q' to quit, 's' to save frame")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            # Capture frame
            frame = camera.capture_frame()
            if frame is None:
                continue
            
            frame_count += 1
            
            # Detect line
            result = detector.detect_line_angle(frame)
            
            # Print results every 30 frames
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed
                
                print(f"Frame {frame_count:4d} | "
                      f"FPS: {fps:5.1f} | "
                      f"Angle: {result['angle']:6.1f}° | "
                      f"Detected: {result['line_detected']} | "
                      f"Confidence: {result['confidence']:.2f}")
            
            # Show debug frame if available
            if 'debug_frame' in result:
                cv2.imshow('Line Detection', result['debug_frame'])
            else:
                cv2.imshow('Line Detection', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"frame_{frame_count:06d}.jpg"
                cv2.imwrite(filename, result.get('debug_frame', frame))
                print(f"Saved frame: {filename}")
    
    finally:
        camera.close_camera()
        cv2.destroyAllWindows()
        
        # Final statistics
        elapsed = time.time() - start_time
        fps = frame_count / elapsed
        print(f"\nFinal Statistics:")
        print(f"Total frames: {frame_count}")
        print(f"Total time: {elapsed:.1f} seconds")
        print(f"Average FPS: {fps:.1f}")


def performance_example():
    """Example with performance optimization."""
    print("\n=== Performance Optimization Example ===")
    
    from simple_line_follower.performance_optimizer import PerformanceOptimizer
    
    # Initialize components
    config_manager = ConfigManager('config.json')
    camera = CameraInterface(device_id=0, width=640, height=480)
    detector = LineDetector(config_manager)
    optimizer = PerformanceOptimizer(config_manager.config)
    
    if not camera.open_camera():
        print("Error: Could not open camera")
        return
    
    print("Running with performance optimization...")
    print("Press 'q' to quit, 'p' for performance summary")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            frame = camera.capture_frame()
            if frame is None:
                continue
            
            frame_count += 1
            
            # Apply performance optimization
            optimized_frame, perf_metrics = optimizer.optimize_frame_processing(frame)
            
            # Detect line
            result = detector.detect_line_angle(optimized_frame)
            
            # Print performance metrics every 60 frames
            if frame_count % 60 == 0:
                print(f"Frame {frame_count:4d} | "
                      f"FPS: {perf_metrics['current_fps']:5.1f} | "
                      f"Memory: {perf_metrics['memory_mb']:5.1f} MB | "
                      f"Angle: {result['angle']:6.1f}°")
            
            # Show frame
            if 'debug_frame' in result:
                cv2.imshow('Optimized Line Detection', result['debug_frame'])
            else:
                cv2.imshow('Optimized Line Detection', optimized_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                status = optimizer.get_optimization_status()
                print(f"\nPerformance Status:")
                print(f"  Current FPS: {status['current_fps']:.1f}")
                print(f"  Recommended FPS: {status['recommended_fps']}")
                print(f"  Memory Usage: {status['memory_stats']['rss_mb']:.1f} MB")
                print(f"  Memory Pressure: {status['memory_stats']['system_percent']:.1f}%")
    
    finally:
        camera.close_camera()
        cv2.destroyAllWindows()
        optimizer.cleanup()
        
        print(f"\nProcessed {frame_count} frames in {time.time() - start_time:.1f} seconds")


def batch_processing_example():
    """Example of batch processing images."""
    print("\n=== Batch Processing Example ===")
    
    import os
    from pathlib import Path
    
    # Create test images directory if it doesn't exist
    test_dir = Path("test_images")
    if not test_dir.exists():
        print("Test images directory not found. Skipping batch example.")
        return
    
    # Initialize detector
    config_manager = ConfigManager('config.json')
    detector = LineDetector(config_manager)
    
    # Process all images in directory
    image_files = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
    
    if not image_files:
        print("No image files found in test_images directory")
        return
    
    print(f"Processing {len(image_files)} images...")
    
    results = []
    for i, image_file in enumerate(image_files):
        # Load image
        frame = cv2.imread(str(image_file))
        if frame is None:
            print(f"Warning: Could not load {image_file}")
            continue
        
        # Process image
        result = detector.detect_line_angle(frame)
        results.append({
            'filename': image_file.name,
            'angle': result['angle'],
            'detected': result['line_detected'],
            'confidence': result['confidence']
        })
        
        # Save debug image
        if 'debug_frame' in result:
            output_file = test_dir / f"processed_{image_file.name}"
            cv2.imwrite(str(output_file), result['debug_frame'])
        
        print(f"  {i+1:3d}/{len(image_files)} - {image_file.name}: "
              f"angle={result['angle']:6.1f}°, detected={result['line_detected']}")
    
    # Summary statistics
    detected_count = sum(1 for r in results if r['detected'])
    avg_angle = sum(abs(r['angle']) for r in results if r['detected']) / max(detected_count, 1)
    
    print(f"\nBatch Processing Summary:")
    print(f"  Total images: {len(results)}")
    print(f"  Lines detected: {detected_count} ({detected_count/len(results)*100:.1f}%)")
    print(f"  Average angle magnitude: {avg_angle:.1f}°")


def configuration_example():
    """Example of different configuration options."""
    print("\n=== Configuration Example ===")
    
    # Create custom configuration
    custom_config = {
        "camera": {
            "device_id": 0,
            "width": 320,  # Lower resolution for faster processing
            "height": 240,
            "fps": 15
        },
        "detection": {
            "binary_threshold": 100,  # Lower threshold for darker lines
            "min_contour_area": 50,   # Smaller minimum area
            "roi_height_ratio": 0.5   # Smaller ROI
        },
        "debug": {
            "show_detected_line": True,
            "print_angle": False,
            "log_level": "WARNING"
        },
        "performance": {
            "max_fps": 15,
            "enable_optimization": True,
            "memory_limit_mb": 50
        }
    }
    
    # Save custom configuration
    import json
    with open('custom_config.json', 'w') as f:
        json.dump(custom_config, f, indent=4)
    
    print("Created custom_config.json with optimized settings")
    
    # Use custom configuration
    config_manager = ConfigManager('custom_config.json')
    
    # Print configuration info
    print(f"Configuration loaded from: {config_manager.config_path}")
    print(f"Camera resolution: {config_manager.get('camera.width')}x{config_manager.get('camera.height')}")
    print(f"Max FPS: {config_manager.get('performance.max_fps')}")
    print(f"Binary threshold: {config_manager.get('detection.binary_threshold')}")


def main():
    """Run all examples."""
    print("Simple Line Follower - Example Usage")
    print("====================================")
    
    try:
        # Run configuration example first
        configuration_example()
        
        # Run basic example
        basic_example()
        
        # Run performance example
        performance_example()
        
        # Run batch processing example
        batch_processing_example()
        
    except KeyboardInterrupt:
        print("\nExamples interrupted by user")
    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()
    
    print("\nExamples completed!")


if __name__ == "__main__":
    main()