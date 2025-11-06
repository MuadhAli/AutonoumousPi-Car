#!/usr/bin/env python3
"""
Test script for configuration management and debugging features.

This script demonstrates and tests the configuration system and debug utilities.
"""

import logging
import cv2
import numpy as np
import json
import time
from simple_line_follower import (
    ConfigManager, LineDetector, CameraInterface, 
    DebugVisualizer, PerformanceMonitor, setup_logging, create_debug_session
)


def test_configuration_system():
    """Test the configuration management system."""
    print("=== Testing Configuration System ===")
    
    # Test 1: Create config manager with default config
    print("\n1. Testing default configuration...")
    config_manager = ConfigManager()
    
    # Display config info
    config_info = config_manager.get_config_info()
    print(f"Config file exists: {config_info['config_exists']}")
    print(f"Configuration valid: {config_info['valid']}")
    print(f"Total parameters: {config_info['total_parameters']}")
    print(f"Sections: {config_info['sections']}")
    
    if config_info['errors']:
        print(f"Validation errors: {config_info['errors']}")
    
    # Test 2: Get and set configuration values
    print("\n2. Testing configuration get/set...")
    
    # Get values using dot notation
    camera_width = config_manager.get('camera.width')
    roi_strategy = config_manager.get('detection.roi_strategy')
    debug_mode = config_manager.get('debug.show_detected_line')
    
    print(f"Camera width: {camera_width}")
    print(f"ROI strategy: {roi_strategy}")
    print(f"Debug mode: {debug_mode}")
    
    # Set new values
    config_manager.set('camera.width', 800)
    config_manager.set('detection.roi_strategy', 'adaptive')
    config_manager.set('debug.show_detected_line', False)
    
    # Verify changes
    print(f"Updated camera width: {config_manager.get('camera.width')}")
    print(f"Updated ROI strategy: {config_manager.get('detection.roi_strategy')}")
    print(f"Updated debug mode: {config_manager.get('debug.show_detected_line')}")
    
    # Test 3: Configuration validation
    print("\n3. Testing configuration validation...")
    
    # Set invalid values
    config_manager.set('camera.width', -100)  # Invalid
    config_manager.set('detection.binary_threshold', 300)  # Invalid
    
    validation_result = config_manager.validate_config()
    print(f"Validation result: {validation_result['valid']}")
    if validation_result['errors']:
        print("Validation errors:")
        for error in validation_result['errors']:
            print(f"  - {error}")
    
    # Test 4: Save and load configuration
    print("\n4. Testing save/load configuration...")
    
    # Reset to valid values
    config_manager.reset_to_defaults('camera')
    config_manager.reset_to_defaults('detection')
    
    # Save configuration
    test_config_path = "test_config.json"
    success = config_manager.save_config(test_config_path)
    print(f"Configuration saved: {success}")
    
    # Load configuration
    new_config_manager = ConfigManager(test_config_path)
    loaded_width = new_config_manager.get('camera.width')
    print(f"Loaded camera width: {loaded_width}")
    
    # Test 5: Export/Import configuration
    print("\n5. Testing export/import configuration...")
    
    # Export configuration
    config_json = config_manager.export_config()
    print(f"Exported config length: {len(config_json)} characters")
    
    # Import configuration
    import_success = new_config_manager.import_config(config_json)
    print(f"Configuration imported: {import_success}")
    
    print("Configuration system tests completed!")


def test_debug_visualization():
    """Test the debug visualization system."""
    print("\n=== Testing Debug Visualization ===")
    
    # Create test configuration
    config = {
        'debug': {
            'show_processed_image': True,
            'show_detected_line': True,
            'save_debug_frames': False,
            'debug_frame_interval': 1
        },
        'detection': {
            'roi_strategy': 'trapezoidal',
            'roi_height_ratio': 0.6
        }
    }
    
    # Create debug visualizer
    visualizer = DebugVisualizer(config)
    
    # Create test image with line
    test_image = np.ones((480, 640, 3), dtype=np.uint8) * 255
    cv2.line(test_image, (320, 100), (350, 400), (0, 0, 0), 8)
    
    # Create processed frame (binary)
    processed_frame = np.zeros((480, 640), dtype=np.uint8)
    cv2.line(processed_frame, (320, 100), (350, 400), 255, 8)
    
    # Create detection result
    detection_result = {
        'line_detected': True,
        'angle': 15.5,
        'line_center': (335, 250),
        'confidence': 0.85
    }
    
    # Create performance info
    performance_info = {
        'processing_time_ms': 45.2,
        'fps': 22.1,
        'total_frames': 150
    }
    
    print("1. Creating debug visualization...")
    debug_frame = visualizer.create_debug_frame(
        test_image, processed_frame, detection_result, performance_info
    )
    
    print(f"Debug frame shape: {debug_frame.shape}")
    
    # Show debug frame
    cv2.imshow('Debug Visualization Test', debug_frame)
    print("Debug frame displayed. Press any key to continue...")
    cv2.waitKey(0)
    
    # Test processing steps visualization
    print("\n2. Creating processing steps visualization...")
    
    # Create mock processing steps
    processing_steps = {
        'grayscale': cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY),
        'blurred': cv2.GaussianBlur(cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY), (5, 5), 0),
        'binary': processed_frame,
        'cleaned': processed_frame,
        'roi_applied': processed_frame
    }
    
    steps_visualization = visualizer.create_processing_steps_visualization(
        test_image, processing_steps
    )
    
    cv2.imshow('Processing Steps Visualization', steps_visualization)
    print("Processing steps displayed. Press any key to continue...")
    cv2.waitKey(0)
    
    cv2.destroyAllWindows()
    print("Debug visualization tests completed!")


def test_performance_monitoring():
    """Test the performance monitoring system."""
    print("\n=== Testing Performance Monitoring ===")
    
    # Create test configuration
    config = {
        'performance': {
            'enable_profiling': True,
            'processing_timeout': 100
        }
    }
    
    # Create performance monitor
    monitor = PerformanceMonitor(config)
    
    print("1. Simulating frame processing...")
    
    # Simulate processing multiple frames
    for i in range(10):
        # Start timing
        start_time = monitor.start_frame_timing()
        
        # Simulate processing work
        time.sleep(0.02 + np.random.random() * 0.03)  # 20-50ms processing time
        
        # Create mock detection result
        detection_result = {
            'line_detected': np.random.random() > 0.2,  # 80% success rate
            'angle': np.random.uniform(-30, 30),
            'confidence': np.random.uniform(0.5, 1.0)
        }
        
        # End timing
        perf_info = monitor.end_frame_timing(start_time, detection_result)
        
        print(f"Frame {i+1}: {perf_info['processing_time_ms']:.1f}ms, "
              f"FPS: {perf_info['fps']:.1f}, "
              f"Success Rate: {perf_info['detection_success_rate']:.1%}")
    
    print("\n2. Performance summary...")
    summary = monitor.get_performance_summary()
    
    print(f"Total frames: {summary['total_frames']}")
    print(f"Detection success rate: {summary['detection_success_rate']:.1%}")
    print(f"Average FPS: {summary['avg_fps']:.1f}")
    print(f"Average processing time: {summary['avg_processing_time_ms']:.1f}ms")
    print(f"Min processing time: {summary['min_processing_time_ms']:.1f}ms")
    print(f"Max processing time: {summary['max_processing_time_ms']:.1f}ms")
    print(f"Uptime: {summary['uptime_seconds']:.1f} seconds")
    
    # Test logging
    print("\n3. Testing performance logging...")
    monitor.log_performance_summary()
    
    print("Performance monitoring tests completed!")


def test_integrated_debug_session():
    """Test integrated debug session with line detector."""
    print("\n=== Testing Integrated Debug Session ===")
    
    # Create configuration with debug enabled
    config_manager = ConfigManager()
    config_manager.set('debug.show_detected_line', True)
    config_manager.set('debug.print_angle', True)
    config_manager.set('performance.enable_profiling', True)
    
    # Create debug session
    visualizer, monitor = create_debug_session(config_manager.config)
    
    # Create line detector with debug enabled
    detector = LineDetector(config_manager)
    
    print("1. Testing line detection with debug enabled...")
    
    # Create test images with different scenarios
    test_scenarios = [
        ("straight_line", 320, 0),
        ("left_angle", 250, -20),
        ("right_angle", 390, 25),
        ("no_line", None, None)
    ]
    
    for scenario_name, line_x, expected_angle in test_scenarios:
        print(f"\nTesting scenario: {scenario_name}")
        
        # Create test image
        test_image = np.ones((480, 640, 3), dtype=np.uint8) * 255
        
        if line_x is not None:
            cv2.line(test_image, (line_x, 100), (line_x, 400), (0, 0, 0), 8)
        
        # Detect line
        result = detector.detect_line_angle(test_image)
        
        # Print results
        print(f"  Line detected: {result['line_detected']}")
        if result['line_detected']:
            print(f"  Calculated angle: {result['angle']:.1f}°")
            if expected_angle is not None:
                error = abs(result['angle'] - expected_angle)
                print(f"  Expected angle: {expected_angle}°, Error: {error:.1f}°")
            print(f"  Confidence: {result['confidence']:.2f}")
        
        # Show debug frame if available
        if 'debug_frame' in result:
            cv2.imshow(f'Debug: {scenario_name}', result['debug_frame'])
            cv2.waitKey(1000)  # Show for 1 second
        
        # Show performance info
        if 'performance' in result:
            perf = result['performance']
            print(f"  Processing time: {perf['processing_time_ms']:.1f}ms")
            print(f"  Current FPS: {perf['fps']:.1f}")
    
    cv2.destroyAllWindows()
    
    # Get final performance summary
    if detector.performance_monitor:
        print("\n2. Final performance summary...")
        detector.performance_monitor.log_performance_summary()
    
    print("Integrated debug session tests completed!")


def test_logging_system():
    """Test the logging system configuration."""
    print("\n=== Testing Logging System ===")
    
    # Test different log levels
    log_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR']
    
    for level in log_levels:
        print(f"\n1. Testing log level: {level}")
        
        config = {'debug': {'log_level': level}}
        setup_logging(config)
        
        logger = logging.getLogger('test_logger')
        logger.debug("This is a debug message")
        logger.info("This is an info message")
        logger.warning("This is a warning message")
        logger.error("This is an error message")
    
    print("Logging system tests completed!")


def main():
    """Main test function."""
    print("Configuration and Debug Features Test Suite")
    print("=" * 50)
    
    try:
        # Run all tests
        test_configuration_system()
        test_debug_visualization()
        test_performance_monitoring()
        test_integrated_debug_session()
        test_logging_system()
        
        print("\n" + "=" * 50)
        print("All tests completed successfully!")
        
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Cleanup
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()