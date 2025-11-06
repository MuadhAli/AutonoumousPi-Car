# Simple Line Follower

A computer vision system for detecting lines and calculating steering angles, optimized for Raspberry Pi 4.

## Overview

This system detects a single line in camera frames and calculates the steering angle needed to follow it. It's designed to be simple, lightweight, and easy to integrate with robotic control systems.

## Features

- **Simple API**: Just call `detect_line_angle(frame)` to get steering angle
- **Pi 4 Optimized**: Runs efficiently on Raspberry Pi 4 CPU (no external accelerators needed)
- **Performance Optimization**: Advanced memory management, adaptive FPS, and resource monitoring
- **Multiple Operation Modes**: Interactive, batch processing, and benchmark modes
- **Configurable**: Easy configuration via JSON file
- **Visual Debugging**: Shows detected lines and calculated angles
- **Robust**: Handles various lighting conditions and line types
- **Comprehensive Testing**: Unit tests and validation suite included

## Hardware Requirements

- Raspberry Pi 4 (2GB RAM minimum)
- USB Camera (any resolution, 30 FPS capable)
- MicroSD card (16GB minimum)

## Software Requirements

- Python 3.7+
- OpenCV 4.5+
- NumPy 1.19+

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Connect USB camera to Pi 4

3. Test camera:
```bash
python -m simple_line_follower.camera_interface
```

## Quick Start

```python
from simple_line_follower import LineDetector, CameraInterface

# Initialize camera and line detector
camera = CameraInterface()
detector = LineDetector()

# Open camera
if camera.open_camera():
    # Capture frame
    frame = camera.capture_frame()
    
    # Detect line and get steering angle
    result = detector.detect_line_angle(frame)
    
    if result['line_detected']:
        angle = result['angle']
        confidence = result['confidence']
        print(f"Steering angle: {angle:.1f}°, Confidence: {confidence:.2f}")
        
        # Use the angle for robot control
        # robot.set_steering_angle(angle)
    else:
        print("No line detected")
    
    camera.close_camera()
```

## Usage

### Interactive Mode (Default)
```bash
# Run with live camera feed and visual feedback
python main.py

# With custom configuration
python main.py --config custom_config.json

# With verbose logging
python main.py --verbose
```

### Batch Processing Mode
```bash
# Process video file
python main.py --mode batch --input video.mp4 --output result.mp4

# Process image directory
python main.py --mode batch --input images/ --output processed/
```

### Benchmark Mode
```bash
# Run performance benchmark
python main.py --mode benchmark --duration 60
```

### Example Scripts
```bash
# Run comprehensive examples
python example_usage.py

# Run unit tests
python run_tests.py
```

## Configuration

Edit `config.json` to adjust system parameters:

- `camera`: Camera settings (resolution, FPS, device ID)
- `detection`: Line detection parameters (thresholds, ROI, algorithms)
- `debug`: Visual debugging and logging options
- `performance`: Optimization settings (memory limits, FPS control, profiling)

### Performance Optimization Settings

```json
{
    "performance": {
        "max_fps": 30,
        "adaptive_fps": true,
        "enable_optimization": true,
        "memory_limit_mb": 100,
        "use_threading": true,
        "enable_profiling": false
    }
}
```

For detailed configuration options, see [USAGE.md](USAGE.md).

## Project Structure

```
simple_line_follower/
├── __init__.py              # Package initialization
├── camera_interface.py      # Camera capture functionality
├── line_detector.py         # Line detection and angle calculation
├── config_manager.py        # Configuration handling
├── debug_utils.py           # Debug visualization and logging
├── image_utils.py           # Image processing utilities
├── performance_optimizer.py # Performance optimization system
└── test_utils.py            # Testing and validation utilities

tests/                       # Unit tests
├── test_camera_interface.py
├── test_line_detector.py
└── ...

main.py                      # Main application with multiple modes
example_usage.py             # Usage examples
config.json                  # Configuration file
requirements.txt             # Python dependencies
USAGE.md                     # Detailed usage guide
README.md                    # This file
```

## License

Open source - feel free to modify and use for your projects!