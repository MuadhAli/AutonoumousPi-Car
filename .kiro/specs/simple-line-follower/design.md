# Design Document

## Overview

The Simple Line Detection System is a computer vision application that processes camera frames to detect a single line and calculate the steering angle needed to follow it. The system is designed to be lightweight, running entirely on Raspberry Pi 4 CPU using OpenCV for image processing.

## Architecture

The system follows a simple pipeline architecture:

```
Camera Frame → Line Detection → Angle Calculation → Output (Steering Angle)
```

### Core Components

1. **Camera Interface**: Captures frames from USB camera
2. **Image Preprocessor**: Converts frames to optimal format for line detection
3. **Line Detector**: Identifies line pixels and extracts line geometry
4. **Angle Calculator**: Computes steering angle based on line position
5. **Visualizer**: Provides debugging output showing detected line and angle

## Components and Interfaces

### 1. LineDetector Class

**Purpose**: Main class that orchestrates the line detection pipeline

**Key Methods**:
- `detect_line_angle(frame)`: Main entry point, returns steering angle
- `preprocess_frame(frame)`: Prepares frame for line detection
- `find_line_pixels(processed_frame)`: Identifies line pixels
- `calculate_steering_angle(line_pixels)`: Computes angle from line position

**Input**: BGR camera frame (numpy array)
**Output**: Steering angle (float, -90 to +90 degrees) or None if no line detected

### 2. Image Preprocessing Pipeline

**Steps**:
1. Convert BGR to Grayscale
2. Apply Gaussian blur to reduce noise
3. Apply binary threshold to isolate dark line from light background
4. Apply morphological operations to clean up the binary image

**Parameters**:
- Blur kernel size: 5x5
- Binary threshold: 127 (adjustable)
- Morphological kernel: 3x3

### 3. Line Detection Algorithm

**Multi-Strategy Approach**: The system uses multiple detection methods in sequence for maximum robustness:

**Strategy 1: Enhanced Contour Detection** (Primary)
1. Find contours in binary image
2. Advanced filtering by area, aspect ratio, extent, solidity, and position
3. Multi-criteria scoring system for contour selection
4. Extract line centerline using contour moments

**Strategy 2: Skeleton-Based Detection** (For thin/broken lines)
1. Create morphological skeleton of binary image
2. Extract skeleton points and calculate centroid
3. Useful for thin lines that don't form good contours

**Strategy 3: Centroid-Based Detection** (For noisy conditions)
1. Find all line pixels in binary image
2. Calculate centroid of pixel clusters
3. Filter pixels around centroid for main line region

**Strategy 4: Hough Line Transform** (Fallback for edge cases)
1. Apply Canny edge detection
2. Use HoughLinesP to detect line segments
3. Filter segments by angle, position, and length
4. Combine multiple segments into single representative line

### 4. Enhanced Angle Calculation Method

**Multi-Algorithm Approach**: The system uses multiple angle calculation methods for maximum accuracy:

**Method 1: Basic Trigonometric Calculation**
- Calculate horizontal offset from frame center
- Use arctangent to convert offset to angle
- Simple and reliable baseline method

**Method 2: Perspective-Corrected Calculation**
- Accounts for camera mounting angle and perspective distortion
- Applies correction factor based on line distance from camera
- Better accuracy for lines at different distances

**Method 3: Distance-Weighted Calculation**
- Weights line influence based on distance from camera
- Closer lines (lower in frame) have more steering influence
- Reduces impact of distant line segments

**Method 4: Combined Weighted Average**
- Combines all methods using configurable weights
- Basic method: 50%, Perspective: 30%, Distance: 20%
- Provides robust angle calculation

**Method 5: Temporal Smoothing**
- Applies exponential smoothing with previous angles
- Reduces jitter and provides stable steering commands
- Configurable smoothing factor

### 5. Advanced ROI Processing

**Multi-Strategy ROI System**: Three different ROI strategies for optimal line detection:

**Strategy 1: Rectangular ROI**
- Simple rectangular region in bottom portion of frame
- Fast processing, good for straight roads
- Configurable height ratio

**Strategy 2: Trapezoidal ROI** (Default)
- Perspective-aware trapezoid shape
- Wider at bottom (closer), narrower at top (further)
- Mimics natural road perspective view

**Strategy 3: Adaptive ROI**
- Dynamically adjusts based on previous line detections
- Creates focused regions around recent line positions
- Improves efficiency and reduces false positives
- Maintains history of recent detections

## Data Models

### Frame Data Structure
```python
frame: numpy.ndarray  # Shape: (height, width, 3) - BGR image
```

### Line Detection Result
```python
{
    'angle': float,           # Steering angle (-90 to +90)
    'line_detected': bool,    # Whether line was found
    'line_center': tuple,     # (x, y) coordinates of line center
    'confidence': float       # Detection confidence (0.0 to 1.0)
}
```

### Configuration Parameters
```python
{
    'blur_kernel_size': int,      # Gaussian blur kernel size
    'binary_threshold': int,      # Binary threshold value
    'min_contour_area': int,      # Minimum contour area for line
    'roi_height_ratio': float,    # Region of interest height (0.0 to 1.0)
    'debug_mode': bool           # Enable visual debugging
}
```

## Error Handling

### Camera Errors
- **Camera not found**: Return error message and exit gracefully
- **Frame capture failure**: Skip frame and continue with next frame
- **Invalid frame data**: Log warning and skip frame

### Line Detection Errors
- **No line detected**: Return None angle with appropriate status
- **Multiple lines detected**: Select largest/most central line
- **Noisy detection**: Apply smoothing filter to angle output

### System Errors
- **OpenCV import failure**: Provide clear error message with installation instructions
- **Memory errors**: Reduce frame resolution or processing frequency
- **Configuration errors**: Use default values and log warnings

## Testing Strategy

### Unit Tests
1. **Image Preprocessing**: Test with known input images
2. **Line Detection**: Test with synthetic line images
3. **Angle Calculation**: Verify angle calculations with known line positions
4. **Edge Cases**: Test with no line, multiple lines, curved lines

### Integration Tests
1. **Camera Integration**: Test with real camera feed
2. **Performance Testing**: Measure processing time per frame
3. **Accuracy Testing**: Compare calculated angles with expected values

### Test Data
- Synthetic images with straight lines at various angles
- Real camera images from different lighting conditions
- Edge case images (no line, multiple lines, curved lines)

## Performance Considerations

### Target Performance
- **Processing Speed**: Minimum 10 FPS on Raspberry Pi 4
- **Latency**: Maximum 100ms from frame capture to angle output
- **Memory Usage**: Maximum 100MB RAM
- **CPU Usage**: Maximum 50% of single core

### Optimization Strategies
1. **Frame Resolution**: Use 320x240 or 640x480 for balance of speed/accuracy
2. **Region of Interest**: Process only bottom half of frame
3. **Algorithm Choice**: Use contour detection (faster) over Hough transform
4. **Memory Management**: Reuse numpy arrays where possible

## Deployment Configuration

### Hardware Requirements
- Raspberry Pi 4 (2GB RAM minimum)
- USB Camera (any resolution, 30 FPS capable)
- MicroSD card (16GB minimum)

### Software Dependencies
- Python 3.7+
- OpenCV 4.5+
- NumPy 1.19+
- (Optional) Matplotlib for debugging visualizations

### Installation Steps
1. Install Raspberry Pi OS
2. Install Python dependencies: `pip install opencv-python numpy`
3. Connect USB camera
4. Run line detection system

### Configuration File (config.json)
```json
{
    "camera": {
        "device_id": 0,
        "width": 640,
        "height": 480,
        "fps": 30
    },
    "detection": {
        "blur_kernel_size": 5,
        "binary_threshold": 127,
        "min_contour_area": 100,
        "roi_height_ratio": 0.6
    },
    "debug": {
        "show_processed_image": true,
        "show_detected_line": true,
        "print_angle": true
    }
}
```