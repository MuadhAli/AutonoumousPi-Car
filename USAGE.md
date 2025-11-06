# Simple Line Follower - Usage Guide

## Overview

The Simple Line Follower is a computer vision system designed for Raspberry Pi 4 that detects lines in camera frames and calculates steering angles. This system focuses purely on computer vision and angle calculation without motor control functionality.

## Quick Start

### Basic Usage

```bash
# Run with default settings (interactive mode)
python main.py

# Run with custom configuration
python main.py --config my_config.json

# Enable verbose logging
python main.py --verbose
```

### Interactive Mode Controls

When running in interactive mode, use these keyboard controls:

- `q` - Quit application
- `s` - Save current frame
- `r` - Reset performance statistics
- `p` - Print performance summary
- `c` - Print current configuration
- `d` - Toggle debug visualization
- `Space` - Pause/Resume processing

## Operation Modes

### 1. Interactive Mode (Default)

Real-time line detection with camera feed and visual feedback.

```bash
python main.py --mode interactive
```

Features:
- Live camera feed with line detection overlay
- Real-time steering angle calculation
- Performance monitoring
- Interactive controls

### 2. Batch Mode

Process video files or image sequences.

```bash
# Process video file
python main.py --mode batch --input video.mp4 --output result.mp4

# Process image directory
python main.py --mode batch --input images/ --output processed/
```

Features:
- Supports MP4, AVI video formats
- Supports JPG, PNG image formats
- Optional output video/image generation
- Progress tracking

### 3. Benchmark Mode

Performance testing and optimization analysis.

```bash
# Run 60-second benchmark
python main.py --mode benchmark --duration 60

# Run 30-second benchmark
python main.py --mode benchmark --duration 30
```

Features:
- Comprehensive performance metrics
- Memory usage analysis
- FPS measurement
- Optimization recommendations

## Configuration

### Configuration File Structure

The system uses JSON configuration files. Default configuration is in `config.json`:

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
        "roi_height_ratio": 0.6,
        "roi_strategy": "trapezoidal"
    },
    "debug": {
        "show_detected_line": true,
        "print_angle": true,
        "log_level": "INFO"
    },
    "performance": {
        "max_fps": 30,
        "enable_optimization": true,
        "memory_limit_mb": 100
    }
}
```

### Key Configuration Sections

#### Camera Settings
- `device_id`: USB camera device ID (usually 0)
- `width/height`: Camera resolution
- `fps`: Target frame rate

#### Detection Settings
- `binary_threshold`: Threshold for line detection (0-255)
- `min_contour_area`: Minimum line area in pixels
- `roi_height_ratio`: Region of interest height (0.0-1.0)
- `blur_kernel_size`: Gaussian blur kernel size

#### Performance Settings
- `max_fps`: Maximum processing frame rate
- `enable_optimization`: Enable performance optimizations
- `memory_limit_mb`: Memory usage limit in MB
- `adaptive_fps`: Enable adaptive frame rate control

## API Usage

### Basic Line Detection

```python
from simple_line_follower import LineDetector, CameraInterface, ConfigManager

# Initialize components
config_manager = ConfigManager('config.json')
camera = CameraInterface(device_id=0, width=640, height=480)
detector = LineDetector(config_manager)

# Open camera
if camera.open_camera():
    # Capture and process frame
    frame = camera.capture_frame()
    result = detector.detect_line_angle(frame)
    
    print(f"Steering angle: {result['angle']:.1f} degrees")
    print(f"Line detected: {result['line_detected']}")
    
    camera.close_camera()
```

### With Performance Optimization

```python
from simple_line_follower import LineDetector, CameraInterface, ConfigManager
from simple_line_follower.performance_optimizer import PerformanceOptimizer

# Initialize with performance optimization
config_manager = ConfigManager('config.json')
camera = CameraInterface(device_id=0, width=640, height=480)
detector = LineDetector(config_manager)
optimizer = PerformanceOptimizer(config_manager.config)

if camera.open_camera():
    frame = camera.capture_frame()
    
    # Apply performance optimization
    optimized_frame, perf_metrics = optimizer.optimize_frame_processing(frame)
    
    # Detect line
    result = detector.detect_line_angle(optimized_frame)
    
    print(f"Angle: {result['angle']:.1f}°")
    print(f"FPS: {perf_metrics['current_fps']:.1f}")
    print(f"Memory: {perf_metrics['memory_mb']:.1f} MB")
    
    camera.close_camera()
    optimizer.cleanup()
```

### Detection Result Format

The `detect_line_angle()` method returns a dictionary with:

```python
{
    'angle': 15.5,              # Steering angle in degrees (-90 to +90)
    'line_detected': True,      # Whether line was found
    'confidence': 0.85,         # Detection confidence (0.0-1.0)
    'line_center': (320, 400),  # Line center point in image
    'debug_frame': frame,       # Debug visualization (if enabled)
    'processing_time_ms': 25.3, # Processing time in milliseconds
    'method_used': 'contour'    # Detection method used
}
```

## Performance Optimization

### Raspberry Pi 4 Optimizations

The system includes several Pi 4-specific optimizations:

1. **Memory Management**
   - Automatic garbage collection
   - Array caching and reuse
   - Memory pressure detection

2. **Processing Optimization**
   - Adaptive frame rate control
   - Region of interest processing
   - Parallel contour processing

3. **Resource Monitoring**
   - CPU temperature monitoring
   - Memory usage tracking
   - Performance profiling

### Optimization Settings

```json
{
    "performance": {
        "enable_optimization": true,
        "auto_optimization": true,
        "adaptive_fps": true,
        "max_fps": 30,
        "min_fps": 5,
        "memory_limit_mb": 100,
        "use_threading": true,
        "thread_pool_size": 2,
        "downscale_factor": 1.0
    }
}
```

### Performance Tuning Tips

1. **For Higher FPS**: Reduce image resolution or enable downscaling
2. **For Lower Memory**: Reduce `memory_limit_mb` and enable `auto_optimization`
3. **For Better Accuracy**: Increase image resolution and disable downscaling
4. **For Stability**: Enable `adaptive_fps` and set conservative limits

## Troubleshooting

### Common Issues

#### Camera Not Found
```
Error: Failed to open camera
```
**Solution**: Check camera connection and device ID in config

#### Low Performance
```
Warning: FPS below minimum threshold
```
**Solution**: Enable performance optimization or reduce image resolution

#### High Memory Usage
```
Warning: Memory pressure detected
```
**Solution**: Reduce `memory_limit_mb` or enable `auto_optimization`

#### No Line Detected
```
Line detected: False
```
**Solutions**:
- Adjust `binary_threshold` value
- Check lighting conditions
- Verify line contrast
- Adjust `min_contour_area`

### Debug Mode

Enable debug visualization to troubleshoot detection issues:

```json
{
    "debug": {
        "show_detected_line": true,
        "show_processed_image": true,
        "print_angle": true,
        "log_level": "DEBUG"
    }
}
```

### Performance Analysis

Use benchmark mode to analyze performance:

```bash
python main.py --mode benchmark --duration 30 --verbose
```

This provides detailed metrics including:
- Frame processing times
- Memory usage patterns
- CPU utilization
- Temperature monitoring
- Optimization recommendations

## Hardware Requirements

### Minimum Requirements
- Raspberry Pi 4 (2GB RAM)
- USB camera (720p minimum)
- MicroSD card (16GB, Class 10)

### Recommended Requirements
- Raspberry Pi 4 (4GB+ RAM)
- USB camera (1080p)
- MicroSD card (32GB, Class 10)
- Active cooling

### Camera Compatibility

Tested cameras:
- Logitech C270
- Logitech C920
- Raspberry Pi Camera Module v2
- Generic USB webcams

## Line Detection Guidelines

### Optimal Line Characteristics
- **Width**: 1-5 cm
- **Color**: Black on white/light background
- **Surface**: Matte finish (avoid reflective surfaces)
- **Contrast**: High contrast ratio

### Track Setup Tips
1. Use black electrical tape on white surface
2. Ensure consistent lighting
3. Avoid shadows across the line
4. Keep line continuous (no gaps)
5. Use smooth curves for turns

### Lighting Recommendations
- Diffused lighting preferred
- Avoid direct sunlight
- Consistent illumination across track
- Minimize shadows and reflections

## Integration Examples

### Robot Control Integration

```python
import time
from simple_line_follower import LineDetector, CameraInterface, ConfigManager

class SimpleRobot:
    def __init__(self):
        self.config_manager = ConfigManager()
        self.camera = CameraInterface(device_id=0)
        self.detector = LineDetector(self.config_manager)
        
    def follow_line(self):
        if not self.camera.open_camera():
            return False
            
        try:
            while True:
                frame = self.camera.capture_frame()
                if frame is None:
                    continue
                    
                result = self.detector.detect_line_angle(frame)
                
                if result['line_detected']:
                    angle = result['angle']
                    # Convert angle to motor commands
                    self.set_motor_speeds(angle)
                else:
                    # Stop or search behavior
                    self.stop_motors()
                    
                time.sleep(0.1)  # 10 FPS
                
        finally:
            self.camera.close_camera()
    
    def set_motor_speeds(self, angle):
        # Implement motor control based on steering angle
        # angle: -90 (turn left) to +90 (turn right)
        pass
    
    def stop_motors(self):
        # Implement motor stop
        pass
```

### Data Logging Integration

```python
import csv
import time
from simple_line_follower import LineDetector, CameraInterface, ConfigManager

def log_detection_data(duration_seconds=60):
    config_manager = ConfigManager()
    camera = CameraInterface(device_id=0)
    detector = LineDetector(config_manager)
    
    if not camera.open_camera():
        return
    
    with open('detection_log.csv', 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['timestamp', 'angle', 'detected', 'confidence', 'processing_time'])
        
        start_time = time.time()
        while (time.time() - start_time) < duration_seconds:
            frame = camera.capture_frame()
            if frame is None:
                continue
                
            result = detector.detect_line_angle(frame)
            
            writer.writerow([
                time.time(),
                result['angle'],
                result['line_detected'],
                result['confidence'],
                result['processing_time_ms']
            ])
            
            time.sleep(0.1)
    
    camera.close_camera()
```

## Support and Contributing

### Getting Help
- Check this documentation first
- Review configuration settings
- Use debug mode for troubleshooting
- Check system requirements

### Performance Issues
- Run benchmark mode for analysis
- Check system resources (memory, CPU)
- Verify camera specifications
- Review optimization settings

For additional support or to contribute improvements, please refer to the project repository.