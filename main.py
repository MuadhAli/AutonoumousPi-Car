#!/usr/bin/env python3
"""
Simple Line Follower - Main Application

Advanced main application with comprehensive features:
- Command line argument parsing
- Multiple operation modes
- Real-time performance monitoring
- Interactive controls
- Graceful error handling and cleanup
"""

import logging
import sys
import argparse
import time
import cv2
import signal
from pathlib import Path
from typing import Optional, Dict, Any
from simple_line_follower import (
    CameraInterface, LineDetector, ConfigManager, 
    setup_logging, create_debug_session
)
from simple_line_follower.performance_optimizer import PerformanceOptimizer


class LineFollowerApp:
    """
    Main application class for the Simple Line Follower system.
    
    Provides a comprehensive interface for running line detection with
    various modes and configuration options.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the application.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_manager = ConfigManager(config_path)
        self.camera = None
        self.detector = None
        self.performance_optimizer = None
        self.running = False
        self.frame_count = 0
        self.start_time = None
        
        # Setup logging
        setup_logging(self.config_manager.config)
        self.logger = logging.getLogger(__name__)
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self.logger.info("Simple Line Follower Application initialized")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        self.logger.info(f"Received signal {signum}, initiating shutdown...")
        self.running = False
    
    def initialize_components(self) -> bool:
        """
        Initialize camera and line detector components.
        
        Returns:
            bool: True if initialization successful
        """
        try:
            # Get configuration sections
            camera_config = self.config_manager.get_section("camera")
            
            # Initialize camera
            self.camera = CameraInterface(
                device_id=camera_config.get("device_id", 0),
                width=camera_config.get("width", 640),
                height=camera_config.get("height", 480),
                fps=camera_config.get("fps", 30)
            )
            
            # Initialize line detector
            self.detector = LineDetector(self.config_manager)
            
            # Initialize performance optimizer
            self.performance_optimizer = PerformanceOptimizer(self.config_manager.config)
            
            self.logger.info("Components initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize components: {e}")
            return False
    
    def run_interactive_mode(self) -> bool:
        """
        Run in interactive mode with real-time display and controls.
        
        Returns:
            bool: True if completed successfully
        """
        self.logger.info("Starting interactive mode")
        
        if not self.camera.open_camera():
            self.logger.error("Failed to open camera")
            return False
        
        # Display camera info
        camera_info = self.camera.get_camera_info()
        self.logger.info(f"Camera: {camera_info}")
        
        # Get configuration
        debug_config = self.config_manager.get_section("debug")
        performance_config = self.config_manager.get_section("performance")
        
        # Display controls
        self._display_controls()
        
        self.running = True
        self.start_time = time.time()
        
        try:
            while self.running:
                # Capture frame
                frame = self.camera.capture_frame()
                
                if frame is None:
                    self.logger.warning("Failed to capture frame")
                    continue
                
                self.frame_count += 1
                
                # Apply performance optimization to frame
                optimized_frame, perf_metrics = self.performance_optimizer.optimize_frame_processing(frame)
                
                # Process frame
                result = self.detector.detect_line_angle(optimized_frame)
                
                # Add performance metrics to result
                result['performance'] = perf_metrics
                
                # Display results
                self._display_results(result, debug_config)
                
                # Show debug visualization
                if 'debug_frame' in result:
                    cv2.imshow('Simple Line Follower', result['debug_frame'])
                else:
                    cv2.imshow('Simple Line Follower', frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if not self._handle_keyboard_input(key):
                    break
                
                # Limit FPS if configured
                max_fps = performance_config.get('max_fps', 30)
                if max_fps > 0:
                    time.sleep(max(0, 1.0/max_fps - 0.001))
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error in interactive mode: {e}")
            return False
        
        finally:
            self._cleanup()
    
    def run_batch_mode(self, input_path: str, output_path: Optional[str] = None) -> bool:
        """
        Run in batch mode processing video file or image sequence.
        
        Args:
            input_path: Path to input video file or image directory
            output_path: Path for output video (optional)
            
        Returns:
            bool: True if completed successfully
        """
        self.logger.info(f"Starting batch mode: {input_path}")
        
        # Check if input is video file or image directory
        input_path_obj = Path(input_path)
        
        if input_path_obj.is_file():
            return self._process_video_file(input_path, output_path)
        elif input_path_obj.is_dir():
            return self._process_image_directory(input_path, output_path)
        else:
            self.logger.error(f"Invalid input path: {input_path}")
            return False
    
    def run_benchmark_mode(self, duration: int = 60) -> bool:
        """
        Run benchmark mode to test performance.
        
        Args:
            duration: Benchmark duration in seconds
            
        Returns:
            bool: True if completed successfully
        """
        self.logger.info(f"Starting benchmark mode for {duration} seconds")
        
        if not self.camera.open_camera():
            self.logger.error("Failed to open camera")
            return False
        
        # Performance optimizer is already initialized
        
        self.running = True
        self.start_time = time.time()
        benchmark_start = time.time()
        
        try:
            while self.running and (time.time() - benchmark_start) < duration:
                frame = self.camera.capture_frame()
                
                if frame is None:
                    continue
                
                self.frame_count += 1
                
                # Process frame with optimization (no display in benchmark mode)
                optimized_frame, perf_metrics = self.performance_optimizer.optimize_frame_processing(frame)
                result = self.detector.detect_line_angle(optimized_frame)
                result['performance'] = perf_metrics
                
                # Log progress every 5 seconds
                elapsed = time.time() - benchmark_start
                if self.frame_count % 150 == 0:  # Assuming ~30 FPS
                    progress = (elapsed / duration) * 100
                    self.logger.info(f"Benchmark progress: {progress:.1f}% ({self.frame_count} frames)")
            
            # Display final benchmark results
            self._display_benchmark_results()
            return True
            
        except Exception as e:
            self.logger.error(f"Error in benchmark mode: {e}")
            return False
        
        finally:
            self._cleanup()
    
    def _process_video_file(self, video_path: str, output_path: Optional[str]) -> bool:
        """Process video file in batch mode."""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            self.logger.error(f"Failed to open video file: {video_path}")
            return False
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        self.logger.info(f"Processing video: {width}x{height} @ {fps} FPS, {total_frames} frames")
        
        # Setup output video writer if requested
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        try:
            frame_num = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_num += 1
                
                # Process frame
                result = self.detector.detect_line_angle(frame)
                
                # Create output frame with debug info
                if 'debug_frame' in result:
                    output_frame = result['debug_frame']
                else:
                    output_frame = frame
                
                # Write to output video
                if out:
                    out.write(output_frame)
                
                # Log progress
                if frame_num % 100 == 0:
                    progress = (frame_num / total_frames) * 100
                    self.logger.info(f"Processing: {progress:.1f}% ({frame_num}/{total_frames})")
            
            self.logger.info(f"Batch processing completed: {frame_num} frames processed")
            return True
            
        finally:
            cap.release()
            if out:
                out.release()
    
    def _process_image_directory(self, image_dir: str, output_dir: Optional[str]) -> bool:
        """Process directory of images in batch mode."""
        image_path = Path(image_dir)
        image_files = list(image_path.glob("*.jpg")) + list(image_path.glob("*.png"))
        
        if not image_files:
            self.logger.error(f"No image files found in: {image_dir}")
            return False
        
        # Create output directory if specified
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Processing {len(image_files)} images")
        
        for i, image_file in enumerate(image_files):
            # Load image
            frame = cv2.imread(str(image_file))
            if frame is None:
                self.logger.warning(f"Failed to load image: {image_file}")
                continue
            
            # Process image
            result = self.detector.detect_line_angle(frame)
            
            # Save result if output directory specified
            if output_dir:
                if 'debug_frame' in result:
                    output_frame = result['debug_frame']
                else:
                    output_frame = frame
                
                output_file = Path(output_dir) / f"processed_{image_file.name}"
                cv2.imwrite(str(output_file), output_frame)
            
            # Log progress
            if (i + 1) % 10 == 0:
                progress = ((i + 1) / len(image_files)) * 100
                self.logger.info(f"Processing: {progress:.1f}% ({i + 1}/{len(image_files)})")
        
        self.logger.info("Image batch processing completed")
        return True
    
    def _display_controls(self):
        """Display interactive mode controls."""
        controls = [
            "=== Interactive Mode Controls ===",
            "q - Quit application",
            "s - Save current frame",
            "r - Reset performance statistics",
            "p - Print performance summary",
            "c - Print current configuration",
            "d - Toggle debug visualization",
            "Space - Pause/Resume processing",
            "=================================="
        ]
        
        for control in controls:
            print(control)
    
    def _display_results(self, result: Dict[str, Any], debug_config: Dict[str, Any]):
        """Display detection results."""
        if debug_config.get("print_angle", False) and self.frame_count % 30 == 0:
            elapsed = time.time() - self.start_time
            fps = self.frame_count / elapsed if elapsed > 0 else 0
            
            angle = result.get('angle', 0)
            detected = result.get('line_detected', False)
            confidence = result.get('confidence', 0)
            
            self.logger.info(f"Frame {self.frame_count:6d} | FPS: {fps:5.1f} | "
                           f"Angle: {angle:6.1f}° | Detected: {detected} | Conf: {confidence:.2f}")
    
    def _handle_keyboard_input(self, key: int) -> bool:
        """
        Handle keyboard input in interactive mode.
        
        Args:
            key: Key code from cv2.waitKey()
            
        Returns:
            bool: True to continue, False to quit
        """
        if key == ord('q'):
            self.logger.info("Quit requested")
            return False
        
        elif key == ord('s'):
            self._save_current_frame()
        
        elif key == ord('r'):
            self._reset_performance_stats()
        
        elif key == ord('p'):
            self._print_performance_summary()
        
        elif key == ord('c'):
            self._print_configuration()
        
        elif key == ord('d'):
            self._toggle_debug_visualization()
        
        elif key == ord(' '):  # Space key
            self._pause_resume()
        
        return True
    
    def _save_current_frame(self):
        """Save current frame to file."""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"frame_{timestamp}_{self.frame_count:06d}.jpg"
        # This would need access to current frame - simplified for now
        self.logger.info(f"Frame save requested: {filename}")
    
    def _reset_performance_stats(self):
        """Reset performance statistics."""
        if self.performance_optimizer:
            # Reinitialize performance optimizer to reset stats
            self.performance_optimizer = PerformanceOptimizer(self.config_manager.config)
            self.logger.info("Performance statistics reset")
        else:
            self.logger.info("Performance optimizer not available")
    
    def _print_performance_summary(self):
        """Print current performance summary."""
        if self.performance_optimizer:
            status = self.performance_optimizer.get_optimization_status()
            elapsed = time.time() - self.start_time if self.start_time else 0
            fps = self.frame_count / elapsed if elapsed > 0 else 0
            
            self.logger.info(f"Performance Summary:")
            self.logger.info(f"  Frames processed: {self.frame_count}")
            self.logger.info(f"  Average FPS: {fps:.1f}")
            self.logger.info(f"  Current FPS: {status['current_fps']:.1f}")
            self.logger.info(f"  Recommended FPS: {status['recommended_fps']}")
            self.logger.info(f"  Memory usage: {status['memory_stats']['rss_mb']:.1f} MB")
            self.logger.info(f"  Memory pressure: {status['memory_stats']['system_percent']:.1f}%")
        else:
            elapsed = time.time() - self.start_time if self.start_time else 0
            fps = self.frame_count / elapsed if elapsed > 0 else 0
            self.logger.info(f"Basic stats - Frames: {self.frame_count}, FPS: {fps:.1f}")
    
    def _print_configuration(self):
        """Print current configuration."""
        config_info = self.config_manager.get_config_info()
        self.logger.info(f"Configuration: {config_info}")
    
    def _toggle_debug_visualization(self):
        """Toggle debug visualization on/off."""
        current = self.config_manager.get('debug.show_detected_line', True)
        self.config_manager.set('debug.show_detected_line', not current)
        self.logger.info(f"Debug visualization: {'ON' if not current else 'OFF'}")
    
    def _pause_resume(self):
        """Pause/resume processing (simplified implementation)."""
        self.logger.info("Pause/Resume requested")
        cv2.waitKey(0)  # Wait for any key to resume
    
    def _display_benchmark_results(self):
        """Display benchmark results."""
        if self.performance_optimizer:
            status = self.performance_optimizer.get_optimization_status()
            elapsed = time.time() - self.start_time if self.start_time else 0
            fps = self.frame_count / elapsed if elapsed > 0 else 0
            
            print("\n" + "="*50)
            print("BENCHMARK RESULTS")
            print("="*50)
            print(f"Total Frames Processed: {self.frame_count}")
            print(f"Total Runtime: {elapsed:.1f} seconds")
            print(f"Average FPS: {fps:.1f}")
            print(f"Current FPS: {status['current_fps']:.1f}")
            print(f"Recommended FPS: {status['recommended_fps']}")
            print(f"Memory Usage: {status['memory_stats']['rss_mb']:.1f} MB")
            print(f"Peak Memory: {status['memory_stats']['peak_mb']:.1f} MB")
            print(f"System Memory: {status['memory_stats']['system_percent']:.1f}%")
            print(f"Cache Hits: {status['memory_stats']['cache_hits']}")
            print(f"Cache Misses: {status['memory_stats']['cache_misses']}")
            
            # Show performance recommendations
            perf_report = status.get('performance_report', {})
            if perf_report.get('recommendations'):
                print("\nPerformance Recommendations:")
                for rec in perf_report['recommendations']:
                    print(f"  - {rec}")
            
            print("="*50)
    
    def _cleanup(self):
        """Cleanup resources."""
        self.logger.info("Cleaning up resources...")
        
        if self.camera:
            self.camera.close_camera()
        
        cv2.destroyAllWindows()
        
        # Final performance summary and cleanup
        if self.performance_optimizer:
            self._print_performance_summary()
            self.performance_optimizer.cleanup()
        
        self.logger.info("Cleanup completed")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Simple Line Follower - Computer Vision Line Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Interactive mode with camera
  python main.py --mode batch --input video.mp4 --output result.mp4
  python main.py --mode benchmark --duration 30
  python main.py --config custom_config.json
        """
    )
    
    parser.add_argument(
        '--mode', 
        choices=['interactive', 'batch', 'benchmark'],
        default='interactive',
        help='Operation mode (default: interactive)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.json',
        help='Configuration file path (default: config.json)'
    )
    
    parser.add_argument(
        '--input',
        type=str,
        help='Input video file or image directory (batch mode only)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        help='Output video file or directory (batch mode only)'
    )
    
    parser.add_argument(
        '--duration',
        type=int,
        default=60,
        help='Benchmark duration in seconds (default: 60)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser.parse_args()


def main():
    """Main application entry point."""
    # Parse command line arguments
    args = parse_arguments()
    
    try:
        # Create application instance
        app = LineFollowerApp(args.config)
        
        # Override log level if verbose requested
        if args.verbose:
            app.config_manager.set('debug.log_level', 'DEBUG')
            setup_logging(app.config_manager.config)
        
        # Initialize components
        if not app.initialize_components():
            return False
        
        # Run in requested mode
        if args.mode == 'interactive':
            success = app.run_interactive_mode()
        
        elif args.mode == 'batch':
            if not args.input:
                print("Error: --input required for batch mode")
                return False
            success = app.run_batch_mode(args.input, args.output)
        
        elif args.mode == 'benchmark':
            success = app.run_benchmark_mode(args.duration)
        
        else:
            print(f"Error: Unknown mode '{args.mode}'")
            return False
        
        return success
        
    except Exception as e:
        print(f"Application error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)