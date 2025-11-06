"""
Debug Utilities Module

Provides comprehensive debugging and visualization tools for the line detection system.
Includes frame visualization, performance monitoring, and detailed logging.
"""

import cv2
import numpy as np
import logging
import time
import os
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import json


class DebugVisualizer:
    """
    Handles visual debugging and frame visualization for line detection.
    
    Provides various visualization modes and debugging overlays.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize debug visualizer.
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config
        self.debug_config = config.get('debug', {})
        
        # Visualization settings
        self.show_processed = self.debug_config.get('show_processed_image', False)
        self.show_detected_line = self.debug_config.get('show_detected_line', True)
        self.save_debug_frames = self.debug_config.get('save_debug_frames', False)
        self.debug_frame_interval = self.debug_config.get('debug_frame_interval', 30)
        
        # Create debug output directory
        if self.save_debug_frames:
            self.debug_dir = f"debug_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            os.makedirs(self.debug_dir, exist_ok=True)
            self.logger.info(f"Debug frames will be saved to: {self.debug_dir}")
        
        # Frame counter for saving
        self.frame_counter = 0
        
        # Color definitions for visualization
        self.colors = {
            'line_center': (0, 255, 0),      # Green
            'steering_arrow': (0, 0, 255),   # Red
            'roi_boundary': (255, 255, 0),   # Yellow
            'frame_center': (255, 0, 0),     # Blue
            'text': (255, 255, 255),         # White
            'background': (0, 0, 0),         # Black
            'contour': (0, 255, 255),        # Cyan
            'skeleton': (255, 0, 255)        # Magenta
        }
    
    def create_debug_frame(self, original_frame: np.ndarray, 
                          processed_frame: Optional[np.ndarray],
                          detection_result: Dict[str, Any],
                          processing_info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """
        Create comprehensive debug visualization frame.
        
        Args:
            original_frame: Original camera frame
            processed_frame: Processed binary frame
            detection_result: Line detection result
            processing_info: Additional processing information
            
        Returns:
            numpy.ndarray: Debug visualization frame
        """
        # Create debug frame by copying original
        debug_frame = original_frame.copy()
        height, width = debug_frame.shape[:2]
        
        # Draw ROI boundary
        self._draw_roi_boundary(debug_frame, height, width)
        
        # Draw frame center line
        self._draw_frame_center(debug_frame, width, height)
        
        # Draw detected line information
        if detection_result.get('line_detected', False):
            self._draw_line_detection(debug_frame, detection_result)
            self._draw_steering_visualization(debug_frame, detection_result, width, height)
        
        # Add text information overlay
        self._add_text_overlay(debug_frame, detection_result, processing_info)
        
        # Create multi-panel view if processed frame available
        if processed_frame is not None and self.show_processed:
            debug_frame = self._create_multi_panel_view(debug_frame, processed_frame, detection_result)
        
        # Save debug frame if enabled
        if self.save_debug_frames and self.frame_counter % self.debug_frame_interval == 0:
            self._save_debug_frame(debug_frame, detection_result)
        
        self.frame_counter += 1
        return debug_frame
    
    def _draw_roi_boundary(self, frame: np.ndarray, height: int, width: int) -> None:
        """Draw ROI boundary on frame."""
        roi_height_ratio = self.config.get('detection', {}).get('roi_height_ratio', 0.6)
        roi_strategy = self.config.get('detection', {}).get('roi_strategy', 'trapezoidal')
        
        if roi_strategy == 'rectangular':
            roi_top = int(height * (1 - roi_height_ratio))
            cv2.rectangle(frame, (0, roi_top), (width, height), self.colors['roi_boundary'], 2)
            
        elif roi_strategy == 'trapezoidal':
            roi_top = int(height * (1 - roi_height_ratio))
            top_width_ratio = 0.3
            bottom_width_ratio = 0.8
            
            top_left = int(width * (0.5 - top_width_ratio / 2))
            top_right = int(width * (0.5 + top_width_ratio / 2))
            bottom_left = int(width * (0.5 - bottom_width_ratio / 2))
            bottom_right = int(width * (0.5 + bottom_width_ratio / 2))
            
            vertices = np.array([
                [bottom_left, height],
                [bottom_right, height],
                [top_right, roi_top],
                [top_left, roi_top]
            ], dtype=np.int32)
            
            cv2.polylines(frame, [vertices], True, self.colors['roi_boundary'], 2)
    
    def _draw_frame_center(self, frame: np.ndarray, width: int, height: int) -> None:
        """Draw frame center reference line."""
        center_x = width // 2
        cv2.line(frame, (center_x, 0), (center_x, height), self.colors['frame_center'], 1)
    
    def _draw_line_detection(self, frame: np.ndarray, detection_result: Dict[str, Any]) -> None:
        """Draw detected line center and information."""
        line_center = detection_result.get('line_center')
        if line_center:
            cx, cy = line_center
            
            # Draw line center point
            cv2.circle(frame, (cx, cy), 8, self.colors['line_center'], -1)
            cv2.circle(frame, (cx, cy), 12, self.colors['line_center'], 2)
            
            # Draw crosshair at line center
            cv2.line(frame, (cx - 15, cy), (cx + 15, cy), self.colors['line_center'], 2)
            cv2.line(frame, (cx, cy - 15), (cx, cy + 15), self.colors['line_center'], 2)
    
    def _draw_steering_visualization(self, frame: np.ndarray, detection_result: Dict[str, Any], 
                                   width: int, height: int) -> None:
        """Draw steering angle visualization."""
        line_center = detection_result.get('line_center')
        angle = detection_result.get('angle', 0)
        
        if line_center:
            cx, cy = line_center
            
            # Draw steering angle arrow
            arrow_length = 80
            angle_rad = np.radians(angle)
            
            # Calculate arrow endpoint
            end_x = int(cx + arrow_length * np.sin(angle_rad))
            end_y = int(cy - arrow_length * np.cos(angle_rad))
            
            # Draw arrow
            cv2.arrowedLine(frame, (cx, cy), (end_x, end_y), self.colors['steering_arrow'], 3, tipLength=0.3)
            
            # Draw angle arc
            if abs(angle) > 1:  # Only draw arc for significant angles
                arc_radius = 40
                start_angle = -90  # Straight up
                end_angle = start_angle + angle
                
                cv2.ellipse(frame, (cx, cy), (arc_radius, arc_radius), 0, 
                           min(start_angle, end_angle), max(start_angle, end_angle), 
                           self.colors['steering_arrow'], 2)
    
    def _add_text_overlay(self, frame: np.ndarray, detection_result: Dict[str, Any], 
                         processing_info: Optional[Dict[str, Any]]) -> None:
        """Add text information overlay to frame."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        line_height = 25
        
        # Background for text
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 200), self.colors['background'], -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        y_pos = 35
        
        # Detection status
        status = "DETECTED" if detection_result.get('line_detected', False) else "NO LINE"
        color = self.colors['line_center'] if detection_result.get('line_detected', False) else (0, 0, 255)
        cv2.putText(frame, f"Status: {status}", (15, y_pos), font, font_scale, color, thickness)
        y_pos += line_height
        
        # Steering angle
        angle = detection_result.get('angle', 0)
        cv2.putText(frame, f"Angle: {angle:.1f}°", (15, y_pos), font, font_scale, self.colors['text'], thickness)
        y_pos += line_height
        
        # Confidence
        confidence = detection_result.get('confidence', 0)
        cv2.putText(frame, f"Confidence: {confidence:.2f}", (15, y_pos), font, font_scale, self.colors['text'], thickness)
        y_pos += line_height
        
        # Line center coordinates
        line_center = detection_result.get('line_center')
        if line_center:
            cx, cy = line_center
            cv2.putText(frame, f"Center: ({cx}, {cy})", (15, y_pos), font, font_scale, self.colors['text'], thickness)
        else:
            cv2.putText(frame, "Center: N/A", (15, y_pos), font, font_scale, self.colors['text'], thickness)
        y_pos += line_height
        
        # Frame counter
        cv2.putText(frame, f"Frame: {self.frame_counter}", (15, y_pos), font, font_scale, self.colors['text'], thickness)
        y_pos += line_height
        
        # Processing info
        if processing_info:
            fps = processing_info.get('fps', 0)
            cv2.putText(frame, f"FPS: {fps:.1f}", (15, y_pos), font, font_scale, self.colors['text'], thickness)
    
    def _create_multi_panel_view(self, debug_frame: np.ndarray, processed_frame: np.ndarray,
                                detection_result: Dict[str, Any]) -> np.ndarray:
        """Create multi-panel view with original and processed frames."""
        height, width = debug_frame.shape[:2]
        
        # Resize frames for side-by-side display
        panel_width = width // 2
        panel_height = height // 2
        
        # Resize debug frame
        debug_resized = cv2.resize(debug_frame, (panel_width, panel_height))
        
        # Convert processed frame to color and resize
        if len(processed_frame.shape) == 2:
            processed_color = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2BGR)
        else:
            processed_color = processed_frame
        processed_resized = cv2.resize(processed_color, (panel_width, panel_height))
        
        # Create combined frame
        combined_frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Place frames
        combined_frame[0:panel_height, 0:panel_width] = debug_resized
        combined_frame[0:panel_height, panel_width:width] = processed_resized
        
        # Add labels
        cv2.putText(combined_frame, "Original + Debug", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(combined_frame, "Processed", (panel_width + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return combined_frame
    
    def _save_debug_frame(self, debug_frame: np.ndarray, detection_result: Dict[str, Any]) -> None:
        """Save debug frame to file."""
        if hasattr(self, 'debug_dir'):
            timestamp = datetime.now().strftime('%H%M%S_%f')[:-3]  # Include milliseconds
            angle = detection_result.get('angle', 0)
            detected = detection_result.get('line_detected', False)
            
            filename = f"debug_{self.frame_counter:06d}_{timestamp}_angle{angle:.1f}_{'detected' if detected else 'no_line'}.jpg"
            filepath = os.path.join(self.debug_dir, filename)
            
            cv2.imwrite(filepath, debug_frame)
            
            # Also save detection result as JSON
            json_filename = filename.replace('.jpg', '.json')
            json_filepath = os.path.join(self.debug_dir, json_filename)
            
            with open(json_filepath, 'w') as f:
                json.dump(detection_result, f, indent=2, default=str)
    
    def create_processing_steps_visualization(self, original_frame: np.ndarray,
                                            processing_steps: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Create visualization showing all processing steps.
        
        Args:
            original_frame: Original camera frame
            processing_steps: Dictionary of processing step images
            
        Returns:
            numpy.ndarray: Combined visualization of all steps
        """
        # Define step order and labels
        step_order = ['original', 'grayscale', 'blurred', 'binary', 'cleaned', 'roi_applied']
        step_labels = {
            'original': 'Original',
            'grayscale': 'Grayscale',
            'blurred': 'Blurred',
            'binary': 'Binary',
            'cleaned': 'Cleaned',
            'roi_applied': 'ROI Applied'
        }
        
        # Calculate grid dimensions
        cols = 3
        rows = 2
        
        # Get frame dimensions
        height, width = original_frame.shape[:2]
        panel_width = width // cols
        panel_height = height // rows
        
        # Create combined visualization
        combined = np.zeros((height, width, 3), dtype=np.uint8)
        
        for i, step_name in enumerate(step_order):
            if step_name in processing_steps or step_name == 'original':
                row = i // cols
                col = i % cols
                
                # Get step image
                if step_name == 'original':
                    step_image = original_frame
                else:
                    step_image = processing_steps[step_name]
                
                # Convert to color if needed
                if len(step_image.shape) == 2:
                    step_image = cv2.cvtColor(step_image, cv2.COLOR_GRAY2BGR)
                
                # Resize and place
                resized = cv2.resize(step_image, (panel_width, panel_height))
                y_start = row * panel_height
                y_end = y_start + panel_height
                x_start = col * panel_width
                x_end = x_start + panel_width
                
                combined[y_start:y_end, x_start:x_end] = resized
                
                # Add label
                label = step_labels.get(step_name, step_name)
                cv2.putText(combined, label, (x_start + 10, y_start + 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return combined


class PerformanceMonitor:
    """
    Monitors and logs performance metrics for the line detection system.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize performance monitor.
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config
        self.perf_config = config.get('performance', {})
        
        # Performance tracking
        self.frame_times = []
        self.processing_times = []
        self.detection_success_count = 0
        self.total_frames = 0
        self.start_time = time.time()
        
        # Enable profiling if configured
        self.enable_profiling = self.perf_config.get('enable_profiling', False)
        self.profiling_data = {}
        
        self.logger.info("Performance monitoring initialized")
    
    def start_frame_timing(self) -> float:
        """
        Start timing a frame processing cycle.
        
        Returns:
            float: Start timestamp
        """
        return time.time()
    
    def end_frame_timing(self, start_time: float, detection_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        End timing and record performance metrics.
        
        Args:
            start_time: Frame processing start time
            detection_result: Line detection result
            
        Returns:
            dict: Performance metrics for this frame
        """
        end_time = time.time()
        processing_time = (end_time - start_time) * 1000  # Convert to milliseconds
        
        # Update counters
        self.total_frames += 1
        self.processing_times.append(processing_time)
        
        if detection_result.get('line_detected', False):
            self.detection_success_count += 1
        
        # Keep only recent timing data (last 100 frames)
        if len(self.processing_times) > 100:
            self.processing_times.pop(0)
        
        # Calculate current FPS
        if len(self.processing_times) > 1:
            avg_processing_time = sum(self.processing_times) / len(self.processing_times)
            current_fps = 1000.0 / avg_processing_time if avg_processing_time > 0 else 0
        else:
            current_fps = 0
        
        # Create performance info
        perf_info = {
            'processing_time_ms': processing_time,
            'fps': current_fps,
            'total_frames': self.total_frames,
            'detection_success_rate': self.detection_success_count / self.total_frames if self.total_frames > 0 else 0
        }
        
        # Log performance warnings
        timeout = self.perf_config.get('processing_timeout', 100)
        if processing_time > timeout:
            self.logger.warning(f"Frame processing took {processing_time:.1f}ms (timeout: {timeout}ms)")
        
        return perf_info
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive performance summary.
        
        Returns:
            dict: Performance summary statistics
        """
        if not self.processing_times:
            return {'status': 'no_data'}
        
        # Calculate statistics
        avg_processing_time = sum(self.processing_times) / len(self.processing_times)
        min_processing_time = min(self.processing_times)
        max_processing_time = max(self.processing_times)
        
        avg_fps = 1000.0 / avg_processing_time if avg_processing_time > 0 else 0
        
        # Calculate uptime
        uptime_seconds = time.time() - self.start_time
        
        return {
            'status': 'active',
            'uptime_seconds': uptime_seconds,
            'total_frames': self.total_frames,
            'detection_success_count': self.detection_success_count,
            'detection_success_rate': self.detection_success_count / self.total_frames if self.total_frames > 0 else 0,
            'avg_processing_time_ms': avg_processing_time,
            'min_processing_time_ms': min_processing_time,
            'max_processing_time_ms': max_processing_time,
            'avg_fps': avg_fps,
            'recent_frames_count': len(self.processing_times)
        }
    
    def log_performance_summary(self) -> None:
        """Log performance summary to logger."""
        summary = self.get_performance_summary()
        
        if summary['status'] == 'active':
            self.logger.info(
                f"Performance Summary - "
                f"Frames: {summary['total_frames']}, "
                f"Success Rate: {summary['detection_success_rate']:.1%}, "
                f"Avg FPS: {summary['avg_fps']:.1f}, "
                f"Avg Processing: {summary['avg_processing_time_ms']:.1f}ms"
            )


def setup_logging(config: Dict[str, Any]) -> None:
    """
    Set up logging configuration.
    
    Args:
        config: Configuration dictionary
    """
    debug_config = config.get('debug', {})
    log_level = debug_config.get('log_level', 'INFO')
    
    # Convert string level to logging constant
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    
    # Configure logging
    logging.basicConfig(
        level=numeric_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Set specific logger levels
    logging.getLogger('simple_line_follower').setLevel(numeric_level)
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging configured with level: {log_level}")


def create_debug_session(config: Dict[str, Any]) -> Tuple[DebugVisualizer, PerformanceMonitor]:
    """
    Create debug session with visualizer and performance monitor.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        tuple: (DebugVisualizer, PerformanceMonitor)
    """
    # Set up logging
    setup_logging(config)
    
    # Create debug tools
    visualizer = DebugVisualizer(config)
    monitor = PerformanceMonitor(config)
    
    logger = logging.getLogger(__name__)
    logger.info("Debug session created")
    
    return visualizer, monitor