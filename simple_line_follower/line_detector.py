"""
Line Detector Module

Main class for detecting lines in camera frames and calculating steering angles.
Implements computer vision algorithms optimized for Raspberry Pi 4.
"""

import logging
import cv2
import numpy as np
import math
from typing import Optional, Dict, Any, Tuple, List, Union
from . import image_utils
from .config_manager import ConfigManager
from .debug_utils import DebugVisualizer, PerformanceMonitor


class LineDetector:
    """
    Main class for line detection and steering angle calculation.
    
    This class processes camera frames to detect lines and calculate
    the steering angle needed to follow them using computer vision techniques.
    """
    
    def __init__(self, config: Optional[Union[Dict[str, Any], ConfigManager]] = None):
        """
        Initialize line detector with configuration.
        
        Args:
            config: Configuration dictionary, ConfigManager instance, or None for default
        """
        self.logger = logging.getLogger(__name__)
        
        # Handle different config input types
        if isinstance(config, ConfigManager):
            self.config_manager = config
            self.config = config.config
        elif isinstance(config, dict):
            # Create temporary config manager for validation
            self.config_manager = ConfigManager()
            self.config_manager.config = self.config_manager._merge_configs(
                self.config_manager.defaults, config
            )
            self.config = self.config_manager.config
        else:
            # Use default configuration
            self.config_manager = ConfigManager()
            self.config = self.config_manager.config
        
        detection_config = self.config.get('detection', {})
        
        # Image preprocessing parameters
        self.blur_kernel_size = detection_config.get('blur_kernel_size', 5)
        self.binary_threshold = detection_config.get('binary_threshold', 127)
        self.min_contour_area = detection_config.get('min_contour_area', 100)
        self.roi_height_ratio = detection_config.get('roi_height_ratio', 0.6)
        
        # Hough line detection parameters
        self.hough_threshold = detection_config.get('hough_threshold', 30)
        self.hough_min_line_length = detection_config.get('hough_min_line_length', 50)
        self.hough_max_line_gap = detection_config.get('hough_max_line_gap', 20)
        
        # ROI processing parameters
        self.roi_strategy = detection_config.get('roi_strategy', 'trapezoidal')  # rectangular, trapezoidal, adaptive
        
        # Initialize adaptive ROI state
        self.last_line_center = None
        self.line_center_history = []
        
        # Debug settings (must be defined before using them)
        debug_config = self.config.get('debug', {})
        self.debug_mode = debug_config.get('show_processed_image', False)
        self.show_detected_line = debug_config.get('show_detected_line', False)
        
        # Initialize debug tools if enabled
        if self.debug_mode or self.show_detected_line:
            self.debug_visualizer = DebugVisualizer(self.config)
        else:
            self.debug_visualizer = None
        
        # Initialize performance monitoring
        if self.config.get('performance', {}).get('enable_profiling', False):
            self.performance_monitor = PerformanceMonitor(self.config)
        else:
            self.performance_monitor = None
        
        # Internal state
        self.last_valid_angle = 0.0
        self.frame_count = 0
        
        self.logger.info(f"LineDetector initialized with config: blur={self.blur_kernel_size}, "
                        f"threshold={self.binary_threshold}, min_area={self.min_contour_area}")
    
    def detect_line_angle(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Main entry point: detect line in frame and calculate steering angle.
        
        Args:
            frame: BGR camera frame (numpy array)
            
        Returns:
            dict: Detection result containing:
                - angle: Steering angle in degrees (-90 to +90)
                - line_detected: Boolean indicating if line was found
                - line_center: (x, y) coordinates of line center
                - confidence: Detection confidence (0.0 to 1.0)
                - processed_frame: Debug frame with visualizations (if debug enabled)
        """
        self.frame_count += 1
        
        # Start performance timing
        start_time = None
        if self.performance_monitor:
            start_time = self.performance_monitor.start_frame_timing()
        
        # Validate input frame
        if not self._validate_frame(frame):
            return self._create_error_result("Invalid input frame")
        
        try:
            # Step 1: Preprocess the frame
            processed_frame = self.preprocess_frame(frame)
            
            # Step 2: Find line pixels using contour detection
            line_pixels, line_center = self.find_line_pixels(processed_frame)
            
            # Step 3: Calculate steering angle if line found
            if line_center is not None:
                angle = self.calculate_steering_angle(line_center, frame.shape)
                confidence = self._calculate_confidence(line_pixels)
                
                # Update last valid angle for smoothing
                self.last_valid_angle = angle
                
                # Update adaptive ROI state
                self._update_adaptive_roi_state(line_center)
                
                result = {
                    'angle': float(angle),
                    'line_detected': True,
                    'line_center': line_center,
                    'confidence': float(confidence)
                }
                
                self.logger.debug(f"Line detected: angle={angle:.1f}°, center={line_center}, conf={confidence:.2f}")
                
            else:
                # No line detected
                result = {
                    'angle': 0.0,
                    'line_detected': False,
                    'line_center': None,
                    'confidence': 0.0
                }
                
                self.logger.debug("No line detected in frame")
            
            # Add performance monitoring
            if self.performance_monitor and start_time:
                perf_info = self.performance_monitor.end_frame_timing(start_time, result)
                result['performance'] = perf_info
            
            # Add debug visualization if enabled
            if self.debug_visualizer:
                debug_frame = self.debug_visualizer.create_debug_frame(
                    frame, processed_frame, result, result.get('performance')
                )
                result['debug_frame'] = debug_frame
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in line detection: {e}")
            return self._create_error_result(f"Detection error: {str(e)}")
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for line detection.
        
        Enhanced preprocessing pipeline with multiple steps:
        1. Convert BGR to Grayscale
        2. Apply Gaussian blur to reduce noise
        3. Apply binary threshold to isolate dark lines
        4. Apply morphological operations to clean up
        5. Apply region of interest
        
        Args:
            frame: Input BGR frame
            
        Returns:
            numpy.ndarray: Processed binary frame with ROI applied
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        if self.blur_kernel_size > 1:
            blurred = cv2.GaussianBlur(gray, (self.blur_kernel_size, self.blur_kernel_size), 0)
        else:
            blurred = gray
        
        # Apply binary threshold (dark lines on light background)
        # Using THRESH_BINARY_INV so line pixels are white (255) and background is black (0)
        _, binary = cv2.threshold(blurred, self.binary_threshold, 255, cv2.THRESH_BINARY_INV)
        
        # Apply morphological operations to clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        
        # Remove small noise (opening operation)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Fill small gaps in lines (closing operation)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        # Apply region of interest to focus on bottom portion
        roi_frame = self._apply_roi(cleaned)
        
        return roi_frame
    
    def find_line_pixels(self, processed_frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]:
        """
        Find line pixels in processed frame using enhanced contour detection.
        
        This method uses multiple strategies to detect lines:
        1. Primary contour-based detection with advanced filtering
        2. Fallback methods for challenging conditions
        
        Args:
            processed_frame: Binary processed frame
            
        Returns:
            tuple: (line_pixels_array, line_center_point) or (None, None) if no line found
        """
        # The processed frame already has ROI applied, so work directly with it
        
        # Strategy 1: Enhanced contour detection
        contour_result = self._detect_line_by_contours(processed_frame)
        if contour_result[0] is not None:
            return contour_result
        
        # Strategy 2: Skeleton-based detection (for thin or broken lines)
        skeleton_result = self._detect_line_by_skeleton(processed_frame)
        if skeleton_result[0] is not None:
            return skeleton_result
        
        # Strategy 3: Centroid-based detection (for noisy conditions)
        centroid_result = self._detect_line_by_centroid(processed_frame)
        if centroid_result[0] is not None:
            return centroid_result
        
        # Strategy 4: Hough line detection (fallback for edge cases)
        hough_result = self._detect_line_by_hough(processed_frame)
        if hough_result[0] is not None:
            return hough_result
        
        return None, None
    
    def _detect_line_by_contours(self, processed_frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]:
        """
        Enhanced contour-based line detection with sophisticated filtering.
        
        Args:
            processed_frame: Binary processed frame
            
        Returns:
            tuple: (line_contour, line_center) or (None, None)
        """
        # Find contours
        contours, _ = cv2.findContours(processed_frame, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None, None
        
        # Enhanced contour filtering
        valid_contours = []
        frame_height, frame_width = processed_frame.shape
        frame_center_x = frame_width // 2
        
        for contour in contours:
            # Basic area filter
            area = cv2.contourArea(contour)
            if area < self.min_contour_area:
                continue
            
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate various metrics
            aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0
            extent = area / (w * h) if (w * h) > 0 else 0
            solidity = area / cv2.contourArea(cv2.convexHull(contour)) if cv2.contourArea(cv2.convexHull(contour)) > 0 else 0
            
            # Calculate distance from frame center (prefer central lines)
            contour_center_x = x + w // 2
            distance_from_center = abs(contour_center_x - frame_center_x) / frame_width
            
            # Calculate vertical position score (prefer lines in bottom portion)
            vertical_position = (y + h // 2) / frame_height
            
            # Multi-criteria filtering
            criteria_score = 0
            
            # Aspect ratio: lines should be elongated
            if aspect_ratio >= 2.0:
                criteria_score += 2
            elif aspect_ratio >= 1.5:
                criteria_score += 1
            
            # Extent: lines should fill their bounding rectangle reasonably
            if 0.3 <= extent <= 0.8:
                criteria_score += 1
            
            # Solidity: lines should be relatively solid
            if solidity >= 0.7:
                criteria_score += 1
            
            # Position preference: prefer central and lower lines
            if distance_from_center <= 0.3:  # Within 30% of center
                criteria_score += 1
            if vertical_position >= 0.5:  # In bottom half
                criteria_score += 1
            
            # Size preference: not too small, not too large
            relative_area = area / (frame_width * frame_height)
            if 0.001 <= relative_area <= 0.1:
                criteria_score += 1
            
            # Only consider contours that meet minimum criteria
            if criteria_score >= 3:
                valid_contours.append({
                    'contour': contour,
                    'area': area,
                    'score': criteria_score,
                    'distance_from_center': distance_from_center,
                    'aspect_ratio': aspect_ratio,
                    'extent': extent,
                    'solidity': solidity
                })
        
        if not valid_contours:
            return None, None
        
        # Select best contour based on composite score
        # Prioritize: high criteria score, large area, central position
        best_contour_info = max(valid_contours, key=lambda x: (
            x['score'],  # Primary: criteria score
            x['area'],   # Secondary: area
            -x['distance_from_center']  # Tertiary: centrality (negative for closer to center)
        ))
        
        best_contour = best_contour_info['contour']
        
        # Calculate line center using moments
        moments = cv2.moments(best_contour)
        if moments['m00'] != 0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
            
            # Adjust coordinates back to full frame (accounting for ROI)
            roi_top = int(processed_frame.shape[0] * (1 - self.roi_height_ratio))
            cy += roi_top
            
            self.logger.debug(f"Contour detection: score={best_contour_info['score']}, "
                            f"area={best_contour_info['area']}, center=({cx}, {cy})")
            
            return best_contour, (cx, cy)
        
        return None, None
    
    def _detect_line_by_skeleton(self, processed_frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]:
        """
        Skeleton-based line detection for thin or broken lines.
        
        Args:
            processed_frame: Binary processed frame
            
        Returns:
            tuple: (skeleton_points, line_center) or (None, None)
        """
        try:
            # Create skeleton using morphological operations
            skeleton = self._create_skeleton(processed_frame)
            
            if skeleton is None or np.sum(skeleton) < 10:  # Too few skeleton pixels
                return None, None
            
            # Find skeleton points
            skeleton_points = np.column_stack(np.where(skeleton > 0))
            
            if len(skeleton_points) < 10:  # Need minimum points for reliable detection
                return None, None
            
            # Calculate center of skeleton points
            center_y, center_x = np.mean(skeleton_points, axis=0)
            
            # Adjust coordinates back to full frame
            roi_top = int(processed_frame.shape[0] * (1 - self.roi_height_ratio))
            center_y += roi_top
            
            self.logger.debug(f"Skeleton detection: {len(skeleton_points)} points, center=({center_x:.1f}, {center_y:.1f})")
            
            return skeleton_points, (int(center_x), int(center_y))
            
        except Exception as e:
            self.logger.debug(f"Skeleton detection failed: {e}")
            return None, None
    
    def _detect_line_by_centroid(self, processed_frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]:
        """
        Centroid-based line detection for noisy conditions.
        
        Args:
            processed_frame: Binary processed frame
            
        Returns:
            tuple: (line_pixels, line_center) or (None, None)
        """
        try:
            # Find all white pixels (line pixels)
            line_pixels = np.column_stack(np.where(processed_frame > 0))
            
            if len(line_pixels) < self.min_contour_area:
                return None, None
            
            # Calculate centroid of all line pixels
            center_y, center_x = np.mean(line_pixels, axis=0)
            
            # Filter pixels around the centroid to get main line
            center_region_size = 50  # pixels
            distances = np.sqrt((line_pixels[:, 0] - center_y)**2 + (line_pixels[:, 1] - center_x)**2)
            main_line_pixels = line_pixels[distances <= center_region_size]
            
            if len(main_line_pixels) < 20:  # Need minimum pixels
                return None, None
            
            # Recalculate centroid with filtered pixels
            final_center_y, final_center_x = np.mean(main_line_pixels, axis=0)
            
            # Adjust coordinates back to full frame
            roi_top = int(processed_frame.shape[0] * (1 - self.roi_height_ratio))
            final_center_y += roi_top
            
            self.logger.debug(f"Centroid detection: {len(main_line_pixels)} pixels, center=({final_center_x:.1f}, {final_center_y:.1f})")
            
            return main_line_pixels, (int(final_center_x), int(final_center_y))
            
        except Exception as e:
            self.logger.debug(f"Centroid detection failed: {e}")
            return None, None
    
    def _create_skeleton(self, binary_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Create skeleton of binary image using morphological operations.
        
        Args:
            binary_image: Binary input image
            
        Returns:
            numpy.ndarray: Skeleton image or None if failed
        """
        try:
            # Create skeleton using iterative erosion
            skeleton = np.zeros_like(binary_image)
            element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            
            # Make a copy to work with
            temp = binary_image.copy()
            
            # Iterative thinning
            for _ in range(10):  # Limit iterations to prevent infinite loop
                eroded = cv2.erode(temp, element)
                opened = cv2.morphologyEx(eroded, cv2.MORPH_OPEN, element)
                subset = eroded - opened
                skeleton = cv2.bitwise_or(skeleton, subset)
                temp = eroded.copy()
                
                if np.sum(temp) == 0:  # No more pixels to process
                    break
            
            return skeleton
            
        except Exception as e:
            self.logger.debug(f"Skeleton creation failed: {e}")
            return None
    
    def _detect_line_by_hough(self, processed_frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]:
        """
        Hough line detection as fallback method.
        
        This method uses Hough Line Transform to detect lines when contour-based
        methods fail. It's particularly useful for detecting straight line segments.
        
        Args:
            processed_frame: Binary processed frame
            
        Returns:
            tuple: (line_segments, line_center) or (None, None)
        """
        try:
            # Apply Canny edge detection for better Hough line detection
            edges = cv2.Canny(processed_frame, 50, 150, apertureSize=3)
            
            # Hough Line Transform parameters
            rho = 1  # Distance resolution in pixels
            theta = np.pi / 180  # Angular resolution in radians (1 degree)
            threshold = self.hough_threshold  # Minimum number of votes
            min_line_length = self.hough_min_line_length  # Minimum line length
            max_line_gap = self.hough_max_line_gap  # Maximum gap between line segments
            
            # Detect line segments
            line_segments = cv2.HoughLinesP(
                edges, rho, theta, threshold,
                minLineLength=min_line_length,
                maxLineGap=max_line_gap
            )
            
            if line_segments is None or len(line_segments) == 0:
                return None, None
            
            # Process and filter line segments
            valid_lines = self._filter_hough_lines(line_segments, processed_frame.shape)
            
            if not valid_lines:
                return None, None
            
            # Combine line segments into a single line
            combined_line = self._combine_line_segments(valid_lines)
            
            if combined_line is None:
                return None, None
            
            # Calculate line center
            line_center = self._calculate_hough_line_center(combined_line, processed_frame.shape)
            
            if line_center is None:
                return None, None
            
            # Adjust coordinates back to full frame
            roi_top = int(processed_frame.shape[0] * (1 - self.roi_height_ratio))
            adjusted_center = (line_center[0], line_center[1] + roi_top)
            
            self.logger.debug(f"Hough detection: {len(valid_lines)} segments, center={adjusted_center}")
            
            return np.array(valid_lines), adjusted_center
            
        except Exception as e:
            self.logger.debug(f"Hough line detection failed: {e}")
            return None, None
    
    def _filter_hough_lines(self, line_segments: np.ndarray, frame_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
        """
        Filter Hough line segments based on various criteria.
        
        Args:
            line_segments: Array of line segments from HoughLinesP
            frame_shape: Shape of the frame (height, width)
            
        Returns:
            list: Filtered line segments as (x1, y1, x2, y2) tuples
        """
        frame_height, frame_width = frame_shape
        frame_center_x = frame_width // 2
        valid_lines = []
        
        for line_segment in line_segments:
            x1, y1, x2, y2 = line_segment[0]
            
            # Calculate line properties
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            
            # Skip very short lines
            if length < 30:
                continue
            
            # Calculate angle (avoid division by zero)
            if x2 != x1:
                angle = np.degrees(np.arctan((y2 - y1) / (x2 - x1)))
            else:
                angle = 90 if y2 > y1 else -90
            
            # Filter by angle (lines should be roughly vertical to diagonal)
            # Allow angles between -60 and +60 degrees from vertical
            if abs(angle) > 60:
                continue
            
            # Calculate distance from frame center
            line_center_x = (x1 + x2) // 2
            distance_from_center = abs(line_center_x - frame_center_x) / frame_width
            
            # Prefer lines closer to center
            if distance_from_center > 0.4:  # Skip lines too far from center
                continue
            
            # Calculate vertical position (prefer lines in lower portion)
            line_center_y = (y1 + y2) // 2
            vertical_position = line_center_y / frame_height
            
            if vertical_position < 0.3:  # Skip lines in upper portion
                continue
            
            valid_lines.append((x1, y1, x2, y2))
        
        return valid_lines
    
    def _combine_line_segments(self, line_segments: List[Tuple[int, int, int, int]]) -> Optional[Tuple[int, int, int, int]]:
        """
        Combine multiple line segments into a single representative line.
        
        Args:
            line_segments: List of line segments as (x1, y1, x2, y2) tuples
            
        Returns:
            tuple: Combined line as (x1, y1, x2, y2) or None
        """
        if not line_segments:
            return None
        
        if len(line_segments) == 1:
            return line_segments[0]
        
        # Method 1: Average endpoints
        try:
            # Separate all points
            all_points = []
            for x1, y1, x2, y2 in line_segments:
                all_points.extend([(x1, y1), (x2, y2)])
            
            # Fit a line through all points using least squares
            points_array = np.array(all_points)
            x_coords = points_array[:, 0]
            y_coords = points_array[:, 1]
            
            # Fit line: y = mx + b
            if len(np.unique(x_coords)) > 1:  # Avoid vertical lines
                coeffs = np.polyfit(x_coords, y_coords, 1)
                m, b = coeffs
                
                # Find extent of the combined line
                x_min, x_max = np.min(x_coords), np.max(x_coords)
                y1_fit = int(m * x_min + b)
                y2_fit = int(m * x_max + b)
                
                return (int(x_min), y1_fit, int(x_max), y2_fit)
            else:
                # Handle vertical lines
                x_avg = int(np.mean(x_coords))
                y_min, y_max = int(np.min(y_coords)), int(np.max(y_coords))
                return (x_avg, y_min, x_avg, y_max)
                
        except Exception as e:
            self.logger.debug(f"Line combination failed: {e}")
            
            # Fallback: return the longest line segment
            longest_line = max(line_segments, key=lambda line: 
                              np.sqrt((line[2] - line[0])**2 + (line[3] - line[1])**2))
            return longest_line
    
    def _calculate_hough_line_center(self, line: Tuple[int, int, int, int], frame_shape: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """
        Calculate the center point of a Hough-detected line.
        
        Args:
            line: Line as (x1, y1, x2, y2) tuple
            frame_shape: Shape of the frame (height, width)
            
        Returns:
            tuple: Line center as (x, y) or None
        """
        try:
            x1, y1, x2, y2 = line
            frame_height, frame_width = frame_shape
            
            # Find intersection with bottom portion of frame
            # Use a point that's 3/4 down the frame
            target_y = int(frame_height * 0.75)
            
            # Calculate line equation: y = mx + b
            if x2 != x1:
                m = (y2 - y1) / (x2 - x1)
                b = y1 - m * x1
                
                # Find x coordinate at target_y
                center_x = int((target_y - b) / m)
                
                # Ensure center_x is within frame bounds
                center_x = max(0, min(frame_width - 1, center_x))
                
                return (center_x, target_y)
            else:
                # Vertical line
                center_x = x1
                return (center_x, target_y)
                
        except Exception as e:
            self.logger.debug(f"Hough line center calculation failed: {e}")
            
            # Fallback: use midpoint of line segment
            x1, y1, x2, y2 = line
            return ((x1 + x2) // 2, (y1 + y2) // 2)
    
    def calculate_steering_angle(self, line_center: Tuple[int, int], frame_shape: Tuple[int, int, int]) -> float:
        """
        Enhanced steering angle calculation with multiple algorithms.
        
        This method uses sophisticated trigonometry and considers multiple factors:
        1. Basic trigonometric calculation from line center
        2. Perspective correction for camera mounting angle
        3. Distance-based angle scaling
        4. Smoothing with previous angles
        
        Args:
            line_center: (x, y) coordinates of line center
            frame_shape: Shape of the original frame (height, width, channels)
            
        Returns:
            float: Steering angle in degrees (-90 to +90)
        """
        height, width = frame_shape[:2]
        
        # Get line center coordinates
        line_x, line_y = line_center
        
        # Method 1: Enhanced trigonometric calculation
        angle_basic = self._calculate_basic_angle(line_x, line_y, width, height)
        
        # Method 2: Perspective-corrected angle
        angle_perspective = self._calculate_perspective_corrected_angle(line_x, line_y, width, height)
        
        # Method 3: Distance-weighted angle
        angle_distance_weighted = self._calculate_distance_weighted_angle(line_x, line_y, width, height)
        
        # Combine angles using weighted average
        final_angle = self._combine_angle_calculations(angle_basic, angle_perspective, angle_distance_weighted)
        
        # Apply smoothing with previous angle
        smoothed_angle = self._apply_angle_smoothing(final_angle)
        
        # Validate and clamp angle to valid range
        validated_angle = self._validate_angle_range(smoothed_angle)
        
        self.logger.debug(f"Angle calculation: basic={angle_basic:.1f}°, perspective={angle_perspective:.1f}°, "
                         f"distance_weighted={angle_distance_weighted:.1f}°, final={validated_angle:.1f}°")
        
        return validated_angle
    
    def _calculate_basic_angle(self, line_x: int, line_y: int, width: int, height: int) -> float:
        """
        Basic trigonometric angle calculation.
        
        Args:
            line_x, line_y: Line center coordinates
            width, height: Frame dimensions
            
        Returns:
            float: Basic steering angle in degrees
        """
        # Calculate horizontal offset from frame center
        frame_center_x = width // 2
        horizontal_offset = line_x - frame_center_x
        
        # Use distance from bottom of frame for vertical reference
        vertical_distance = height - line_y
        
        # Prevent division by zero
        if vertical_distance <= 0:
            vertical_distance = 1
        
        # Calculate angle using arctangent
        angle_radians = math.atan(horizontal_offset / vertical_distance)
        angle_degrees = math.degrees(angle_radians)
        
        return angle_degrees
    
    def _calculate_perspective_corrected_angle(self, line_x: int, line_y: int, width: int, height: int) -> float:
        """
        Perspective-corrected angle calculation accounting for camera mounting.
        
        This method corrects for the fact that the camera may not be perfectly
        perpendicular to the ground, which affects angle perception.
        
        Args:
            line_x, line_y: Line center coordinates
            width, height: Frame dimensions
            
        Returns:
            float: Perspective-corrected steering angle in degrees
        """
        frame_center_x = width // 2
        horizontal_offset = line_x - frame_center_x
        
        # Use a reference point closer to the bottom for better perspective
        reference_y = int(height * 0.85)  # 85% down the frame
        vertical_distance = reference_y - line_y
        
        if vertical_distance <= 0:
            vertical_distance = height * 0.1  # Fallback to 10% of frame height
        
        # Apply perspective correction factor
        # Lines further from camera (higher in frame) appear more compressed
        perspective_factor = 1.0 + (line_y / height) * 0.3  # Up to 30% correction
        
        corrected_horizontal_offset = horizontal_offset * perspective_factor
        
        # Calculate corrected angle
        angle_radians = math.atan(corrected_horizontal_offset / vertical_distance)
        angle_degrees = math.degrees(angle_radians)
        
        return angle_degrees
    
    def _calculate_distance_weighted_angle(self, line_x: int, line_y: int, width: int, height: int) -> float:
        """
        Distance-weighted angle calculation that considers line distance from camera.
        
        Lines closer to the camera (lower in frame) should have more influence
        on steering decisions than lines further away.
        
        Args:
            line_x, line_y: Line center coordinates
            width, height: Frame dimensions
            
        Returns:
            float: Distance-weighted steering angle in degrees
        """
        frame_center_x = width // 2
        horizontal_offset = line_x - frame_center_x
        
        # Calculate distance from camera (normalized)
        distance_from_camera = (height - line_y) / height
        
        # Weight the horizontal offset by distance
        # Closer lines (higher distance_from_camera) get more weight
        distance_weight = 0.5 + distance_from_camera * 0.5  # Weight between 0.5 and 1.0
        weighted_offset = horizontal_offset * distance_weight
        
        # Use a fixed vertical reference for consistency
        vertical_reference = height * 0.3  # 30% of frame height
        
        # Calculate weighted angle
        angle_radians = math.atan(weighted_offset / vertical_reference)
        angle_degrees = math.degrees(angle_radians)
        
        return angle_degrees
    
    def _combine_angle_calculations(self, angle_basic: float, angle_perspective: float, angle_distance_weighted: float) -> float:
        """
        Combine multiple angle calculations using weighted average.
        
        Args:
            angle_basic: Basic trigonometric angle
            angle_perspective: Perspective-corrected angle
            angle_distance_weighted: Distance-weighted angle
            
        Returns:
            float: Combined steering angle
        """
        # Weights for different calculation methods
        # Basic method gets highest weight as it's most reliable
        weight_basic = 0.5
        weight_perspective = 0.3
        weight_distance = 0.2
        
        # Calculate weighted average
        combined_angle = (
            angle_basic * weight_basic +
            angle_perspective * weight_perspective +
            angle_distance_weighted * weight_distance
        )
        
        return combined_angle
    
    def _apply_angle_smoothing(self, current_angle: float) -> float:
        """
        Apply smoothing to reduce angle jitter between frames.
        
        Args:
            current_angle: Current calculated angle
            
        Returns:
            float: Smoothed angle
        """
        # Smoothing factor (0.0 = no smoothing, 1.0 = maximum smoothing)
        smoothing_factor = 0.3
        
        # Apply exponential smoothing
        if hasattr(self, 'last_valid_angle') and self.last_valid_angle is not None:
            smoothed_angle = (
                smoothing_factor * self.last_valid_angle +
                (1.0 - smoothing_factor) * current_angle
            )
        else:
            smoothed_angle = current_angle
        
        return smoothed_angle
    
    def _validate_angle_range(self, angle: float) -> float:
        """
        Validate and clamp angle to valid steering range.
        
        Args:
            angle: Input angle in degrees
            
        Returns:
            float: Validated angle clamped to [-90, +90] degrees
        """
        # Clamp to valid steering range
        clamped_angle = max(-90.0, min(90.0, angle))
        
        # Round to reasonable precision (0.1 degrees)
        validated_angle = round(clamped_angle, 1)
        
        return validated_angle
    
    def _validate_frame(self, frame: np.ndarray) -> bool:
        """
        Validate input frame.
        
        Args:
            frame: Input frame to validate
            
        Returns:
            bool: True if frame is valid, False otherwise
        """
        if frame is None:
            self.logger.error("Frame is None")
            return False
        
        if not isinstance(frame, np.ndarray):
            self.logger.error("Frame is not a numpy array")
            return False
        
        if frame.size == 0:
            self.logger.error("Frame is empty")
            return False
        
        if len(frame.shape) != 3 or frame.shape[2] != 3:
            self.logger.error(f"Frame has invalid shape: {frame.shape}, expected (H, W, 3)")
            return False
        
        return True
    
    def _apply_roi(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply enhanced region of interest processing.
        
        This method uses multiple ROI strategies to optimize line detection:
        1. Basic rectangular ROI (bottom portion)
        2. Trapezoidal ROI (perspective-aware)
        3. Adaptive ROI based on previous detections
        
        Args:
            frame: Input frame
            
        Returns:
            numpy.ndarray: Frame with optimized ROI applied
        """
        # Choose ROI strategy based on configuration and conditions
        roi_strategy = getattr(self, 'roi_strategy', 'trapezoidal')  # Default to trapezoidal
        
        if roi_strategy == 'rectangular':
            return self._apply_rectangular_roi(frame)
        elif roi_strategy == 'trapezoidal':
            return self._apply_trapezoidal_roi(frame)
        elif roi_strategy == 'adaptive':
            return self._apply_adaptive_roi(frame)
        else:
            # Fallback to rectangular
            return self._apply_rectangular_roi(frame)
    
    def _apply_rectangular_roi(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply basic rectangular ROI focusing on bottom portion of frame.
        
        Args:
            frame: Input frame
            
        Returns:
            numpy.ndarray: Frame with rectangular ROI applied
        """
        height, width = frame.shape[:2]
        roi_top = int(height * (1 - self.roi_height_ratio))
        
        # Create rectangular mask
        mask = np.zeros_like(frame)
        mask[roi_top:, :] = 255
        
        # Apply mask
        roi_frame = cv2.bitwise_and(frame, mask)
        
        return roi_frame
    
    def _apply_trapezoidal_roi(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply trapezoidal ROI that mimics perspective view of road.
        
        This creates a trapezoid shape that's wider at the bottom (closer to camera)
        and narrower at the top (further from camera), matching natural perspective.
        
        Args:
            frame: Input frame
            
        Returns:
            numpy.ndarray: Frame with trapezoidal ROI applied
        """
        height, width = frame.shape[:2]
        
        # Define trapezoidal ROI vertices
        roi_top = int(height * (1 - self.roi_height_ratio))
        
        # Top of trapezoid (narrower, further from camera)
        top_width_ratio = 0.3  # 30% of frame width at top
        top_left = int(width * (0.5 - top_width_ratio / 2))
        top_right = int(width * (0.5 + top_width_ratio / 2))
        
        # Bottom of trapezoid (wider, closer to camera)
        bottom_width_ratio = 0.8  # 80% of frame width at bottom
        bottom_left = int(width * (0.5 - bottom_width_ratio / 2))
        bottom_right = int(width * (0.5 + bottom_width_ratio / 2))
        
        # Create trapezoidal mask
        vertices = np.array([
            [bottom_left, height],      # Bottom left
            [bottom_right, height],     # Bottom right
            [top_right, roi_top],       # Top right
            [top_left, roi_top]         # Top left
        ], dtype=np.int32)
        
        mask = np.zeros_like(frame)
        cv2.fillPoly(mask, [vertices], 255)
        
        # Apply mask
        roi_frame = cv2.bitwise_and(frame, mask)
        
        return roi_frame
    
    def _apply_adaptive_roi(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply adaptive ROI that adjusts based on previous line detections.
        
        This method creates a focused ROI around the area where lines were
        previously detected, improving efficiency and reducing false positives.
        
        Args:
            frame: Input frame
            
        Returns:
            numpy.ndarray: Frame with adaptive ROI applied
        """
        height, width = frame.shape[:2]
        
        # Start with basic rectangular ROI as fallback
        base_roi = self._apply_rectangular_roi(frame)
        
        # If we have previous line detection, create focused ROI
        if hasattr(self, 'last_line_center') and self.last_line_center is not None:
            last_x, last_y = self.last_line_center
            
            # Create focused region around last detection
            focus_width = int(width * 0.4)  # 40% of frame width
            focus_height = int(height * 0.3)  # 30% of frame height
            
            # Calculate focus region bounds
            focus_left = max(0, last_x - focus_width // 2)
            focus_right = min(width, last_x + focus_width // 2)
            focus_top = max(0, last_y - focus_height // 2)
            focus_bottom = min(height, last_y + focus_height // 2)
            
            # Create focused mask
            focused_mask = np.zeros_like(frame)
            focused_mask[focus_top:focus_bottom, focus_left:focus_right] = 255
            
            # Combine with base ROI
            combined_mask = cv2.bitwise_or(base_roi, focused_mask)
            
            return combined_mask
        
        # No previous detection, use base ROI
        return base_roi
    
    def _create_roi_mask(self, frame_shape: Tuple[int, int], roi_type: str = 'trapezoidal') -> np.ndarray:
        """
        Create ROI mask for given frame shape and type.
        
        Args:
            frame_shape: (height, width) of the frame
            roi_type: Type of ROI ('rectangular', 'trapezoidal', 'adaptive')
            
        Returns:
            numpy.ndarray: Binary ROI mask
        """
        height, width = frame_shape
        
        if roi_type == 'rectangular':
            roi_top = int(height * (1 - self.roi_height_ratio))
            mask = np.zeros((height, width), dtype=np.uint8)
            mask[roi_top:, :] = 255
            
        elif roi_type == 'trapezoidal':
            roi_top = int(height * (1 - self.roi_height_ratio))
            
            # Trapezoidal vertices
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
            
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [vertices], 255)
            
        else:  # Default to rectangular
            roi_top = int(height * (1 - self.roi_height_ratio))
            mask = np.zeros((height, width), dtype=np.uint8)
            mask[roi_top:, :] = 255
        
        return mask
    
    def _update_adaptive_roi_state(self, line_center: Optional[Tuple[int, int]]) -> None:
        """
        Update state for adaptive ROI based on current detection.
        
        Args:
            line_center: Current line center coordinates or None
        """
        if line_center is not None:
            self.last_line_center = line_center
        
        # Keep history of recent detections for more robust adaptive ROI
        if not hasattr(self, 'line_center_history'):
            self.line_center_history = []
        
        if line_center is not None:
            self.line_center_history.append(line_center)
            
            # Keep only recent history (last 10 detections)
            if len(self.line_center_history) > 10:
                self.line_center_history.pop(0)
    
    def _get_roi_info(self, frame_shape: Tuple[int, int]) -> Dict[str, Any]:
        """
        Get information about current ROI configuration.
        
        Args:
            frame_shape: (height, width) of the frame
            
        Returns:
            dict: ROI configuration information
        """
        height, width = frame_shape
        roi_strategy = getattr(self, 'roi_strategy', 'trapezoidal')
        
        info = {
            'strategy': roi_strategy,
            'height_ratio': self.roi_height_ratio,
            'frame_size': (width, height)
        }
        
        if roi_strategy == 'rectangular':
            roi_top = int(height * (1 - self.roi_height_ratio))
            info['roi_bounds'] = {
                'top': roi_top,
                'bottom': height,
                'left': 0,
                'right': width
            }
            
        elif roi_strategy == 'trapezoidal':
            roi_top = int(height * (1 - self.roi_height_ratio))
            top_width_ratio = 0.3
            bottom_width_ratio = 0.8
            
            info['roi_bounds'] = {
                'top': roi_top,
                'bottom': height,
                'top_width_ratio': top_width_ratio,
                'bottom_width_ratio': bottom_width_ratio
            }
        
        return info
    
    def _calculate_confidence(self, line_pixels: Optional[np.ndarray]) -> float:
        """
        Calculate detection confidence based on line pixel count and shape.
        
        Args:
            line_pixels: Array of line pixels
            
        Returns:
            float: Confidence value between 0.0 and 1.0
        """
        if line_pixels is None:
            return 0.0
        
        # Simple confidence based on contour area
        area = cv2.contourArea(line_pixels)
        
        # Normalize confidence (adjust these values based on testing)
        max_expected_area = 5000  # Adjust based on typical line sizes
        confidence = min(1.0, area / max_expected_area)
        
        return confidence
    

    
    def _create_error_result(self, error_message: str) -> Dict[str, Any]:
        """
        Create error result dictionary.
        
        Args:
            error_message: Error description
            
        Returns:
            dict: Error result
        """
        return {
            'angle': 0.0,
            'line_detected': False,
            'line_center': None,
            'confidence': 0.0,
            'error': error_message
        }