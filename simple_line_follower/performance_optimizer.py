"""
Performance Optimization Module

Provides performance optimization utilities specifically designed for Raspberry Pi 4.
Includes memory management, processing optimization, and resource monitoring.
"""

import cv2
import numpy as np
import logging
import time
import psutil
import gc
from typing import Dict, Any, Optional, Tuple, List
from functools import wraps
import threading
from queue import Queue, Empty


class MemoryManager:
    """
    Manages memory usage and optimization for efficient processing on Pi 4.
    
    Provides memory monitoring, garbage collection optimization, and
    memory-efficient image processing techniques.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize memory manager.
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config
        self.perf_config = config.get('performance', {})
        
        # Memory limits
        self.memory_limit_mb = self.perf_config.get('memory_limit_mb', 100)
        self.gc_threshold = self.perf_config.get('gc_threshold', 0.8)
        
        # Memory tracking
        self.peak_memory_usage = 0
        self.current_memory_usage = 0
        
        # Pre-allocated arrays for reuse
        self._array_cache = {}
        self._cache_hits = 0
        self._cache_misses = 0
        
        self.logger.info(f"Memory manager initialized with {self.memory_limit_mb}MB limit")
    
    def get_memory_usage(self) -> Dict[str, float]:
        """
        Get current memory usage statistics.
        
        Returns:
            dict: Memory usage information
        """
        process = psutil.Process()
        memory_info = process.memory_info()
        
        # Convert to MB
        rss_mb = memory_info.rss / 1024 / 1024
        vms_mb = memory_info.vms / 1024 / 1024
        
        # System memory
        system_memory = psutil.virtual_memory()
        
        self.current_memory_usage = rss_mb
        self.peak_memory_usage = max(self.peak_memory_usage, rss_mb)
        
        return {
            'rss_mb': rss_mb,
            'vms_mb': vms_mb,
            'peak_mb': self.peak_memory_usage,
            'system_available_mb': system_memory.available / 1024 / 1024,
            'system_percent': system_memory.percent,
            'cache_hits': self._cache_hits,
            'cache_misses': self._cache_misses
        }
    
    def check_memory_pressure(self) -> bool:
        """
        Check if system is under memory pressure.
        
        Returns:
            bool: True if memory pressure detected
        """
        memory_stats = self.get_memory_usage()
        
        # Check process memory limit
        if memory_stats['rss_mb'] > self.memory_limit_mb:
            return True
        
        # Check system memory pressure
        if memory_stats['system_percent'] > 85:  # 85% system memory usage
            return True
        
        return False
    
    def optimize_memory(self) -> None:
        """Perform memory optimization."""
        if self.check_memory_pressure():
            self.logger.warning("Memory pressure detected, optimizing...")
            
            # Clear array cache
            self._clear_array_cache()
            
            # Force garbage collection
            collected = gc.collect()
            self.logger.debug(f"Garbage collection freed {collected} objects")  
          
            # Log memory status after optimization
            memory_after = self.get_memory_usage()
            self.logger.info(f"Memory optimization complete: {memory_after['rss_mb']:.1f}MB used")
    
    def get_cached_array(self, shape: Tuple[int, ...], dtype: np.dtype = np.uint8) -> np.ndarray:
        """
        Get a cached array for reuse to reduce memory allocations.
        
        Args:
            shape: Array shape
            dtype: Array data type
            
        Returns:
            numpy.ndarray: Cached or new array
        """
        cache_key = (shape, dtype)
        
        if cache_key in self._array_cache:
            self._cache_hits += 1
            array = self._array_cache[cache_key]
            array.fill(0)  # Clear the array
            return array
        else:
            self._cache_misses += 1
            array = np.zeros(shape, dtype=dtype)
            
            # Only cache if not too large
            array_size_mb = array.nbytes / 1024 / 1024
            if array_size_mb < 10:  # Don't cache arrays larger than 10MB
                self._array_cache[cache_key] = array
            
            return array
    
    def _clear_array_cache(self) -> None:
        """Clear the array cache to free memory."""
        cache_size = len(self._array_cache)
        self._array_cache.clear()
        self.logger.debug(f"Cleared array cache: {cache_size} arrays freed")


class FrameRateMonitor:
    """
    Monitors and adjusts frame rate for optimal performance on Pi 4.
    
    Provides adaptive frame rate control based on processing performance
    and system resource availability.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize frame rate monitor.
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config
        self.perf_config = config.get('performance', {})
        
        # Frame rate settings
        self.target_fps = self.perf_config.get('max_fps', 30)
        self.min_fps = self.perf_config.get('min_fps', 5)
        self.adaptive_fps = self.perf_config.get('adaptive_fps', True)
        
        # Timing tracking
        self.frame_times = []
        self.processing_times = []
        self.last_frame_time = time.time()
        self.current_fps = 0.0
        self.target_frame_time = 1.0 / self.target_fps
        
        # Performance tracking
        self.dropped_frames = 0
        self.total_frames = 0
        
        self.logger.info(f"Frame rate monitor initialized: target={self.target_fps} FPS")
    
    def start_frame(self) -> float:
        """
        Mark the start of frame processing.
        
        Returns:
            float: Frame start timestamp
        """
        current_time = time.time()
        
        # Calculate frame interval
        if self.last_frame_time > 0:
            frame_interval = current_time - self.last_frame_time
            self.frame_times.append(frame_interval) 
       
        self.last_frame_time = current_time
        self.total_frames += 1
        
        return current_time
    
    def end_frame(self, start_time: float) -> Dict[str, Any]:
        """
        Mark the end of frame processing and calculate performance metrics.
        
        Args:
            start_time: Frame start timestamp from start_frame()
            
        Returns:
            dict: Performance metrics
        """
        end_time = time.time()
        processing_time = end_time - start_time
        self.processing_times.append(processing_time)
        
        # Keep only recent measurements (last 30 frames)
        if len(self.frame_times) > 30:
            self.frame_times = self.frame_times[-30:]
        if len(self.processing_times) > 30:
            self.processing_times = self.processing_times[-30:]
        
        # Calculate current FPS
        if len(self.frame_times) > 1:
            avg_frame_time = sum(self.frame_times) / len(self.frame_times)
            self.current_fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0
        
        # Check if frame should be dropped
        should_drop = self._should_drop_frame(processing_time)
        if should_drop:
            self.dropped_frames += 1
        
        return {
            'current_fps': self.current_fps,
            'processing_time_ms': processing_time * 1000,
            'avg_processing_time_ms': (sum(self.processing_times) / len(self.processing_times)) * 1000 if self.processing_times else 0,
            'dropped_frames': self.dropped_frames,
            'total_frames': self.total_frames,
            'drop_rate': self.dropped_frames / self.total_frames if self.total_frames > 0 else 0,
            'should_drop_frame': should_drop
        }
    
    def _should_drop_frame(self, processing_time: float) -> bool:
        """
        Determine if current frame should be dropped to maintain target FPS.
        
        Args:
            processing_time: Time taken to process current frame
            
        Returns:
            bool: True if frame should be dropped
        """
        if not self.adaptive_fps:
            return False
        
        # Drop frame if processing is taking too long
        max_processing_time = self.target_frame_time * 0.8  # 80% of target frame time
        if processing_time > max_processing_time:
            return True
        
        # Drop frame if FPS is too low
        if self.current_fps < self.min_fps:
            return True
        
        return False
    
    def get_recommended_fps(self) -> int:
        """
        Get recommended FPS based on current performance.
        
        Returns:
            int: Recommended FPS
        """
        if not self.processing_times:
            return self.target_fps
        
        avg_processing_time = sum(self.processing_times) / len(self.processing_times)
        max_possible_fps = 1.0 / avg_processing_time if avg_processing_time > 0 else self.target_fps
        
        # Add safety margin (use 80% of max possible)
        recommended_fps = int(max_possible_fps * 0.8)
        
        # Clamp to min/max range
        return max(self.min_fps, min(recommended_fps, self.target_fps))


class ProcessingOptimizer:
    """
    Optimizes image processing operations for Raspberry Pi 4 performance.
    
    Provides optimized versions of common computer vision operations
    with reduced computational complexity and memory usage.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize processing optimizer.
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config
        self.perf_config = config.get('performance', {})
        
        # Processing optimization settings
        self.use_threading = self.perf_config.get('use_threading', True)
        self.thread_pool_size = self.perf_config.get('thread_pool_size', 2)
        self.enable_roi_optimization = self.perf_config.get('enable_roi_optimization', True)
        self.downscale_factor = self.perf_config.get('downscale_factor', 1.0)
        
        # Thread pool for parallel processing
        self._thread_pool = None
        if self.use_threading:
            self._init_thread_pool()
        
        self.logger.info("Processing optimizer initialized")
    
    def _init_thread_pool(self) -> None:
        """Initialize thread pool for parallel processing."""
        try:
            import concurrent.futures
            self._thread_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.thread_pool_size
            )
            self.logger.debug(f"Thread pool initialized with {self.thread_pool_size} workers")
        except ImportError:
            self.logger.warning("concurrent.futures not available, threading disabled")
            self.use_threading = False
    
    def optimize_frame_size(self, frame: np.ndarray) -> np.ndarray:
        """
        Optimize frame size for processing performance.
        
        Args:
            frame: Input frame
            
        Returns:
            numpy.ndarray: Optimized frame
        """
        if self.downscale_factor == 1.0:
            return frame
        
        height, width = frame.shape[:2]
        new_width = int(width * self.downscale_factor)
        new_height = int(height * self.downscale_factor)
        
        # Use INTER_AREA for downscaling (better quality)
        return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    
    def fast_gaussian_blur(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """
        Fast Gaussian blur optimized for Pi 4.
        
        Args:
            image: Input image
            kernel_size: Blur kernel size
            
        Returns:
            numpy.ndarray: Blurred image
        """
        # Use separable filter for better performance
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    def fast_threshold(self, image: np.ndarray, threshold_value: int = 127) -> np.ndarray:
        """
        Fast binary thresholding optimized for Pi 4.
        
        Args:
            image: Input grayscale image
            threshold_value: Threshold value
            
        Returns:
            numpy.ndarray: Binary image
        """
        # Use Otsu's method for automatic threshold if value is 0
        if threshold_value == 0:
            _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(image, threshold_value, 255, cv2.THRESH_BINARY)
        
        return binary
    
    def roi_processing(self, image: np.ndarray, roi_ratio: float = 0.6) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Extract region of interest for focused processing.
        
        Args:
            image: Input image
            roi_ratio: Ratio of image height to use as ROI (from bottom)
            
        Returns:
            tuple: (ROI image, ROI coordinates (x, y, w, h))
        """
        if not self.enable_roi_optimization:
            height, width = image.shape[:2]
            return image, (0, 0, width, height)
        
        height, width = image.shape[:2]
        roi_height = int(height * roi_ratio)
        roi_y = height - roi_height
        
        roi = image[roi_y:height, 0:width]
        return roi, (0, roi_y, width, roi_height)
    
    def parallel_contour_processing(self, contours: List[np.ndarray]) -> List[Dict[str, Any]]:
        """
        Process contours in parallel for better performance.
        
        Args:
            contours: List of contours
            
        Returns:
            list: List of contour properties
        """
        if not self.use_threading or not self._thread_pool:
            return [self._process_single_contour(contour) for contour in contours]
        
        try:
            futures = [
                self._thread_pool.submit(self._process_single_contour, contour)
                for contour in contours
            ]
            
            results = []
            for future in futures:
                try:
                    result = future.result(timeout=0.1)  # 100ms timeout
                    results.append(result)
                except Exception as e:
                    self.logger.warning(f"Contour processing failed: {e}")
                    results.append(None)
            
            return [r for r in results if r is not None]
        
        except Exception as e:
            self.logger.warning(f"Parallel processing failed: {e}")
            return [self._process_single_contour(contour) for contour in contours]
    
    def _process_single_contour(self, contour: np.ndarray) -> Dict[str, Any]:
        """
        Process a single contour and extract properties.
        
        Args:
            contour: Single contour
            
        Returns:
            dict: Contour properties
        """
        try:
            area = cv2.contourArea(contour)
            if area < 10:  # Skip very small contours
                return None
            
            # Calculate bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0
            
            # Calculate moments for centroid
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = x + w // 2, y + h // 2
            
            return {
                'contour': contour,
                'area': area,
                'bbox': (x, y, w, h),
                'aspect_ratio': aspect_ratio,
                'centroid': (cx, cy)
            }
        
        except Exception as e:
            self.logger.warning(f"Contour processing error: {e}")
            return None


class PerformanceProfiler:
    """
    Profiles performance of different components for optimization insights.
    
    Provides detailed timing and resource usage analysis to identify
    performance bottlenecks in the line detection system.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize performance profiler.
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config
        self.perf_config = config.get('performance', {})
        
        # Profiling settings
        self.enable_profiling = self.perf_config.get('enable_profiling', False)
        self.profile_interval = self.perf_config.get('profile_interval', 10)  # frames
        
        # Performance data
        self.timing_data = {}
        self.resource_data = []
        self.frame_count = 0
        
        self.logger.info(f"Performance profiler initialized (enabled: {self.enable_profiling})")
    
    def profile_function(self, func_name: str):
        """
        Decorator for profiling function execution time.
        
        Args:
            func_name: Name of the function being profiled
            
        Returns:
            function: Decorated function
        """
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                if not self.enable_profiling:
                    return func(*args, **kwargs)
                
                start_time = time.perf_counter()
                try:
                    result = func(*args, **kwargs)
                    return result
                finally:
                    end_time = time.perf_counter()
                    execution_time = end_time - start_time
                    
                    if func_name not in self.timing_data:
                        self.timing_data[func_name] = []
                    
                    self.timing_data[func_name].append(execution_time)
                    
                    # Keep only recent measurements
                    if len(self.timing_data[func_name]) > 100:
                        self.timing_data[func_name] = self.timing_data[func_name][-100:]
            
            return wrapper
        return decorator
    
    def record_frame_metrics(self, memory_manager: MemoryManager, 
                           frame_monitor: FrameRateMonitor) -> None:
        """
        Record comprehensive frame metrics.
        
        Args:
            memory_manager: Memory manager instance
            frame_monitor: Frame rate monitor instance
        """
        if not self.enable_profiling:
            return
        
        self.frame_count += 1
        
        if self.frame_count % self.profile_interval == 0:
            # Collect resource metrics
            memory_stats = memory_manager.get_memory_usage()
            
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=None)
            
            # Temperature (Pi 4 specific)
            temperature = self._get_cpu_temperature()
            
            metrics = {
                'frame': self.frame_count,
                'timestamp': time.time(),
                'memory_mb': memory_stats['rss_mb'],
                'cpu_percent': cpu_percent,
                'temperature_c': temperature,
                'fps': frame_monitor.current_fps
            }
            
            self.resource_data.append(metrics)
            
            # Keep only recent data
            if len(self.resource_data) > 1000:
                self.resource_data = self.resource_data[-1000:]
    
    def _get_cpu_temperature(self) -> Optional[float]:
        """
        Get CPU temperature on Raspberry Pi.
        
        Returns:
            float: CPU temperature in Celsius, or None if unavailable
        """
        try:
            with open('/sys/class/thermal/thermal_zone0/temp', 'r') as f:
                temp_str = f.read().strip()
                return float(temp_str) / 1000.0  # Convert from millidegrees
        except (FileNotFoundError, ValueError, PermissionError):
            return None
    
    def get_performance_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive performance report.
        
        Returns:
            dict: Performance analysis report
        """
        if not self.enable_profiling:
            return {'profiling_disabled': True}
        
        report = {
            'timing_analysis': {},
            'resource_analysis': {},
            'recommendations': []
        }
        
        # Analyze timing data
        for func_name, times in self.timing_data.items():
            if times:
                report['timing_analysis'][func_name] = {
                    'avg_ms': (sum(times) / len(times)) * 1000,
                    'max_ms': max(times) * 1000,
                    'min_ms': min(times) * 1000,
                    'calls': len(times)
                }
        
        # Analyze resource data
        if self.resource_data:
            memory_values = [d['memory_mb'] for d in self.resource_data]
            cpu_values = [d['cpu_percent'] for d in self.resource_data]
            fps_values = [d['fps'] for d in self.resource_data if d['fps'] > 0]
            temp_values = [d['temperature_c'] for d in self.resource_data if d['temperature_c'] is not None]
            
            report['resource_analysis'] = {
                'memory': {
                    'avg_mb': sum(memory_values) / len(memory_values),
                    'max_mb': max(memory_values),
                    'min_mb': min(memory_values)
                },
                'cpu': {
                    'avg_percent': sum(cpu_values) / len(cpu_values),
                    'max_percent': max(cpu_values)
                },
                'fps': {
                    'avg': sum(fps_values) / len(fps_values) if fps_values else 0,
                    'min': min(fps_values) if fps_values else 0
                }
            }
            
            if temp_values:
                report['resource_analysis']['temperature'] = {
                    'avg_c': sum(temp_values) / len(temp_values),
                    'max_c': max(temp_values)
                }
        
        # Generate recommendations
        report['recommendations'] = self._generate_recommendations(report)
        
        return report
    
    def _generate_recommendations(self, report: Dict[str, Any]) -> List[str]:
        """
        Generate performance optimization recommendations.
        
        Args:
            report: Performance report data
            
        Returns:
            list: List of recommendations
        """
        recommendations = []
        
        # Check timing analysis
        timing = report.get('timing_analysis', {})
        for func_name, stats in timing.items():
            if stats['avg_ms'] > 50:  # Functions taking more than 50ms
                recommendations.append(f"Optimize {func_name}: avg {stats['avg_ms']:.1f}ms")
        
        # Check resource analysis
        resources = report.get('resource_analysis', {})
        
        if 'memory' in resources:
            if resources['memory']['max_mb'] > 150:
                recommendations.append("High memory usage detected, consider reducing image resolution")
        
        if 'cpu' in resources:
            if resources['cpu']['avg_percent'] > 80:
                recommendations.append("High CPU usage, consider frame rate reduction or processing optimization")
        
        if 'fps' in resources:
            if resources['fps']['avg'] < 10:
                recommendations.append("Low frame rate detected, optimize processing pipeline")
        
        if 'temperature' in resources:
            if resources['temperature']['max_c'] > 70:
                recommendations.append("High CPU temperature, consider thermal management")
        
        return recommendations


class PerformanceOptimizer:
    """
    Main performance optimization coordinator for the line detection system.
    
    Integrates all performance optimization components and provides a unified
    interface for performance management on Raspberry Pi 4.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize performance optimizer.
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        # Initialize components
        self.memory_manager = MemoryManager(config)
        self.frame_monitor = FrameRateMonitor(config)
        self.processing_optimizer = ProcessingOptimizer(config)
        self.profiler = PerformanceProfiler(config)
        
        # Performance state
        self.optimization_enabled = config.get('performance', {}).get('enable_optimization', True)
        self.auto_optimization = config.get('performance', {}).get('auto_optimization', True)
        
        self.logger.info("Performance optimizer initialized")
    
    def optimize_frame_processing(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Apply comprehensive frame processing optimizations.
        
        Args:
            frame: Input frame
            
        Returns:
            tuple: (Optimized frame, performance metrics)
        """
        start_time = self.frame_monitor.start_frame()
        
        try:
            # Memory optimization
            if self.auto_optimization:
                self.memory_manager.optimize_memory()
            
            # Frame size optimization
            optimized_frame = self.processing_optimizer.optimize_frame_size(frame)
            
            # Record performance metrics
            frame_metrics = self.frame_monitor.end_frame(start_time)
            self.profiler.record_frame_metrics(self.memory_manager, self.frame_monitor)
            
            # Combine all metrics
            memory_stats = self.memory_manager.get_memory_usage()
            
            performance_metrics = {
                **frame_metrics,
                'memory_mb': memory_stats['rss_mb'],
                'memory_pressure': self.memory_manager.check_memory_pressure(),
                'recommended_fps': self.frame_monitor.get_recommended_fps()
            }
            
            return optimized_frame, performance_metrics
        
        except Exception as e:
            self.logger.error(f"Frame optimization failed: {e}")
            # Return original frame with error metrics
            error_metrics = {
                'error': str(e),
                'current_fps': 0,
                'memory_mb': 0,
                'memory_pressure': False
            }
            return frame, error_metrics
    
    def get_optimization_status(self) -> Dict[str, Any]:
        """
        Get current optimization status and recommendations.
        
        Returns:
            dict: Optimization status information
        """
        return {
            'optimization_enabled': self.optimization_enabled,
            'auto_optimization': self.auto_optimization,
            'memory_stats': self.memory_manager.get_memory_usage(),
            'current_fps': self.frame_monitor.current_fps,
            'recommended_fps': self.frame_monitor.get_recommended_fps(),
            'performance_report': self.profiler.get_performance_report()
        }
    
    def cleanup(self) -> None:
        """Clean up resources and generate final performance report."""
        try:
            # Generate final performance report
            final_report = self.profiler.get_performance_report()
            if final_report.get('recommendations'):
                self.logger.info("Performance recommendations:")
                for rec in final_report['recommendations']:
                    self.logger.info(f"  - {rec}")
            
            # Cleanup thread pool
            if hasattr(self.processing_optimizer, '_thread_pool') and self.processing_optimizer._thread_pool:
                self.processing_optimizer._thread_pool.shutdown(wait=True)
            
            self.logger.info("Performance optimizer cleanup complete")
        
        except Exception as e:
            self.logger.error(f"Cleanup failed: {e}")