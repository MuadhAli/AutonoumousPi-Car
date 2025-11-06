"""
Simple Line Follower - A computer vision system for line detection and steering angle calculation.

This package provides a simple interface for detecting lines in camera frames
and calculating steering angles for robotic applications on Raspberry Pi 4.
"""

__version__ = "1.0.0"
__author__ = "Line Follower Project"

from .line_detector import LineDetector
from .camera_interface import CameraInterface
from .config_manager import ConfigManager, get_config_manager, get_config, set_config
from .debug_utils import DebugVisualizer, setup_logging, create_debug_session
from .performance_optimizer import PerformanceOptimizer
from .test_utils import SyntheticDataGenerator, AccuracyTester, ValidationSuite
from . import image_utils

__all__ = ['LineDetector', 'CameraInterface', 'ConfigManager', 'get_config_manager', 
           'get_config', 'set_config', 'DebugVisualizer', 'PerformanceOptimizer',
           'setup_logging', 'create_debug_session', 'SyntheticDataGenerator', 
           'AccuracyTester', 'ValidationSuite', 'image_utils']