"""
Configuration Manager Module

Handles loading, validation, and management of configuration parameters
for the Simple Line Follower system.
"""

import json
import logging
import os
from typing import Dict, Any, Optional, Union
from pathlib import Path


class ConfigManager:
    """
    Manages configuration loading, validation, and default values.
    
    Supports multiple configuration sources:
    1. JSON configuration files
    2. Environment variables
    3. Default values
    4. Runtime parameter updates
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file (optional)
        """
        self.logger = logging.getLogger(__name__)
        self.config_path = config_path or "config.json"
        self.config = {}
        self.defaults = self._get_default_config()
        
        # Load configuration
        self.load_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """
        Get default configuration values.
        
        Returns:
            dict: Default configuration parameters
        """
        return {
            "camera": {
                "device_id": 0,
                "width": 640,
                "height": 480,
                "fps": 30
            },
            "detection": {
                # Image preprocessing
                "blur_kernel_size": 5,
                "binary_threshold": 127,
                "min_contour_area": 100,
                
                # ROI processing
                "roi_height_ratio": 0.6,
                "roi_strategy": "trapezoidal",  # rectangular, trapezoidal, adaptive
                
                # Hough line detection
                "hough_threshold": 30,
                "hough_min_line_length": 50,
                "hough_max_line_gap": 20,
                
                # Angle calculation
                "angle_smoothing_factor": 0.3,
                "angle_weight_basic": 0.5,
                "angle_weight_perspective": 0.3,
                "angle_weight_distance": 0.2,
                
                # Advanced detection
                "use_adaptive_threshold": False,
                "enhance_contrast": False,
                "skeleton_iterations": 10,
                "centroid_region_size": 50
            },
            "debug": {
                "show_processed_image": False,
                "show_detected_line": True,
                "print_angle": True,
                "save_debug_frames": False,
                "debug_frame_interval": 30,
                "log_level": "INFO"
            },
            "performance": {
                "max_fps": 30,
                "processing_timeout": 100,  # milliseconds
                "memory_limit_mb": 100,
                "enable_profiling": False
            }
        }
    
    def load_config(self) -> bool:
        """
        Load configuration from file with fallback to defaults.
        
        Returns:
            bool: True if config loaded successfully, False if using defaults
        """
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r') as f:
                    file_config = json.load(f)
                
                # Merge with defaults (file config overrides defaults)
                self.config = self._merge_configs(self.defaults, file_config)
                
                # Validate configuration
                validation_result = self.validate_config()
                if not validation_result['valid']:
                    self.logger.warning(f"Configuration validation issues: {validation_result['errors']}")
                    # Use defaults for invalid sections
                    self._fix_invalid_config(validation_result['errors'])
                
                self.logger.info(f"Configuration loaded from {self.config_path}")
                return True
            else:
                self.logger.warning(f"Config file {self.config_path} not found, using defaults")
                self.config = self.defaults.copy()
                self._save_default_config()
                return False
                
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid JSON in config file: {e}")
            self.config = self.defaults.copy()
            return False
        except Exception as e:
            self.logger.error(f"Error loading config: {e}")
            self.config = self.defaults.copy()
            return False
    
    def save_config(self, config_path: Optional[str] = None) -> bool:
        """
        Save current configuration to file.
        
        Args:
            config_path: Path to save config (optional, uses default if None)
            
        Returns:
            bool: True if saved successfully
        """
        save_path = config_path or self.config_path
        
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            with open(save_path, 'w') as f:
                json.dump(self.config, f, indent=4, sort_keys=True)
            
            self.logger.info(f"Configuration saved to {save_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving config: {e}")
            return False
    
    def _save_default_config(self) -> None:
        """Save default configuration to file."""
        try:
            self.save_config()
            self.logger.info("Default configuration file created")
        except Exception as e:
            self.logger.error(f"Failed to create default config file: {e}")
    
    def _merge_configs(self, default: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """
        Recursively merge configuration dictionaries.
        
        Args:
            default: Default configuration
            override: Override configuration
            
        Returns:
            dict: Merged configuration
        """
        merged = default.copy()
        
        for key, value in override.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = self._merge_configs(merged[key], value)
            else:
                merged[key] = value
        
        return merged
    
    def validate_config(self) -> Dict[str, Any]:
        """
        Validate configuration parameters.
        
        Returns:
            dict: Validation result with 'valid' flag and 'errors' list
        """
        errors = []
        
        # Validate camera configuration
        camera_errors = self._validate_camera_config()
        errors.extend(camera_errors)
        
        # Validate detection configuration
        detection_errors = self._validate_detection_config()
        errors.extend(detection_errors)
        
        # Validate debug configuration
        debug_errors = self._validate_debug_config()
        errors.extend(debug_errors)
        
        # Validate performance configuration
        performance_errors = self._validate_performance_config()
        errors.extend(performance_errors)
        
        return {
            'valid': len(errors) == 0,
            'errors': errors
        }
    
    def _validate_camera_config(self) -> list:
        """Validate camera configuration parameters."""
        errors = []
        camera_config = self.config.get('camera', {})
        
        # Device ID
        device_id = camera_config.get('device_id', 0)
        if not isinstance(device_id, int) or device_id < 0:
            errors.append("camera.device_id must be a non-negative integer")
        
        # Resolution
        width = camera_config.get('width', 640)
        height = camera_config.get('height', 480)
        if not isinstance(width, int) or width < 320 or width > 1920:
            errors.append("camera.width must be between 320 and 1920")
        if not isinstance(height, int) or height < 240 or height > 1080:
            errors.append("camera.height must be between 240 and 1080")
        
        # FPS
        fps = camera_config.get('fps', 30)
        if not isinstance(fps, (int, float)) or fps <= 0 or fps > 60:
            errors.append("camera.fps must be between 1 and 60")
        
        return errors
    
    def _validate_detection_config(self) -> list:
        """Validate detection configuration parameters."""
        errors = []
        detection_config = self.config.get('detection', {})
        
        # Blur kernel size
        blur_kernel = detection_config.get('blur_kernel_size', 5)
        if not isinstance(blur_kernel, int) or blur_kernel < 1 or blur_kernel % 2 == 0:
            errors.append("detection.blur_kernel_size must be an odd positive integer")
        
        # Binary threshold
        threshold = detection_config.get('binary_threshold', 127)
        if not isinstance(threshold, int) or threshold < 0 or threshold > 255:
            errors.append("detection.binary_threshold must be between 0 and 255")
        
        # ROI height ratio
        roi_ratio = detection_config.get('roi_height_ratio', 0.6)
        if not isinstance(roi_ratio, (int, float)) or roi_ratio <= 0 or roi_ratio > 1:
            errors.append("detection.roi_height_ratio must be between 0 and 1")
        
        # ROI strategy
        roi_strategy = detection_config.get('roi_strategy', 'trapezoidal')
        valid_strategies = ['rectangular', 'trapezoidal', 'adaptive']
        if roi_strategy not in valid_strategies:
            errors.append(f"detection.roi_strategy must be one of {valid_strategies}")
        
        # Angle smoothing factor
        smoothing = detection_config.get('angle_smoothing_factor', 0.3)
        if not isinstance(smoothing, (int, float)) or smoothing < 0 or smoothing > 1:
            errors.append("detection.angle_smoothing_factor must be between 0 and 1")
        
        return errors
    
    def _validate_debug_config(self) -> list:
        """Validate debug configuration parameters."""
        errors = []
        debug_config = self.config.get('debug', {})
        
        # Log level
        log_level = debug_config.get('log_level', 'INFO')
        valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if log_level not in valid_levels:
            errors.append(f"debug.log_level must be one of {valid_levels}")
        
        # Debug frame interval
        interval = debug_config.get('debug_frame_interval', 30)
        if not isinstance(interval, int) or interval < 1:
            errors.append("debug.debug_frame_interval must be a positive integer")
        
        return errors
    
    def _validate_performance_config(self) -> list:
        """Validate performance configuration parameters."""
        errors = []
        perf_config = self.config.get('performance', {})
        
        # Max FPS
        max_fps = perf_config.get('max_fps', 30)
        if not isinstance(max_fps, (int, float)) or max_fps <= 0:
            errors.append("performance.max_fps must be positive")
        
        # Processing timeout
        timeout = perf_config.get('processing_timeout', 100)
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            errors.append("performance.processing_timeout must be positive")
        
        return errors
    
    def _fix_invalid_config(self, errors: list) -> None:
        """Fix invalid configuration by reverting to defaults."""
        for error in errors:
            if error.startswith('camera.'):
                self.config['camera'] = self.defaults['camera'].copy()
            elif error.startswith('detection.'):
                self.config['detection'] = self.defaults['detection'].copy()
            elif error.startswith('debug.'):
                self.config['debug'] = self.defaults['debug'].copy()
            elif error.startswith('performance.'):
                self.config['performance'] = self.defaults['performance'].copy()
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'camera.width' or 'detection.roi_strategy')
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'camera.width')
            value: Value to set
        """
        keys = key.split('.')
        config_ref = self.config
        
        # Navigate to parent dictionary
        for k in keys[:-1]:
            if k not in config_ref:
                config_ref[k] = {}
            config_ref = config_ref[k]
        
        # Set the value
        config_ref[keys[-1]] = value
        
        self.logger.debug(f"Configuration updated: {key} = {value}")
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get entire configuration section.
        
        Args:
            section: Section name (e.g., 'camera', 'detection')
            
        Returns:
            dict: Configuration section or empty dict if not found
        """
        return self.config.get(section, {})
    
    def update_section(self, section: str, updates: Dict[str, Any]) -> None:
        """
        Update configuration section with new values.
        
        Args:
            section: Section name
            updates: Dictionary of updates to apply
        """
        if section not in self.config:
            self.config[section] = {}
        
        self.config[section].update(updates)
        self.logger.debug(f"Configuration section '{section}' updated")
    
    def reset_to_defaults(self, section: Optional[str] = None) -> None:
        """
        Reset configuration to defaults.
        
        Args:
            section: Specific section to reset (optional, resets all if None)
        """
        if section:
            if section in self.defaults:
                self.config[section] = self.defaults[section].copy()
                self.logger.info(f"Configuration section '{section}' reset to defaults")
        else:
            self.config = self.defaults.copy()
            self.logger.info("All configuration reset to defaults")
    
    def export_config(self) -> str:
        """
        Export configuration as JSON string.
        
        Returns:
            str: JSON representation of configuration
        """
        return json.dumps(self.config, indent=2, sort_keys=True)
    
    def import_config(self, config_json: str) -> bool:
        """
        Import configuration from JSON string.
        
        Args:
            config_json: JSON string containing configuration
            
        Returns:
            bool: True if imported successfully
        """
        try:
            imported_config = json.loads(config_json)
            self.config = self._merge_configs(self.defaults, imported_config)
            
            # Validate imported configuration
            validation_result = self.validate_config()
            if not validation_result['valid']:
                self.logger.warning(f"Imported config has issues: {validation_result['errors']}")
                self._fix_invalid_config(validation_result['errors'])
            
            self.logger.info("Configuration imported successfully")
            return True
            
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid JSON in imported config: {e}")
            return False
        except Exception as e:
            self.logger.error(f"Error importing config: {e}")
            return False
    
    def get_config_info(self) -> Dict[str, Any]:
        """
        Get information about current configuration.
        
        Returns:
            dict: Configuration metadata and statistics
        """
        validation_result = self.validate_config()
        
        return {
            'config_path': self.config_path,
            'config_exists': os.path.exists(self.config_path),
            'valid': validation_result['valid'],
            'errors': validation_result['errors'],
            'sections': list(self.config.keys()),
            'total_parameters': self._count_parameters(self.config),
            'defaults_used': self._count_defaults_used()
        }
    
    def _count_parameters(self, config: Dict[str, Any]) -> int:
        """Count total number of configuration parameters."""
        count = 0
        for value in config.values():
            if isinstance(value, dict):
                count += self._count_parameters(value)
            else:
                count += 1
        return count
    
    def _count_defaults_used(self) -> int:
        """Count how many default values are being used."""
        return self._compare_configs(self.config, self.defaults)
    
    def _compare_configs(self, config1: Dict[str, Any], config2: Dict[str, Any]) -> int:
        """Compare two configurations and count matching values."""
        matches = 0
        for key, value in config2.items():
            if key in config1:
                if isinstance(value, dict) and isinstance(config1[key], dict):
                    matches += self._compare_configs(config1[key], value)
                elif config1[key] == value:
                    matches += 1
        return matches


# Global configuration manager instance
_config_manager = None


def get_config_manager(config_path: Optional[str] = None) -> ConfigManager:
    """
    Get global configuration manager instance.
    
    Args:
        config_path: Path to configuration file (only used on first call)
        
    Returns:
        ConfigManager: Global configuration manager instance
    """
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager(config_path)
    return _config_manager


def get_config(key: str, default: Any = None) -> Any:
    """
    Convenience function to get configuration value.
    
    Args:
        key: Configuration key
        default: Default value
        
    Returns:
        Configuration value
    """
    return get_config_manager().get(key, default)


def set_config(key: str, value: Any) -> None:
    """
    Convenience function to set configuration value.
    
    Args:
        key: Configuration key
        value: Value to set
    """
    get_config_manager().set(key, value)