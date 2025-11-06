"""
Unit tests for ConfigManager class.

Tests configuration loading, validation, and management functionality.
"""

import unittest
import tempfile
import json
import os
from unittest.mock import patch, mock_open
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from simple_line_follower import ConfigManager


class TestConfigManager(unittest.TestCase):
    """Test cases for ConfigManager class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_config_path = os.path.join(self.temp_dir, 'test_config.json')
        
        # Sample valid configuration
        self.valid_config = {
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
                "show_detected_line": True,
                "log_level": "INFO"
            }
        }
        
        # Sample invalid configuration
        self.invalid_config = {
            "camera": {
                "device_id": -1,  # Invalid
                "width": 100,     # Too small
                "height": 50,     # Too small
                "fps": 0          # Invalid
            },
            "detection": {
                "blur_kernel_size": 4,        # Must be odd
                "binary_threshold": 300,      # Out of range
                "roi_height_ratio": 1.5,      # Out of range
                "roi_strategy": "invalid"     # Invalid strategy
            },
            "debug": {
                "log_level": "INVALID"        # Invalid log level
            }
        }
    
    def tearDown(self):
        """Clean up test fixtures."""
        # Clean up temporary files
        if os.path.exists(self.test_config_path):
            os.remove(self.test_config_path)
        os.rmdir(self.temp_dir)
    
    def test_initialization_with_existing_config(self):
        """Test initialization with existing config file."""
        # Create test config file
        with open(self.test_config_path, 'w') as f:
            json.dump(self.valid_config, f)
        
        config_manager = ConfigManager(self.test_config_path)
        
        self.assertEqual(config_manager.config_path, self.test_config_path)
        self.assertEqual(config_manager.get('camera.width'), 640)
        self.assertEqual(config_manager.get('detection.roi_strategy'), 'trapezoidal')
    
    def test_initialization_without_config_file(self):
        """Test initialization when config file doesn't exist."""
        non_existent_path = os.path.join(self.temp_dir, 'non_existent.json')
        
        config_manager = ConfigManager(non_existent_path)
        
        # Should use defaults
        self.assertIsNotNone(config_manager.config)
        self.assertIn('camera', config_manager.config)
        self.assertIn('detection', config_manager.config)
    
    def test_default_configuration(self):
        """Test default configuration values."""
        config_manager = ConfigManager()
        defaults = config_manager._get_default_config()
        
        # Check required sections exist
        self.assertIn('camera', defaults)
        self.assertIn('detection', defaults)
        self.assertIn('debug', defaults)
        self.assertIn('performance', defaults)
        
        # Check some specific defaults
        self.assertEqual(defaults['camera']['width'], 640)
        self.assertEqual(defaults['camera']['height'], 480)
        self.assertEqual(defaults['detection']['binary_threshold'], 127)
        self.assertEqual(defaults['debug']['log_level'], 'INFO')
    
    def test_config_validation_valid(self):
        """Test validation with valid configuration."""
        config_manager = ConfigManager()
        config_manager.config = self.valid_config
        
        result = config_manager.validate_config()
        
        self.assertTrue(result['valid'])
        self.assertEqual(len(result['errors']), 0)
    
    def test_config_validation_invalid(self):
        """Test validation with invalid configuration."""
        config_manager = ConfigManager()
        config_manager.config = self.invalid_config
        
        result = config_manager.validate_config()
        
        self.assertFalse(result['valid'])
        self.assertGreater(len(result['errors']), 0)
        
        # Check specific error types
        error_messages = ' '.join(result['errors'])
        self.assertIn('device_id', error_messages)
        self.assertIn('width', error_messages)
        self.assertIn('blur_kernel_size', error_messages)
        self.assertIn('binary_threshold', error_messages)
    
    def test_camera_config_validation(self):
        """Test camera configuration validation."""
        config_manager = ConfigManager()
        
        # Test valid camera config
        config_manager.config = {'camera': self.valid_config['camera']}
        errors = config_manager._validate_camera_config()
        self.assertEqual(len(errors), 0)
        
        # Test invalid camera config
        config_manager.config = {'camera': self.invalid_config['camera']}
        errors = config_manager._validate_camera_config()
        self.assertGreater(len(errors), 0)
    
    def test_detection_config_validation(self):
        """Test detection configuration validation."""
        config_manager = ConfigManager()
        
        # Test valid detection config
        config_manager.config = {'detection': self.valid_config['detection']}
        errors = config_manager._validate_detection_config()
        self.assertEqual(len(errors), 0)
        
        # Test invalid detection config
        config_manager.config = {'detection': self.invalid_config['detection']}
        errors = config_manager._validate_detection_config()
        self.assertGreater(len(errors), 0)
    
    def test_get_configuration_value(self):
        """Test getting configuration values with dot notation."""
        config_manager = ConfigManager()
        config_manager.config = self.valid_config
        
        # Test existing values
        self.assertEqual(config_manager.get('camera.width'), 640)
        self.assertEqual(config_manager.get('detection.roi_strategy'), 'trapezoidal')
        self.assertEqual(config_manager.get('debug.log_level'), 'INFO')
        
        # Test non-existing values
        self.assertIsNone(config_manager.get('non.existent.key'))
        self.assertEqual(config_manager.get('non.existent.key', 'default'), 'default')
    
    def test_set_configuration_value(self):
        """Test setting configuration values with dot notation."""
        config_manager = ConfigManager()
        
        # Set existing key
        config_manager.set('camera.width', 800)
        self.assertEqual(config_manager.get('camera.width'), 800)
        
        # Set new key
        config_manager.set('new.section.key', 'value')
        self.assertEqual(config_manager.get('new.section.key'), 'value')
        
        # Set nested key
        config_manager.set('detection.new_param', 42)
        self.assertEqual(config_manager.get('detection.new_param'), 42)
    
    def test_get_section(self):
        """Test getting entire configuration sections."""
        config_manager = ConfigManager()
        config_manager.config = self.valid_config
        
        camera_section = config_manager.get_section('camera')
        self.assertEqual(camera_section, self.valid_config['camera'])
        
        # Test non-existent section
        empty_section = config_manager.get_section('non_existent')
        self.assertEqual(empty_section, {})
    
    def test_update_section(self):
        """Test updating configuration sections."""
        config_manager = ConfigManager()
        config_manager.config = self.valid_config.copy()
        
        # Update existing section
        updates = {'width': 800, 'height': 600}
        config_manager.update_section('camera', updates)
        
        self.assertEqual(config_manager.get('camera.width'), 800)
        self.assertEqual(config_manager.get('camera.height'), 600)
        self.assertEqual(config_manager.get('camera.fps'), 30)  # Should remain unchanged
        
        # Update non-existent section
        config_manager.update_section('new_section', {'key': 'value'})
        self.assertEqual(config_manager.get('new_section.key'), 'value')
    
    def test_reset_to_defaults(self):
        """Test resetting configuration to defaults."""
        config_manager = ConfigManager()
        config_manager.config = self.valid_config.copy()
        
        # Modify a value
        config_manager.set('camera.width', 800)
        self.assertEqual(config_manager.get('camera.width'), 800)
        
        # Reset specific section
        config_manager.reset_to_defaults('camera')
        self.assertEqual(config_manager.get('camera.width'), 640)  # Back to default
        
        # Reset all
        config_manager.set('detection.binary_threshold', 200)
        config_manager.reset_to_defaults()
        self.assertEqual(config_manager.get('detection.binary_threshold'), 127)  # Back to default
    
    def test_save_config(self):
        """Test saving configuration to file."""
        config_manager = ConfigManager()
        config_manager.config = self.valid_config
        
        # Save to test file
        success = config_manager.save_config(self.test_config_path)
        self.assertTrue(success)
        self.assertTrue(os.path.exists(self.test_config_path))
        
        # Verify saved content
        with open(self.test_config_path, 'r') as f:
            saved_config = json.load(f)
        
        self.assertEqual(saved_config['camera']['width'], 640)
        self.assertEqual(saved_config['detection']['roi_strategy'], 'trapezoidal')
    
    def test_load_config_invalid_json(self):
        """Test loading configuration with invalid JSON."""
        # Create file with invalid JSON
        with open(self.test_config_path, 'w') as f:
            f.write('{ invalid json }')
        
        config_manager = ConfigManager(self.test_config_path)
        
        # Should fall back to defaults
        self.assertIsNotNone(config_manager.config)
        self.assertEqual(config_manager.get('camera.width'), 640)  # Default value
    
    def test_export_import_config(self):
        """Test exporting and importing configuration."""
        config_manager = ConfigManager()
        config_manager.config = self.valid_config
        
        # Export configuration
        exported_json = config_manager.export_config()
        self.assertIsInstance(exported_json, str)
        
        # Create new config manager and import
        new_config_manager = ConfigManager()
        success = new_config_manager.import_config(exported_json)
        self.assertTrue(success)
        
        # Verify imported values
        self.assertEqual(new_config_manager.get('camera.width'), 640)
        self.assertEqual(new_config_manager.get('detection.roi_strategy'), 'trapezoidal')
    
    def test_import_invalid_json(self):
        """Test importing invalid JSON configuration."""
        config_manager = ConfigManager()
        
        success = config_manager.import_config('{ invalid json }')
        self.assertFalse(success)
    
    def test_config_info(self):
        """Test getting configuration information."""
        # Create test config file
        with open(self.test_config_path, 'w') as f:
            json.dump(self.valid_config, f)
        
        config_manager = ConfigManager(self.test_config_path)
        info = config_manager.get_config_info()
        
        self.assertIn('config_path', info)
        self.assertIn('config_exists', info)
        self.assertIn('valid', info)
        self.assertIn('sections', info)
        self.assertIn('total_parameters', info)
        
        self.assertTrue(info['config_exists'])
        self.assertTrue(info['valid'])
        self.assertGreater(info['total_parameters'], 0)
    
    def test_merge_configs(self):
        """Test configuration merging."""
        config_manager = ConfigManager()
        
        default_config = {
            'section1': {'key1': 'default1', 'key2': 'default2'},
            'section2': {'key3': 'default3'}
        }
        
        override_config = {
            'section1': {'key1': 'override1'},
            'section3': {'key4': 'new4'}
        }
        
        merged = config_manager._merge_configs(default_config, override_config)
        
        # Check merged values
        self.assertEqual(merged['section1']['key1'], 'override1')  # Overridden
        self.assertEqual(merged['section1']['key2'], 'default2')   # Preserved
        self.assertEqual(merged['section2']['key3'], 'default3')   # Preserved
        self.assertEqual(merged['section3']['key4'], 'new4')       # Added
    
    def test_parameter_counting(self):
        """Test parameter counting functionality."""
        config_manager = ConfigManager()
        
        test_config = {
            'section1': {'key1': 'value1', 'key2': 'value2'},
            'section2': {'key3': 'value3', 'subsection': {'key4': 'value4'}}
        }
        
        count = config_manager._count_parameters(test_config)
        self.assertEqual(count, 4)  # 4 leaf parameters
    
    def test_fix_invalid_config(self):
        """Test fixing invalid configuration."""
        config_manager = ConfigManager()
        config_manager.config = self.invalid_config.copy()
        
        # Fix camera errors
        config_manager._fix_invalid_config(['camera.device_id must be non-negative'])
        
        # Camera section should be reset to defaults
        self.assertEqual(config_manager.get('camera.device_id'), 0)  # Default value


class TestConfigManagerGlobalFunctions(unittest.TestCase):
    """Test global configuration manager functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Reset global config manager
        import simple_line_follower.config_manager
        simple_line_follower.config_manager._config_manager = None
    
    def test_get_config_manager(self):
        """Test global config manager getter."""
        from simple_line_follower.config_manager import get_config_manager
        
        # First call should create instance
        manager1 = get_config_manager()
        self.assertIsNotNone(manager1)
        
        # Second call should return same instance
        manager2 = get_config_manager()
        self.assertIs(manager1, manager2)
    
    def test_get_config_convenience_function(self):
        """Test convenience function for getting config values."""
        from simple_line_follower.config_manager import get_config
        
        # Should return default value
        width = get_config('camera.width')
        self.assertEqual(width, 640)
        
        # Should return provided default for non-existent key
        value = get_config('non.existent.key', 'default')
        self.assertEqual(value, 'default')
    
    def test_set_config_convenience_function(self):
        """Test convenience function for setting config values."""
        from simple_line_follower.config_manager import set_config, get_config
        
        # Set value
        set_config('camera.width', 800)
        
        # Verify value was set
        width = get_config('camera.width')
        self.assertEqual(width, 800)


if __name__ == '__main__':
    unittest.main()