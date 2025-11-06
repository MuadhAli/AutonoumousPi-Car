#!/usr/bin/env python3
"""
Example of integrating the line follower with robot control.
"""

import time
from simple_line_follower import LineDetector, CameraInterface, ConfigManager

class SimpleRobot:
    """Example robot class showing how to use line detection for control."""
    
    def __init__(self):
        # Initialize line detection components
        self.config_manager = ConfigManager('config.json')
        self.camera = CameraInterface(device_id=0, width=640, height=480)
        self.detector = LineDetector(self.config_manager)
        
        # Robot state
        self.running = False
        
    def start_line_following(self):
        """Start the line following behavior."""
        print("Starting line following...")
        
        # Open camera
        if not self.camera.open_camera():
            print("Error: Could not open camera!")
            return False
        
        self.running = True
        
        try:
            while self.running:
                # Capture frame from camera
                frame = self.camera.capture_frame()
                if frame is None:
                    continue
                
                # Detect line and get steering angle
                result = self.detector.detect_line_angle(frame)
                
                if result['line_detected']:
                    # Line found - calculate motor speeds
                    angle = result['angle']
                    confidence = result['confidence']
                    
                    print(f"Line detected: angle={angle:.1f}°, confidence={confidence:.2f}")
                    
                    # Convert angle to motor commands
                    left_speed, right_speed = self.angle_to_motor_speeds(angle)
                    
                    # Send commands to motors
                    self.set_motor_speeds(left_speed, right_speed)
                    
                else:
                    # No line detected - stop or search
                    print("No line detected - stopping")
                    self.set_motor_speeds(0, 0)
                
                # Small delay to prevent overwhelming the system
                time.sleep(0.1)  # 10 FPS
                
        except KeyboardInterrupt:
            print("Line following stopped by user")
            
        finally:
            self.stop()
    
    def angle_to_motor_speeds(self, angle):
        """
        Convert steering angle to motor speeds.
        
        Args:
            angle: Steering angle in degrees (-90 to +90)
                  Negative = turn left, Positive = turn right
        
        Returns:
            tuple: (left_speed, right_speed) from -100 to +100
        """
        base_speed = 50  # Base forward speed
        max_turn = 30    # Maximum turn adjustment
        
        # Calculate turn adjustment based on angle
        turn_adjustment = (angle / 90.0) * max_turn
        
        # Calculate individual motor speeds
        left_speed = base_speed - turn_adjustment
        right_speed = base_speed + turn_adjustment
        
        # Clamp speeds to valid range
        left_speed = max(-100, min(100, left_speed))
        right_speed = max(-100, min(100, right_speed))
        
        return left_speed, right_speed
    
    def set_motor_speeds(self, left_speed, right_speed):
        """
        Set motor speeds. Replace this with your actual motor control code.
        
        Args:
            left_speed: Left motor speed (-100 to +100)
            right_speed: Right motor speed (-100 to +100)
        """
        # This is where you'd send commands to your actual motors
        # For example, using GPIO pins, serial communication, etc.
        
        print(f"Motors: Left={left_speed:+3.0f}, Right={right_speed:+3.0f}")
        
        # Example for different motor control libraries:
        
        # For GPIO-based motor control:
        # self.left_motor.set_speed(left_speed)
        # self.right_motor.set_speed(right_speed)
        
        # For serial communication:
        # self.serial.write(f"M{left_speed},{right_speed}\n".encode())
        
        # For I2C motor controller:
        # self.motor_controller.set_speeds(left_speed, right_speed)
    
    def stop(self):
        """Stop the robot and cleanup resources."""
        print("Stopping robot...")
        self.running = False
        
        # Stop motors
        self.set_motor_speeds(0, 0)
        
        # Close camera
        if self.camera:
            self.camera.close_camera()
        
        print("Robot stopped")

def main():
    """Main function to run the robot."""
    robot = SimpleRobot()
    
    try:
        robot.start_line_following()
    except Exception as e:
        print(f"Error: {e}")
    finally:
        robot.stop()

if __name__ == "__main__":
    main()