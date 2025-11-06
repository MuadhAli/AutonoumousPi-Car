# Requirements Document

## Introduction

This document specifies the requirements for a simple line detection system that uses a Raspberry Pi 4 and camera to detect a single line and calculate the steering angle needed to follow it. The system focuses only on computer vision and angle calculation, without any motor control or movement functionality.

## Glossary

- **Line_Detection_System**: The computer vision system that processes camera frames and calculates steering angles
- **Target_Line**: A single line on the ground that the system should detect
- **Camera_Feed**: Real-time video stream from the USB camera
- **Steering_Angle**: The calculated angle (in degrees) indicating direction to turn (left/right)
- **Line_Detection_Algorithm**: Computer vision algorithm that identifies the target line in camera frames

## Requirements

### Requirement 1

**User Story:** As a developer, I want a simple line detection system that can identify a single line in camera frames and calculate the steering angle needed to follow it, so that I can use this information for robot control.

#### Acceptance Criteria

1. WHEN the Camera_Feed is active, THE Line_Detection_System SHALL capture video frames from USB camera
2. WHEN a Target_Line is visible in the camera frame, THE Line_Detection_Algorithm SHALL identify the line position
3. WHEN the Target_Line is detected, THE Line_Detection_System SHALL calculate a steering angle in degrees
4. WHEN no Target_Line is detected, THE Line_Detection_System SHALL return a "no line detected" status
5. THE Line_Detection_System SHALL operate using only Raspberry Pi 4 CPU without requiring external accelerators

### Requirement 2

**User Story:** As a user, I want the system to detect black lines on light backgrounds, so that I can use simple black tape to create tracks.

#### Acceptance Criteria

1. THE Line_Detection_Algorithm SHALL detect black lines on white/light backgrounds
2. WHEN line width varies between 1-5 cm, THE Line_Detection_Algorithm SHALL maintain detection capability
3. THE Line_Detection_System SHALL process each frame and output steering angle within 100 milliseconds
4. THE steering angle SHALL range from -90 to +90 degrees (negative = turn left, positive = turn right, 0 = go straight)

### Requirement 3

**User Story:** As a developer, I want simple and clean code that only handles line detection and angle calculation, so that I can easily integrate it with my own control system.

#### Acceptance Criteria

1. THE Line_Detection_System SHALL use only standard Python libraries and OpenCV
2. THE system SHALL provide a simple function that takes a camera frame and returns a steering angle
3. THE Line_Detection_System SHALL include visual debugging output showing detected line and calculated angle
4. THE system SHALL be contained in a single Python module for easy integration