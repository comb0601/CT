# VXREGC Core Components

This directory contains the core components of the VXREGC (X-Ray Geometry Calibration) system.

## Modules

### ball_detection.py
Handles the detection of calibration balls in X-ray images.
- BallDetector: Main class for ball detection algorithm
- BallDetectionWorker: Threading worker for background processing
- Supporting data classes for parameters and results

### calibration.py
Implements the geometric calibration algorithms.
- GeometryCalibrator: Main calibration logic
- CalibrationParameters: Data structure for geometry parameters
- CalibrationResult: Data structure for calibration results

### data_handling.py
Manages data input/output operations.
- DataLoader: Handles loading of raw images and other input files
- DataExporter: Manages export of results and parameters
- ProjectionSpec: Specifications for projection data

### gui.py
Contains the graphical user interface components.
- MainWindow: Main application window
- Control panels and displays
- Event handling and user interaction