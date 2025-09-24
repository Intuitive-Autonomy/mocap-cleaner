# Mocap Cleaner

A tool for processing motion capture data and converting it to ITOP format with point cloud reconstruction.

## Files Overview

### 1. `config.py`
Central configuration file containing all paths, constants, and parameters used across the project. Key parameters:

- `CSV_DIR`: Directory containing OptiTrack segmented motion capture data files
- `RECORDINGS_DIR`: Directory containing recorded RGB-D images from cameras
- `OUTPUT_DIR`: Specified output path for processed ITOP format data
- `X_MIN/MAX`, `Y_MIN/MAX`, `Z_MIN/MAX`: Point cloud cropping bounds based on actual room dimensions
- `CAMERA_ANGLE_BETWEEN`: Angle between two cameras
- `CAMERA_LINK_TILT`: Camera link tilt upward (15°)
- `CAMERA_BIAS_CORRECTION`: Bias correction angle (10°, need more examination)
- `CAMERA_OFFSET_MM`: Camera position offset from mocap markers (50mm)

### 2. `mocap_visualizer.py`
Interactive visualization tool for mocap data. Displays skeleton tracking, RGB/depth camera feeds, and reconstructed point clouds in real-time animation.

### 3. `session_arm_mask.py`
Generates robot arm masks by analyzing depth images across multiple sessions. Creates masks to filter out robotic arms from point clouds.

**Run this first** - Must be executed before `extract_mocap_to_itop.py` to generate the required arm masks.

### 4. `extract_mocap_to_itop.py`
Main processing script that extracts human pose data from mocap CSV files and converts it to ITOP format. Reconstructs point clouds with arm filtering and applies coordinate transformations.

## Usage Order

1. Configure paths in `config.py`
2. Run `session_arm_mask.py` to generate arm masks
3. Run `extract_mocap_to_itop.py` to process mocap data
4. Use `mocap_visualizer.py` for data visualization and verification