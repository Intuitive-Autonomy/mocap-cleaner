#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration file for Mocap Cleaner project
Contains all hardcoded paths and constants
"""

import os

# Base directories
CSV_DIR = "/home/oliver/Documents/data/Mocap/csv"
RECORDINGS_DIR = "/home/oliver/Documents/data/Mocap/recordings"
OUTPUT_DIR = "/home/oliver/Documents/data/Mocap/itop_format_test"

# RGB and depth processing
RGB_PANEL_WIDTH = 240
RGB_STEP = 5
DEPTH_STEP = 5
POINT_CLOUD_DOWNSAMPLE = 2

# Arm mask configuration
ARM_MASK_PATH = "arm_masks/robot_arm_mask.png"
ARM_MASK_OUTPUT_DIR = "arm_masks"
ARM_MAX_DEPTH = 800  # Maximum depth for arm detection (mm) - 80cm

# Morphological filtering
MORPHOLOGICAL_FILTER = True
MORPHOLOGICAL_RADIUS = 40.0  # Radius for morphological operations (mm)

# Processing parameters
MIN_CONTOUR_AREA = 500  # Minimum contour area to keep

# CSV processing
PREFERRED_CSV = "2025-09-17_10-46-11-697.csv"

# Frame rates and timing
FRAME_RATE_DEFAULT = 120.0

# Camera intrinsics defaults
DEFAULT_CAMERA_INTRINSICS = {
    'fx': 525.0,
    'fy': 525.0,
    'cx': 320.0,
    'cy': 240.0
}

# Marker definitions
MARKER_LEFT_ARM = {'004', '006'}
MARKER_RIGHT_ARM = {'002', '007'}
MARKER_CAM = {'008', '005'}

# Skeleton joint definitions
MAIN_JOINTS = {
    'Ab','Chest','Head','LFArm','LFoot','LHand','LShin','LShoulder','LThigh','LToe',
    'LUArm','Neck','RFArm','RFoot','RHand','RShin','RShoulder','RThigh','RToe','RUArm','Skeleton'
}

SKELETON_EDGES = [
    ('Skeleton', 'Ab'), ('Ab', 'Chest'), ('Chest', 'Neck'), ('Neck', 'Head'),
    ('Chest', 'LShoulder'), ('LShoulder', 'LUArm'), ('LUArm', 'LFArm'), ('LFArm', 'LHand'),
    ('Chest', 'RShoulder'), ('RShoulder', 'RUArm'), ('RUArm', 'RFArm'), ('RFArm', 'RHand'),
    ('Ab', 'LThigh'), ('LThigh', 'LShin'), ('LShin', 'LFoot'), ('LFoot', 'LToe'),
    ('Ab', 'RThigh'), ('RThigh', 'RShin'), ('RShin', 'RFoot'), ('RFoot', 'RToe'),
]

# ITOP format joint mapping
ITOP_JOINTS = [
    'head', 'neck', 'r_shoulder', 'l_shoulder', 'r_elbow', 'l_elbow',
    'r_hand', 'l_hand', 'torso', 'r_hip', 'l_hip', 'r_knee', 'l_knee',
    'r_foot', 'l_foot'
]

# Mapping from Mocap skeleton to ITOP format
MOCAP_TO_ITOP = {
    'Head': 'head',
    'Neck': 'neck',
    'RUArm': 'l_shoulder',  # Note: Mocap right = ITOP left
    'LUArm': 'r_shoulder',  # Note: Mocap left = ITOP right
    'RFArm': 'l_elbow',
    'LFArm': 'r_elbow',
    'RHand': 'l_hand',
    'LHand': 'r_hand',
    'Chest': 'torso',
    'RThigh': 'l_hip',
    'LThigh': 'r_hip',
    'RShin': 'l_knee',
    'LShin': 'r_knee',
    'RFoot': 'l_foot',
    'LFoot': 'r_foot'
}

# Coordinate filtering bounds
Z_MIN = 250
Z_MAX = 2000
Y_MIN = -1500
Y_MAX = 1200
X_MIN = -1000
X_MAX = 1000

# Point cloud limits
POINT_CLOUD_MAX_POINTS = 20000

# Camera positioning
CAMERA_OFFSET_MM = 50.0  # Camera is 50mm in front of camera mocap markers

# Camera angle configuration
CAMERA_ANGLE_BETWEEN = 115.0  # Angle between two cameras (degrees)
CAMERA_LINK_TILT = 15.0       # Camera link tilt upward (degrees)
CAMERA_BIAS_CORRECTION = 10.0 # Bias correction angle (degrees)

# Session arm mask processing
SESSION_ARM_MASK_VOTE_THRESHOLD = 10
SESSION_ARM_MASK_MIN_CONTOUR_MULTIPLIER = 3  # Multiplier for MIN_CONTOUR_AREA in final union

# Morphological operations parameters
KERNEL_CLOSE_SIZE = (20, 20)
KERNEL_OPEN_SIZE = (8, 8)
KERNEL_CLOSE_FINAL_SIZE = (15, 15)
KERNEL_DILATE_SIZE = (7, 7)