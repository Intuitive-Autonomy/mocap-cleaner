#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract human point clouds from Mocap data and convert skeleton to ITOP format
"""

import os
import glob
import csv
import re
import argparse
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from config import *

def load_camera_intrinsics(file_path):
    """Load camera intrinsics"""
    intr = DEFAULT_CAMERA_INTRINSICS.copy()
    if not os.path.exists(file_path): return intr
    with open(file_path,'r') as f:
        for line in f:
            if '=' in line and not line.startswith('#'):
                k,v = line.strip().split('='); intr[k]=float(v)
    return intr

def depth_to_points(depth_img, intr, downsample=2, mask=None):
    """Convert depth to 3D points"""
    if depth_img is None: return np.empty((0,3))
    D = depth_img[::downsample, ::downsample] if downsample>1 else depth_img
    H, W = D.shape

    if mask is not None:
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
        valid_mask = (mask>128)
    else:
        valid_mask = np.ones_like(D, dtype=bool)

    u,v = np.meshgrid(np.arange(W), np.arange(H))
    fx,fy = intr['fx']/downsample, intr['fy']/downsample
    cx,cy = intr['cx']/downsample, intr['cy']/downsample

    depth = D.astype(np.float32)
    valid = (depth>0) & (depth<5000) & valid_mask

    u,v,d = u[valid], v[valid], depth[valid]
    x = (u - cx) * d / fx
    y = (v - cy) * d / fy
    z = d
    return np.column_stack([x,y,z])

def apply_rotation(points, camera_name):
    """Apply camera rotation"""
    if len(points)==0: return points
    if 'camera_1' in camera_name:
        R1 = np.array([[1,0,0],[0,-1,0],[0,0,-1]])
        pts = points @ R1.T
        ang = np.deg2rad(CAMERA_ANGLE_BETWEEN/2 + CAMERA_LINK_TILT + CAMERA_BIAS_CORRECTION); c,s = np.cos(ang), np.sin(ang)
        R2 = np.array([[1,0,0],[0,c,-s],[0,s,c]])
        return pts @ R2.T
    else:
        ang = np.deg2rad(-CAMERA_ANGLE_BETWEEN/2 + CAMERA_LINK_TILT + CAMERA_BIAS_CORRECTION); c,s = np.cos(ang), np.sin(ang)
        R = np.array([[1,0,0],[0,c,-s],[0,s,c]])
        return points @ R.T

def transform_mocap_coordinates(points):
    """Transform mocap coordinates: 1. rotate 90° around X-axis, 2. rotate 90° around Z-axis"""
    if len(points) == 0:
        return points

    # 1. Rotate 90° around X-axis
    R_x = np.array([[1, 0, 0],
                    [0, 0, -1],
                    [0, 1, 0]])

    # 2. Rotate 90° around Z-axis
    R_z = np.array([[0, -1, 0],
                    [1, 0, 0],
                    [0, 0, 1]])

    # Combined rotation: first X, then Z
    R_combined = R_z @ R_x

    # Apply transformation
    return points @ R_combined.T

def morphological_opening_3d(points, radius):
    """3D morphological opening: erosion followed by dilation"""
    if len(points) == 0:
        return points

    # Step 1: Erosion - remove points with too few neighbors
    eroded = morphological_erosion_3d(points, radius)

    # Step 2: Dilation - expand remaining points
    dilated = morphological_dilation_3d(eroded, radius)

    return dilated

def morphological_closing_3d(points, radius):
    """3D morphological closing: dilation followed by erosion"""
    if len(points) == 0:
        return points

    # Step 1: Dilation - expand points
    dilated = morphological_dilation_3d(points, radius)

    # Step 2: Erosion - remove points with too few neighbors
    eroded = morphological_erosion_3d(dilated, radius)

    return eroded

def morphological_erosion_3d(points, radius):
    """3D erosion: remove points with insufficient neighbors"""
    if len(points) == 0:
        return points

    from sklearn.neighbors import NearestNeighbors

    # For each point, count neighbors within radius
    nbrs = NearestNeighbors(radius=radius, metric='euclidean').fit(points)
    neighbor_counts = nbrs.radius_neighbors(points, return_distance=False)

    # Keep points that have enough neighbors (threshold based on local density)
    min_neighbors = max(3, len(points) // 1000)  # Adaptive threshold
    neighbor_counts = [len(neighbors) for neighbors in neighbor_counts]

    # Keep points with sufficient neighbors
    mask = np.array(neighbor_counts) >= min_neighbors
    return points[mask]

def morphological_dilation_3d(points, radius):
    """3D dilation: add nearby points to fill gaps"""
    if len(points) == 0:
        return points

    # For dilation in point clouds, we generate new points around existing ones
    # This is approximated by slightly expanding the point set
    dilated_points = []

    # Add original points
    dilated_points.append(points)

    # Add small perturbations to existing points to simulate dilation
    num_expansions = min(len(points) // 10, 500)  # Limit expansion
    if num_expansions > 0:
        # Set fixed random seed for deterministic results
        np.random.seed(42)

        # Random selection of points to expand
        indices = np.random.choice(len(points), num_expansions, replace=False)
        selected_points = points[indices]

        # Add small random offsets
        offsets = np.random.normal(0, radius/3, (num_expansions, 3))
        expanded_points = selected_points + offsets

        dilated_points.append(expanded_points)

    return np.vstack(dilated_points)

def remove_isolated_points(points, radius, min_neighbors=3):
    """Remove isolated points with too few neighbors"""
    if len(points) == 0:
        return points

    from sklearn.neighbors import NearestNeighbors

    nbrs = NearestNeighbors(radius=radius, metric='euclidean').fit(points)
    neighbor_counts = nbrs.radius_neighbors(points, return_distance=False)
    neighbor_counts = [len(neighbors) for neighbors in neighbor_counts]

    # Keep points with sufficient neighbors
    mask = np.array(neighbor_counts) >= min_neighbors
    return points[mask]

def morphological_filter_pointcloud(points, radius=None):
    if radius is None:
        radius = MORPHOLOGICAL_RADIUS
    """Apply morphological filtering to remove noise and fill gaps"""
    if len(points) == 0:
        return points

    # Step 1: Remove isolated noise points
    cleaned = remove_isolated_points(points, radius/2, min_neighbors=2)

    # Step 2: Morphological opening (removes small structures)
    opened = morphological_opening_3d(cleaned, radius)

    # Step 3: Morphological closing (fills gaps)
    closed = morphological_closing_3d(opened, radius*0.8)

    return closed

def find_depth_pairs(depth_dir0, depth_dir1, max_diff=500):
    """Find depth file pairs from two cameras"""
    files0 = sorted(glob.glob(os.path.join(depth_dir0, "depth_*.png")))
    files1 = sorted(glob.glob(os.path.join(depth_dir1, "depth_*.png")))

    def ts(f):
        m = re.search(r'depth_?(\d+)_', os.path.basename(f))
        return int(m.group(1)) if m else None

    cam0 = [(ts(f), f) for f in files0 if ts(f) is not None]
    cam1 = [(ts(f), f) for f in files1 if ts(f) is not None]
    pairs = []

    for t0, f0 in cam0:
        best = min(cam1, key=lambda x: abs(x[0]-t0), default=None)
        if best and abs(best[0]-t0) <= max_diff:
            pairs.append((f0, best[1]))
    return pairs

class MocapExtractor:
    def __init__(self, csv_path, recordings_dir=None):
        if recordings_dir is None:
            recordings_dir = RECORDINGS_DIR
        self.csv_path = csv_path
        self.recordings_dir = recordings_dir
        self.frame_rate = FRAME_RATE_DEFAULT
        self.start_time = None
        self.data = None
        self.skel_cols = {}
        self.rb_cols = {}
        self.rb_marker_cols = {}
        self.depth_pairs = []
        self.camera_intrinsics = [None, None]

    def _parse_time_from_filename(self):
        """Parse time from CSV filename"""
        fn = os.path.basename(self.csv_path).replace(".csv", "")
        parts = fn.split('-')
        try:
            year = int(parts[0]); month = int(parts[1])
            day, hour = map(int, parts[2].split('_'))
            minute = int(parts[3]); second = int(parts[4]); ms = int(parts[5])
            return datetime(year, month, day, hour, minute, second, ms*1000)
        except Exception:
            return None

    def _parse_header_meta(self):
        """Parse CSV header"""
        with open(self.csv_path, 'r', newline='') as f:
            reader = csv.reader(f)
            rows = [next(reader) for _ in range(6)]

        meta = rows[0]
        for i in range(0, len(meta)-1, 2):
            k = meta[i].strip(); v = meta[i+1].strip() if i+1 < len(meta) else ""
            if k == "Capture Frame Rate":
                try: self.frame_rate = float(v)
                except: pass
            elif k == "Capture Start Time" and self.start_time is None:
                for fmt in ['%Y-%m-%d %I:%M:%S.%f %p', '%Y-%m-%d %H:%M:%S.%f']:
                    try:
                        self.start_time = datetime.strptime(v, fmt)
                        break
                    except: pass
        return rows[2], rows[3]

    def analyze(self):
        """Analyze CSV structure"""
        self.start_time = self._parse_time_from_filename()
        type_row, name_row = self._parse_header_meta()

        skel_groups, rb_groups, rbm_groups = {}, {}, {}
        for i, (t, n) in enumerate(zip(type_row, name_row)):
            t = str(t); n = str(n)
            if 'Skeleton:' in n and t == 'Bone':
                j = n.split('Skeleton:')[1]
                skel_groups.setdefault(j, []).append(i)
            elif t == 'Rigid Body':
                rb_groups.setdefault(n, []).append(i)
            elif t == 'Rigid Body Marker':
                rbm_groups.setdefault(n, []).append(i)

        def xyz_indices(lst):
            return lst[4:7] if len(lst) >= 7 else lst[:3]

        for j, idxs in skel_groups.items():
            if j in MAIN_JOINTS and len(idxs) >= 3:
                self.skel_cols[j] = xyz_indices(idxs)

        for name, idxs in rb_groups.items():
            if len(idxs) >= 3: self.rb_cols[name] = xyz_indices(idxs)
        for name, idxs in rbm_groups.items():
            if len(idxs) >= 3: self.rb_marker_cols[name] = xyz_indices(idxs)

    def load_csv(self):
        """Load CSV data"""
        df = pd.read_csv(self.csv_path, header=3, engine="python")
        df = df.apply(pd.to_numeric, errors='coerce')
        self.data = df
        return len(self.data)

    def _row_xyz(self, row, cols):
        """Extract XYZ from row"""
        x = row.iloc[cols[0]] if cols[0] < len(row) else np.nan
        y = row.iloc[cols[1]] if cols[1] < len(row) else np.nan
        z = row.iloc[cols[2]] if cols[2] < len(row) else np.nan
        if not (pd.isna(x) or pd.isna(y) or pd.isna(z)):
            return np.array([float(x), float(y), float(z)])
        return None

    def skel_at(self, i):
        """Get skeleton at frame i"""
        if self.data is None or i >= len(self.data): return {}
        row = self.data.iloc[i]
        out = {}
        for j, idxs in self.skel_cols.items():
            p = self._row_xyz(row, idxs)
            if p is not None:
                # Apply mocap coordinate transformation
                p_transformed = transform_mocap_coordinates(p.reshape(1, -1))[0]
                out[j] = p_transformed
        return out

    def rigid_at(self, i):
        """Get rigid bodies at frame i"""
        if self.data is None or i >= len(self.data): return {}
        row = self.data.iloc[i]
        out = {}
        for name, idxs in self.rb_cols.items():
            # Skip chair-related rigid bodies
            if 'chair' in name.lower():
                continue
            p = self._row_xyz(row, idxs)
            if p is not None:
                # Apply mocap coordinate transformation
                p_transformed = transform_mocap_coordinates(p.reshape(1, -1))[0]
                out[f"RB_{name}"] = p_transformed
        for name, idxs in self.rb_marker_cols.items():
            # Skip chair-related markers
            if 'chair' in name.lower():
                continue
            p = self._row_xyz(row, idxs)
            if p is not None:
                # Apply mocap coordinate transformation
                p_transformed = transform_mocap_coordinates(p.reshape(1, -1))[0]
                out[f"RM_{name}"] = p_transformed
        return out

    def load_data(self):
        """Load all data"""
        if not (os.path.isdir(self.recordings_dir) and self.start_time):
            return

        # Find session directory
        fn = os.path.basename(self.csv_path).replace(".csv","")
        parts = fn.split('-')
        try:
            y, m = parts[0], parts[1]
            d, h = parts[2].split('_')
            minute, second = parts[3], parts[4]
            session_guess = f"session_{y}{m}{d}_{h}{minute}{second}"
        except:
            session_guess = None

        session_dir = None
        if session_guess:
            p = os.path.join(self.recordings_dir, session_guess)
            if os.path.isdir(p): session_dir = p

        if not session_dir:
            sdirs = [d for d in os.listdir(self.recordings_dir) if d.startswith('session_')]
            best = None; best_dt = float('inf')
            for d in sdirs:
                try:
                    _, ymd, hms = d.split('_')
                    dt = datetime.strptime(ymd+'_'+hms, '%Y%m%d_%H%M%S')
                    diff = abs((dt - self.start_time).total_seconds())
                    if diff < best_dt: best_dt, best = diff, os.path.join(self.recordings_dir, d)
                except: pass
            if best: session_dir = best

        if session_dir:
            self._load_session_data(session_dir)

    def _load_session_data(self, session_dir):
        """Load session depth and intrinsics"""
        # Load depth
        cam_dirs = sorted(glob.glob(os.path.join(session_dir, "camera_*")))[:2]
        if len(cam_dirs) >= 2:
            ts_dirs = sorted([d for d in os.listdir(cam_dirs[0]) if os.path.isdir(os.path.join(cam_dirs[0], d)) and d[:4].isdigit()])

            all_depth_pairs = []
            for stamp in ts_dirs:
                depth_dir0 = os.path.join(cam_dirs[0], stamp, "depth")
                depth_dir1 = os.path.join(cam_dirs[1], stamp, "depth")
                if os.path.exists(depth_dir0) and os.path.exists(depth_dir1):
                    pairs = find_depth_pairs(depth_dir0, depth_dir1)
                    all_depth_pairs.extend(pairs)

            if all_depth_pairs:
                def get_timestamp(pair):
                    m = re.search(r'depth_?(\d+)_', os.path.basename(pair[0]))
                    return int(m.group(1)) if m else 0

                all_depth_pairs.sort(key=get_timestamp)
                self.depth_pairs = all_depth_pairs

        # Load intrinsics
        for i, cam_dir in enumerate(cam_dirs[:2]):
            intrinsics_file = os.path.join(cam_dir, "camera_intrinsics.txt")
            self.camera_intrinsics[i] = load_camera_intrinsics(intrinsics_file)

    def _depth_pair_by_timestamp(self, target_timestamp):
        """Find depth pair by timestamp"""
        if not self.depth_pairs: return None

        timestamps = []
        for depth0_path, _ in self.depth_pairs:
            m = re.search(r'depth_?(\d+)_', os.path.basename(depth0_path))
            timestamps.append(int(m.group(1)) / 1000.0 if m else 0)

        left, right = 0, len(timestamps) - 1
        best_idx = 0; best_diff = float('inf')

        while left <= right:
            mid = (left + right) // 2
            diff = abs(timestamps[mid] - target_timestamp)
            if diff < best_diff:
                best_diff = diff; best_idx = mid
            if timestamps[mid] < target_timestamp:
                left = mid + 1
            else:
                right = mid - 1

        return self.depth_pairs[best_idx]

    def _reconstruct_pointcloud(self, frame_index):
        """Reconstruct point cloud in world coordinates"""
        if not self.depth_pairs or not self.camera_intrinsics[0]: return np.empty((0,3))

        # Get marker data for world coordinate transformation
        markers = self.rigid_at(frame_index)

        if not self.start_time:
            idx = frame_index // 5
            if idx >= len(self.depth_pairs): return np.empty((0,3))
            depth0_path, depth1_path = self.depth_pairs[idx]
        else:
            frame_time_offset = frame_index / self.frame_rate
            target_timestamp = self.start_time.timestamp() + frame_time_offset
            pair = self._depth_pair_by_timestamp(target_timestamp)
            if pair is None:
                idx = frame_index // 5
                if idx >= len(self.depth_pairs): return np.empty((0,3))
                depth0_path, depth1_path = self.depth_pairs[idx]
            else:
                depth0_path, depth1_path = pair

        depth0 = cv2.imread(depth0_path, cv2.IMREAD_UNCHANGED)
        depth1 = cv2.imread(depth1_path, cv2.IMREAD_UNCHANGED)
        if depth0 is None or depth1 is None: return np.empty((0,3))

        try:
            # Load arm mask if available
            arm_mask_inv = None
            if os.path.exists(ARM_MASK_PATH):
                arm_mask = cv2.imread(ARM_MASK_PATH, cv2.IMREAD_GRAYSCALE)
                if arm_mask is not None:
                    arm_mask_inv = 255 - arm_mask  # Invert mask: 255 for valid areas, 0 for arms

            pts0 = depth_to_points(depth0, self.camera_intrinsics[0], downsample=POINT_CLOUD_DOWNSAMPLE, mask=arm_mask_inv)
            pts1 = depth_to_points(depth1, self.camera_intrinsics[1], downsample=POINT_CLOUD_DOWNSAMPLE)

            pts0 = apply_rotation(pts0, "camera_0")
            pts1 = apply_rotation(pts1, "camera_1")

            if len(pts0) > 0 and len(pts1) > 0:
                combined = np.vstack([pts0, pts1])
            elif len(pts0) > 0:
                combined = pts0
            elif len(pts1) > 0:
                combined = pts1
            else:
                combined = np.empty((0,3))

            # Transform to world coordinates: pitch + yaw rotation + translation
            if len(combined) > 0:
                marker_002 = markers.get('RM_Rigid Body 001:Marker 002')
                marker_004 = markers.get('RM_Rigid Body 001:Marker 004')
                marker_005 = markers.get('RM_Rigid Body 001:Marker 005')
                marker_006 = markers.get('RM_Rigid Body 001:Marker 006')
                marker_007 = markers.get('RM_Rigid Body 001:Marker 007')
                marker_008 = markers.get('RM_Rigid Body 001:Marker 008')

                if all(m is not None for m in [marker_002, marker_004, marker_005, marker_006, marker_007, marker_008]):
                    # Calculate camera pitch angle
                    front_point = (marker_002 + marker_004) / 2.0
                    back_point = (marker_006 + marker_007) / 2.0
                    direction_vec = back_point - front_point

                    # Calculate pitch angle (rotation around x-axis)
                    pitch_angle = np.arctan2(direction_vec[2], direction_vec[1])

                    # Calculate yaw angle (rotation around z-axis)
                    yaw_vec = marker_005 - marker_008  # Direction from 008 to 005
                    yaw_angle = np.arctan2(yaw_vec[1], yaw_vec[0])

                    # Create rotation matrix for pitch (rotation around x-axis)
                    cos_pitch = np.cos(pitch_angle)
                    sin_pitch = np.sin(pitch_angle)
                    R_pitch = np.array([[1, 0, 0],
                                      [0, cos_pitch, -sin_pitch],
                                      [0, sin_pitch, cos_pitch]])

                    # Create rotation matrix for yaw (rotation around z-axis)
                    cos_yaw = np.cos(yaw_angle)
                    sin_yaw = np.sin(yaw_angle)
                    R_yaw = np.array([[cos_yaw, -sin_yaw, 0],
                                    [sin_yaw, cos_yaw, 0],
                                    [0, 0, 1]])

                    # Apply combined rotation: first pitch, then yaw
                    R_combined = R_yaw @ R_pitch
                    combined = combined @ R_combined.T

                    # Add camera center translation with offset along front-to-back direction
                    camera_center = (marker_005 + marker_008) / 2.0
                    direction_normalized = direction_vec / np.linalg.norm(direction_vec)
                    camera_center_offset = camera_center + CAMERA_OFFSET_MM * direction_normalized
                    combined = combined + camera_center_offset

            # Filter point cloud by coordinates
            if len(combined) > 0:
                # Remove points outside the specified bounds
                mask = (combined[:, 2] >= Z_MIN) & (combined[:, 2] <= Z_MAX) & \
                       (combined[:, 1] >= Y_MIN) & (combined[:, 1] <= Y_MAX) & \
                       (combined[:, 0] >= X_MIN) & (combined[:, 0] <= X_MAX)
                combined = combined[mask]

                # Apply morphological filtering to clean up noise and fill gaps
                if MORPHOLOGICAL_FILTER and len(combined) > 100:  # Only if enough points
                    combined = morphological_filter_pointcloud(combined)

            return combined
        except:
            return np.empty((0,3))

    def convert_skeleton_to_itop(self, skeleton_data):
        """Convert Mocap skeleton to ITOP format"""
        itop_joints = np.zeros((15, 3))
        valid_joints = np.zeros(15, dtype=bool)

        for i, itop_joint in enumerate(ITOP_JOINTS):
            # Find corresponding mocap joint
            mocap_joint = None
            for mocap_name, itop_name in MOCAP_TO_ITOP.items():
                if itop_name == itop_joint:
                    mocap_joint = mocap_name
                    break

            if mocap_joint and mocap_joint in skeleton_data:
                itop_joints[i] = skeleton_data[mocap_joint]
                valid_joints[i] = True

        return itop_joints, valid_joints

def process_csv_file(csv_path, output_dir, label_only=False):
    """Process a single CSV file"""
    csv_name = os.path.splitext(os.path.basename(csv_path))[0]
    print(f"Processing {csv_name}")

    extractor = MocapExtractor(csv_path)
    extractor.analyze()
    total_frames = extractor.load_csv()

    if not label_only:
        extractor.load_data()
        if not extractor.depth_pairs:
            print(f"No depth pairs found for {csv_path}")
            return

    # Create output subdirectory
    session_output_dir = os.path.join(output_dir, csv_name)
    os.makedirs(session_output_dir, exist_ok=True)

    if not label_only:
        pointcloud_dir = os.path.join(session_output_dir, "pointclouds")
        os.makedirs(pointcloud_dir, exist_ok=True)

    # Prepare arrays for labels
    all_real_world_coords = []
    all_valid_flags = []
    all_ids = []
    all_arm_endpoints = []  # Store left/right arm endpoints (004, 006, 002, 007)
    all_left_arm_coords = []  # Store left arm coordinates (004, 006)
    all_right_arm_coords = []  # Store right arm coordinates (002, 007)

    # Process frames (step by 10 for performance)
    frame_step = 10
    processed_count = 0
    max_frames = total_frames if label_only else min(total_frames, len(extractor.depth_pairs) * 5)

    print(f"Processing {max_frames // frame_step} frames...")

    for frame_idx in range(0, max_frames, frame_step):
        # Show progress
        progress = (frame_idx // frame_step + 1) * 100 // (max_frames // frame_step)
        if frame_idx % (frame_step * 50) == 0:  # Print every 50 processed frames
            print(f"Progress: {progress}% ({frame_idx // frame_step}/{max_frames // frame_step})")

        # Extract skeleton
        skeleton = extractor.skel_at(frame_idx)

        # Extract rigid body markers for arm endpoints
        rigid_bodies = extractor.rigid_at(frame_idx)

        # Extract point cloud only if not in label-only mode
        point_cloud = np.empty((0,3))
        if not label_only:
            point_cloud = extractor._reconstruct_pointcloud(frame_idx)

        # Process if we have skeleton data (and point cloud if not label-only)
        has_required_data = len(skeleton) > 0 and (label_only or len(point_cloud) > 0)
        if has_required_data:
            # Convert skeleton to ITOP format
            itop_joints, valid_joints = extractor.convert_skeleton_to_itop(skeleton)

            # Extract arm endpoints (004, 006, 002, 007)
            arm_endpoints = np.zeros((4, 3))  # [004, 006, 002, 007]
            arm_valid = np.zeros(4, dtype=bool)

            endpoint_markers = ['004', '006', '002', '007']
            for i, marker_id in enumerate(endpoint_markers):
                marker_key = f'RM_Rigid Body 001:Marker {marker_id}'
                if marker_key in rigid_bodies:
                    arm_endpoints[i] = rigid_bodies[marker_key]
                    arm_valid[i] = True

            # Extract left arm coordinates (004, 006)
            left_arm_coords = np.zeros((2, 3))  # [004, 006]
            left_arm_valid = np.zeros(2, dtype=bool)
            for i, marker_id in enumerate(['004', '006']):
                marker_key = f'RM_Rigid Body 001:Marker {marker_id}'
                if marker_key in rigid_bodies:
                    left_arm_coords[i] = rigid_bodies[marker_key]
                    left_arm_valid[i] = True

            # Extract right arm coordinates (002, 007)
            right_arm_coords = np.zeros((2, 3))  # [002, 007]
            right_arm_valid = np.zeros(2, dtype=bool)
            for i, marker_id in enumerate(['002', '007']):
                marker_key = f'RM_Rigid Body 001:Marker {marker_id}'
                if marker_key in rigid_bodies:
                    right_arm_coords[i] = rigid_bodies[marker_key]
                    right_arm_valid[i] = True

            # Save point cloud only if not in label-only mode
            if not label_only:
                pc_filename = f"{processed_count:06d}.npz"
                np.savez_compressed(os.path.join(pointcloud_dir, pc_filename), point_cloud)

            # Store labels
            all_real_world_coords.append(itop_joints)
            all_valid_flags.append(valid_joints.all())  # True if all joints are valid
            all_ids.append(processed_count)
            all_arm_endpoints.append(arm_endpoints)
            all_left_arm_coords.append(left_arm_coords)
            all_right_arm_coords.append(right_arm_coords)

            processed_count += 1

    # Save data
    if processed_count > 0:
        # Save main labels in HDF5 format
        labels_file = os.path.join(session_output_dir, "labels.h5")
        with h5py.File(labels_file, 'w') as f:
            f.create_dataset('id', data=np.array(all_ids))
            f.create_dataset('real_world_coordinates', data=np.array(all_real_world_coords))
            f.create_dataset('is_valid', data=np.array(all_valid_flags))
            f.create_dataset('visible_joints', data=np.array([valid_joints for _ in range(processed_count)]))
            # Create dummy image coordinates and segmentation for ITOP compatibility
            f.create_dataset('image_coordinates', data=np.zeros((processed_count, 15, 2)))
            f.create_dataset('segmentation', data=np.zeros((processed_count, 240, 320)))
            # Keep arm endpoints for backward compatibility
            f.create_dataset('arm_endpoints', data=np.array(all_arm_endpoints))  # Shape: (N, 4, 3)

        # Save left/right arm coordinates in separate file
        arm_coords_file = os.path.join(session_output_dir, "arm_coordinates.h5")
        with h5py.File(arm_coords_file, 'w') as f:
            f.create_dataset('id', data=np.array(all_ids))
            f.create_dataset('left_arm_coords', data=np.array(all_left_arm_coords))  # Shape: (N, 2, 3) - [004, 006]
            f.create_dataset('right_arm_coords', data=np.array(all_right_arm_coords))  # Shape: (N, 2, 3) - [002, 007]
            # Add metadata
            f.attrs['left_arm_markers'] = ['004', '006']
            f.attrs['right_arm_markers'] = ['002', '007']
            f.attrs['description'] = 'Left and right arm coordinates extracted from Mocap rigid body markers'

        print(f"Saved {processed_count} frames to {session_output_dir}")
        mode_str = "(labels only)" if label_only else "(full processing)"
        print(f"Mode: {mode_str}")
        if not label_only:
            print(f"  - Point clouds: {processed_count} files")
        print(f"  - Main labels: labels.h5")
        print(f"  - Arm coordinates: arm_coordinates.h5")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Extract Mocap data to ITOP format')
    parser.add_argument('--label-only', action='store_true',
                      help='Process only labels and arm coordinates without point clouds')
    parser.add_argument('--csv-dir', default=CSV_DIR,
                      help=f'Directory containing CSV files (default: {CSV_DIR})')
    parser.add_argument('--output-dir', default=OUTPUT_DIR,
                      help=f'Output directory (default: {OUTPUT_DIR})')

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Find all CSV files
    csv_files = sorted(glob.glob(os.path.join(args.csv_dir, "*.csv")))

    if not csv_files:
        print(f"No CSV files found in {args.csv_dir}")
        return

    mode_str = "labels only" if args.label_only else "full processing"
    print(f"Found {len(csv_files)} CSV files - Mode: {mode_str}")

    for i, csv_file in enumerate(csv_files, 1):
        try:
            print(f"\n[{i}/{len(csv_files)}] Processing file...")
            process_csv_file(csv_file, args.output_dir, label_only=args.label_only)
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")

    print(f"\nProcessing complete! All {len(csv_files)} files processed.")

if __name__ == "__main__":
    main()