#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mocap Visualizer with Point Cloud
- Mocap skeleton visualization
- RGB image stitching
- Full point cloud reconstruction (20K points max)
"""

import os, re, glob, csv
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
from config import *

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

    print(f"Applying morphological filtering to {len(points)} points...")

    # Step 1: Remove isolated noise points
    cleaned = remove_isolated_points(points, radius/2, min_neighbors=2)
    print(f"After noise removal: {len(cleaned)} points")

    # Step 2: Morphological opening (removes small structures)
    opened = morphological_opening_3d(cleaned, radius)
    print(f"After opening: {len(opened)} points")

    # Step 3: Morphological closing (fills gaps)
    closed = morphological_closing_3d(opened, radius*0.8)
    print(f"After closing: {len(closed)} points")

    return closed

class MocapViz:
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
        self.rgb_index = {'camera_0': [], 'camera_1': []}
        self.depth_pairs = []
        self.camera_intrinsics = [None, None]
        self.arm_mask = self._load_arm_mask()

    def _load_arm_mask(self):
        """Load robot arm mask"""
        if os.path.exists(ARM_MASK_PATH):
            mask = cv2.imread(ARM_MASK_PATH, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                print(f"Loaded arm mask from {ARM_MASK_PATH}, shape: {mask.shape}")
                return mask
            else:
                print(f"Failed to load arm mask from {ARM_MASK_PATH}")
        else:
            print(f"Arm mask not found at {ARM_MASK_PATH}")
        return None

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

    def _scan_rgb_dir(self, rgb_dir):
        """Scan RGB directory"""
        files = sorted(glob.glob(os.path.join(rgb_dir, '*.png')))
        out = []
        for fp in files:
            fn = os.path.basename(fp)
            m = re.search(r'(\d{13})', fn) or re.search(r'rgb_(\d+)_', fn)
            if m:
                ts = int(m.group(1))
                out.append({'timestamp': ts, 'file_path': fp, 'datetime': datetime.fromtimestamp(ts/1000.0)})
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
        """Load session RGB, depth and intrinsics"""
        # Load RGB
        for cam in ['camera_0', 'camera_1']:
            base = os.path.join(session_dir, cam)
            if not os.path.isdir(base): continue
            tdirs = sorted([d for d in os.listdir(base) if os.path.isdir(os.path.join(base,d)) and d[:4].isdigit()])
            if not tdirs: continue

            all_rgb_files = []
            for tdir in tdirs:
                rgb_dir = os.path.join(base, tdir, 'rgb')
                if os.path.isdir(rgb_dir):
                    rgb_files = self._scan_rgb_dir(rgb_dir)
                    all_rgb_files.extend(rgb_files)

            all_rgb_files.sort(key=lambda x: x['timestamp'])
            self.rgb_index[cam] = all_rgb_files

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
                print(f"Found {len(self.depth_pairs)} depth pairs")

        # Load intrinsics
        for i, cam_dir in enumerate(cam_dirs[:2]):
            intrinsics_file = os.path.join(cam_dir, "camera_intrinsics.txt")
            self.camera_intrinsics[i] = load_camera_intrinsics(intrinsics_file)

    def _rgb_by_timestamp(self, cam, target_timestamp):
        """Get RGB by timestamp"""
        if not self.rgb_index[cam]: return None, None

        timestamps = [entry['timestamp'] / 1000.0 for entry in self.rgb_index[cam]]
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

        fp = self.rgb_index[cam][best_idx]['file_path']
        img = cv2.imread(fp)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]; nh = int(RGB_PANEL_WIDTH / (w/h))
            img = cv2.resize(img, (RGB_PANEL_WIDTH, nh))
            return img, self.rgb_index[cam][best_idx]
        return None, None

    def _stitch_rgb_by_index(self, frame_index):
        """Stitch RGB images"""
        if not self.start_time:
            return None

        frame_time_offset = frame_index / self.frame_rate
        target_timestamp = self.start_time.timestamp() + frame_time_offset

        img0, _ = self._rgb_by_timestamp('camera_0', target_timestamp)
        img1, _ = self._rgb_by_timestamp('camera_1', target_timestamp)

        if img0 is None and img1 is None: return None
        if img0 is None: return img1
        if img1 is None: return img0

        h0, w0 = img0.shape[:2]; h1, w1 = img1.shape[:2]
        w = min(w0, w1)
        if w0 != w: img0 = cv2.resize(img0, (w, int(h0*w/w0)))
        if w1 != w: img1 = cv2.resize(img1, (w, int(h1*w/w1)))

        return np.vstack([img0, img1])

    def _stitch_depth_by_index(self, frame_index):
        """Stitch depth images for visualization"""
        if not self.start_time:
            return None

        frame_time_offset = frame_index / self.frame_rate
        target_timestamp = self.start_time.timestamp() + frame_time_offset
        pair = self._depth_pair_by_timestamp(target_timestamp)

        if pair is None:
            idx = frame_index // DEPTH_STEP
            if idx < len(self.depth_pairs):
                depth0_path, depth1_path = self.depth_pairs[idx]
            else:
                return None
        else:
            depth0_path, depth1_path = pair

        depth0 = cv2.imread(depth0_path, cv2.IMREAD_UNCHANGED)
        depth1 = cv2.imread(depth1_path, cv2.IMREAD_UNCHANGED)

        if depth0 is None and depth1 is None:
            return None
        if depth0 is None:
            depth1_vis = cv2.applyColorMap((depth1 / 16).astype(np.uint8), cv2.COLORMAP_JET)
            return cv2.resize(depth1_vis, (RGB_PANEL_WIDTH, int(RGB_PANEL_WIDTH * depth1_vis.shape[0] / depth1_vis.shape[1])))
        if depth1 is None:
            depth0_vis = cv2.applyColorMap((depth0 / 16).astype(np.uint8), cv2.COLORMAP_JET)
            return cv2.resize(depth0_vis, (RGB_PANEL_WIDTH, int(RGB_PANEL_WIDTH * depth0_vis.shape[0] / depth0_vis.shape[1])))

        # Convert depth to color for visualization
        depth0_vis = cv2.applyColorMap((depth0 / 16).astype(np.uint8), cv2.COLORMAP_JET)
        depth1_vis = cv2.applyColorMap((depth1 / 16).astype(np.uint8), cv2.COLORMAP_JET)

        # Resize to match RGB panel width
        h0, w0 = depth0_vis.shape[:2]
        h1, w1 = depth1_vis.shape[:2]
        target_h0 = int(RGB_PANEL_WIDTH * h0 / w0)
        target_h1 = int(RGB_PANEL_WIDTH * h1 / w1)

        depth0_resized = cv2.resize(depth0_vis, (RGB_PANEL_WIDTH, target_h0))
        depth1_resized = cv2.resize(depth1_vis, (RGB_PANEL_WIDTH, target_h1))

        return np.vstack([depth0_resized, depth1_resized])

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
            idx = frame_index // DEPTH_STEP
            depth0_path, depth1_path = self.depth_pairs[idx % len(self.depth_pairs)]
        else:
            frame_time_offset = frame_index / self.frame_rate
            target_timestamp = self.start_time.timestamp() + frame_time_offset
            pair = self._depth_pair_by_timestamp(target_timestamp)
            if pair is None:
                idx = frame_index // DEPTH_STEP
                depth0_path, depth1_path = self.depth_pairs[idx % len(self.depth_pairs)]
            else:
                depth0_path, depth1_path = pair

        depth0 = cv2.imread(depth0_path, cv2.IMREAD_UNCHANGED)
        depth1 = cv2.imread(depth1_path, cv2.IMREAD_UNCHANGED)
        if depth0 is None or depth1 is None: return np.empty((0,3))

        try:
            # Apply arm mask only to camera_0 to filter out robot arms
            arm_mask_inv = None
            if self.arm_mask is not None:
                arm_mask_inv = 255 - self.arm_mask  # Invert mask: 255 for valid areas, 0 for arms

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

            # Transform to world coordinates: pitch rotation + translation
            marker_002 = markers.get('RM_Rigid Body 001:Marker 002')
            marker_004 = markers.get('RM_Rigid Body 001:Marker 004')
            marker_005 = markers.get('RM_Rigid Body 001:Marker 005')
            marker_006 = markers.get('RM_Rigid Body 001:Marker 006')
            marker_007 = markers.get('RM_Rigid Body 001:Marker 007')
            marker_008 = markers.get('RM_Rigid Body 001:Marker 008')

            if all(m is not None for m in [marker_002, marker_004, marker_005, marker_006, marker_007, marker_008]) and len(combined) > 0:
                # Calculate camera pitch angle
                front_point = (marker_002 + marker_004) / 2.0
                back_point = (marker_006 + marker_007) / 2.0
                direction_vec = back_point - front_point

                # Calculate pitch angle (rotation around x-axis)
                # Pitch is the angle between y-axis and the projection of direction vector on yz-plane
                pitch_angle = np.arctan2(direction_vec[2], direction_vec[1])

                # Calculate yaw angle (rotation around z-axis)
                # Yaw is the angle from x-axis positive direction to 008->005 line projected on xy-plane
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

                # Calculate front-to-back direction
                front_point = (marker_002 + marker_004) / 2.0
                back_point = (marker_006 + marker_007) / 2.0
                direction_vec = back_point - front_point
                direction_normalized = direction_vec / np.linalg.norm(direction_vec)

                # Offset camera center in the front-to-back direction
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

            if len(combined) > POINT_CLOUD_MAX_POINTS:
                # Set fixed random seed for deterministic results
                np.random.seed(123)
                indices = np.random.choice(len(combined), POINT_CLOUD_MAX_POINTS, replace=False)
                combined = combined[indices]

            return combined
        except:
            return np.empty((0,3))

    def animate(self, start_frame=0, num_frames=None, frame_step=10):
        """Create animation"""
        assert self.data is not None
        N = len(self.data)
        if num_frames is None: num_frames = N - start_frame
        frames = list(range(start_frame, min(start_frame+num_frames, N), frame_step))

        # Calculate coordinate range with equal aspect ratio
        pts = []
        for i in frames[::20]:
            for p in self.skel_at(i).values(): pts.append(p)
            for p in self.rigid_at(i).values(): pts.append(p)
        if pts:
            P = np.vstack(pts)
            # Calculate center and range for equal aspect ratio
            center_x, center_y, center_z = P[:,0].mean(), P[:,1].mean(), P[:,2].mean()
            range_x = P[:,0].max() - P[:,0].min()
            range_y = P[:,1].max() - P[:,1].min()
            range_z = P[:,2].max() - P[:,2].min()
            max_range = max(range_x, range_y, range_z) / 2 + 100  # Add margin

            xr = [center_x - max_range, center_x + max_range]
            yr = [center_y - max_range, center_y + max_range]
            zr = [center_z - max_range, center_z + max_range]
        else:
            xr = yr = zr = [-1000, 1000]

        fig = plt.figure(figsize=(16,12))
        ax_rgb = fig.add_subplot(2,2,1); ax_rgb.axis('off')
        ax_depth = fig.add_subplot(2,2,2); ax_depth.axis('off')
        ax3d = fig.add_subplot(2,2,3, projection='3d')
        ax_pointcloud = fig.add_subplot(2,2,4, projection='3d')

        scat_skel = ax3d.scatter([],[],[], s=60, alpha=0.85)
        scat_l = ax3d.scatter([],[],[], s=50, alpha=0.85)
        scat_r = ax3d.scatter([],[],[], s=50, alpha=0.85)
        scat_c = ax3d.scatter([],[],[], s=50, alpha=0.85)
        info = ax3d.text2D(0.02, 0.98, '', transform=ax3d.transAxes, fontsize=10, family='monospace', va='top')
        ax3d.set(xlim=xr, ylim=yr, zlim=zr, xlabel='X (mm)', ylabel='Y (mm)', zlabel='Z (mm)')
        # Set equal aspect ratio for mocap 3D plot
        ax3d.set_box_aspect([1,1,1])

        stitched_rgb_img = ax_rgb.imshow(np.zeros((270, RGB_PANEL_WIDTH, 3), dtype=np.uint8))
        stitched_depth_img = ax_depth.imshow(np.zeros((270, RGB_PANEL_WIDTH, 3), dtype=np.uint8))
        pointcloud_scatter = ax_pointcloud.scatter([], [], [], s=1, alpha=0.7)

        # Add mocap skeleton visualization to point cloud plot
        mocap_skel_scatter = ax_pointcloud.scatter([], [], [], s=60, alpha=0.85, c='red')
        mocap_rb_scatter = ax_pointcloud.scatter([], [], [], s=50, alpha=0.85, c='blue')

        ax_pointcloud.set_xlabel('X (mm)')
        ax_pointcloud.set_ylabel('Y (mm)')
        ax_pointcloud.set_zlabel('Z (mm)')
        ax_pointcloud.set_xlim(-1500, 1500)
        ax_pointcloud.set_ylim(-1500, 1500)
        ax_pointcloud.set_zlim(0, 3000)
        # Set equal aspect ratio for point cloud 3D plot
        ax_pointcloud.set_box_aspect([1,1,1])

        skel_lines, marker_texts = [], []
        pointcloud_skel_lines = []

        def update(fi):
            i = frames[fi]
            for ln in skel_lines: ln.remove()
            skel_lines.clear()
            for ln in pointcloud_skel_lines: ln.remove()
            pointcloud_skel_lines.clear()
            for t in marker_texts: t.remove()
            marker_texts.clear()

            sk = self.skel_at(i); rb = self.rigid_at(i)

            if sk:
                P = np.vstack(list(sk.values()))
                scat_skel._offsets3d = (P[:,0], P[:,1], P[:,2])
                for a,b in SKELETON_EDGES:
                    if a in sk and b in sk:
                        pa, pb = sk[a], sk[b]
                        ln = ax3d.plot([pa[0],pb[0]],[pa[1],pb[1]],[pa[2],pb[2]], '-', lw=2, alpha=0.7)[0]
                        skel_lines.append(ln)
            else:
                scat_skel._offsets3d = ([],[],[])

            left_arm_pts, right_arm_pts = [], []
            left_arm_markers, right_arm_markers = {}, {}
            for name, p in rb.items():
                if not name.startswith('RM_'): continue
                m = re.search(r'(\d{3})$', name)
                tag = m.group(1) if m else None
                if tag in MARKER_LEFT_ARM:
                    left_arm_pts.append(p)
                    left_arm_markers[tag] = p
                    marker_texts.append(ax3d.text(p[0],p[1],p[2], tag, fontsize=9))
                elif tag in MARKER_RIGHT_ARM:
                    right_arm_pts.append(p)
                    right_arm_markers[tag] = p
                    marker_texts.append(ax3d.text(p[0],p[1],p[2], tag, fontsize=9))

            # Draw connecting lines for left arm (004-006)
            if '004' in left_arm_markers and '006' in left_arm_markers:
                p1, p2 = left_arm_markers['004'], left_arm_markers['006']
                ln = ax3d.plot([p1[0],p2[0]],[p1[1],p2[1]],[p1[2],p2[2]], '-', lw=3, alpha=0.8, color='orange')[0]
                skel_lines.append(ln)

            # Draw connecting lines for right arm (002-007)
            if '002' in right_arm_markers and '007' in right_arm_markers:
                p1, p2 = right_arm_markers['002'], right_arm_markers['007']
                ln = ax3d.plot([p1[0],p2[0]],[p1[1],p2[1]],[p1[2],p2[2]], '-', lw=3, alpha=0.8, color='green')[0]
                skel_lines.append(ln)

            def set_scat(scat, arr):
                if arr:
                    A = np.vstack(arr); scat._offsets3d = (A[:,0],A[:,1],A[:,2])
                else:
                    scat._offsets3d = ([],[],[])
            set_scat(scat_l, left_arm_pts); set_scat(scat_r, right_arm_pts); set_scat(scat_c, [])

            # RGB
            stitched_rgb = self._stitch_rgb_by_index(i)
            if stitched_rgb is not None:
                stitched_rgb_img.set_array(stitched_rgb)
                ax_rgb.set_xlim(0, stitched_rgb.shape[1])
                ax_rgb.set_ylim(stitched_rgb.shape[0], 0)

            # Depth
            stitched_depth = self._stitch_depth_by_index(i)
            if stitched_depth is not None:
                stitched_depth_img.set_array(stitched_depth)
                ax_depth.set_xlim(0, stitched_depth.shape[1])
                ax_depth.set_ylim(stitched_depth.shape[0], 0)

            # Point cloud
            full_points = self._reconstruct_pointcloud(i)
            if len(full_points) > 0:
                pointcloud_scatter._offsets3d = (full_points[:,0], full_points[:,1], full_points[:,2])
            else:
                pointcloud_scatter._offsets3d = ([], [], [])

            # Add mocap skeleton to point cloud visualization
            if sk:
                P = np.vstack(list(sk.values()))
                mocap_skel_scatter._offsets3d = (P[:,0], P[:,1], P[:,2])
                # Draw skeleton lines on point cloud plot
                for a,b in SKELETON_EDGES:
                    if a in sk and b in sk:
                        pa, pb = sk[a], sk[b]
                        ln = ax_pointcloud.plot([pa[0],pb[0]],[pa[1],pb[1]],[pa[2],pb[2]], '-', lw=2, alpha=0.8, color='red')[0]
                        pointcloud_skel_lines.append(ln)
            else:
                mocap_skel_scatter._offsets3d = ([],[],[])

            # Add only left/right arm markers to point cloud visualization
            arm_pts = []
            for name, p in rb.items():
                if not name.startswith('RM_'): continue
                m = re.search(r'(\d{3})$', name)
                tag = m.group(1) if m else None
                if tag in MARKER_LEFT_ARM or tag in MARKER_RIGHT_ARM:
                    arm_pts.append(p)
            if arm_pts:
                ARM = np.vstack(arm_pts)
                mocap_rb_scatter._offsets3d = (ARM[:,0], ARM[:,1], ARM[:,2])
            else:
                mocap_rb_scatter._offsets3d = ([],[],[])

            t = i / self.frame_rate
            info.set_text(f"Frame: {i:5d}\nTime: {t:7.3f}s\nJoints: {len(sk):2d}\nPoints: {len(full_points)}")
            ax_rgb.set_title(f"RGB Stitched", fontsize=12)
            ax_depth.set_title(f"Depth Stitched", fontsize=12)
            ax3d.set_title(f"Mocap (frame {i})", fontsize=12)
            ax_pointcloud.set_title(f"Point Cloud + Mocap ({len(full_points)} points)", fontsize=12)

            return [scat_skel, scat_l, scat_r, scat_c, info, stitched_rgb_img, stitched_depth_img, pointcloud_scatter, mocap_skel_scatter, mocap_rb_scatter] + skel_lines + marker_texts + pointcloud_skel_lines

        ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=33, blit=False)
        plt.tight_layout()
        return ani

def pick_csv():
    """Pick CSV file randomly"""
    import random
    files = sorted(glob.glob(os.path.join(CSV_DIR, "*.csv")))
    if not files: raise FileNotFoundError(f"No CSV in {CSV_DIR}")

    # Set fixed random seed for deterministic results
    random.seed(456)
    # Randomly select a CSV file
    selected_csv = random.choice(files)
    print(f"Randomly selected CSV: {os.path.basename(selected_csv)}")
    return selected_csv

def main():
    csv_path = pick_csv()
    viz = MocapViz(csv_path)
    viz.analyze()
    total = viz.load_csv()
    viz.load_data()

    # Calculate playback range
    if viz.start_time and viz.rgb_index['camera_0']:
        mocap_start = viz.start_time.timestamp()
        mocap_end = mocap_start + (total / viz.frame_rate)
        rgb_start = viz.rgb_index['camera_0'][0]['timestamp'] / 1000.0
        rgb_end = viz.rgb_index['camera_0'][-1]['timestamp'] / 1000.0

        overlap_start = max(mocap_start, rgb_start)
        overlap_end = min(mocap_end, rgb_end)

        start_frame = max(0, int((overlap_start - mocap_start) * viz.frame_rate))
        end_frame = min(total, int((overlap_end - mocap_start) * viz.frame_rate))
        num_frames = end_frame - start_frame

        print(f"Playing {num_frames} frames from {start_frame} to {end_frame}")
    else:
        start_frame = 0
        num_frames = min(100, total)
        print(f"Playing first {num_frames} frames")

    ani = viz.animate(start_frame=start_frame, num_frames=num_frames, frame_step=10)
    plt.show()

if __name__ == "__main__":
    main()