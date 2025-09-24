#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate arm masks by color segmentation and taking intersection across a session
"""

import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import re
from config import *

def find_depth_files_by_session():
    """Find depth files organized by session"""
    sessions = defaultdict(list)

    for root, dirs, files in os.walk(RECORDINGS_DIR):
        if 'camera_0' in root and 'depth' in root:
            # Extract session name from path
            session_match = re.search(r'session_(\d{8}_\d{6})', root)
            if session_match:
                session_name = session_match.group(1)

                for file in files:
                    if file.startswith('depth_') and file.endswith('.png'):
                        sessions[session_name].append(os.path.join(root, file))

    # Sort files within each session
    for session in sessions:
        sessions[session] = sorted(sessions[session])

    return sessions

def detect_arm_regions_from_depth(depth_img, max_depth=None):
    if max_depth is None:
        max_depth = ARM_MAX_DEPTH
    """Detect mechanical arm regions from depth image - pixels closer than 80cm"""
    if depth_img is None:
        return None

    # Create mask for depth values closer than max_depth (default 80cm)
    # Only consider valid depth values (> 0) and closer than threshold
    arm_mask = ((depth_img > 0) & (depth_img < max_depth)).astype(np.uint8) * 255

    # Apply light morphological operations to clean up small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    arm_mask = cv2.morphologyEx(arm_mask, cv2.MORPH_CLOSE, kernel)
    arm_mask = cv2.morphologyEx(arm_mask, cv2.MORPH_OPEN, kernel)

    return arm_mask

def process_session(session_name, depth_files):
    """Process a session - use only the first depth file"""
    print(f"\nProcessing session: {session_name}")
    print(f"Total depth files: {len(depth_files)}")

    if not depth_files:
        print("No depth files found!")
        return None, None

    # Use only the first depth file
    depth_file = depth_files[0]
    print(f"Using first file: {os.path.basename(depth_file)}")

    # Load depth image
    depth_img = cv2.imread(depth_file, cv2.IMREAD_UNCHANGED)
    if depth_img is None:
        print("Failed to load depth image")
        return None, None

    # Detect arm regions from depth
    arm_mask = detect_arm_regions_from_depth(depth_img)
    if arm_mask is None:
        print("Failed to generate mask")
        return None, None

    print(f"Generated mask with {np.sum(arm_mask > 0)} pixels")
    return arm_mask, [depth_file]

def visualize_results(session_name, depth_files, intersection_mask, num_samples=5):
    """Visualize the intersection mask on sample depth images"""
    if not depth_files or intersection_mask is None:
        return

    # Sample some files for visualization
    step = max(1, len(depth_files) // num_samples)
    sample_files = depth_files[::step][:num_samples]

    fig, axes = plt.subplots(3, len(sample_files), figsize=(4*len(sample_files), 12))
    if len(sample_files) == 1:
        axes = axes.reshape(-1, 1)

    for i, depth_file in enumerate(sample_files):
        # Load depth image
        depth_img = cv2.imread(depth_file, cv2.IMREAD_UNCHANGED)
        if depth_img is None:
            continue

        # Convert depth to colormap for visualization
        depth_vis = cv2.applyColorMap((depth_img / 16).astype(np.uint8), cv2.COLORMAP_JET)

        # Generate individual mask
        individual_mask = detect_arm_regions_from_depth(depth_img)

        # Show original depth image
        axes[0, i].imshow(depth_vis)
        axes[0, i].set_title(f'Depth {i+1}')
        axes[0, i].axis('off')

        # Show individual mask
        if individual_mask is not None:
            axes[1, i].imshow(individual_mask, cmap='gray')
            axes[1, i].set_title(f'Individual Mask {i+1}')
        else:
            axes[1, i].text(0.5, 0.5, 'No Mask', ha='center', va='center')
        axes[1, i].axis('off')

        # Show intersection mask overlay
        masked_img = depth_vis.copy()
        if intersection_mask is not None:
            masked_img[intersection_mask > 0] = [0, 0, 255]  # Red overlay
        axes[2, i].imshow(masked_img)
        axes[2, i].set_title(f'Intersection Mask {i+1}')
        axes[2, i].axis('off')

    plt.suptitle(f'Session: {session_name}\nDepth-based Intersection Mask Results', fontsize=14)
    plt.tight_layout()
    plt.show()

    # Print statistics
    total_pixels = intersection_mask.size
    mask_pixels = np.sum(intersection_mask > 0)
    coverage = mask_pixels / total_pixels * 100

    print(f"\nMask Statistics for {session_name}:")
    print(f"Total pixels: {total_pixels}")
    print(f"Masked pixels: {mask_pixels}")
    print(f"Coverage: {coverage:.2f}%")

def save_mask(session_name, intersection_mask):
    """Save the intersection mask"""
    if intersection_mask is None:
        return

    os.makedirs(ARM_MASK_OUTPUT_DIR, exist_ok=True)

    # Save as PNG
    mask_file = os.path.join(ARM_MASK_OUTPUT_DIR, f"{session_name}_arm_mask.png")
    cv2.imwrite(mask_file, intersection_mask)

    print(f"Saved mask to {mask_file}")

def main():
    """Main function"""
    print("Session-based Arm Mask Generation (Depth-based)")
    print("===============================================")

    # Find depth files by session
    sessions = find_depth_files_by_session()

    if not sessions:
        print("No sessions found!")
        return

    print(f"Found {len(sessions)} sessions:")
    for session_name, files in sessions.items():
        print(f"  {session_name}: {len(files)} files")

    # Process each session and collect masks
    all_session_masks = []

    for session_name, depth_files in sessions.items():
        print(f"\n{'='*50}")

        # Process session to get mask from first depth image
        session_mask, valid_files = process_session(session_name, depth_files)

        if session_mask is not None:
            # Save individual session mask
            save_mask(session_name, session_mask)
            all_session_masks.append(session_mask)

            # Visualize results
            # visualize_results(session_name, valid_files, session_mask)
        else:
            print(f"Failed to generate mask for session {session_name}")

    # Compute voting-based union of all session masks
    if all_session_masks:
        print(f"\n{'='*50}")
        print("Computing voting-based union of all session masks...")

        # Convert masks to binary (0/1) and sum them up
        vote_sum = np.zeros_like(all_session_masks[0], dtype=np.int32)

        for mask in all_session_masks:
            # Convert to binary (0 or 1)
            binary_mask = (mask > 0).astype(np.int32)
            vote_sum += binary_mask

        # Apply voting threshold (at least 10 sessions must vote for a pixel)
        total_sessions = len(all_session_masks)
        vote_threshold = SESSION_ARM_MASK_VOTE_THRESHOLD

        print(f"Total sessions: {total_sessions}")
        print(f"Vote threshold: {vote_threshold} (need at least 10 sessions)")

        # Create union mask based on voting
        union_mask = (vote_sum >= vote_threshold).astype(np.uint8) * 255

        # Print voting statistics
        pixels_before = np.sum(vote_sum > 0)  # Any session voted
        pixels_after = np.sum(union_mask > 0)  # Passed voting threshold
        print(f"Pixels with any votes: {pixels_before}")
        print(f"Pixels passing vote threshold: {pixels_after}")
        print(f"Reduction ratio: {pixels_after/pixels_before:.3f}")

        # Apply comprehensive morphological operations to final union mask
        print("Applying morphological operations to final union mask...")

        # Step 1: Close holes
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, KERNEL_CLOSE_SIZE)
        union_mask = cv2.morphologyEx(union_mask, cv2.MORPH_CLOSE, kernel_close)

        # Step 2: Remove small noise
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, KERNEL_OPEN_SIZE)
        union_mask = cv2.morphologyEx(union_mask, cv2.MORPH_OPEN, kernel_open)

        # Step 3: Final hole filling
        kernel_close_final = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, KERNEL_CLOSE_FINAL_SIZE)
        union_mask = cv2.morphologyEx(union_mask, cv2.MORPH_CLOSE, kernel_close_final)

        # Step 4: Remove small components in final mask
        contours, _ = cv2.findContours(union_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cleaned_union_mask = np.zeros_like(union_mask)

        for contour in contours:
            if cv2.contourArea(contour) >= MIN_CONTOUR_AREA * SESSION_ARM_MASK_MIN_CONTOUR_MULTIPLIER:  # Even higher threshold for final union
                cv2.fillPoly(cleaned_union_mask, [contour], 255)

        union_mask = cleaned_union_mask

        # Dilate the final mask by 7 pixels to grow outward
        print(f"Dilating final mask by {KERNEL_DILATE_SIZE[0]} pixels...")
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, KERNEL_DILATE_SIZE)
        union_mask = cv2.dilate(union_mask, kernel_dilate, iterations=1)

        # Save final robot arm mask
        os.makedirs(ARM_MASK_OUTPUT_DIR, exist_ok=True)
        final_mask_path = os.path.join(ARM_MASK_OUTPUT_DIR, "robot_arm_mask.png")
        cv2.imwrite(final_mask_path, union_mask)

        # Print statistics
        total_pixels = union_mask.size
        mask_pixels = np.sum(union_mask > 0)
        coverage = mask_pixels / total_pixels * 100

        print(f"\nFinal Robot Arm Mask Statistics:")
        print(f"Combined {len(all_session_masks)} session masks")
        print(f"Total pixels: {total_pixels}")
        print(f"Masked pixels: {mask_pixels}")
        print(f"Coverage: {coverage:.2f}%")
        print(f"Saved final mask to {final_mask_path}")
    else:
        print("\nNo valid session masks found!")

    print(f"\nAll masks saved to {ARM_MASK_OUTPUT_DIR}")

if __name__ == "__main__":
    main()