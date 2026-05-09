from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..models import HandDetectionResult


def _plot_hand_fingers(ax, hand_positions, hand_name: str):
    """
    Helper function to plot fingertip trajectories for a single hand on a given axis.

    Args:
        ax: Matplotlib axis to plot on
        hand_positions: List of HandPosition objects (or None)
        hand_name: Name of the hand for the title ("Right" or "Left")
    """
    # Collect fingertip positions for each finger across all frames
    fingers = {
        "thumb": {"color": "red", "label": "Thumb (T)"},
        "index": {"color": "blue", "label": "Index (I)"},
        "middle": {"color": "green", "label": "Middle (M)"},
        "ring": {"color": "orange", "label": "Ring (R)"},
        "pinky": {"color": "purple", "label": "Pinky (P)"},
    }

    # Collect data for each fingertip (landmark index 0 = tip)
    for finger_name, finger_info in fingers.items():
        distal_coords = []
        lateral_coords = []

        # Collect coordinates across all frames
        for hand_pos in hand_positions:
            if hand_pos is None:
                distal_coords.append(np.nan)
                lateral_coords.append(np.nan)
            else:
                finger_landmarks = getattr(hand_pos, finger_name)
                if (
                    finger_landmarks is not None
                    and len(finger_landmarks) > 0
                    and finger_landmarks[0] is not None
                ):
                    distal, lateral = finger_landmarks[0]  # Only fingertip (index 0)
                    distal_coords.append(distal)
                    lateral_coords.append(lateral)
                else:
                    distal_coords.append(np.nan)
                    lateral_coords.append(np.nan)

        # Convert to numpy arrays
        distal = np.array(distal_coords)
        lateral = np.array(lateral_coords)

        # Skip if no valid data
        if np.all(np.isnan(distal)):
            continue

        # Plot the trajectory
        ax.plot(
            lateral,
            distal,
            color=finger_info["color"],
            linewidth=1.5,
            label=finger_info["label"],
            alpha=0.7,
        )

        # Plot scatter points for each frame
        ax.scatter(
            lateral, distal, color=finger_info["color"], s=10, marker="o", alpha=0.5
        )

    # Set labels and title
    ax.set_xlabel("Lateral Coordinate (Index → Pinky)")
    ax.set_ylabel("Distal Coordinate (Wrist → Fingers)")
    ax.set_title(f"{hand_name} Hand Finger Trajectories")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    # Equal aspect ratio for proper visualization
    ax.set_aspect("equal", adjustable="box")

    # Add origin lines
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)
    ax.axvline(x=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)


def plot_trajectories(
    detections: list[HandDetectionResult | None],
    output_path: Path,
) -> Path:
    """
    Plot fingertip trajectories in distal/lateral 2D space for both hands.

    Creates two vertically stacked subplots showing how each fingertip moves
    in the coordinate system defined by each hand's distal and lateral vectors.
    Each finger is plotted with a different color.

    Args:
        detections: List of detection results from process_video
        output_path: Path to save the plot image

    Returns:
        Path to saved plot
    """
    # Extract left and right hand positions
    right_hand_positions = []
    left_hand_positions = []

    for detection in detections:
        if detection is None:
            right_hand_positions.append(None)
            left_hand_positions.append(None)
        else:
            right_hand_positions.append(detection.right_hand)
            left_hand_positions.append(detection.left_hand)

    # Create figure with 2 subplots stacked vertically
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 16))
    fig.subplots_adjust(hspace=0.25)

    # Plot right hand on top subplot
    _plot_hand_fingers(ax1, right_hand_positions, "Right")

    # Plot left hand on bottom subplot
    _plot_hand_fingers(ax2, left_hand_positions, "Left")

    # Overall title
    fig.suptitle("Finger Trajectories in Distal/Lateral Space", fontsize=14, y=0.995)

    # Save plot
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def plot_finger_evolution(
    detections: list[HandDetectionResult | None],
    fps: float,
    output_path: Path,
) -> Path:
    """
    Plot fingertip position evolution over time in distal/lateral coordinates.

    Creates 4 vertically stacked subplots:
    - Right hand distal coordinates
    - Right hand lateral coordinates
    - Left hand distal coordinates
    - Left hand lateral coordinates

    Args:
        detections: List of detection results from process_video
        fps: Frames per second of the video
        output_path: Path to save the plot image

    Returns:
        Path to saved plot
    """
    # Extract left and right hand positions
    right_hand_positions = []
    left_hand_positions = []

    for detection in detections:
        if detection is None:
            right_hand_positions.append(None)
            left_hand_positions.append(None)
        else:
            right_hand_positions.append(detection.right_hand)
            left_hand_positions.append(detection.left_hand)

    # Create time axis
    num_frames = len(detections)
    time = np.arange(num_frames) / fps

    # Finger colors and labels
    fingers = {
        "thumb": {"color": "red", "label": "Thumb (T)"},
        "index": {"color": "blue", "label": "Index (I)"},
        "middle": {"color": "green", "label": "Middle (M)"},
        "ring": {"color": "orange", "label": "Ring (R)"},
        "pinky": {"color": "purple", "label": "Pinky (P)"},
    }

    # Create figure with 4 subplots stacked vertically
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12), sharex=True)
    fig.subplots_adjust(hspace=0.25, wspace=0.15)

    # Helper function to extract fingertip coordinates
    def extract_fingertips(hand_positions, coord_idx):
        """
        Extract fingertip coordinates over time.
        coord_idx: 0 for distal, 1 for lateral
        Returns dict of {finger_name: array of coordinates}
        """
        result = {}
        for finger_name in fingers.keys():
            coords = []
            for hand_pos in hand_positions:
                if hand_pos is None:
                    coords.append(np.nan)
                else:
                    finger_landmarks = getattr(hand_pos, finger_name)
                    if (
                        finger_landmarks is not None
                        and len(finger_landmarks) > 0
                        and finger_landmarks[0] is not None
                    ):
                        coords.append(finger_landmarks[0][coord_idx])
                    else:
                        coords.append(np.nan)
            result[finger_name] = np.array(coords)
        return result

    # Right hand distal
    right_distal = extract_fingertips(right_hand_positions, 0)
    for finger_name, coords in right_distal.items():
        if not np.all(np.isnan(coords)):
            ax1.plot(
                time,
                coords,
                color=fingers[finger_name]["color"],
                label=fingers[finger_name]["label"],
                linewidth=1.5,
                alpha=0.8,
            )
    ax1.set_ylabel("Distal Coordinate")
    ax1.set_title("Right Hand - Distal")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")
    ax1.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)

    # Right hand lateral
    right_lateral = extract_fingertips(right_hand_positions, 1)
    for finger_name, coords in right_lateral.items():
        if not np.all(np.isnan(coords)):
            ax2.plot(
                time,
                coords,
                color=fingers[finger_name]["color"],
                label=fingers[finger_name]["label"],
                linewidth=1.5,
                alpha=0.8,
            )
    ax2.set_ylabel("Lateral Coordinate")
    ax2.set_title("Right Hand - Lateral")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")
    ax2.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)

    # Left hand distal
    left_distal = extract_fingertips(left_hand_positions, 0)
    for finger_name, coords in left_distal.items():
        if not np.all(np.isnan(coords)):
            ax3.plot(
                time,
                coords,
                color=fingers[finger_name]["color"],
                label=fingers[finger_name]["label"],
                linewidth=1.5,
                alpha=0.8,
            )
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Distal Coordinate")
    ax3.set_title("Left Hand - Distal")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="best")
    ax3.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)

    # Left hand lateral
    left_lateral = extract_fingertips(left_hand_positions, 1)
    for finger_name, coords in left_lateral.items():
        if not np.all(np.isnan(coords)):
            ax4.plot(
                time,
                coords,
                color=fingers[finger_name]["color"],
                label=fingers[finger_name]["label"],
                linewidth=1.5,
                alpha=0.8,
            )
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Lateral Coordinate")
    ax4.set_title("Left Hand - Lateral")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="best")
    ax4.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)

    # Overall title
    fig.suptitle("Fingertip Position Evolution Over Time", fontsize=14, y=0.995)

    # Save plot
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def plot_finger_movement(df: pd.DataFrame, output_path: Path) -> Path:
    """
    Plot average finger movement speed over time for both hands.

    Creates a plot with two lines showing r_fm and l_fm over time (frames).

    Args:
        df: DataFrame with analysis results (from analyze)
        output_path: Path to save the plot image

    Returns:
        Path to saved plot
    """
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 6))

    # Plot right hand finger movement
    if 'r_fm' in df.columns and df['r_fm'].notna().sum() > 0:
        ax.plot(
            df['time'],
            df['r_fm'],
            color='red',
            label='Right Hand',
            linewidth=2,
            alpha=0.8,
        )

    # Plot left hand finger movement
    if 'l_fm' in df.columns and df['l_fm'].notna().sum() > 0:
        ax.plot(
            df['time'],
            df['l_fm'],
            color='green',
            label='Left Hand',
            linewidth=2,
            alpha=0.8,
        )

    # Set labels and title
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Finger Movement Speed (MRS dispersion)', fontsize=12)
    ax.set_title('Average Finger Movement Over Time', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=11)

    # Save plot
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path
