from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb


def _sigmoid(x, elbow=0.5, steepness=10):
    return 1 / (1 + np.exp(-steepness * (x - elbow)))


def _plot_band_direction(ax, time, speed, direction, cmap, height, y_offset=0.0):
    """
    Plot a horizontal band with color based on direction and alpha based on speed.

    Args:
        ax: Matplotlib axis to plot on
        time: Time values (x-axis)
        speed: Speed values (controls alpha/intensity)
        direction: Direction angles for coloring (in radians, -π to π)
        cmap: Colormap to use
        height: Height of the band
        y_offset: Vertical offset for the band
    """
    # Normalize direction from [-π, π] to [0, 1] for colormap
    # π/2 (up) -> 0 (gold), 0 (right) -> 0.25 (green/blue),
    # -π/2 (down) -> 0.5 (red), ±π (left) -> 0.75 (blue/green)
    norm_angles = (np.pi / 2 - direction) / (2 * np.pi)
    norm_angles = norm_angles % 1

    # Normalize speed to [0, 1] for alpha using sigmoid
    # This saturates high values and emphasizes regime changes
    # Scale by 2 to control saturation interval
    norm_speed = _sigmoid(speed, 0.16, 22)

    # Create rectangles for each time segment
    for i in range(len(time) - 1):
        # Get color from colormap
        color = cmap(norm_angles[i])

        # Create rectangle with alpha based on speed
        # Convert RGB to RGBA with variable alpha
        rgba_color = (*color[:3], norm_speed[i])

        # Draw rectangle
        rect_width = time[i + 1] - time[i]
        rect = plt.Rectangle(
            (time[i], y_offset),
            rect_width,
            height,
            facecolor=rgba_color,
            edgecolor=None,
        )
        ax.add_patch(rect)


def _plot_band_sign(ax, time, speed, height, y_offset=0.0, swap_colors=False):
    """
    Plot a horizontal band with color based on sign (green=right, blue=left)
    and alpha based on speed magnitude.

    Args:
        ax: Matplotlib axis to plot on
        time: Time values (x-axis)
        speed: Speed values (positive or negative, controls color and intensity)
        height: Height of the band
        y_offset: Vertical offset for the band
        swap_colors: If True, swap green and blue (for left hand)
    """
    # Normalize absolute speed to [0, 1] for alpha using sigmoid
    # This saturates high values and emphasizes regime changes
    # Scale by 0.5 to control saturation interval
    abs_speed = np.abs(speed)
    norm_speed = _sigmoid(abs_speed, 0.5, 8)

    # Get base colors using matplotlib's color names
    green_rgb = to_rgb("green")  # Matplotlib's green: darker, more natural
    blue_rgb = to_rgb("blue")  # Matplotlib's blue

    # Create rectangles for each time segment
    for i in range(len(time) - 1):
        # Determine color based on sign (using right/left colors from movement colormap)
        if swap_colors:
            base_color = (
                blue_rgb if speed[i] >= 0 else green_rgb
            )  # Swapped for left hand
        else:
            base_color = (
                green_rgb if speed[i] >= 0 else blue_rgb
            )  # Green (right) or blue (left)

        # Create RGBA color with alpha based on speed
        rgba_color = (*base_color, norm_speed[i])

        # Draw rectangle
        rect_width = time[i + 1] - time[i]
        rect = plt.Rectangle(
            (time[i], y_offset),
            rect_width,
            height,
            facecolor=rgba_color,
            edgecolor=None,
        )
        ax.add_patch(rect)


def _plot_band_intensity(ax, time, speed, height, y_offset=0.0, color="purple"):
    """
    Plot a horizontal band with fixed color and alpha based on speed magnitude.

    Args:
        ax: Matplotlib axis to plot on
        time: Time values (x-axis)
        speed: Speed values (controls intensity)
        height: Height of the band
        y_offset: Vertical offset for the band
        color: Base color for the band
    """
    # Normalize speed to [0, 1] for alpha using sigmoid
    # This saturates high values and emphasizes regime changes
    # Scale to control saturation interval
    norm_speed = _sigmoid(speed * 5, 0.15, 50)

    # Get base color RGB
    base_color = to_rgb(color)

    # Create rectangles for each time segment
    for i in range(len(time) - 1):
        # Create RGBA color with alpha based on speed
        rgba_color = (*base_color, norm_speed[i])

        # Draw rectangle
        rect_width = time[i + 1] - time[i]
        rect = plt.Rectangle(
            (time[i], y_offset),
            rect_width,
            height,
            facecolor=rgba_color,
            edgecolor=None,
        )
        ax.add_patch(rect)


def plot_boxes(df: pd.DataFrame, output_path: Path, borderless: bool = False) -> Path:
    """
    Plot hand velocity and rotation over time as horizontal bands (spectrogram-style).

    Creates eighteen horizontal bands stacked vertically:
    1. Right hand movement (color by direction, alpha by speed)
    2. Left hand movement (color by direction, alpha by speed)
    3. Right hand distal rotation (green=CCW, red=CW, alpha by speed)
    4. Left hand distal rotation (green=CCW, red=CW, alpha by speed)
    5. Right hand lateral rotation (green=CCW, red=CW, alpha by speed)
    6. Left hand lateral rotation (green=CCW, red=CW, alpha by speed)
    7-16. Individual finger movements for all 10 fingers (5 right, 5 left)

    Args:
        df: DataFrame with velocity data (from analyze)
        output_path: Path to save the plot image
        borderless: If True, removes title and margins for viewer mode

    Returns:
        Path to saved plot
    """
    # Create colormaps for direction
    # Right hand: down=gold, right=green, up=red, left=blue
    colors_right = ["gold", "green", "red", "blue", "gold"]
    nodes = [0, 0.25, 0.5, 0.75, 1]
    cmap_right = LinearSegmentedColormap.from_list(
        "direction_right", list(zip(nodes, colors_right)), N=256
    )

    # Left hand: down=gold, right=blue, up=red, left=green (green/blue swapped)
    colors_left = ["gold", "blue", "red", "green", "gold"]
    cmap_left = LinearSegmentedColormap.from_list(
        "direction_left", list(zip(nodes, colors_left)), N=256
    )

    # Define band heights and spacing
    movement_height = 3  # Wider for hand movement bands
    narrow_height = 1.5  # Narrower for rotation and finger bands
    band_spacing = 0.1
    group_spacing = 0.6  # Extra spacing between groups

    # Define finger names and colors
    fingers = {
        "t": ("Thumb", "red"),
        "i": ("Index", "orange"),
        "m": ("Middle", "purple"),
        "r": ("Ring", "green"),
        "p": ("Pinky", "blue"),
    }

    # Build bands list with their heights and y-positions
    # Format: (column, direction_column, label, y_offset, height, plot_type, color)
    bands = []

    # Start from the top
    current_y = 0

    # Group 1: Hand movement (2 bands, wider)
    bands.append(
        (
            "r_speed",
            "r_direction",
            "Right Movement",
            current_y,
            movement_height,
            "direction",
            None,
        )
    )
    current_y += movement_height + band_spacing

    bands.append(
        (
            "l_speed",
            "l_direction",
            "Left Movement",
            current_y,
            movement_height,
            "direction",
            None,
        )
    )
    current_y += movement_height + group_spacing  # Extra spacing after group

    # Group 2: Rotation (4 bands, narrow)
    bands.append(
        ("r_ds", None, "Distal Rot. (R)", current_y, narrow_height, "sign", None)
    )
    current_y += narrow_height + band_spacing

    bands.append(
        ("r_ls", None, "Lateral Rot. (R)", current_y, narrow_height, "sign", None)
    )
    current_y += narrow_height + group_spacing

    bands.append(
        ("l_ds", None, "Distal Rot. (L)", current_y, narrow_height, "sign", None)
    )
    current_y += narrow_height + band_spacing

    bands.append(
        ("l_ls", None, "Lateral Rot. (L)", current_y, narrow_height, "sign", None)
    )
    current_y += narrow_height + group_spacing  # Extra spacing after group

    # Group 3: Right hand fingers (5 bands, narrow)
    for finger_code, (finger_name, color) in fingers.items():
        bands.append(
            (
                f"r_{finger_code}_0v",
                None,
                f"Right {finger_name}",
                current_y,
                narrow_height,
                "intensity",
                color,
            )
        )
        current_y += narrow_height + band_spacing

    # Remove last spacing, add group spacing
    current_y = current_y - band_spacing + group_spacing

    # Group 4: Left hand fingers (5 bands, narrow)
    for finger_code, (finger_name, color) in fingers.items():
        bands.append(
            (
                f"l_{finger_code}_0v",
                None,
                f"Left {finger_name}",
                current_y,
                narrow_height,
                "intensity",
                color,
            )
        )
        current_y += narrow_height + band_spacing

    # Calculate total plot height
    total_plot_height = current_y - band_spacing  # Remove last spacing
    fig_height = total_plot_height * 0.2  # Scale factor to get reasonable figure size

    # Create figure with single axis
    fig, ax = plt.subplots(1, 1, figsize=(12, fig_height))

    # Plot each band
    for speed_col, dir_col, label, y_offset, height, plot_type, color in bands:
        # Check if column exists in dataframe
        if speed_col in df.columns and df[speed_col].notna().any():
            mask = df[speed_col].notna()
            time = df.loc[mask, "time"].values
            speed = df.loc[mask, speed_col].values

            # Check if this is a left hand (use different colormap)
            is_left_hand = speed_col.startswith("l_")

            if plot_type == "direction":
                direction = df.loc[mask, dir_col].values
                cmap = cmap_left if is_left_hand else cmap_right
                _plot_band_direction(ax, time, speed, direction, cmap, height, y_offset)
            elif plot_type == "sign":
                _plot_band_sign(
                    ax, time, speed, height, y_offset, swap_colors=is_left_hand
                )
            else:  # intensity
                _plot_band_intensity(ax, time, speed, height, y_offset, color=color)

    # Build y-tick labels and positions from bands
    y_labels = [label for _, _, label, _, _, _, _ in bands]
    y_tick_positions = [
        y_offset + height / 2 for _, _, _, y_offset, height, _, _ in bands
    ]

    # Set axis properties
    ax.set_xlim(df["time"].min(), df["time"].max())
    ax.set_ylim(-band_spacing, total_plot_height + band_spacing)
    ax.set_aspect("auto")  # Prevent matplotlib from stretching bands

    if borderless:
        # Borderless mode: remove all labels and spines
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(False)
    else:
        # Normal mode: full labels and title
        ax.set_xlabel("Time (s)")
        ax.set_yticks(y_tick_positions)
        ax.set_yticklabels(y_labels)

    # Invert y-axis so top band appears at top
    ax.invert_yaxis()

    # Add white background
    ax.set_facecolor("white")

    # Save plot
    if borderless:
        # Borderless mode: no margins at all
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        plt.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0)
    else:
        # Normal mode: standard layout
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close()

    return output_path
