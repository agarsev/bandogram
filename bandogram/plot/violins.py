from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap


def _plot_filled_line_direction(
    ax,
    time,
    values,
    angles,
    cmap,
):
    """
    Helper function to plot a filled area with color based on direction angle.

    Args:
        ax: Matplotlib axis to plot on
        time: Time values (x-axis)
        values: Values to plot (y-axis)
        angles: Direction angles for coloring (in radians, -π to π)
        cmap: Colormap to use
    """
    # Normalize direction from [-π, π] to [0, 1] for colormap
    # π/2 (up) -> 0 (gold), 0 (right) -> 0.25 (green/blue),
    # -π/2 (down) -> 0.5 (red), ±π (left) -> 0.75 (blue/green)
    norm_angles = (np.pi / 2 - angles) / (2 * np.pi)
    norm_angles = norm_angles % 1

    # Create filled polygons for area under curve
    verts = []
    colors_list = []
    for i in range(len(time) - 1):
        # Create a polygon from baseline to curve for this segment
        polygon = [
            (time[i], 0),
            (time[i], values[i]),
            (time[i + 1], values[i + 1]),
            (time[i + 1], 0),
        ]
        verts.append(polygon)
        colors_list.append(norm_angles[i])

    # Create polygon collection with no transparency
    pc = PolyCollection(verts, cmap=cmap)
    pc.set_array(np.array(colors_list))
    pc.set_clim(0, 1)
    ax.add_collection(pc)


def _plot_filled_line_sign(
    ax,
    time,
    values,
    invert=False,
    swap_colors=False,
):
    """
    Helper function to plot absolute values with color based on sign.
    Green for positive (right direction), blue for negative (left direction).

    Args:
        ax: Matplotlib axis to plot on
        time: Time values (x-axis)
        values: Values to plot (can be positive or negative)
        invert: If True, plot negative values (for visual separation)
        swap_colors: If True, swap green and blue (for left hand)
    """
    # Take absolute value for plotting
    abs_values = np.abs(values)
    if invert:
        abs_values = -abs_values

    # Create filled polygons for area under curve
    for i in range(len(time) - 1):
        # Determine color based on sign (using right/left colors from movement colormap)
        if swap_colors:
            color = "blue" if values[i] >= 0 else "green"  # Swapped for left hand
        else:
            color = "green" if values[i] >= 0 else "blue"

        # Create a polygon from baseline to curve for this segment
        polygon = [
            (time[i], 0),
            (time[i], abs_values[i]),
            (time[i + 1], abs_values[i + 1]),
            (time[i + 1], 0),
        ]

        # Plot filled polygon with no transparency
        ax.fill(*zip(*polygon), color=color, edgecolor=None)


def plot_violins(df: pd.DataFrame, output_path: Path, borderless: bool = False) -> Path:
    """
    Plot hand velocity and rotation over time with direction-based coloring using filled line plots.

    When borderless=True, creates a single subplot (hand movement velocity only) with no
    axes, labels, or padding — suitable for the viewer.

    When borderless=False, creates three vertically stacked subplots:
    1. Hand movement velocity (colored by movement direction)
    2. Distal vector rotation (colored by vector angle)
    3. Lateral vector rotation (colored by vector angle)

    Args:
        df: DataFrame with velocity data (from analyze)
        output_path: Path to save the plot image
        borderless: If True, generate a single borderless subplot for the viewer

    Returns:
        Path to saved plot
    """
    # Create colormaps for direction
    # Right hand: up=gold, right=green, down=red, left=blue
    colors_right = ["gold", "green", "red", "blue", "gold"]
    nodes = [0, 0.25, 0.5, 0.75, 1]
    cmap_right = LinearSegmentedColormap.from_list(
        "direction_right", list(zip(nodes, colors_right)), N=256
    )

    # Left hand: up=gold, right=blue, down=red, left=green (green/blue swapped)
    colors_left = ["gold", "blue", "red", "green", "gold"]
    cmap_left = LinearSegmentedColormap.from_list(
        "direction_left", list(zip(nodes, colors_left)), N=256
    )

    if borderless:
        fig, ax1 = plt.subplots(1, 1, figsize=(12, 3))
        fig.patch.set_facecolor("white")
        ax1.set_facecolor("white")

        if df["r_speed"].notna().any():
            mask = df["r_speed"].notna()
            time = df.loc[mask, "time"].values
            speed = df.loc[mask, "r_speed"].values
            direction = df.loc[mask, "r_direction"].values
            _plot_filled_line_direction(ax1, time, speed, direction, cmap_right)

        if df["l_speed"].notna().any():
            mask = df["l_speed"].notna()
            time = df.loc[mask, "time"].values
            speed = -df.loc[mask, "l_speed"].values
            direction = df.loc[mask, "l_direction"].values
            _plot_filled_line_direction(ax1, time, speed, direction, cmap_left)

        ax1.autoscale(axis="y")
        ax1.set_xlim(df["time"].min(), df["time"].max())
        ax1.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.3)
        ax1.set_axis_off()
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        plt.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close()
        return output_path

    # Create figure with 3 subplots stacked vertically
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.subplots_adjust(hspace=0.15)  # Minimal space between plots

    # ===== Subplot 1: Hand Movement Velocity =====
    # Plot right hand movement
    if df["r_speed"].notna().any():
        mask = df["r_speed"].notna()
        time = df.loc[mask, "time"].values
        speed = df.loc[mask, "r_speed"].values
        direction = df.loc[mask, "r_direction"].values
        _plot_filled_line_direction(ax1, time, speed, direction, cmap_right)

    # Plot left hand movement (negative for symmetry, with green/blue swapped colormap)
    if df["l_speed"].notna().any():
        mask = df["l_speed"].notna()
        time = df.loc[mask, "time"].values
        speed = -df.loc[mask, "l_speed"].values
        direction = df.loc[mask, "l_direction"].values
        _plot_filled_line_direction(ax1, time, speed, direction, cmap_left)

    ax1.autoscale()
    ax1.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.3)
    ax1.set_ylabel("Movement Speed\n(Right +, Left -)")
    ax1.set_title("Hand Movement (colored by movement direction)")
    ax1.grid(True, alpha=0.3)

    # ===== Subplot 2: Distal Vector Rotation =====
    # Plot right hand distal rotation
    if df["r_ds"].notna().any():
        mask = df["r_ds"].notna()
        time = df.loc[mask, "time"].values
        rot_speed = df.loc[mask, "r_ds"].values
        _plot_filled_line_sign(ax2, time, rot_speed)

    # Plot left hand distal rotation (with green/blue swapped)
    if df["l_ds"].notna().any():
        mask = df["l_ds"].notna()
        time = df.loc[mask, "time"].values
        rot_speed = df.loc[mask, "l_ds"].values
        _plot_filled_line_sign(ax2, time, rot_speed, invert=True, swap_colors=True)

    ax2.autoscale()
    ax2.set_ylabel("Rotation Speed")
    ax2.set_title("Distal Vector Rotation (green=right, blue=left)")
    ax2.grid(True, alpha=0.3)

    # ===== Subplot 3: Lateral Vector Rotation =====
    # Plot right hand lateral rotation
    if df["r_ls"].notna().any():
        mask = df["r_ls"].notna()
        time = df.loc[mask, "time"].values
        rot_speed = df.loc[mask, "r_ls"].values
        _plot_filled_line_sign(ax3, time, rot_speed)

    # Plot left hand lateral rotation (with green/blue swapped)
    if df["l_ls"].notna().any():
        mask = df["l_ls"].notna()
        time = df.loc[mask, "time"].values
        rot_speed = df.loc[mask, "l_ls"].values
        _plot_filled_line_sign(ax3, time, rot_speed, invert=True, swap_colors=True)

    ax3.autoscale()
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Rotation Speed")
    ax3.set_title("Lateral Vector Rotation (green=right, blue=left)")
    ax3.grid(True, alpha=0.3)

    # Save plot
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path
