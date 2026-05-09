import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .models import HandDetectionResult


def _generate_finger_columns(hand_prefix: str) -> list[str]:
    """
    Generate column names for all finger landmarks.

    Naming: {hand}_{finger}_{landmark}{coord}
    - hand: 'r' or 'l'
    - finger: 't' (thumb), 'i' (index), 'm' (middle), 'r' (ring), 'p' (pinky)
    - landmark: 0-4 from tip to base
    - coord: 'd' (distal), 'l' (lateral)

    Example: 'r_t_0d' = right thumb tip distal coordinate
    """
    columns = []
    fingers = ['t', 'i', 'm', 'r', 'p']
    coords = ['d', 'l']

    for finger in fingers:
        for landmark_idx in range(5):  # 0-4 landmarks per finger
            for coord in coords:
                columns.append(f"{hand_prefix}_{finger}_{landmark_idx}{coord}")

    return columns


def _extract_finger_data(hand_position, hand_prefix: str) -> dict[str, float | None]:
    """
    Extract finger landmark data from a HandPosition into a dict.

    Returns dict with keys like 'r_t_0d', 'r_t_0l', etc.
    """
    if hand_position is None:
        # Return all None values
        columns = _generate_finger_columns(hand_prefix)
        return {col: None for col in columns}

    data = {}

    # Map finger names to HandPosition attributes
    finger_map = {
        't': hand_position.thumb,
        'i': hand_position.index,
        'm': hand_position.middle,
        'r': hand_position.ring,
        'p': hand_position.pinky,
    }

    for finger_code, landmarks in finger_map.items():
        # Each finger has up to 5 landmarks (but actually 4 in MediaPipe)
        # We'll use indices 0-3 for the 4 landmarks and leave 4 as None
        for landmark_idx in range(5):
            if landmarks and landmark_idx < len(landmarks) and landmarks[landmark_idx] is not None:
                distal_coord, lateral_coord = landmarks[landmark_idx]
                data[f"{hand_prefix}_{finger_code}_{landmark_idx}d"] = distal_coord
                data[f"{hand_prefix}_{finger_code}_{landmark_idx}l"] = lateral_coord
            else:
                data[f"{hand_prefix}_{finger_code}_{landmark_idx}d"] = None
                data[f"{hand_prefix}_{finger_code}_{landmark_idx}l"] = None

    return data


def preprocess(
    detections: list[HandDetectionResult | None], fps: float
) -> pd.DataFrame:
    """
    Convert hand tracking detections into a pandas DataFrame.

    Args:
        detections: List of hand detection results for each frame
        fps: Video frames per second

    Returns:
        DataFrame with columns for time, hand position data, and all finger landmarks
    """
    rows = []

    for frame_num, result in enumerate(detections):
        # Calculate time from frame number and fps
        time = frame_num / fps

        # Initialize row with frame time
        row = {"time": time}

        # Add right hand center and vector data
        if result and result.right_hand:
            row["r_cx"] = result.right_hand.center_x
            row["r_cy"] = result.right_hand.center_y
            row["r_dx"] = result.right_hand.distal_x
            row["r_dy"] = result.right_hand.distal_y
            row["r_lx"] = result.right_hand.lateral_x
            row["r_ly"] = result.right_hand.lateral_y
        else:
            # No right hand detected, use None
            row["r_cx"] = None
            row["r_cy"] = None
            row["r_dx"] = None
            row["r_dy"] = None
            row["r_lx"] = None
            row["r_ly"] = None

        # Add right hand finger landmarks
        right_hand = result.right_hand if result else None
        row.update(_extract_finger_data(right_hand, "r"))

        # Add left hand center and vector data
        if result and result.left_hand:
            row["l_cx"] = result.left_hand.center_x
            row["l_cy"] = result.left_hand.center_y
            row["l_dx"] = result.left_hand.distal_x
            row["l_dy"] = result.left_hand.distal_y
            row["l_lx"] = result.left_hand.lateral_x
            row["l_ly"] = result.left_hand.lateral_y
        else:
            # No left hand detected, use None
            row["l_cx"] = None
            row["l_cy"] = None
            row["l_dx"] = None
            row["l_dy"] = None
            row["l_lx"] = None
            row["l_ly"] = None

        # Add left hand finger landmarks
        left_hand = result.left_hand if result else None
        row.update(_extract_finger_data(left_hand, "l"))

        rows.append(row)

    # Build column list
    base_columns = ["time"]
    right_hand_columns = ["r_cx", "r_cy", "r_dx", "r_dy", "r_lx", "r_ly"]
    right_finger_columns = _generate_finger_columns("r")
    left_hand_columns = ["l_cx", "l_cy", "l_dx", "l_dy", "l_lx", "l_ly"]
    left_finger_columns = _generate_finger_columns("l")

    all_columns = (
        base_columns
        + right_hand_columns
        + right_finger_columns
        + left_hand_columns
        + left_finger_columns
    )

    # Create DataFrame with explicit column order
    df = pd.DataFrame(rows, columns=all_columns)

    return df


def compute_velocity(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """
    Compute velocity (speed and direction) for each hand using Savitzky-Golay filter.

    Args:
        df: DataFrame with hand position data (from preprocess)
        fps: Video frames per second

    Returns:
        DataFrame with additional velocity columns
    """
    # Use savgol_filter with derivative mode to get velocity
    # Window length of 5, polynomial order of 2, delta=1/fps for time spacing
    window_length = 5
    polyorder = 2
    delta = 1.0 / fps

    # Right hand velocity
    if df["r_cx"].notna().sum() >= window_length:
        # Fill NaN values temporarily for filtering
        r_cx_filled = df["r_cx"].interpolate(method="linear", limit_direction="both")
        r_cy_filled = df["r_cy"].interpolate(method="linear", limit_direction="both")

        # Compute derivatives using Savitzky-Golay filter
        r_vx = savgol_filter(
            r_cx_filled,
            window_length=window_length,
            polyorder=polyorder,
            deriv=1,
            delta=delta,
        )
        r_vy = savgol_filter(
            r_cy_filled,
            window_length=window_length,
            polyorder=polyorder,
            deriv=1,
            delta=delta,
        )

        # Compute speed (magnitude) and direction
        df["r_speed"] = np.sqrt(r_vx**2 + r_vy**2)
        df["r_direction"] = np.arctan2(r_vy, r_vx)

        # Set velocity to NaN where original position was NaN
        df.loc[df["r_cx"].isna(), ["r_speed", "r_direction"]] = None
    else:
        df["r_speed"] = None
        df["r_direction"] = None

    # Left hand velocity
    if df["l_cx"].notna().sum() >= window_length:
        # Fill NaN values temporarily for filtering
        l_cx_filled = df["l_cx"].interpolate(method="linear", limit_direction="both")
        l_cy_filled = df["l_cy"].interpolate(method="linear", limit_direction="both")

        # Compute derivatives using Savitzky-Golay filter
        l_vx = savgol_filter(
            l_cx_filled,
            window_length=window_length,
            polyorder=polyorder,
            deriv=1,
            delta=delta,
        )
        l_vy = savgol_filter(
            l_cy_filled,
            window_length=window_length,
            polyorder=polyorder,
            deriv=1,
            delta=delta,
        )

        # Compute speed (magnitude) and direction
        df["l_speed"] = np.sqrt(l_vx**2 + l_vy**2)
        df["l_direction"] = np.arctan2(l_vy, l_vx)

        # Set velocity to NaN where original position was NaN
        df.loc[df["l_cx"].isna(), ["l_speed", "l_direction"]] = None
    else:
        df["l_speed"] = None
        df["l_direction"] = None

    return df


def _unwrap_angles(angles):
    """
    Unwrap angles to remove discontinuities at ±π.

    When consecutive angles differ by more than π, add/subtract 2π to maintain continuity.

    Args:
        angles: Array of angles in radians

    Returns:
        Unwrapped angles
    """
    unwrapped = np.copy(angles)
    for i in range(1, len(unwrapped)):
        diff = unwrapped[i] - unwrapped[i - 1]
        if diff > np.pi:
            unwrapped[i:] -= 2 * np.pi
        elif diff < -np.pi:
            unwrapped[i:] += 2 * np.pi
    return unwrapped


def _compute_mrs_dispersion(
    values: np.ndarray, window_size: int, lookahead: int
) -> np.ndarray:
    """
    Compute Mean Root Square dispersion in a sliding window.

    For each frame, computes the RMS of differences from the mean within the window.
    This gives a measure of "jitter" or movement without requiring derivatives.

    Args:
        values: Array of values (may contain NaN)
        window_size: Total window size
        lookahead: Number of lookahead frames

    Returns:
        Array of MRS dispersion values (same length as input)
    """
    n = len(values)
    result = np.full(n, np.nan)

    for i in range(n):
        # Define window boundaries
        window_start = i - (window_size - lookahead - 1)
        window_end = i + lookahead + 1

        # Extract window values, handling boundaries
        window_vals = []
        for j in range(window_start, window_end):
            if 0 <= j < n and not np.isnan(values[j]):
                window_vals.append(values[j])

        # Compute MRS if we have enough valid values
        if len(window_vals) >= 3:  # Need at least 3 points
            mean_val = np.mean(window_vals)
            squared_diffs = [(v - mean_val) ** 2 for v in window_vals]
            result[i] = np.sqrt(np.mean(squared_diffs))

    return result


def compute_fingers(df: pd.DataFrame, window_size: int = 8, lookahead: int = 3) -> pd.DataFrame:
    """
    Compute velocity (MRS dispersion) for all finger landmarks.

    Uses Mean Root Square dispersion in a sliding window as a measure of
    finger movement/jitter, which is more robust than derivatives for noisy data.

    Args:
        df: DataFrame with finger landmark data (from preprocess)
        window_size: Total window size for dispersion calculation (default: 8)
        lookahead: Number of lookahead frames (default: 3)

    Returns:
        DataFrame with additional velocity columns for each finger landmark
        and average finger movement columns (r_fm, l_fm)
    """
    # Generate all finger landmark column names for both hands
    finger_columns_r = _generate_finger_columns("r")
    finger_columns_l = _generate_finger_columns("l")

    # Track velocity columns for averaging later
    velocity_columns_r = []
    velocity_columns_l = []

    # Process each finger landmark column
    for col in finger_columns_r + finger_columns_l:
        # Check if column has enough non-NaN values
        if df[col].notna().sum() >= 3:
            # Extract values as numpy array
            values = df[col].values

            # Compute MRS dispersion
            mrs = _compute_mrs_dispersion(values, window_size, lookahead)

            # Create velocity column name: replace last char with 'v'
            # e.g., 'r_t_0d' -> 'r_t_0v', 'r_t_0l' -> 'r_t_0v'
            # We need to handle both 'd' and 'l' endings
            base = col[:-1]  # Remove last character (d or l)
            vel_col = f"{base}v"

            # If velocity column doesn't exist yet, create it
            if vel_col not in df.columns:
                df[vel_col] = mrs
                # Track this velocity column
                if col.startswith('r_'):
                    velocity_columns_r.append(vel_col)
                else:
                    velocity_columns_l.append(vel_col)
            else:
                # If it exists, average with existing (combines d and l contributions)
                df[vel_col] = (df[vel_col] + mrs) / 2

    # Compute average finger movement for right hand
    if velocity_columns_r:
        df['r_fm'] = df[velocity_columns_r].mean(axis=1)
    else:
        df['r_fm'] = None

    # Compute average finger movement for left hand
    if velocity_columns_l:
        df['l_fm'] = df[velocity_columns_l].mean(axis=1)
    else:
        df['l_fm'] = None

    return df


def compute_internals(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """
    Compute rotation speed and angles for distal and lateral vectors.

    Args:
        df: DataFrame with hand position data (from preprocess)
        fps: Video frames per second

    Returns:
        DataFrame with additional rotation columns
    """
    # Use savgol_filter with derivative mode to get rotation speed
    window_length = 5
    polyorder = 2
    delta = 1.0 / fps

    # Right hand distal vector
    if df["r_dx"].notna().sum() >= window_length:
        # Compute angle of distal vector
        df["r_da"] = np.arctan2(df["r_dy"], df["r_dx"])

        # Fill NaN values temporarily for filtering
        r_da_filled = df["r_da"].interpolate(method="linear", limit_direction="both")

        # Unwrap angles to handle ±π discontinuities
        r_da_unwrapped = _unwrap_angles(r_da_filled.values)

        # Compute rotation speed using Savitzky-Golay filter on unwrapped angle
        r_ds = savgol_filter(
            r_da_unwrapped,
            window_length=window_length,
            polyorder=polyorder,
            deriv=1,
            delta=delta,
        )

        df["r_ds"] = r_ds

        # Set to NaN where original position was NaN
        df.loc[df["r_dx"].isna(), ["r_da", "r_ds"]] = None
    else:
        df["r_da"] = None
        df["r_ds"] = None

    # Right hand lateral vector
    if df["r_lx"].notna().sum() >= window_length:
        # Compute angle of lateral vector
        df["r_la"] = np.arctan2(df["r_ly"], df["r_lx"])

        # Fill NaN values temporarily for filtering
        r_la_filled = df["r_la"].interpolate(method="linear", limit_direction="both")

        # Unwrap angles
        r_la_unwrapped = _unwrap_angles(r_la_filled.values)

        # Compute rotation speed using Savitzky-Golay filter on unwrapped angle
        r_ls = savgol_filter(
            r_la_unwrapped,
            window_length=window_length,
            polyorder=polyorder,
            deriv=1,
            delta=delta,
        )

        df["r_ls"] = r_ls

        # Set to NaN where original position was NaN
        df.loc[df["r_lx"].isna(), ["r_la", "r_ls"]] = None
    else:
        df["r_la"] = None
        df["r_ls"] = None

    # Left hand distal vector
    if df["l_dx"].notna().sum() >= window_length:
        # Compute angle of distal vector
        df["l_da"] = np.arctan2(df["l_dy"], df["l_dx"])

        # Fill NaN values temporarily for filtering
        l_da_filled = df["l_da"].interpolate(method="linear", limit_direction="both")

        # Unwrap angles
        l_da_unwrapped = _unwrap_angles(l_da_filled.values)

        # Compute rotation speed using Savitzky-Golay filter on unwrapped angle
        l_ds = savgol_filter(
            l_da_unwrapped,
            window_length=window_length,
            polyorder=polyorder,
            deriv=1,
            delta=delta,
        )

        df["l_ds"] = l_ds

        # Set to NaN where original position was NaN
        df.loc[df["l_dx"].isna(), ["l_da", "l_ds"]] = None
    else:
        df["l_da"] = None
        df["l_ds"] = None

    # Left hand lateral vector
    if df["l_lx"].notna().sum() >= window_length:
        # Compute angle of lateral vector
        df["l_la"] = np.arctan2(df["l_ly"], df["l_lx"])

        # Fill NaN values temporarily for filtering
        l_la_filled = df["l_la"].interpolate(method="linear", limit_direction="both")

        # Unwrap angles
        l_la_unwrapped = _unwrap_angles(l_la_filled.values)

        # Compute rotation speed using Savitzky-Golay filter on unwrapped angle
        l_ls = savgol_filter(
            l_la_unwrapped,
            window_length=window_length,
            polyorder=polyorder,
            deriv=1,
            delta=delta,
        )

        df["l_ls"] = l_ls

        # Set to NaN where original position was NaN
        df.loc[df["l_lx"].isna(), ["l_la", "l_ls"]] = None
    else:
        df["l_la"] = None
        df["l_ls"] = None

    return df


def analyze(detections: list[HandDetectionResult | None], fps: float) -> pd.DataFrame:
    """
    Analyze hand tracking detections: preprocess and compute velocities.

    Args:
        detections: List of hand detection results for each frame
        fps: Video frames per second

    Returns:
        DataFrame with position and velocity data
    """
    # Preprocess detections into DataFrame
    df = preprocess(detections, fps)

    # Compute velocities
    df = compute_velocity(df, fps)

    # Compute internal rotation
    df = compute_internals(df, fps)

    # Compute finger landmark velocities
    df = compute_fingers(df, window_size=8, lookahead=3)

    return df
