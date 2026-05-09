from ..models import HandDetectionResult, HandPosition


def interpolate_hand(
    window: list[HandDetectionResult | None],
    current_idx: int,
    hand_attr: str,
) -> HandPosition | None:
    """
    Interpolate a single hand (left or right) by averaging previous and next frames.

    Args:
        window: List of detection results
        current_idx: Index of current frame to interpolate
        hand_attr: Either "left_hand" or "right_hand"

    Returns:
        Interpolated HandPosition or None if interpolation not possible
    """
    # Find previous frame with this hand
    prev_hand = None
    for i in range(current_idx - 1, -1, -1):
        if window[i] is not None:
            prev_hand = getattr(window[i], hand_attr)
            if prev_hand is not None:
                break

    # Find next frame with this hand
    next_hand = None
    for i in range(current_idx + 1, len(window)):
        if window[i] is not None:
            next_hand = getattr(window[i], hand_attr)
            if next_hand is not None:
                break

    # If we have both previous and next, interpolate
    if prev_hand is None or next_hand is None:
        return None

    return HandPosition(
        center_x=(prev_hand.center_x + next_hand.center_x) / 2,
        center_y=(prev_hand.center_y + next_hand.center_y) / 2,
        distal_x=(prev_hand.distal_x + next_hand.distal_x) / 2,
        distal_y=(prev_hand.distal_y + next_hand.distal_y) / 2,
        lateral_x=(prev_hand.lateral_x + next_hand.lateral_x) / 2,
        lateral_y=(prev_hand.lateral_y + next_hand.lateral_y) / 2,
    )


def interpolate(
    window: list[HandDetectionResult | None], window_size: int, lookahead: int
) -> list[HandDetectionResult | None]:
    """
    Interpolate missing hand detections by averaging previous and next frames.

    If the current frame is missing a hand (left, right, or both) but that hand
    exists in both previous and next frames, fill it in with the average.

    Args:
        window: List of detection results (length = window_size)
        window_size: Total window size (M)
        lookahead: Number of lookahead frames (N)

    Returns:
        Window with interpolated current frame
    """
    current_idx = window_size - lookahead - 1
    current_frame = window[current_idx]

    # Start with existing detection (if any)
    left_hand = current_frame.left_hand if current_frame is not None else None
    right_hand = current_frame.right_hand if current_frame is not None else None

    # Interpolate left hand if missing
    if left_hand is None:
        left_hand = interpolate_hand(window, current_idx, "left_hand")

    # Interpolate right hand if missing
    if right_hand is None:
        right_hand = interpolate_hand(window, current_idx, "right_hand")

    # Update current frame with interpolated hands
    window[current_idx] = HandDetectionResult(left_hand=left_hand, right_hand=right_hand)

    return window
