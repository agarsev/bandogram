from ..models import HandDetectionResult, HandPosition, load_hand_landmarker


def fix_handedness(
    window: list[HandDetectionResult | None], window_size: int, lookahead: int
) -> list[HandDetectionResult | None]:
    """
    Fix handedness by checking if left/right labels were swapped.

    Compares the current frame's hand positions with the rest of the window
    to determine if MediaPipe incorrectly labeled left/right hands.

    Args:
        window: List of detection results (length = window_size)
        window_size: Total window size (M)
        lookahead: Number of lookahead frames (N)

    Returns:
        Window with corrected handedness for current frame
    """
    current_idx = window_size - lookahead - 1
    current = window[current_idx]

    # If no detection, nothing to fix
    if current is None:
        return window

    # Gather valid frames from rest of window (excluding current frame)
    context_frames = [
        window[i]
        for i in range(window_size)
        if i != current_idx and window[i] is not None
    ]

    if not context_frames:
        return window

    # Calculate average positions for left and right hands in context
    context_left = [f.left_hand for f in context_frames if f.left_hand is not None]
    context_right = [f.right_hand for f in context_frames if f.right_hand is not None]

    # Need at least one context hand to compare against
    if not context_left and not context_right:
        return window

    # Handle case where current frame has both hands
    if current.left_hand is not None and current.right_hand is not None:
        # Need both context hands to check for swap
        if not context_left or not context_right:
            return window

        avg_left_x = sum(h.center_x for h in context_left) / len(context_left)
        avg_left_y = sum(h.center_y for h in context_left) / len(context_left)
        avg_right_x = sum(h.center_x for h in context_right) / len(context_right)
        avg_right_y = sum(h.center_y for h in context_right) / len(context_right)

        # Calculate distances from current detections to context averages
        curr_left_to_avg_left = (current.left_hand.center_x - avg_left_x) ** 2 + (
            current.left_hand.center_y - avg_left_y
        ) ** 2
        curr_left_to_avg_right = (current.left_hand.center_x - avg_right_x) ** 2 + (
            current.left_hand.center_y - avg_right_y
        ) ** 2
        curr_right_to_avg_left = (current.right_hand.center_x - avg_left_x) ** 2 + (
            current.right_hand.center_y - avg_left_y
        ) ** 2
        curr_right_to_avg_right = (current.right_hand.center_x - avg_right_x) ** 2 + (
            current.right_hand.center_y - avg_right_y
        ) ** 2

        # Check if hands are swapped (current left is closer to context right and vice versa)
        if (
            curr_left_to_avg_right < curr_left_to_avg_left
            and curr_right_to_avg_left < curr_right_to_avg_right
        ):
            # Swap hands
            window[current_idx] = HandDetectionResult(
                left_hand=current.right_hand, right_hand=current.left_hand
            )

    # Handle case where current frame has only left hand
    elif current.left_hand is not None:
        # Check if it's actually the right hand
        if context_right:
            avg_right_x = sum(h.center_x for h in context_right) / len(context_right)
            avg_right_y = sum(h.center_y for h in context_right) / len(context_right)

            # If context has left hand too, compare distances
            if context_left:
                avg_left_x = sum(h.center_x for h in context_left) / len(context_left)
                avg_left_y = sum(h.center_y for h in context_left) / len(context_left)

                curr_to_avg_left = (current.left_hand.center_x - avg_left_x) ** 2 + (
                    current.left_hand.center_y - avg_left_y
                ) ** 2
                curr_to_avg_right = (current.left_hand.center_x - avg_right_x) ** 2 + (
                    current.left_hand.center_y - avg_right_y
                ) ** 2

                # Closer to right context - swap to right
                if curr_to_avg_right < curr_to_avg_left:
                    window[current_idx] = HandDetectionResult(
                        left_hand=None, right_hand=current.left_hand
                    )
            # Only right hand in context - swap if closer
            else:
                window[current_idx] = HandDetectionResult(
                    left_hand=None, right_hand=current.left_hand
                )

    # Handle case where current frame has only right hand
    elif current.right_hand is not None:
        # Check if it's actually the left hand
        if context_left:
            avg_left_x = sum(h.center_x for h in context_left) / len(context_left)
            avg_left_y = sum(h.center_y for h in context_left) / len(context_left)

            # If context has right hand too, compare distances
            if context_right:
                avg_right_x = sum(h.center_x for h in context_right) / len(
                    context_right
                )
                avg_right_y = sum(h.center_y for h in context_right) / len(
                    context_right
                )

                curr_to_avg_left = (current.right_hand.center_x - avg_left_x) ** 2 + (
                    current.right_hand.center_y - avg_left_y
                ) ** 2
                curr_to_avg_right = (current.right_hand.center_x - avg_right_x) ** 2 + (
                    current.right_hand.center_y - avg_right_y
                ) ** 2

                # Closer to left context - swap to left
                if curr_to_avg_left < curr_to_avg_right:
                    window[current_idx] = HandDetectionResult(
                        left_hand=current.right_hand, right_hand=None
                    )
            # Only left hand in context - swap if closer
            else:
                window[current_idx] = HandDetectionResult(
                    left_hand=current.right_hand, right_hand=None
                )

    return window
