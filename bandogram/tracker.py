from pathlib import Path

import av
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

from .filters import fix_handedness, interpolate
from .models import HandDetectionResult, HandPosition, load_hand_landmarker


def project_landmark(
    landmark, wrist, distal_x: float, distal_y: float, lateral_x: float, lateral_y: float
) -> tuple[float, float] | None:
    """
    Project a landmark onto the distal and lateral vectors.

    Args:
        landmark: MediaPipe landmark to project (or None)
        wrist: Wrist landmark (origin point)
        distal_x, distal_y: Distal vector components
        lateral_x, lateral_y: Lateral vector components

    Returns:
        Tuple of (distal_coord, lateral_coord) or None if landmark is missing
    """
    if landmark is None:
        return None

    # Get landmark position relative to wrist
    rel_x = landmark.x - wrist.x
    rel_y = landmark.y - wrist.y

    # Normalize the basis vectors
    distal_len = np.sqrt(distal_x**2 + distal_y**2)
    lateral_len = np.sqrt(lateral_x**2 + lateral_y**2)

    if distal_len == 0 or lateral_len == 0:
        return None

    distal_norm_x = distal_x / distal_len
    distal_norm_y = distal_y / distal_len
    lateral_norm_x = lateral_x / lateral_len
    lateral_norm_y = lateral_y / lateral_len

    # Project onto the normalized basis vectors
    distal_coord = rel_x * distal_norm_x + rel_y * distal_norm_y
    lateral_coord = rel_x * lateral_norm_x + rel_y * lateral_norm_y

    return (distal_coord, lateral_coord)


def detect_hands(
    frame, landmarker: vision.HandLandmarker, timestamp_ms: int
) -> HandDetectionResult | None:
    """
    Detect hands in a video frame using MediaPipe hand landmarker.

    Args:
        frame: Video frame (numpy array)
        landmarker: MediaPipe HandLandmarker instance
        timestamp_ms: Frame timestamp in milliseconds

    Returns:
        HandDetectionResult with wrist positions or None if no hands detected
    """
    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Create MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Detect hands using VIDEO mode
    detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if not detection_result.hand_landmarks:
        return None

    left_hand = None
    right_hand = None

    # Process detected hands
    for hand_landmarks, handedness in zip(
        detection_result.hand_landmarks, detection_result.handedness
    ):
        # Get wrist landmark (index 0)
        wrist = hand_landmarks[0]

        # Get knuckle landmarks (indices 5, 9, 13, 17 are the MCP joints)
        knuckles = [hand_landmarks[i] for i in [5, 9, 13, 17]]

        # Compute distal center (average of all knuckles)
        distal_center_x = sum(k.x for k in knuckles) / len(knuckles)
        distal_center_y = sum(k.y for k in knuckles) / len(knuckles)

        # Compute center point (midpoint between wrist and distal center)
        center_x = (wrist.x + distal_center_x) / 2
        center_y = (wrist.y + distal_center_y) / 2

        # Compute distal vector (from wrist to distal center, relative)
        distal_x = distal_center_x - wrist.x
        distal_y = distal_center_y - wrist.y

        # Compute lateral vector (from pinky to index finger knuckle in body space)
        # knuckles order: [5=index, 9=middle, 13=ring, 17=pinky]
        lateral_x = knuckles[0].x - knuckles[3].x  # index - pinky
        lateral_y = knuckles[0].y - knuckles[3].y

        # MediaPipe hand landmark indices:
        # Thumb: 4 (tip), 3, 2, 1 (base)
        # Index: 8 (tip), 7, 6, 5 (base/MCP)
        # Middle: 12 (tip), 11, 10, 9 (base/MCP)
        # Ring: 16 (tip), 15, 14, 13 (base/MCP)
        # Pinky: 20 (tip), 19, 18, 17 (base/MCP)

        # Project each finger's landmarks onto distal/lateral vectors
        thumb_landmarks = [
            project_landmark(hand_landmarks[i], wrist, distal_x, distal_y, lateral_x, lateral_y)
            for i in [4, 3, 2, 1]
        ]
        index_landmarks = [
            project_landmark(hand_landmarks[i], wrist, distal_x, distal_y, lateral_x, lateral_y)
            for i in [8, 7, 6, 5]
        ]
        middle_landmarks = [
            project_landmark(hand_landmarks[i], wrist, distal_x, distal_y, lateral_x, lateral_y)
            for i in [12, 11, 10, 9]
        ]
        ring_landmarks = [
            project_landmark(hand_landmarks[i], wrist, distal_x, distal_y, lateral_x, lateral_y)
            for i in [16, 15, 14, 13]
        ]
        pinky_landmarks = [
            project_landmark(hand_landmarks[i], wrist, distal_x, distal_y, lateral_x, lateral_y)
            for i in [20, 19, 18, 17]
        ]

        hand_pos = HandPosition(
            center_x=center_x,
            center_y=center_y,
            distal_x=distal_x,
            distal_y=distal_y,
            lateral_x=lateral_x,
            lateral_y=lateral_y,
            thumb=thumb_landmarks,
            index=index_landmarks,
            middle=middle_landmarks,
            ring=ring_landmarks,
            pinky=pinky_landmarks,
        )

        # Determine if left or right hand
        hand_label = handedness[0].category_name
        if hand_label == "Left":
            left_hand = hand_pos
        else:
            right_hand = hand_pos

    return HandDetectionResult(left_hand=left_hand, right_hand=right_hand)


def draw_hand_arrows(frame, result: HandDetectionResult) -> None:
    """
    Draw distal and lateral orientation vectors from center point on the frame.

    Args:
        frame: Video frame to draw on (modified in place)
        result: HandDetectionResult with hand positions
    """
    if result is None:
        return

    height, width = frame.shape[:2]

    # Draw arrows from center for left hand
    if result.left_hand:
        center_x = int(result.left_hand.center_x * width)
        center_y = int(result.left_hand.center_y * height)

        # Draw distal vector (green)
        distal_end_x = int(
            (result.left_hand.center_x + result.left_hand.distal_x) * width
        )
        distal_end_y = int(
            (result.left_hand.center_y + result.left_hand.distal_y) * height
        )
        cv2.arrowedLine(
            frame,
            (center_x, center_y),
            (distal_end_x, distal_end_y),
            (0, 255, 0),
            2,
            tipLength=0.3,
        )

        # Draw lateral vector (cyan)
        lateral_end_x = int(
            (result.left_hand.center_x + result.left_hand.lateral_x) * width
        )
        lateral_end_y = int(
            (result.left_hand.center_y + result.left_hand.lateral_y) * height
        )
        cv2.arrowedLine(
            frame,
            (center_x, center_y),
            (lateral_end_x, lateral_end_y),
            (255, 255, 0),
            2,
            tipLength=0.3,
        )

    # Draw arrows from center for right hand
    if result.right_hand:
        center_x = int(result.right_hand.center_x * width)
        center_y = int(result.right_hand.center_y * height)

        # Draw distal vector (red)
        distal_end_x = int(
            (result.right_hand.center_x + result.right_hand.distal_x) * width
        )
        distal_end_y = int(
            (result.right_hand.center_y + result.right_hand.distal_y) * height
        )
        cv2.arrowedLine(
            frame,
            (center_x, center_y),
            (distal_end_x, distal_end_y),
            (0, 0, 255),
            2,
            tipLength=0.3,
        )

        # Draw lateral vector (magenta)
        lateral_end_x = int(
            (result.right_hand.center_x + result.right_hand.lateral_x) * width
        )
        lateral_end_y = int(
            (result.right_hand.center_y + result.right_hand.lateral_y) * height
        )
        cv2.arrowedLine(
            frame,
            (center_x, center_y),
            (lateral_end_x, lateral_end_y),
            (255, 0, 255),
            2,
            tipLength=0.3,
        )


def filter_detections(
    detections: list[HandDetectionResult | None],
    filter_func,
    window_size: int,
    lookahead: int,
) -> list[HandDetectionResult | None]:
    """
    Apply a single filter to all frames in the detection sequence.

    Args:
        detections: Full list of detection results
        filter_func: Filter function that takes (window, window_size, lookahead)
        window_size: Total window size (M)
        lookahead: Number of lookahead frames (N)

    Returns:
        Filtered detection results for all frames
    """
    current_idx = window_size - lookahead - 1

    # Build initial window for frame 0
    window = []
    for j in range(window_size):
        window_idx = -(window_size - lookahead - 1) + j
        if 0 <= window_idx < len(detections):
            window.append(detections[window_idx])
        else:
            window.append(None)

    # Process each frame, sliding the window
    for i in range(len(detections)):
        # Apply filter to current window
        filtered_window = filter_func(window, window_size, lookahead)

        # Extract the filtered result for the current frame
        detections[i] = filtered_window[current_idx]

        # Slide window: remove first element, add next element
        if i + 1 < len(detections):
            window.pop(0)
            next_idx = i + lookahead + 1
            if next_idx < len(detections):
                window.append(detections[next_idx])
            else:
                window.append(None)


def process_video(
    video_path: Path, output_path: Path = None, window_size: int = 5, lookahead: int = 2
) -> tuple[Path, list[HandDetectionResult | None], float]:
    """
    Process entire video and draw hand arrows on all frames with temporal filtering.

    Args:
        video_path: Path to input video file
        output_path: Path to save output video (default: data/output/<input_filename>)
        window_size: Size of detection window (M)
        lookahead: Number of lookahead frames (N)

    Returns:
        Tuple of (output video path, detections list, fps)
    """
    if output_path is None:
        output_dir = Path("data/output")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / (video_path.stem + '.mp4')

    # Load hand landmarker
    landmarker = load_hand_landmarker()

    # Open input video
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Open output container (H.264/MP4 via PyAV for browser compatibility)
    container = av.open(str(output_path), 'w')
    stream = container.add_stream('libx264', rate=int(round(fps)))
    stream.width = width
    stream.height = height
    stream.pix_fmt = 'yuv420p'
    stream.options = {'movflags': '+faststart', 'crf': '23', 'preset': 'fast', 'g': '1', 'bf': '0'}

    try:
        # Pass 1: Read all frames and perform detection
        frames = []
        detections = []
        frame_count = 0

        print(f"Pass 1: Detecting hands in all frames...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Calculate timestamp in milliseconds
            timestamp_ms = int(frame_count * 1000 / fps)

            # Detect hands
            result = detect_hands(frame, landmarker, timestamp_ms)

            frames.append(frame)
            detections.append(result)
            frame_count += 1

        print(f"Detected hands in {frame_count} frames")

        # Pass 2: Apply filters to full detection sequence
        print(f"Pass 2: Applying filters to detection sequence...")
        filter_detections(detections, fix_handedness, window_size, lookahead)
        filter_detections(detections, interpolate, window_size, lookahead)

        # Pass 3: Draw arrows and write output frames
        print(f"Pass 3: Drawing arrows and writing output video...")
        for i in range(len(frames)):
            # Draw arrows using filtered detection
            draw_hand_arrows(frames[i], detections[i])

            # Write frame
            av_frame = av.VideoFrame.from_ndarray(frames[i], format='bgr24')
            for packet in stream.encode(av_frame):
                container.mux(packet)

        # Flush encoder
        for packet in stream.encode():
            container.mux(packet)
    finally:
        cap.release()
        container.close()
        landmarker.close()

    return output_path, detections, fps
