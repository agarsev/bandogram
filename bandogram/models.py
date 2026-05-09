from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import requests
import typer
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


@dataclass
class HandPosition:
    """Position of a single hand with center point and orientation vectors."""

    center_x: float
    center_y: float
    distal_x: float
    distal_y: float
    lateral_x: float
    lateral_y: float
    # Finger landmarks projected onto distal/lateral vectors
    # Each finger is a list of (distal_coord, lateral_coord) tuples from tip to base
    # None for missing landmarks
    thumb: list[tuple[float, float] | None] = None
    index: list[tuple[float, float] | None] = None
    middle: list[tuple[float, float] | None] = None
    ring: list[tuple[float, float] | None] = None
    pinky: list[tuple[float, float] | None] = None


@dataclass
class HandDetectionResult:
    """Result of hand detection containing left and right hand positions."""

    left_hand: HandPosition | None
    right_hand: HandPosition | None


MODEL_URLS = {
    "hand_landmarker": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
}


def get_models_dir() -> Path:
    """Get the models directory, creating it if it doesn't exist."""
    models_dir = Path("data/models")
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def download_model(model_name: str, force: bool = False) -> Path:
    """Download a MediaPipe model if it doesn't exist."""
    if model_name not in MODEL_URLS:
        raise ValueError(f"Unknown model: {model_name}")

    models_dir = get_models_dir()
    model_path = models_dir / f"{model_name}.task"

    if model_path.exists() and not force:
        typer.echo(f"Model {model_name} already exists at {model_path}")
        return model_path

    typer.echo(f"Downloading {model_name} model...")

    url = MODEL_URLS[model_name]
    response = requests.get(url, stream=True)
    response.raise_for_status()

    with open(model_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    typer.echo(f"Downloaded {model_name} to {model_path}")
    return model_path


def load_hand_landmarker(model_path: Path = None) -> vision.HandLandmarker:
    """Load the MediaPipe hand landmarker model for video processing."""
    if model_path is None:
        model_path = download_model("hand_landmarker")

    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return vision.HandLandmarker.create_from_options(options)
