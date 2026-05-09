from pathlib import Path
from typing import Optional

import typer

from .analysis import analyze
from .models import download_model
from .plot import plot_boxes, plot_violins
from .tracker import process_video

app = typer.Typer()


@app.command()
def download():
    """Download MediaPipe hand landmarker model."""
    try:
        model_path = download_model("hand_landmarker")
        typer.echo(f"Model downloaded successfully to {model_path}")
    except Exception as e:
        typer.echo(f"Error downloading model: {e}", err=True)
        raise typer.Exit(1)


def track_video(
    video_path: Path,
    output_path: Path,
    output_dir: Path,
    borderless: bool = True,
    window_size: int = 10,
    lookahead: int = 6,
):
    """Full tracking pipeline: detect hands, analyze, and generate plot."""
    result_path, detections, fps = process_video(video_path, output_path, window_size, lookahead)
    print(f"Processed video saved to {result_path}")
    df = analyze(detections, fps)
    suffix = "_marginless" if borderless else "_boxes"
    boxes_path = output_dir / f"{output_path.stem}{suffix}.png"
    plot_boxes(df, boxes_path, borderless=borderless)
    print(f"Boxes plot saved to {boxes_path}")
    violin_path = output_dir / f"{output_path.stem}_violin.png"
    plot_violins(df, violin_path, borderless=borderless)
    print(f"Violin plot saved to {violin_path}")


@app.command()
def track(
    video_path: Path = typer.Argument(..., help="Path to input video file"),
    output_path: Path = typer.Option(
        None, "--output", "-o", help="Path to output video file"
    ),
    output_dir: Path = typer.Option(
        Path("data/output"),
        "--output-dir",
        "-d",
        help="Output directory for video and plot",
    ),
    window_size: int = typer.Option(
        10, "--window-size", "-m", help="Detection window size (M)"
    ),
    lookahead: int = typer.Option(6, "--lookahead", "-n", help="Lookahead frames (N)"),
    borderless: bool = typer.Option(
        False, "--borderless", "-b", help="Generate borderless plot for viewer mode"
    ),
):
    """Track hands in video and draw arrows showing hand orientation."""
    try:
        if output_path is None:
            output_path = output_dir / f"{video_path.stem}.mp4"
        track_video(video_path, output_path, output_dir, borderless, window_size, lookahead)
    except Exception as e:
        typer.echo(f"Error processing video: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def serve(
    port: int = typer.Option(
        8000, "--port", "-p", envvar="BANDOGRAM_PORT", help="Port to listen on"
    ),
    host: str = typer.Option(
        "127.0.0.1", "--host", "-H", envvar="BANDOGRAM_HOST", help="Address to listen on"
    ),
    data_dir: Optional[Path] = typer.Option(
        None,
        "--data-dir",
        "-d",
        envvar="BANDOGRAM_DATA_DIR",
        help="Data directory (default: ./data)",
    ),
    open_browser: bool = typer.Option(
        True, "--open/--no-open", envvar="BANDOGRAM_OPEN", help="Open browser on start"
    ),
    corpus_dir: Optional[Path] = typer.Option(
        None, "--corpus", help="Read-only corpus video directory"
    ),
    corpus_db: Optional[Path] = typer.Option(
        None, "--corpus-db", help="Sign database file"
    ),
):
    """Start the viewer web server."""
    import os
    import threading
    import webbrowser

    import uvicorn

    if (corpus_dir is None) != (corpus_db is None):
        typer.echo(
            "Error: --corpus and --corpus-db must be provided together", err=True
        )
        raise typer.Exit(1)

    if data_dir:
        os.environ["BANDOGRAM_DATA_DIR"] = str(data_dir.resolve())
    if corpus_dir:
        os.environ["BANDOGRAM_CORPUS_DIR"] = str(corpus_dir.resolve())
        os.environ["BANDOGRAM_CORPUS_DB"] = str(corpus_db.resolve())

    if open_browser:
        url = f"http://localhost:{port}"
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    uvicorn.run("bandogram.server:app", host=host, port=port)


def main() -> None:
    app()
