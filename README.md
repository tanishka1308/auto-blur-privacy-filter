# Auto-Blur Privacy Filter

A real-time video privacy filter built with OpenCV and Ultralytics YOLO (`yolo26n.pt`). It detects people and cell phones in live webcam feeds or video files and automatically obscures them using either Gaussian blur or pixelation.

## Features

- **Real-time Object Detection**: Uses `yolo26n.pt` via `ultralytics` with a confidence threshold of `0.45` to detect COCO classes `0` (`person`) and `67` (`cell phone`).
- **Dual Anonymization Modes**:
  - **Gaussian Blur** (default): Smoothly blurs detected regions (`kernel_size=61` in `main.py`).
  - **Pixelation**: Applies a mosaic block effect (`blocks=12` in `main.py`), with automatic fallback to Gaussian blur for regions smaller than the block size.
- **Interactive Controls**: Toggle between Gaussian blur and pixelation on the fly with an on-screen mode indicator.
- **Optional Video Export**: Supports saving the processed output stream as an `.mp4` file (`mp4v` codec).

## Project Structure

```text
auto-blur-privacy-filter/
├── main.py          # Video capture loop, YOLO inference, HUD overlay, and output writer
├── blur_utils.py    # Gaussian blur and pixelation helper functions
└── yolo26n.pt       # YOLO model weights
```

## Requirements

- Python 3.10+ (uses `str | None` union type hints)
- `opencv-python`
- `ultralytics`
- `numpy`

## Installation

1. Create and activate a virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   On macOS/Linux:

   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

2. Install the required dependencies:

   ```bash
   pip install opencv-python ultralytics numpy
   ```

## Usage

### Run with Webcam (Default)

```bash
python main.py
```

This runs `run_privacy_filter(source=0)` using your default camera and opens the **Auto-Blur Privacy Filter** preview window.

### Process a Video File or Save Output

You can import and call `run_privacy_filter` directly from Python with a custom video source and/or output path:

```python
from main import run_privacy_filter

# Process an existing video and save the anonymized result
run_privacy_filter(source="input.mp4", output_path="output.mp4")
```

- `source`: OpenCV `VideoCapture` source (`0` for default webcam, camera index, or path to a video file).
- `output_path`: Optional path (e.g., `"output.mp4"`) to write the processed video using the input FPS (or `30.0` if unavailable) and dimensions.

### Keyboard Controls

While the preview window is focused:

- **`m`**: Toggle between **Gaussian Blur** and **Pixelation** modes.
- **`q`**: Quit and release video resources.

## Customization

- **Target classes & confidence**: Edit `target_classes = {0, 67}` and `conf=0.45` in `main.py`.
- **Blur intensity**: Adjust `kernel_size` in `apply_gaussian_blur` (`blur_utils.py` / `main.py`).
- **Pixelation granularity**: Adjust `blocks` in `apply_pixelation` (`blur_utils.py` / `main.py`).
