# Lane Violation Detection System

A computer vision system that detects lane violations (non-truck/bus vehicles in designated truck/bus lanes) from video or single images, with speed estimation for video mode and live preview.

## Features

- **Dual Mode Operation**: Video mode (full pipeline with tracking and speed estimation) and image mode (single image processing)
- **YOLO26 Detection**: Pretrained vehicle detection (car, motorcycle, bus, truck)
- **Multi-Object Tracking**: Stable track IDs across frames using IoU-based tracking
- **Speed Estimation**: Homography-based pixel-to-world conversion with EMA smoothing
- **Lane Violation Detection**: Configurable truck/bus lane with dwell time threshold
- **Live Preview**: Real-time visualization with OpenCV
- **Event Logging**: JSON output for violation events

## Installation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Download the required model and video files:

   | File | Description | Download |
   |------|-------------|----------|
   | `yolo26s.pt` | YOLO26s detection model | Auto-downloaded on first run |
   | `footage/siteA/video.mp4` | Site A footage | [Google Drive](https://drive.google.com/file/d/1COFa6QTygleyEdgwJbenrdMfixiseS0B/view?usp=drive_link) |
   | `footage/siteB/video.mp4` | Site B footage | [Google Drive](https://drive.google.com/file/d/1y4nnJWjvT9CoA3cLV-B5wkTZRlkzXPyk/view?usp=drive_link) |
   | `runs/overlays/output.mp4` | Site A output (YOLO26s) | [Google Drive](https://drive.google.com/file/d/1sA_dKWz9IWkxcSVOk9L1j2dp99wZ0D56/view?usp=drive_link) |
   | `runs/overlays/outputB.mp4` | Site B output (YOLO26s) | [Google Drive](https://drive.google.com/file/d/1tSGEkty3x0fOID6DsyhcaP-PESb0ek4D/view?usp=drive_link) |

   Place video files in their respective folders as shown in the project structure below.

## Project Structure

```
lane-prototype/
├── src/
│   ├── detect.py           # YOLO26 vehicle detection
│   ├── track.py            # Multi-object tracking
│   ├── calibrate.py        # Camera calibration
│   ├── speed.py            # Speed estimation
│   ├── rules.py            # Lane violation logic
│   ├── overlay.py          # Visualization
│   ├── main.py             # Video processing
│   └── process_image.py    # Image processing
├── configs/
│   ├── detector_yolo26s.yaml
│   └── tracker_bytetrack.yaml
├── footage/
│   ├── siteA/
│   │   ├── video.mp4
│   │   └── config.yaml     # Site-specific config
│   └── siteB/
│       ├── video.mp4
│       └── config.yaml
├── runs/
│   ├── overlays/           # Output videos
│   └── images/             # Output images
└── events/
    └── logs/               # Violation event JSONs
```

## Configuration

### Site Configuration (`footage/siteA/config.yaml`)

```yaml
fps_override: null

homography:
  image_points: [[100, 400], [540, 400], [640, 300], [0, 300]]
  world_points: [[0, 0], [10, 0], [10, 5], [0, 5]]

truck_bus_lane_rect: { x: 820, y: 300, w: 220, h: 380 }

violation:
  dwell_frames: 10
  classes_truck_ok: ["truck", "bus"]

speed:
  smoothing: "ema"
  ema_alpha: 0.2
  min_pixels_per_sec: 3
  report_every_n_frames: 3

overlay:
  draw_speed: true
  draw_lane_rect: true
  draw_track_ids: true
  show_live_preview: true
```

## Usage

### Video Mode

Process a video with tracking, speed estimation, and violation detection:

```bash
python -m src.main --config footage/siteA/config.yaml --video footage/siteA/video.mp4 --output runs/overlays/output.mp4
```

### Image Mode

Process a single image for instant violation detection:

```bash
python -m src.process_image \
  --config footage/siteA/config.yaml \
  --image footage/siteA/frame.jpg \
  --output runs/images/frame_annotated.jpg
```

### Optional Arguments

- `--detector-config`: Custom detector config (default: `configs/detector_yolo26s.yaml`)
- `--tracker-config`: Custom tracker config (default: `configs/tracker_bytetrack.yaml`, video only)
- `--no-events`: Skip JSON event logging (image mode only)

## Lane Configuration Tool

Define the truck/bus lane rectangle interactively:

```bash
python configure_lane.py --image footage/siteA/video.mp4 --config footage/siteA/config.yaml
```

1. Click and drag to draw a rectangle around the truck/bus lane
2. Press **s** to save, **r** to reset, **q** to quit

## Camera Calibration

For accurate speed estimation, calibrate the camera by identifying 4 points on the road plane and their real-world coordinates in meters:

```yaml
homography:
  image_points: [[100, 400], [540, 400], [640, 300], [0, 300]]  # Pixels
  world_points: [[0, 0], [10, 0], [10, 5], [0, 5]]              # Meters
```

## References

- **YOLO26**: Ultralytics (2026) - https://docs.ultralytics.com/models/yolo26/
- **Homography Calibration**: Dubska et al. (2014) - BMVC
- **Speed Estimation**: Sochor et al. (2017) - IEEE TITS
- **Tracking**: IoU-based association with track buffering

