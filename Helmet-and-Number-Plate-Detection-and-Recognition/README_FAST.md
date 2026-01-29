# Optimized Helmet Detection (YOLOv8 + GPU)

High-performance helmet detection optimized for RTX 3060 GPU.

## Key Improvements

### Speed Optimizations:
1. **YOLOv8 instead of YOLOv3** - 3-5x faster inference
2. **Single forward pass** - Fixed 3x redundant YOLO calls
3. **Batch helmet classification** - Process all helmets at once
4. **GPU acceleration** - Full CUDA support for both YOLO and CNN
5. **Frame skipping option** - Process every Nth frame for even faster speed
6. **Optimized display** - Optional headless mode

### Expected Performance:
- **Old version**: ~5-10 FPS
- **New version**: ~30-60+ FPS (depending on video resolution and detections)

## Installation

### 1. Install PyTorch with CUDA support:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 2. Install other dependencies:
```bash
pip install -r requirements_fast.txt
```

### 3. Download YOLOv8 model (first run will auto-download):
The script uses `yolov8n.pt` (nano) by default for maximum speed.
For better accuracy, you can use:
- `yolov8s.pt` (small)
- `yolov8m.pt` (medium)
- Or a custom trained YOLOv8 model for helmet detection

## Usage

### Basic usage (fastest):
```bash
python process_video_fast.py video.mp4
```

### With custom output path:
```bash
python process_video_fast.py video.mp4 -o output.mp4
```

### Process every 2 frames (2x faster):
```bash
python process_video_fast.py video.mp4 --skip 2
```

### Headless mode (no display, fastest):
```bash
python process_video_fast.py video.mp4 --no-display
```

### Custom YOLOv8 model:
```bash
python process_video_fast.py video.mp4 -y custom_yolov8.pt
```

### All options:
```bash
python process_video_fast.py video.mp4 \
    -o output.mp4 \
    -y yolov8s.pt \
    -c 0.4 \
    --skip 1 \
    --no-display
```

## Command-line Arguments

- `video` - Input video path (required)
- `-o, --output` - Output video path (optional)
- `-y, --yolo-model` - YOLOv8 model path (default: yolov8n.pt)
- `-m, --helmet-model` - Helmet CNN model path (default: helmet-nonhelmet_cnn.h5)
- `-c, --conf` - Detection confidence threshold (default: 0.3)
- `-s, --skip` - Process every Nth frame (default: 1)
- `--no-display` - Disable preview window
- `--no-save` - Don't save output video (just display)

## Keyboard Controls (when display enabled)

- `q` - Quit
- `p` - Pause/Resume

## Performance Tips

1. **Use smaller YOLOv8 model**: `yolov8n.pt` is fastest, `yolov8s.pt` is good balance
2. **Enable frame skipping**: `--skip 2` or `--skip 3` for 2-3x speed boost
3. **Disable display**: `--no-display` saves ~10-20% processing time
4. **Reduce video resolution**: Pre-process video to 720p or 1080p if it's 4K
5. **Close other GPU applications**: Free up VRAM for better performance

## GPU Requirements

- NVIDIA GPU with CUDA support (RTX 3060 recommended)
- CUDA 11.8 or later
- 6GB+ VRAM recommended

## Troubleshooting

### "No GPU detected"
- Install PyTorch with CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu118`
- Check CUDA installation: `nvidia-smi`

### Slow performance
- Try smaller model: `-y yolov8n.pt`
- Enable frame skipping: `--skip 2`
- Reduce video resolution
- Close other applications using GPU

### Out of memory
- Use smaller YOLOv8 model (yolov8n.pt)
- Reduce batch size (modify code if needed)
- Process lower resolution video

## Comparison with Original

| Feature | Original (YOLOv3) | Optimized (YOLOv8) |
|---------|-------------------|-------------------|
| Model | YOLOv3 + CNN | YOLOv8 + CNN |
| Forward passes | 3 per frame | 1 per frame |
| Helmet inference | Sequential | Batched |
| GPU support | Partial | Full |
| Typical FPS | 5-10 | 30-60+ |
| Speedup | 1x | 3-6x |

## Next Steps

For even better performance, consider:
1. Training a custom YOLOv8 model that detects helmets directly (no separate CNN needed)
2. Converting models to ONNX/TensorRT for maximum speed
3. Using YOLOv8n-pose for rider pose estimation
