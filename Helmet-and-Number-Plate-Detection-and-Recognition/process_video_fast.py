"""
Optimized helmet detection using YOLOv8 for maximum performance.
Designed for RTX 3060 GPU acceleration.
"""
import cv2
import numpy as np
import sys
import os
import argparse
from pathlib import Path
import time

# GPU Configuration for TensorFlow (must be set BEFORE importing tensorflow)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce TensorFlow logging
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN custom operations

# Import TensorFlow Keras (use exact same import as source.py)
from tensorflow.keras.models import load_model
import tensorflow as tf

# Configure GPU memory growth
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU acceleration enabled: {len(gpus)} GPU(s) detected")
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")

from ultralytics import YOLO


class OptimizedHelmetDetector:
    """Optimized helmet detection using YOLOv8 + CNN classifier."""

    def __init__(self, yolo_model_path='yolov8n.pt', helmet_model_path='helmet-nonhelmet_cnn.h5'):
        """
        Initialize detector with models.

        Args:
            yolo_model_path: Path to YOLOv8 model (use yolov8n.pt for speed)
            helmet_model_path: Path to helmet classification CNN model
        """
        print("Loading models...")

        # Load YOLOv8 for vehicle/person detection
        self.yolo = YOLO(yolo_model_path)

        # Configure YOLOv8 for speed
        self.yolo.overrides['verbose'] = False

        # Load helmet CNN classifier (use exact same method as source.py)
        self.helmet_model = load_model(helmet_model_path)

        # Pre-compile model with sample input for faster first inference
        dummy_input = np.zeros((1, 224, 224, 3), dtype=np.float32)
        try:
            _ = self.helmet_model.predict(dummy_input, verbose=0)
        except Exception as e:
            print(f"Warning: Could not pre-compile model: {e}")

        print("Models loaded successfully!")

        # Detection classes (COCO dataset)
        self.motorcycle_class = 3
        self.bicycle_class = 1
        self.person_class = 0

    def detect_vehicles(self, frame, conf_threshold=0.3):
        """
        Detect motorcycles and bicycles using YOLOv8.

        Args:
            frame: Input frame
            conf_threshold: Confidence threshold for detections

        Returns:
            List of detections with bboxes and classes
        """
        results = self.yolo.predict(
            frame,
            conf=conf_threshold,
            classes=[self.motorcycle_class, self.bicycle_class],
            device=0,  # Use GPU
            verbose=False,
            stream=False
        )

        detections = []
        if len(results) > 0:
            result = results[0]
            boxes = result.boxes

            for box in boxes:
                bbox = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                detections.append({
                    'bbox': bbox,
                    'confidence': conf,
                    'class': cls
                })

        return detections

    def classify_helmets_batch(self, frame, detections):
        """
        Classify helmets for all detected vehicles in batch.

        Args:
            frame: Input frame
            detections: List of vehicle detections

        Returns:
            List of helmet predictions (0=helmet, 1=no helmet)
        """
        if not detections:
            return []

        # Extract helmet ROIs
        helmet_rois = []
        valid_detections = []

        for det in detections:
            x1, y1, x2, y2 = det['bbox']

            # Extract upper portion for helmet detection
            helmet_height = (y2 - y1) // 4
            helmet_roi = frame[y1:y1+helmet_height, x1:x2]

            if helmet_roi.shape[0] > 0 and helmet_roi.shape[1] > 0:
                # Resize to model input size
                helmet_roi = cv2.resize(helmet_roi, (224, 224))
                helmet_roi = helmet_roi.astype('float32') / 255.0
                helmet_rois.append(helmet_roi)
                valid_detections.append(det)

        if not helmet_rois:
            return []

        # Batch predict for all helmets at once (much faster!)
        helmet_batch = np.array(helmet_rois)
        predictions = self.helmet_model.predict(helmet_batch, verbose=0)
        helmet_status = [int(pred[0]) for pred in predictions]

        return helmet_status


def process_video(video_path, output_path=None, detector=None,
                 conf_threshold=0.3, frame_skip=1, show_display=True,
                 save_video=True):
    """
    Process video with optimized helmet detection.

    Args:
        video_path: Path to input video
        output_path: Path to save output video (optional)
        detector: OptimizedHelmetDetector instance
        conf_threshold: Detection confidence threshold
        frame_skip: Process every Nth frame (1=all frames)
        show_display: Show live preview window
        save_video: Save output video
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found")
        return

    if detector is None:
        detector = OptimizedHelmetDetector()

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\nVideo: {width}x{height} @ {fps} FPS, {total_frames} frames")
    print(f"Processing every {frame_skip} frame(s)")

    # Setup video writer
    video_writer = None
    if save_video:
        if output_path is None:
            output_path = str(Path(video_path).stem) + "_processed.mp4"

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Output: {output_path}")

    print("\nProcessing...")
    if show_display:
        print("Press 'q' to quit, 'p' to pause/resume")

    frame_count = 0
    processed_count = 0
    paused = False
    start_time = time.time()

    # Cache last detection results for skipped frames
    last_detections = []
    last_helmet_status = []

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Process frame or use cached results
                if frame_count % frame_skip == 0:
                    # Detect vehicles
                    detections = detector.detect_vehicles(frame, conf_threshold)

                    # Classify helmets in batch
                    helmet_status = detector.classify_helmets_batch(frame, detections)

                    # Cache for skipped frames
                    last_detections = detections
                    last_helmet_status = helmet_status
                    processed_count += 1
                else:
                    # Use cached results
                    detections = last_detections
                    helmet_status = last_helmet_status

                # Draw results
                for i, det in enumerate(detections):
                    x1, y1, x2, y2 = det['bbox']
                    has_helmet = helmet_status[i] == 0 if i < len(helmet_status) else None

                    # Draw bounding box
                    color = (0, 255, 0) if has_helmet else (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Draw label
                    if has_helmet is not None:
                        label = 'Helmet' if has_helmet else 'No Helmet'
                        label_color = (0, 255, 0) if has_helmet else (0, 0, 255)
                        cv2.putText(frame, label, (x1, y1 - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color, 2)

                # Add frame info
                elapsed = time.time() - start_time
                actual_fps = frame_count / elapsed if elapsed > 0 else 0
                progress = (frame_count / total_frames * 100) if total_frames > 0 else 0

                info_text = f"Frame: {frame_count}/{total_frames} ({progress:.1f}%) | FPS: {actual_fps:.1f}"
                cv2.putText(frame, info_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Save frame
                if video_writer:
                    video_writer.write(frame)

                # Display
                if show_display:
                    cv2.imshow('Helmet Detection (Optimized)', frame)

                # Progress update
                if frame_count % 30 == 0:
                    print(f"Progress: {frame_count}/{total_frames} ({progress:.1f}%) - {actual_fps:.1f} FPS", end='\r')

            # Handle keyboard input
            if show_display:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\nStopped by user")
                    break
                elif key == ord('p'):
                    paused = not paused
                    print("\nPaused" if paused else "\nResumed")
            else:
                # Small delay to prevent CPU spinning
                time.sleep(0.001)

    finally:
        # Cleanup
        cap.release()
        if video_writer:
            video_writer.release()
        if show_display:
            cv2.destroyAllWindows()

    # Final stats
    elapsed = time.time() - start_time
    print(f"\n\nProcessing complete!")
    print(f"  Total frames: {frame_count}")
    print(f"  Processed frames: {processed_count}")
    print(f"  Time elapsed: {elapsed:.1f}s")
    print(f"  Average FPS: {frame_count/elapsed:.1f}")
    if save_video:
        print(f"  Output saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Optimized helmet detection using YOLOv8 + GPU acceleration'
    )
    parser.add_argument('video', help='Path to input video')
    parser.add_argument('-o', '--output', help='Path to output video')
    parser.add_argument('-y', '--yolo-model', default='yolov8n.pt',
                       help='YOLOv8 model path (default: yolov8n.pt)')
    parser.add_argument('-m', '--helmet-model', default='helmet-nonhelmet_cnn.h5',
                       help='Helmet CNN model path')
    parser.add_argument('-c', '--conf', type=float, default=0.3,
                       help='Detection confidence threshold (default: 0.3)')
    parser.add_argument('-s', '--skip', type=int, default=1,
                       help='Process every Nth frame (default: 1=all frames)')
    parser.add_argument('--no-display', action='store_true',
                       help='Disable display window')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save output video')

    args = parser.parse_args()

    # Initialize detector
    detector = OptimizedHelmetDetector(args.yolo_model, args.helmet_model)

    # Process video
    process_video(
        video_path=args.video,
        output_path=args.output,
        detector=detector,
        conf_threshold=args.conf,
        frame_skip=args.skip,
        show_display=not args.no_display,
        save_video=not args.no_save
    )


if __name__ == "__main__":
    main()
