import cv2
import numpy as np
import sys
import os
import imutils
from tensorflow.keras.models import load_model

def main():
    if len(sys.argv) < 2:
        print("Usage: python process_video.py <video_path> [output_path]")
        print("Example: python process_video.py video.mp4")
        print("Example: python process_video.py video.mp4 output.mp4")
        sys.exit(1)

    video_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None

    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found")
        sys.exit(1)

    print("Loading models...")

    # Load YOLO model
    net = cv2.dnn.readNet("yolov3-custom_7000.weights", "yolov3-custom.cfg")
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

    # Define mask values for each YOLO layer
    mask1 = [0, 1, 2]
    mask2 = [3, 4, 5]
    mask3 = [6, 7, 8]

    # Load helmet detection model
    model = load_model('helmet-nonhelmet_cnn.h5')
    print('Models loaded successfully!')

    # Open video
    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        print("Error: Could not open video file.")
        sys.exit(1)

    # Get video properties
    fps = int(video.get(cv2.CAP_PROP_FPS))
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    # Setup video writer if output path is provided
    video_writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # Will set width/height after first frame is processed
        video_writer_initialized = False

    print(f"Processing video: {video_path}")
    print(f"Total frames: {total_frames}, FPS: {fps}")
    if output_path:
        print(f"Output will be saved to: {output_path}")
    print("Press 'q' to quit, 'p' to pause/resume")

    frame_count = 0
    paused = False

    while True:
        if not paused:
            ret, frame = video.read()

            if not ret:
                print("\nVideo processing completed!")
                break

            frame_count += 1

            # Resize frame
            frame = imutils.resize(frame, height=500)
            height, width = frame.shape[:2]

            # Initialize video writer with actual frame dimensions
            if output_path and not video_writer_initialized:
                video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                video_writer_initialized = True

            # YOLO detection
            blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
            net.setInput(blob)

            # Specify the correct mask for the YOLO layer
            if mask1:
                outs = [net.forward("yolo_82"), net.forward("yolo_94"), net.forward("yolo_106")]
            elif mask2:
                outs = [net.forward("yolo_89"), net.forward("yolo_101"), net.forward("yolo_113")]
            elif mask3:
                outs = [net.forward("yolo_96"), net.forward("yolo_108"), net.forward("yolo_120")]

            confidences = []
            boxes = []
            classIds = []

            for out in outs:
                for detection in out:
                    scores = detection[5:]
                    class_id = np.argmax(scores)
                    confidence = scores[class_id]
                    if confidence > 0.3:
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)
                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        classIds.append(class_id)

            indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

            for i in range(len(boxes)):
                if i in indexes:
                    x, y, w, h = boxes[i]
                    if classIds[i] == 0:  # bike
                        helmet_roi = frame[max(0, y):max(0, y) + max(0, h) // 4, max(0, x):max(0, x) + max(0, w)]
                        if helmet_roi.shape[0] > 0 and helmet_roi.shape[1] > 0:
                            helmet_roi = cv2.resize(helmet_roi, (224, 224))
                            helmet_roi = np.array(helmet_roi, dtype='float32')
                            helmet_roi = helmet_roi.reshape(1, 224, 224, 3)
                            helmet_roi = helmet_roi / 255.0
                            prediction = int(model.predict(helmet_roi, verbose=0)[0][0])
                            if prediction == 0:
                                frame = cv2.putText(frame, 'Helmet', (x, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                                    (0, 255, 0), 2)
                            else:
                                frame = cv2.putText(frame, 'No Helmet', (x, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                                    (0, 0, 255), 2)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Add progress info
            progress_text = f"Frame: {frame_count}/{total_frames}"
            cv2.putText(frame, progress_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Write frame if output is enabled
            if video_writer:
                video_writer.write(frame)

            # Display frame
            cv2.imshow('Helmet Detection', frame)

            # Print progress
            if frame_count % 30 == 0:
                print(f"Progress: {frame_count}/{total_frames} ({100*frame_count/total_frames:.1f}%)", end='\r')

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\nStopped by user")
            break
        elif key == ord('p'):
            paused = not paused
            print("\nPaused" if paused else "\nResumed")

    # Cleanup
    video.release()
    if video_writer:
        video_writer.release()
        print(f"\nOutput saved to: {output_path}")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
