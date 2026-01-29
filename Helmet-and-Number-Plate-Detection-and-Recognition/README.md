# Helmet and Number Plate Detection and Recognition

A Streamlit-based application for detecting helmets, bikes, and recognizing number plates in video streams. It uses the YOLOv3 object detection model for detecting bikes and helmets, a CNN model for helmet classification, and recognizes number plates in real-time.

## Overview

Motorcycle accidents have been rapidly growing throughout the years in many countries. This system proposes an automated approach for detecting motorcyclists who do not wear a helmet and retrieving their vehicle's number plate. The deep learning pipeline uses CNN (Convolutional Neural Network) to recognize specific objects in videos, live images, or feeds.

## Installation

1. Clone this repository to your local machine.

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the required model files and place them in the project root directory:

   | File | Description | Download |
   |------|-------------|----------|
   | `yolov3-custom_7000.weights` | YOLOv3 custom-trained weights | [Google Drive](https://drive.google.com/file/d/10-dpvF2yw9VkJmYFCphEa0nSqqZdSGie/view?usp=drive_link) |
   | `helmet-nonhelmet_cnn.h5` | Helmet detection CNN model | [Google Drive](https://drive.google.com/file/d/1eXbPVcugGD2a3z_e2Jd2GhlSU_ZPBj4J/view?usp=drive_link) |
   | `yolov8n.pt` | YOLOv8 nano model | [Google Drive](https://drive.google.com/file/d/1HsjlPCvE6xVmJpKHvyOmTuqubuxaO5QA/view?usp=drive_link) |

## Usage

1. Run the Streamlit app:
   ```bash
   streamlit run source.py
   ```

2. Use the file uploader to select a video file (MP4 or AVI) to process.

3. The app displays the video with real-time detections of bikes and helmets. Riders are labeled as "Helmet" or "No Helmet" based on the CNN model's prediction. Number plates, if present, are also recognized and displayed.

4. You can pause, resume, and navigate through the video using the app's interface.

## File Structure

- `source.py` -- Main Streamlit app for helmet, bike, and number plate detection
- `process_video.py` -- Batch video processing script
- `process_video_fast.py` -- GPU-accelerated video processing using YOLOv8
- `requirements.txt` -- Python dependencies
- `yolov3-custom.cfg` -- YOLOv3 custom model configuration
- `yolov3-custom_7000.weights` -- YOLOv3 custom-trained weights (download above)
- `helmet-nonhelmet_cnn.h5` -- Helmet detection CNN model (download above)
- `yolov8n.pt` -- YOLOv8 nano model (download above)

## Acknowledgements

- [YOLOv3](https://pjreddie.com/darknet/yolo/) for object detection
- The helmet detection model is a CNN-based model for classifying helmet usage on bike riders
- Number plate recognition is performed in real-time using OCR
- Built with [Streamlit](https://streamlit.io/) for the web interface
