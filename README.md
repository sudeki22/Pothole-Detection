# Pothole Detection from Dashcam Video

## 1. Project Overview

This project aims to detect potential potholes and road surface irregularities from dashcam images and videos using classical image processing techniques.

The system processes road images and video frames, identifies candidate regions, and marks potential potholes using green bounding boxes.

## 2. Technologies Used

- Python
- OpenCV
- NumPy
- Matplotlib

## 3. Image Processing Pipeline

The proposed system follows these steps:

1. **Grayscale Conversion:** Converts input images into grayscale.
2. **CLAHE:** Enhances local image contrast.
3. **Gaussian Blur:** Reduces image noise.
4. **Canny Edge Detection:** Extracts road surface edges.
5. **Region of Interest (ROI):** Focuses processing on the road area.
6. **Morphological Closing:** Connects nearby edge regions.
7. **Contour Detection:** Identifies candidate regions.
8. **Bounding Box Merging:** Combines nearby candidate regions.
9. **Visualization:** Displays potential potholes with green bounding boxes.

## 4. Video Processing

The system processes dashcam video frame by frame and generates an output video containing the detected candidate regions.

The output video is saved as:

`dataset/output/detected_potholes.mp4`

## 5. Evaluation

Twenty video frames were extracted and manually annotated to evaluate the detection system.

The evaluation uses:

- True Positives (TP)
- False Positives (FP)
- False Negatives (FN)
- Precision
- Recall
- F1-score

The current experimental evaluation produced:

- TP: 0
- FP: 42
- FN: 34
- Precision: 0.0000
- Recall: 0.0000
- F1-score: 0.0000

These results indicate that the current contour-based detection method needs further improvement in matching detected regions with manually annotated potholes.

## 6. Project Limitations

- Road cracks and shadows may cause false detections.
- Water-filled potholes can be difficult to distinguish from other dark road regions.
- The current approach relies on handcrafted image processing techniques rather than a trained deep learning model.
- Detection performance depends on lighting, road texture, and image quality.

## 7. How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Place the dashcam video at:

`dataset/input/road_video.mov`

Run image and video processing:

```bash
python src/main.py
```

Run evaluation:

```bash
python src/evaluate.py
```

## 8. Project Structure

```text
Pothole-Detection/
├── dataset/
│   ├── evaluation_frames/
│   ├── input/
│   ├── output/
│   └── annotations.json
├── src/
├── main.py
├── ui.py
├── extract_frames.py
├── annotate_frames.py
└── evaluate.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 9. Conclusion

This project demonstrates a classical computer vision approach for identifying potential potholes in dashcam footage.

Although the current method has limitations and produces false detections, it provides a working prototype and a foundation for future improvements using more advanced image processing and machine learning techniques.

## Graphical User Interface (GUI)

The project includes a desktop graphical user interface developed using Python Tkinter.

The interface provides the following features:

- Select an image for pothole detection.
- Select a dashcam video for processing.
- Run the pothole detection pipeline.
- Open the generated detection result.

### How to Run the GUI

1. Activate the Python virtual environment:

   ```bash
   source .venv/bin/activate
   ```

2. Run the application from the project root directory:

   ```bash
   python src/ui.py
   ```

3. Select an image or video and click **RUN DETECTION**.

### Output

Generated results are saved in the `dataset/output/` directory.

- Image result: `detections.jpg`
- Video result: `detected_potholes.mp4`

The GUI uses the existing image and video processing functions implemented in `src/main.py`.
