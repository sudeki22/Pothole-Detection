# Pothole Detection from Dashcam Video

## Project Description

This project aims to detect potholes from dashcam videos using classical image processing techniques.

The system will process road videos, identify potential pothole regions, and mark detected areas with bounding boxes.

## Objectives

- Extract frames from dashcam videos.
- Apply image preprocessing techniques.
- Detect road surface edges and irregularities.
- Identify potential pothole regions.
- Evaluate detection performance.

## Technologies

- Python 3.13
- OpenCV
- NumPy
- Matplotlib
- Pandas

## Processing Pipeline

1. Road Region of Interest (ROI)
2. Gaussian Blur and CLAHE
3. Thresholding and Canny Edge Detection
4. Morphological Operations
5. Contour Detection and Filtering
6. Bounding Box Visualization

## Evaluation

The project will be evaluated using precision and recall on approximately 100 manually labeled frames.

## Project Status

Week 1 - Initial setup and environment configuration.
