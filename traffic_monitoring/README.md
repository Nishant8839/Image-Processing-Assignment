# Assignment 4: Feature-Based Traffic Monitoring System

## Problem Context
Traffic monitoring systems rely on detecting vehicles, lanes, and pedestrians. Feature extraction and object representation are fundamental steps in modern intelligent transportation systems.

## What This System Does
1. **Edge Detection**: Applies Sobel operator and Canny edge detector with comparison
2. **Object Representation**: Detects contours, draws bounding boxes, computes area and perimeter
3. **Feature Extraction**: Uses ORB and SIFT detectors to extract and visualize keypoints
4. **Comparative Analysis**: Compares edge detectors and feature extractors for traffic applications

## Sample Images
- `traffic1.png` — Road intersection with vehicles
- `traffic2.png` — Highway traffic
- `traffic3.png` — Pedestrian crossing

## How to Run
```bash
pip install -r ../requirements.txt
python traffic_monitoring.py
```

## Output
All processed images are saved in the `outputs/` folder.

## References
- OpenCV Documentation: https://docs.opencv.org/
- Digital Image Processing - Gonzalez & Woods
- ORB: An efficient alternative to SIFT or SURF (Rublee et al., 2011)
