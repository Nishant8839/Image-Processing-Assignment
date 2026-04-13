# Assignment 3: Medical Image Compression & Segmentation System

## Problem Context
Medical imaging systems generate large volumes of data. Efficient storage and accurate segmentation of regions of interest (tumors, bones, organs) are critical in healthcare.

## What This System Does
1. **Image Compression**: Implements Run Length Encoding (RLE) with compression ratio and storage savings calculation
2. **Image Segmentation**: Applies Global thresholding and Otsu's thresholding to identify regions of interest
3. **Morphological Processing**: Applies Dilation and Erosion to refine segmented boundaries
4. **Clinical Analysis**: Discusses relevance for X-ray, MRI, and CT imaging

## Sample Images
- `medical1_xray.png` — Chest X-ray
- `medical2_mri.png` — Brain MRI scan
- `medical3_ct.png` — Abdominal CT scan

## How to Run
```bash
pip install -r ../requirements.txt
python medical_image_system.py
```

## Output
All processed images and RLE data are saved in the `outputs/` folder.

## References
- OpenCV Documentation: https://docs.opencv.org/
- Digital Image Processing - Gonzalez & Woods
