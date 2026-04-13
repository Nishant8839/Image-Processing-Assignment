# Assignment 5: Intelligent Image Enhancement & Analysis System (Capstone)

## Problem Context
In real-world applications such as surveillance, medical imaging, document digitization, and traffic monitoring, images often suffer from poor lighting, noise, low contrast, and unclear boundaries. An end-to-end system is required to enhance, restore, segment, and analyze such images.

## What This System Does
This capstone project integrates ALL units of the course into a single pipeline:

1. **Image Acquisition & Preprocessing** (Unit 1): Load, resize, grayscale conversion
2. **Enhancement & Restoration** (Unit 2): Gaussian/S&P noise, Mean/Median/Gaussian filters, Histogram Equalization, CLAHE
3. **Segmentation & Morphology** (Unit 3): Global/Otsu thresholding, Dilation, Erosion
4. **Object Representation & Features** (Unit 4): Sobel/Canny edges, Contours, Bounding boxes, ORB keypoints
5. **Performance Evaluation**: MSE, PSNR, SSIM metrics
6. **Final Visualization**: Complete pipeline in a single comparison figure

## Sample Images
- `sample1.png` — Building surveillance scene
- `sample2.png` — Warehouse interior
- `sample3.png` — University campus scene

## How to Run
```bash
pip install -r ../requirements.txt
python main.py
```

## Output
All processed images and evaluation metrics are saved in the `outputs/` folder.

## References
- OpenCV Documentation: https://docs.opencv.org/
- scikit-image Documentation: https://scikit-image.org/docs/stable/
- Digital Image Processing - Gonzalez & Woods
