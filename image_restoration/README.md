# Assignment 2: Image Restoration for Surveillance Camera Systems

## Problem Context
Surveillance cameras operate in low light, rain, fog, and dusty environments. Captured images are often corrupted by noise, making it difficult to identify people or vehicles.

## What This System Does
1. **Noise Modeling**: Simulates Gaussian noise (sensor noise) and Salt-and-Pepper noise (transmission errors)
2. **Image Restoration**: Applies Mean, Median, and Gaussian spatial filters
3. **Performance Evaluation**: Computes MSE and PSNR metrics for objective comparison
4. **Analytical Discussion**: Identifies best filter per noise type with theoretical justification

## Sample Images
- `surveillance1.png` — Street view (night surveillance)
- `surveillance2.png` — Parking area
- `surveillance3.png` — Indoor corridor

## How to Run
```bash
pip install -r ../requirements.txt
python restoration.py
```

## Output
All processed images are saved in the `outputs/` folder.

## References
- OpenCV Documentation: https://docs.opencv.org/
- Digital Image Processing - Gonzalez & Woods
