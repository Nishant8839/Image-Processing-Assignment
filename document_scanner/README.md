# Assignment 1: Smart Document Scanner & Quality Analysis System

## Problem Context
Documents are frequently digitized in universities, banks, courts, and offices. Poor image acquisition, improper resolution, and low bit-depth can severely degrade document readability and OCR accuracy.

## What This System Does
1. **Image Acquisition**: Loads document images, resizes to 512×512, converts to grayscale
2. **Sampling Analysis**: Simulates different scanning resolutions (512×512, 256×256, 128×128)
3. **Quantization Analysis**: Reduces gray levels (256, 16, 4 levels) to show bit-depth effects
4. **Quality Observations**: Analyzes text clarity, readability, and OCR suitability

## Sample Images
- `document1.png` — Printed text document
- `document2.png` — Scanned PDF page
- `document3.png` — Photographed document

## How to Run
```bash
pip install -r ../requirements.txt
python scanner.py
```

## Output
All processed images are saved in the `outputs/` folder.

## References
- OpenCV Documentation: https://docs.opencv.org/
- Digital Image Processing - Gonzalez & Woods
