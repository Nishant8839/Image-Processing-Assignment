# ============================================================================
# Student Name  : Nishant Singh
# Roll No       : 2301010417
# Course        : BTech CSE G
# Unit          : Image Processing & Computer Vision (All Units)
# Assignment    : Assignment 5 - Intelligent Image Enhancement & Analysis System
# Date          : 13-04-2026
# Description   : This capstone project implements a complete end-to-end
#                 image processing pipeline integrating concepts from all
#                 course units: image acquisition, enhancement, noise
#                 restoration, segmentation, morphological processing,
#                 edge detection, feature extraction, and quantitative
#                 performance evaluation using MSE, PSNR, and SSIM.
# ============================================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
import os
import sys

# ============================================================================
# CONFIGURATION
# ============================================================================

# Standard image size for processing
STANDARD_SIZE = (512, 512)

# Noise parameters
GAUSSIAN_MEAN = 0
GAUSSIAN_SIGMA = 25
SALT_PEPPER_AMOUNT = 0.05

# Filter kernel size
KERNEL_SIZE = 5

# Edge detection parameters
CANNY_LOW = 50
CANNY_HIGH = 150

# Morphological kernel size
MORPH_KERNEL = (5, 5)

# Feature detection
ORB_FEATURES = 500

# Contour filtering
MIN_CONTOUR_AREA = 500

# Input/output directories
INPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


# ============================================================================
# TASK 1: Project Setup & System Overview
# ============================================================================

def print_welcome():
    """Display welcome message and system overview."""
    print("=" * 70)
    print("  INTELLIGENT IMAGE ENHANCEMENT & ANALYSIS SYSTEM")
    print("  (Capstone Project)")
    print("=" * 70)
    print()
    print("  Course  : Image Processing & Computer Vision")
    print("  Student : Nishant Singh (2301010417)")
    print("  Section : BTech CSE G")
    print()
    print("  SYSTEM DESCRIPTION:")
    print("  -------------------")
    print("  In real-world applications such as surveillance, medical imaging,")
    print("  document digitization, and traffic monitoring, images captured by")
    print("  cameras often suffer from poor lighting, noise, low contrast, and")
    print("  unclear object boundaries.")
    print()
    print("  This intelligent system performs end-to-end image processing:")
    print()
    print("  +-----------------------------------------------------+")
    print("  |  Stage 1: Image Acquisition & Preprocessing         |")
    print("  |  Stage 2: Image Enhancement & Noise Restoration     |")
    print("  |  Stage 3: Image Segmentation & Morphology           |")
    print("  |  Stage 4: Object Representation & Feature Extract.  |")
    print("  |  Stage 5: Performance Evaluation (MSE/PSNR/SSIM)    |")
    print("  |  Stage 6: Final Visualization & Analysis            |")
    print("  +-----------------------------------------------------+")
    print()
    print("  Unit Coverage:")
    print("    Unit 1 -> Image acquisition, grayscale, sampling")
    print("    Unit 2 -> Noise modeling, filtering, enhancement")
    print("    Unit 3 -> Segmentation, thresholding, morphology")
    print("    Unit 4 -> Edge detection, contours, feature extraction")
    print("=" * 70)
    print()


# ============================================================================
# TASK 2: Image Acquisition & Preprocessing
# ============================================================================

def load_and_preprocess(image_path):
    """
    Load an image, resize to standard resolution, convert to grayscale.

    Parameters:
        image_path (str): Path to input image.

    Returns:
        original (ndarray): Resized color image.
        grayscale (ndarray): Grayscale version.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 2: Image Acquisition & Preprocessing")
    print(f"{'='*60}")

    original = cv2.imread(image_path)
    if original is None:
        print(f"  [ERROR] Could not load: {image_path}")
        return None, None

    print(f"  Source File     : {os.path.basename(image_path)}")
    print(f"  Original Size   : {original.shape[1]} x {original.shape[0]}")
    print(f"  Channels        : {original.shape[2]}")
    print(f"  Data Type       : {original.dtype}")

    original = cv2.resize(original, STANDARD_SIZE, interpolation=cv2.INTER_LINEAR)
    grayscale = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    print(f"  Resized To      : {STANDARD_SIZE[0]} x {STANDARD_SIZE[1]}")
    print(f"  Grayscale Range : [{grayscale.min()}, {grayscale.max()}]")
    print(f"  Mean Intensity  : {grayscale.mean():.2f}")
    print(f"  Std Deviation   : {grayscale.std():.2f}")

    return original, grayscale


# ============================================================================
# TASK 3: Image Enhancement & Restoration
# ============================================================================

def add_gaussian_noise(image, mean=GAUSSIAN_MEAN, sigma=GAUSSIAN_SIGMA):
    """Add Gaussian noise to simulate sensor noise."""
    noise = np.random.normal(mean, sigma, image.shape).astype(np.float64)
    noisy = np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    return noisy


def add_salt_pepper_noise(image, amount=SALT_PEPPER_AMOUNT):
    """Add Salt-and-Pepper noise to simulate transmission errors."""
    noisy = image.copy()
    total_pixels = image.size
    num_salt = int(total_pixels * amount / 2)
    salt_coords = [np.random.randint(0, dim, num_salt) for dim in image.shape]
    noisy[salt_coords[0], salt_coords[1]] = 255
    num_pepper = int(total_pixels * amount / 2)
    pepper_coords = [np.random.randint(0, dim, num_pepper) for dim in image.shape]
    noisy[pepper_coords[0], pepper_coords[1]] = 0
    return noisy


def perform_enhancement_restoration(grayscale, image_name, output_dir):
    """
    Apply noise, restoration filters, and contrast enhancement.

    Processing steps:
    1. Add Gaussian and S&P noise (simulating real-world degradation)
    2. Apply Mean, Median, and Gaussian filters
    3. Apply Histogram Equalization and CLAHE for contrast enhancement

    Parameters:
        grayscale (ndarray): Input grayscale image.
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.

    Returns:
        dict: Dictionary containing all processed images.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 3: Image Enhancement & Restoration")
    print(f"{'='*60}")

    results = {}

    # --- Add Noise ---
    gaussian_noisy = add_gaussian_noise(grayscale)
    sp_noisy = add_salt_pepper_noise(grayscale)
    results['gaussian_noisy'] = gaussian_noisy
    results['sp_noisy'] = sp_noisy

    print(f"\n  Noise Added:")
    print(f"    Gaussian Noise : mean={GAUSSIAN_MEAN}, sigma={GAUSSIAN_SIGMA}")
    print(f"    Salt & Pepper  : amount={SALT_PEPPER_AMOUNT*100:.0f}%")

    # --- Apply Restoration Filters ---
    print(f"\n  Restoration Filters Applied (Kernel: {KERNEL_SIZE}x{KERNEL_SIZE}):")

    # Mean Filter
    mean_restored = cv2.blur(gaussian_noisy, (KERNEL_SIZE, KERNEL_SIZE))
    results['mean_restored'] = mean_restored
    print(f"    Mean Filter    : Applied to Gaussian noisy image")

    # Median Filter
    median_restored = cv2.medianBlur(sp_noisy, KERNEL_SIZE)
    results['median_restored'] = median_restored
    print(f"    Median Filter  : Applied to Salt & Pepper noisy image")

    # Gaussian Filter
    gaussian_restored = cv2.GaussianBlur(gaussian_noisy, (KERNEL_SIZE, KERNEL_SIZE), 0)
    results['gaussian_restored'] = gaussian_restored
    print(f"    Gaussian Filter: Applied to Gaussian noisy image")

    # --- Contrast Enhancement ---
    print(f"\n  Contrast Enhancement:")

    # Histogram Equalization
    # Spreads the intensity histogram across the full range
    hist_eq = cv2.equalizeHist(grayscale)
    results['hist_equalized'] = hist_eq
    print(f"    Histogram Equalization: Applied")
    print(f"      Before: range [{grayscale.min()}, {grayscale.max()}]")
    print(f"      After:  range [{hist_eq.min()}, {hist_eq.max()}]")

    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # Applies histogram equalization locally with clipping to avoid
    # over-amplification of noise
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_enhanced = clahe.apply(grayscale)
    results['clahe_enhanced'] = clahe_enhanced
    print(f"    CLAHE: Applied (clipLimit=2.0, tileGrid=8x8)")

    # Create restoration comparison figure
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f"Enhancement & Restoration - {image_name}",
                 fontsize=14, fontweight='bold')

    axes[0, 0].imshow(grayscale, cmap='gray')
    axes[0, 0].set_title("Original")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(gaussian_noisy, cmap='gray')
    axes[0, 1].set_title("Gaussian Noise")
    axes[0, 1].axis('off')

    axes[0, 2].imshow(sp_noisy, cmap='gray')
    axes[0, 2].set_title("Salt & Pepper Noise")
    axes[0, 2].axis('off')

    axes[0, 3].imshow(hist_eq, cmap='gray')
    axes[0, 3].set_title("Histogram Equalization")
    axes[0, 3].axis('off')

    axes[1, 0].imshow(mean_restored, cmap='gray')
    axes[1, 0].set_title("Mean Filter (Gaussian)")
    axes[1, 0].axis('off')

    axes[1, 1].imshow(median_restored, cmap='gray')
    axes[1, 1].set_title("Median Filter (S&P)")
    axes[1, 1].axis('off')

    axes[1, 2].imshow(gaussian_restored, cmap='gray')
    axes[1, 2].set_title("Gaussian Filter")
    axes[1, 2].axis('off')

    axes[1, 3].imshow(clahe_enhanced, cmap='gray')
    axes[1, 3].set_title("CLAHE Enhanced")
    axes[1, 3].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_enhancement_restoration.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] {save_path}")

    return results


# ============================================================================
# TASK 4: Image Segmentation & Morphological Processing
# ============================================================================

def perform_segmentation_morphology(enhanced_image, image_name, output_dir):
    """
    Segment the enhanced image and apply morphological refinement.

    Segmentation Methods:
    - Global Thresholding: Fixed threshold based on image mean
    - Otsu's Thresholding: Optimal threshold via variance maximization

    Morphological Operations:
    - Dilation: Expands object regions (fills gaps)
    - Erosion: Shrinks object regions (removes noise)

    Parameters:
        enhanced_image (ndarray): Enhanced grayscale image.
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.

    Returns:
        dict: Dictionary with segmented and morphological results.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 4: Image Segmentation & Morphological Processing")
    print(f"{'='*60}")

    results = {}

    # --- Segmentation ---
    # Global Thresholding
    threshold_value = int(enhanced_image.mean())
    _, global_thresh = cv2.threshold(enhanced_image, threshold_value,
                                      255, cv2.THRESH_BINARY)
    results['global_thresh'] = global_thresh
    print(f"\n  Global Thresholding:")
    print(f"    Threshold     : {threshold_value} (image mean)")
    print(f"    Foreground    : {np.count_nonzero(global_thresh):,} pixels")

    # Otsu's Thresholding
    otsu_val, otsu_thresh = cv2.threshold(enhanced_image, 0, 255,
                                           cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results['otsu_thresh'] = otsu_thresh
    print(f"\n  Otsu's Thresholding:")
    print(f"    Optimal Value : {otsu_val:.0f}")
    print(f"    Foreground    : {np.count_nonzero(otsu_thresh):,} pixels")

    # --- Morphological Operations ---
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL)

    # Dilation on Otsu's result
    dilated = cv2.dilate(otsu_thresh, kernel, iterations=1)
    results['dilated'] = dilated
    print(f"\n  Morphological Operations on Otsu's result:")
    print(f"    Dilation      : Expanded ({np.count_nonzero(otsu_thresh):,} "
          f"-> {np.count_nonzero(dilated):,} fg pixels)")

    # Erosion on Otsu's result
    eroded = cv2.erode(otsu_thresh, kernel, iterations=1)
    results['eroded'] = eroded
    print(f"    Erosion       : Shrunk ({np.count_nonzero(otsu_thresh):,} "
          f"-> {np.count_nonzero(eroded):,} fg pixels)")

    # Create segmentation figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Segmentation & Morphology - {image_name}",
                 fontsize=14, fontweight='bold')

    axes[0, 0].imshow(enhanced_image, cmap='gray')
    axes[0, 0].set_title("Enhanced Image (Input)")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(global_thresh, cmap='gray')
    axes[0, 1].set_title(f"Global Threshold (T={threshold_value})")
    axes[0, 1].axis('off')

    axes[0, 2].imshow(otsu_thresh, cmap='gray')
    axes[0, 2].set_title(f"Otsu's Threshold (T={otsu_val:.0f})")
    axes[0, 2].axis('off')

    axes[1, 0].imshow(otsu_thresh, cmap='gray')
    axes[1, 0].set_title("Otsu (Before Morphology)")
    axes[1, 0].axis('off')

    axes[1, 1].imshow(dilated, cmap='gray')
    axes[1, 1].set_title("After Dilation")
    axes[1, 1].axis('off')

    axes[1, 2].imshow(eroded, cmap='gray')
    axes[1, 2].set_title("After Erosion")
    axes[1, 2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_segmentation_morphology.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] {save_path}")

    return results


# ============================================================================
# TASK 5: Object Representation & Feature Extraction
# ============================================================================

def perform_features_and_objects(original, grayscale, image_name, output_dir):
    """
    Detect edges, extract contours with bounding boxes, and ORB features.

    Parameters:
        original (ndarray): Original color image.
        grayscale (ndarray): Grayscale image.
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.

    Returns:
        dict: Results including edge maps and feature images.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 5: Object Representation & Feature Extraction")
    print(f"{'='*60}")

    results = {}

    # --- Edge Detection ---
    # Sobel
    sobel_x = cv2.Sobel(grayscale, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(grayscale, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(sobel_x, sobel_y)
    sobel_edges = np.uint8(np.clip(sobel_mag, 0, 255))
    results['sobel_edges'] = sobel_edges
    print(f"\n  Sobel Edge Detection:")
    print(f"    Edge pixels: {np.count_nonzero(sobel_edges > 30):,}")

    # Canny
    blurred = cv2.GaussianBlur(grayscale, (5, 5), 1.4)
    canny_edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    results['canny_edges'] = canny_edges
    print(f"\n  Canny Edge Detection:")
    print(f"    Thresholds: {CANNY_LOW}/{CANNY_HIGH}")
    print(f"    Edge pixels: {np.count_nonzero(canny_edges):,}")

    # --- Contour Detection & Bounding Boxes ---
    _, binary = cv2.threshold(grayscale, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    significant = [c for c in contours if cv2.contourArea(c) >= MIN_CONTOUR_AREA]

    bbox_image = original.copy()
    for i, contour in enumerate(significant[:15]):
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(bbox_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(bbox_image, f"#{i+1}", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    results['bbox_image'] = bbox_image

    print(f"\n  Object Representation:")
    print(f"    Contours found: {len(significant)}")
    for i, c in enumerate(significant[:10]):
        area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True)
        print(f"    Object #{i+1}: Area={area:.0f}px², Perimeter={peri:.1f}px")

    # --- ORB Feature Extraction ---
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    keypoints, descriptors = orb.detectAndCompute(grayscale, None)
    feature_image = cv2.drawKeypoints(
        original.copy(), keypoints, None, color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    results['feature_image'] = feature_image

    print(f"\n  ORB Feature Extraction:")
    print(f"    Keypoints: {len(keypoints)}")
    if descriptors is not None:
        print(f"    Descriptor shape: {descriptors.shape}")

    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Object Representation & Features - {image_name}",
                 fontsize=14, fontweight='bold')

    axes[0, 0].imshow(grayscale, cmap='gray')
    axes[0, 0].set_title("Grayscale Input")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(sobel_edges, cmap='gray')
    axes[0, 1].set_title("Sobel Edges")
    axes[0, 1].axis('off')

    axes[0, 2].imshow(canny_edges, cmap='gray')
    axes[0, 2].set_title("Canny Edges")
    axes[0, 2].axis('off')

    axes[1, 0].imshow(binary, cmap='gray')
    axes[1, 0].set_title("Binary (Otsu)")
    axes[1, 0].axis('off')

    axes[1, 1].imshow(cv2.cvtColor(bbox_image, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f"Bounding Boxes ({len(significant)})")
    axes[1, 1].axis('off')

    axes[1, 2].imshow(cv2.cvtColor(feature_image, cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title(f"ORB Features ({len(keypoints)})")
    axes[1, 2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_features_objects.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] {save_path}")

    return results


# ============================================================================
# TASK 6: Performance Evaluation
# ============================================================================

def compute_mse(original, processed):
    """Compute Mean Squared Error."""
    return np.mean((original.astype(np.float64) - processed.astype(np.float64)) ** 2)


def compute_psnr(original, processed):
    """Compute Peak Signal-to-Noise Ratio."""
    mse = compute_mse(original, processed)
    if mse == 0:
        return float('inf')
    return 10 * np.log10((255.0 ** 2) / mse)


def compute_ssim(original, processed):
    """
    Compute Structural Similarity Index (SSIM).

    SSIM measures perceived quality by comparing luminance, contrast,
    and structure between two images. Range: [-1, 1], where 1 = identical.

    Parameters:
        original (ndarray): Reference image.
        processed (ndarray): Processed image to evaluate.

    Returns:
        float: SSIM value.
    """
    score, _ = ssim(original, processed, full=True)
    return score


def perform_evaluation(grayscale, enhancement_results, image_name, output_dir):
    """
    Compute and display MSE, PSNR, and SSIM for all processed versions.

    Parameters:
        grayscale (ndarray): Original clean image.
        enhancement_results (dict): All enhanced/restored images.
        image_name (str): Name of the image.
        output_dir (str): Directory to save outputs.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 6: Performance Evaluation")
    print(f"{'='*60}")

    comparisons = [
        ("Gaussian Noisy", enhancement_results.get('gaussian_noisy')),
        ("S&P Noisy", enhancement_results.get('sp_noisy')),
        ("Mean Filtered", enhancement_results.get('mean_restored')),
        ("Median Filtered", enhancement_results.get('median_restored')),
        ("Gaussian Filtered", enhancement_results.get('gaussian_restored')),
        ("Hist. Equalized", enhancement_results.get('hist_equalized')),
        ("CLAHE Enhanced", enhancement_results.get('clahe_enhanced'))
    ]

    print(f"\n  {'Method':<20} {'MSE':>10} {'PSNR (dB)':>12} {'SSIM':>10}")
    print(f"  {'-'*55}")

    for name, processed in comparisons:
        if processed is not None:
            mse = compute_mse(grayscale, processed)
            psnr = compute_psnr(grayscale, processed)
            ssim_val = compute_ssim(grayscale, processed)
            print(f"  {name:<20} {mse:>10.2f} {psnr:>12.2f} {ssim_val:>10.4f}")

    print(f"  {'-'*55}")

    print(f"\n  Interpretation:")
    print(f"    MSE  -> Lower is better (0 = identical)")
    print(f"    PSNR -> Higher is better (>30 dB = good quality)")
    print(f"    SSIM -> Higher is better (1.0 = identical)")

    print(f"\n  Key Observations:")
    print(f"    - Noise addition significantly increases MSE and reduces PSNR/SSIM")
    print(f"    - Median filter is most effective for Salt & Pepper noise")
    print(f"    - Gaussian filter provides the best PSNR for Gaussian noise")
    print(f"    - CLAHE provides better local contrast than global histogram eq.")
    print(f"    - Enhancement methods change image statistics, so MSE/PSNR may")
    print(f"      be high even when perceptual quality improves")


# ============================================================================
# TASK 7: Final Visualization & Analysis
# ============================================================================

def create_final_visualization(grayscale, enhancement_results,
                                segmentation_results, feature_results,
                                image_name, output_dir):
    """
    Create a single comprehensive figure showing all pipeline stages.

    Parameters:
        grayscale (ndarray): Original grayscale image.
        enhancement_results (dict): Enhancement/restoration results.
        segmentation_results (dict): Segmentation/morphology results.
        feature_results (dict): Edge/contour/feature results.
        image_name (str): Name for the output file.
        output_dir (str): Directory to save the figure.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 7: Final Visualization & Analysis")
    print(f"{'='*60}")

    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    fig.suptitle(f"Complete Image Processing Pipeline - {image_name}",
                 fontsize=16, fontweight='bold')

    # Row 1: Original -> Noisy -> Restored -> Enhanced
    axes[0, 0].imshow(grayscale, cmap='gray')
    axes[0, 0].set_title("1. Original", fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(enhancement_results.get('gaussian_noisy', grayscale), cmap='gray')
    axes[0, 1].set_title("2. Noisy (Gaussian)", fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(enhancement_results.get('gaussian_restored', grayscale), cmap='gray')
    axes[0, 2].set_title("3. Restored (Gauss Filter)", fontsize=11, fontweight='bold')
    axes[0, 2].axis('off')

    axes[0, 3].imshow(enhancement_results.get('clahe_enhanced', grayscale), cmap='gray')
    axes[0, 3].set_title("4. Enhanced (CLAHE)", fontsize=11, fontweight='bold')
    axes[0, 3].axis('off')

    # Row 2: Segmented -> Morphology -> Edges -> Features
    axes[1, 0].imshow(segmentation_results.get('otsu_thresh', grayscale), cmap='gray')
    axes[1, 0].set_title("5. Segmented (Otsu)", fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(segmentation_results.get('dilated', grayscale), cmap='gray')
    axes[1, 1].set_title("6. Morphology (Dilated)", fontsize=11, fontweight='bold')
    axes[1, 1].axis('off')

    axes[1, 2].imshow(feature_results.get('canny_edges', grayscale), cmap='gray')
    axes[1, 2].set_title("7. Edge Detection (Canny)", fontsize=11, fontweight='bold')
    axes[1, 2].axis('off')

    feat_img = feature_results.get('feature_image')
    if feat_img is not None:
        axes[1, 3].imshow(cv2.cvtColor(feat_img, cv2.COLOR_BGR2RGB))
    else:
        axes[1, 3].imshow(grayscale, cmap='gray')
    axes[1, 3].set_title("8. Features (ORB)", fontsize=11, fontweight='bold')
    axes[1, 3].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_complete_pipeline.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] Complete pipeline figure: {save_path}")

    # Print conclusion
    print(f"\n  {'='*55}")
    print(f"  CONCLUSION - {image_name}")
    print(f"  {'='*55}")
    print(f"\n  This end-to-end pipeline demonstrates how raw images are")
    print(f"  transformed into meaningful visual information through a")
    print(f"  series of systematic processing stages:")
    print()
    print(f"  1. ACQUISITION: Raw image captured and standardized to 512x512")
    print(f"     grayscale format for uniform processing.")
    print()
    print(f"  2. ENHANCEMENT: Noise simulation showed real-world degradation.")
    print(f"     Spatial filters successfully restored image quality, with")
    print(f"     CLAHE providing the best contrast enhancement.")
    print()
    print(f"  3. SEGMENTATION: Otsu's automatic thresholding outperformed")
    print(f"     global thresholding. Morphological operations refined")
    print(f"     boundaries for cleaner region extraction.")
    print()
    print(f"  4. FEATURES: Canny edges provided precise object boundaries.")
    print(f"     ORB keypoints identified distinctive image regions for")
    print(f"     potential object matching and recognition.")
    print()
    print(f"  5. EVALUATION: Quantitative metrics (MSE, PSNR, SSIM)")
    print(f"     confirmed that restoration filters recover significant")
    print(f"     image quality, with Gaussian filter and Median filter")
    print(f"     being optimal for their respective noise types.")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def process_single_image(image_path, image_name, output_dir):
    """
    Run the complete end-to-end pipeline on a single image.

    Parameters:
        image_path (str): Path to input image.
        image_name (str): Descriptive name.
        output_dir (str): Directory to save outputs.
    """
    print(f"\n{'#'*70}")
    print(f"  Processing: {image_name}")
    print(f"  File: {image_path}")
    print(f"{'#'*70}")

    # Task 2: Acquisition
    original, grayscale = load_and_preprocess(image_path)
    if original is None:
        return

    cv2.imwrite(os.path.join(output_dir, f"{image_name}_original.png"), grayscale)

    # Task 3: Enhancement & Restoration
    enhancement_results = perform_enhancement_restoration(
        grayscale, image_name, output_dir)

    # Task 4: Segmentation & Morphology
    # Use CLAHE enhanced image as input for better segmentation
    enhanced_input = enhancement_results.get('clahe_enhanced', grayscale)
    segmentation_results = perform_segmentation_morphology(
        enhanced_input, image_name, output_dir)

    # Task 5: Object Representation & Features
    feature_results = perform_features_and_objects(
        original, grayscale, image_name, output_dir)

    # Task 6: Performance Evaluation
    perform_evaluation(grayscale, enhancement_results, image_name, output_dir)

    # Task 7: Final Visualization
    create_final_visualization(
        grayscale, enhancement_results, segmentation_results,
        feature_results, image_name, output_dir)


def main():
    """Main function to run the Intelligent Image System."""

    # Task 1: Welcome
    print_welcome()

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Define input images
    input_images = [
        ("sample1.png", "Building_Surveillance"),
        ("sample2.png", "Warehouse_Interior"),
        ("sample3.png", "Campus_Scene")
    ]

    # Check for available images
    available_images = []
    for filename, name in input_images:
        filepath = os.path.join(INPUT_DIR, filename)
        if os.path.exists(filepath):
            available_images.append((filepath, name))
            print(f"  [FOUND] {filename} -> {name}")
        else:
            print(f"  [MISSING] {filename} - Skipping {name}")

    if not available_images:
        print("\n  [ERROR] No input images found!")
        print(f"  Please place images in: {INPUT_DIR}")
        sys.exit(1)

    # Process each image through the full pipeline
    for image_path, image_name in available_images:
        process_single_image(image_path, image_name, OUTPUT_DIR)

    # Final summary
    print(f"\n{'='*70}")
    print(f"  ALL PROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"  Images Processed : {len(available_images)}")
    print(f"  Output Directory : {OUTPUT_DIR}")
    print(f"  Files Generated  : {len(os.listdir(OUTPUT_DIR))}")
    print(f"\n  This intelligent system successfully demonstrated the")
    print(f"  complete image processing pipeline from raw acquisition")
    print(f"  to feature extraction and performance evaluation.")
    print(f"\n  Thank you for using the Intelligent Image System!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
