# ============================================================================
# Student Name  : Nishant Singh
# Roll No       : 2301010417
# Course        : BTech CSE G
# Unit          : Image Processing & Computer Vision
# Assignment    : Assignment 1 - Smart Document Scanner & Quality Analysis System
# Date          : 13-04-2026
# Description   : This program simulates a real-world document digitization
#                 system and analyzes how sampling and quantization affect
#                 document quality. It demonstrates image acquisition,
#                 resolution analysis, and gray level reduction.
# ============================================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# ============================================================================
# CONFIGURATION
# ============================================================================

# Standard image size for processing
STANDARD_SIZE = (512, 512)

# Sampling resolutions to analyze
SAMPLING_RESOLUTIONS = [
    (512, 512, "High Resolution (512x512)"),
    (256, 256, "Medium Resolution (256x256)"),
    (128, 128, "Low Resolution (128x128)")
]

# Quantization levels to analyze
QUANTIZATION_LEVELS = [
    (256, "8-bit (256 levels)"),
    (16, "4-bit (16 levels)"),
    (4, "2-bit (4 levels)")
]

# Input/output directories
INPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


# ============================================================================
# TASK 1: Welcome Message & System Introduction
# ============================================================================

def print_welcome():
    """Display a welcome message describing the document scanning system."""
    print("=" * 70)
    print("  SMART DOCUMENT SCANNER & QUALITY ANALYSIS SYSTEM")
    print("=" * 70)
    print()
    print("  Course  : Image Processing & Computer Vision")
    print("  Student : Nishant Singh (2301010417)")
    print("  Section : BTech CSE G")
    print()
    print("  SYSTEM DESCRIPTION:")
    print("  -------------------")
    print("  In universities, banks, courts, and offices, documents are")
    print("  frequently digitized using scanners or mobile cameras. Poor")
    print("  image acquisition, improper resolution, and low bit-depth can")
    print("  severely degrade document readability and OCR accuracy.")
    print()
    print("  This system simulates a real-world document digitization")
    print("  pipeline and analyzes how SAMPLING (resolution reduction)")
    print("  and QUANTIZATION (bit-depth reduction) affect document quality.")
    print()
    print("  Processing Pipeline:")
    print("    1. Image Acquisition & Preprocessing")
    print("    2. Sampling Analysis (Resolution Reduction)")
    print("    3. Quantization Analysis (Gray Level Reduction)")
    print("    4. Quality Observation & Comparison")
    print("=" * 70)
    print()


# ============================================================================
# TASK 2: Image Acquisition & Preprocessing
# ============================================================================

def load_and_preprocess(image_path):
    """
    Load a document image, resize it, and convert to grayscale.

    Parameters:
        image_path (str): Path to the input document image.

    Returns:
        original (ndarray): Original color image resized to STANDARD_SIZE.
        grayscale (ndarray): Grayscale version of the image.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 2: Image Acquisition")
    print(f"{'='*60}")

    # Load the image from disk
    original = cv2.imread(image_path)
    if original is None:
        print(f"  [ERROR] Could not load image: {image_path}")
        return None, None

    # Print original image metadata
    print(f"  Source File    : {os.path.basename(image_path)}")
    print(f"  Original Size  : {original.shape[1]} x {original.shape[0]} pixels")
    print(f"  Channels       : {original.shape[2] if len(original.shape) == 3 else 1}")
    print(f"  Data Type      : {original.dtype}")

    # Resize to standard size for uniform processing
    original = cv2.resize(original, STANDARD_SIZE, interpolation=cv2.INTER_LINEAR)
    print(f"  Resized To     : {STANDARD_SIZE[0]} x {STANDARD_SIZE[1]} pixels")

    # Convert to grayscale for analysis
    # Grayscale conversion uses the luminosity formula:
    # Gray = 0.299*R + 0.587*G + 0.114*B
    grayscale = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    print(f"  Grayscale      : Single channel (8-bit, 0-255)")
    print(f"  Min Intensity  : {grayscale.min()}")
    print(f"  Max Intensity  : {grayscale.max()}")
    print(f"  Mean Intensity : {grayscale.mean():.2f}")

    return original, grayscale


def display_acquisition(original, grayscale, image_name, output_dir):
    """
    Display and save original vs grayscale comparison.

    Parameters:
        original (ndarray): Color image (BGR format).
        grayscale (ndarray): Grayscale image.
        image_name (str): Name identifier for saving output files.
        output_dir (str): Directory to save output images.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Image Acquisition - {image_name}", fontsize=14, fontweight='bold')

    # Display original (convert BGR to RGB for matplotlib)
    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Color Image")
    axes[0].axis('off')

    # Display grayscale
    axes[1].imshow(grayscale, cmap='gray')
    axes[1].set_title("Grayscale Conversion")
    axes[1].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_acquisition.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [SAVED] {save_path}")


# ============================================================================
# TASK 3: Image Sampling (Resolution Analysis)
# ============================================================================

def apply_sampling(grayscale, target_width, target_height):
    """
    Down-sample the image to a lower resolution, then upscale back
    to the original size for visual comparison.

    This simulates what happens when a document is scanned at lower
    resolutions — fine details like thin text strokes and small fonts
    are lost due to insufficient pixel density.

    Parameters:
        grayscale (ndarray): Input grayscale image (512x512).
        target_width (int): Width to downsample to.
        target_height (int): Height to downsample to.

    Returns:
        sampled (ndarray): Image downsampled and then upscaled back.
    """
    # Downsample using nearest neighbor to clearly show pixelation
    # (nearest neighbor preserves the "blocky" sampling effect)
    downsampled = cv2.resize(grayscale, (target_width, target_height),
                             interpolation=cv2.INTER_NEAREST)

    # Upscale back to original size for side-by-side comparison
    # Using INTER_NEAREST to show the actual pixel blocks
    sampled = cv2.resize(downsampled, STANDARD_SIZE,
                         interpolation=cv2.INTER_NEAREST)

    return sampled


def perform_sampling_analysis(grayscale, image_name, output_dir):
    """
    Perform sampling analysis at multiple resolutions and create
    comparison visualizations.

    Parameters:
        grayscale (ndarray): Input grayscale image.
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.

    Returns:
        sampled_images (list): List of (label, sampled_image) tuples.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 3: Image Sampling (Resolution Analysis)")
    print(f"{'='*60}")

    sampled_images = []

    for width, height, label in SAMPLING_RESOLUTIONS:
        sampled = apply_sampling(grayscale, width, height)
        sampled_images.append((label, sampled))

        # Print analysis for each resolution
        print(f"\n  Resolution: {label}")
        print(f"    Downsample to  : {width} x {height}")
        print(f"    Total Pixels   : {width * height:,}")
        print(f"    Pixel Ratio    : {(width * height) / (512 * 512) * 100:.1f}%")

        # Save individual sampled image
        save_path = os.path.join(output_dir, f"{image_name}_sampled_{width}x{height}.png")
        cv2.imwrite(save_path, sampled)
        print(f"    [SAVED] {save_path}")

    # Create comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Sampling Analysis (Resolution Reduction) - {image_name}",
                 fontsize=14, fontweight='bold')

    for idx, (label, sampled) in enumerate(sampled_images):
        axes[idx].imshow(sampled, cmap='gray')
        axes[idx].set_title(label, fontsize=10)
        axes[idx].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_sampling_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] Sampling comparison: {save_path}")

    return sampled_images


# ============================================================================
# TASK 4: Image Quantization (Gray Level Reduction)
# ============================================================================

def apply_quantization(grayscale, num_levels):
    """
    Quantize the grayscale image to a specified number of gray levels.

    Quantization reduces the number of distinct intensity values in
    the image. This simulates what happens when images are stored
    with fewer bits per pixel — smooth gradients become flat regions
    and fine tonal variations in text are lost.

    Formula: quantized = floor(pixel / (256 / levels)) * (256 / levels)

    Parameters:
        grayscale (ndarray): Input grayscale image (8-bit, 0-255).
        num_levels (int): Number of gray levels to quantize to.

    Returns:
        quantized (ndarray): Quantized image.
    """
    # Calculate the quantization step size
    # For 256 levels: step = 1 (no change)
    # For 16 levels:  step = 16 (groups of 16 intensities)
    # For 4 levels:   step = 64 (groups of 64 intensities)
    step = 256 // num_levels

    # Apply quantization: divide by step (integer division), multiply back
    quantized = (grayscale // step) * step

    # Ensure the output uses the full range for better visualization
    # Scale the quantized values to span 0-255
    if num_levels < 256:
        quantized = (quantized.astype(np.float64) / (256 - step) * 255).astype(np.uint8)

    return quantized


def perform_quantization_analysis(grayscale, image_name, output_dir):
    """
    Perform quantization analysis at multiple bit depths and create
    comparison visualizations.

    Parameters:
        grayscale (ndarray): Input grayscale image.
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.

    Returns:
        quantized_images (list): List of (label, quantized_image) tuples.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 4: Image Quantization (Gray Level Reduction)")
    print(f"{'='*60}")

    quantized_images = []

    for num_levels, label in QUANTIZATION_LEVELS:
        quantized = apply_quantization(grayscale, num_levels)
        quantized_images.append((label, quantized))

        # Calculate bits per pixel
        bits = int(np.log2(num_levels))

        # Count unique intensity values
        unique_values = len(np.unique(quantized))

        print(f"\n  Quantization: {label}")
        print(f"    Bits per pixel : {bits}")
        print(f"    Gray Levels    : {num_levels}")
        print(f"    Unique Values  : {unique_values}")
        print(f"    Storage Ratio  : {bits / 8 * 100:.1f}% of 8-bit")

        # Save individual quantized image
        save_path = os.path.join(output_dir, f"{image_name}_quantized_{num_levels}levels.png")
        cv2.imwrite(save_path, quantized)
        print(f"    [SAVED] {save_path}")

    # Create comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Quantization Analysis (Gray Level Reduction) - {image_name}",
                 fontsize=14, fontweight='bold')

    for idx, (label, quantized) in enumerate(quantized_images):
        axes[idx].imshow(quantized, cmap='gray')
        axes[idx].set_title(label, fontsize=10)
        axes[idx].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_quantization_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] Quantization comparison: {save_path}")

    return quantized_images


# ============================================================================
# TASK 5: Quality Observation & Analysis
# ============================================================================

def print_observations(image_name):
    """
    Print detailed observations about the effects of sampling and
    quantization on document quality.

    Parameters:
        image_name (str): Name of the image being analyzed.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 5: Quality Observation & Analysis - {image_name}")
    print(f"{'='*60}")

    print("\n  --- SAMPLING OBSERVATIONS ---")
    print()
    print("  1. Loss of Fine Text Details:")
    print("     - At 512x512 (high res): Text remains sharp and all")
    print("       characters are clearly distinguishable. Fine serifs")
    print("       and thin strokes are well-preserved.")
    print("     - At 256x256 (medium res): Slight blurring of small text.")
    print("       Fine details like punctuation and thin strokes begin")
    print("       to merge. Still readable for standard font sizes.")
    print("     - At 128x128 (low res): Significant loss of detail.")
    print("       Small fonts become unreadable, characters merge,")
    print("       and the document appears heavily pixelated.")
    print()
    print("  2. Readability Degradation:")
    print("     - High resolution preserves full readability.")
    print("     - Medium resolution is acceptable for large fonts (>12pt)")
    print("       but degrades smaller text and footnotes.")
    print("     - Low resolution makes most text unreadable. Only large")
    print("       headings remain partially recognizable.")
    print()
    print("  3. OCR Suitability:")
    print("     - 512x512: Excellent for OCR — high character recognition")
    print("       accuracy expected (>95%).")
    print("     - 256x256: Moderate OCR performance — accuracy drops for")
    print("       small fonts, may produce errors with similar characters")
    print("       (e.g., 'l' vs 'I', '0' vs 'O').")
    print("     - 128x128: Poor OCR suitability — recognition accuracy")
    print("       would fall below usable thresholds (<70%).")

    print("\n  --- QUANTIZATION OBSERVATIONS ---")
    print()
    print("  1. Loss of Fine Text Details:")
    print("     - 8-bit (256 levels): No visible degradation. Full")
    print("       tonal range preserved — text edges are smooth.")
    print("     - 4-bit (16 levels): Visible contouring in gradient")
    print("       areas. Text contrast is preserved but subtle shading")
    print("       differences are lost (e.g., pencil vs pen marks).")
    print("     - 2-bit (4 levels): Severe posterization effect. Text")
    print("       appears harsh with stark transitions. Fine strokes")
    print("       may disappear entirely if their intensity falls")
    print("       between quantization thresholds.")
    print()
    print("  2. Readability Degradation:")
    print("     - 8-bit: No degradation — identical to original.")
    print("     - 4-bit: Minimal impact on black text on white background,")
    print("       but colored or gray text quality drops noticeably.")
    print("     - 2-bit: Readable only for high-contrast black/white text.")
    print("       Any mid-tone content (stamps, logos, watermarks) is lost.")
    print()
    print("  3. OCR Suitability:")
    print("     - 8-bit: Excellent — same as original grayscale.")
    print("     - 4-bit: Good for high-contrast documents; accuracy may")
    print("       drop for documents with varied ink colors or faded text.")
    print("     - 2-bit: Only suitable for clean, high-contrast printed")
    print("       text. Handwritten or faded documents will fail OCR.")


def create_comparison_figure(original, grayscale, sampled_images,
                              quantized_images, image_name, output_dir):
    """
    Create a single comprehensive comparison figure showing all
    processing stages.

    Parameters:
        original (ndarray): Original color image.
        grayscale (ndarray): Grayscale image.
        sampled_images (list): List of (label, image) from sampling.
        quantized_images (list): List of (label, image) from quantization.
        image_name (str): Name for output file.
        output_dir (str): Directory to save the figure.
    """
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f"Complete Document Quality Analysis - {image_name}",
                 fontsize=16, fontweight='bold')

    # Row 1: Original + Sampled images
    axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Original (Color)", fontsize=10)
    axes[0, 0].axis('off')

    for idx, (label, sampled) in enumerate(sampled_images):
        axes[0, idx + 1].imshow(sampled, cmap='gray')
        axes[0, idx + 1].set_title(f"Sampled: {label}", fontsize=9)
        axes[0, idx + 1].axis('off')

    # Row 2: Grayscale + Quantized images
    axes[1, 0].imshow(grayscale, cmap='gray')
    axes[1, 0].set_title("Grayscale (Original)", fontsize=10)
    axes[1, 0].axis('off')

    for idx, (label, quantized) in enumerate(quantized_images):
        axes[1, idx + 1].imshow(quantized, cmap='gray')
        axes[1, idx + 1].set_title(f"Quantized: {label}", fontsize=9)
        axes[1, idx + 1].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_complete_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] Complete comparison figure: {save_path}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def process_single_image(image_path, image_name, output_dir):
    """
    Run the complete document scanning pipeline on a single image.

    Parameters:
        image_path (str): Path to the input document image.
        image_name (str): Descriptive name for the image.
        output_dir (str): Directory to save output images.
    """
    print(f"\n{'#'*70}")
    print(f"  Processing: {image_name}")
    print(f"  File: {image_path}")
    print(f"{'#'*70}")

    # Task 2: Image Acquisition
    original, grayscale = load_and_preprocess(image_path)
    if original is None:
        return

    display_acquisition(original, grayscale, image_name, output_dir)

    # Task 3: Sampling Analysis
    sampled_images = perform_sampling_analysis(grayscale, image_name, output_dir)

    # Task 4: Quantization Analysis
    quantized_images = perform_quantization_analysis(grayscale, image_name, output_dir)

    # Task 5: Quality Observations
    print_observations(image_name)

    # Create comprehensive comparison figure
    create_comparison_figure(original, grayscale, sampled_images,
                            quantized_images, image_name, output_dir)


def main():
    """Main function to run the Smart Document Scanner system."""

    # Task 1: Welcome message
    print_welcome()

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Define input images for 3 sample runs
    input_images = [
        ("document1.png", "Printed_Text_Document"),
        ("document2.png", "Scanned_PDF_Page"),
        ("document3.png", "Photographed_Document")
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
        print(f"  Please place document images in: {INPUT_DIR}")
        print("  Expected files: document1.png, document2.png, document3.png")
        sys.exit(1)

    # Process each image through the full pipeline
    for image_path, image_name in available_images:
        process_single_image(image_path, image_name, OUTPUT_DIR)

    # Final summary
    print(f"\n{'='*70}")
    print(f"  PROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"  Images Processed : {len(available_images)}")
    print(f"  Output Directory : {OUTPUT_DIR}")
    print(f"  Files Generated  : {len(os.listdir(OUTPUT_DIR))}")
    print(f"\n  All output images have been saved successfully.")
    print(f"  Thank you for using the Smart Document Scanner!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
