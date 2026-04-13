# ============================================================================
# Student Name  : Nishant Singh
# Roll No       : 2301010417
# Course        : BTech CSE G
# Unit          : Image Processing & Computer Vision
# Assignment    : Assignment 3 - Medical Image Compression & Segmentation
# Date          : 13-04-2026
# Description   : This program focuses on compressing medical images using
#                 Run Length Encoding (RLE) and segmenting meaningful regions
#                 using thresholding and morphological operations. It analyzes
#                 compression efficiency and clinical relevance of segmented
#                 regions from X-ray, MRI, and CT scan images.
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

# Morphological kernel size
MORPH_KERNEL_SIZE = (5, 5)

# Input/output directories
INPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


# ============================================================================
# WELCOME MESSAGE
# ============================================================================

def print_welcome():
    """Display a welcome message describing the medical image system."""
    print("=" * 70)
    print("  MEDICAL IMAGE COMPRESSION & SEGMENTATION SYSTEM")
    print("=" * 70)
    print()
    print("  Course  : Image Processing & Computer Vision")
    print("  Student : Nishant Singh (2301010417)")
    print("  Section : BTech CSE G")
    print()
    print("  SYSTEM DESCRIPTION:")
    print("  -------------------")
    print("  Medical imaging systems (X-ray, MRI, CT) generate large volumes")
    print("  of data. Efficient storage through compression and accurate")
    print("  segmentation of regions of interest (tumors, bones, organs)")
    print("  are critical in healthcare diagnostics.")
    print()
    print("  This system implements:")
    print("    1. Image Compression using Run Length Encoding (RLE)")
    print("    2. Image Segmentation using Thresholding (Global & Otsu)")
    print("    3. Morphological Processing (Dilation & Erosion)")
    print("    4. Clinical Relevance Analysis")
    print("=" * 70)
    print()


# ============================================================================
# TASK 1: Image Compression (Run Length Encoding)
# ============================================================================

def load_and_preprocess(image_path):
    """
    Load a medical image and convert to grayscale.

    Parameters:
        image_path (str): Path to the medical image.

    Returns:
        original (ndarray): Original image resized.
        grayscale (ndarray): Grayscale version.
    """
    original = cv2.imread(image_path)
    if original is None:
        print(f"  [ERROR] Could not load image: {image_path}")
        return None, None

    print(f"  Source File    : {os.path.basename(image_path)}")
    print(f"  Original Size  : {original.shape[1]} x {original.shape[0]} pixels")

    original = cv2.resize(original, STANDARD_SIZE, interpolation=cv2.INTER_LINEAR)
    grayscale = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    print(f"  Resized To     : {STANDARD_SIZE[0]} x {STANDARD_SIZE[1]}")
    print(f"  Grayscale      : Converted")
    print(f"  Intensity Range: [{grayscale.min()}, {grayscale.max()}]")

    return original, grayscale


def run_length_encode(image):
    """
    Perform Run Length Encoding (RLE) on a grayscale image.

    RLE is a lossless compression technique that stores consecutive
    runs of the same pixel value as (value, count) pairs. It is
    particularly effective for images with large uniform regions,
    which is common in medical images (dark backgrounds, uniform
    tissue regions).

    The encoding works row-by-row:
    - Flatten each row into a 1D sequence
    - Identify consecutive runs of identical values
    - Store each run as (intensity_value, run_length)

    Parameters:
        image (ndarray): 2D grayscale image.

    Returns:
        encoded (list): List of (value, count) tuples.
        original_size (int): Size of original image in bytes.
        compressed_size (int): Estimated size of compressed data in bytes.
    """
    # Flatten the image to a 1D array (row-by-row scanning)
    flat = image.flatten()
    encoded = []

    # Track current run
    current_value = flat[0]
    count = 1

    # Scan through all pixels
    for i in range(1, len(flat)):
        if flat[i] == current_value and count < 255:
            # Same value, extend the run
            count += 1
        else:
            # Different value or max count reached, store the run
            encoded.append((current_value, count))
            current_value = flat[i]
            count = 1

    # Don't forget the last run
    encoded.append((current_value, count))

    # Calculate sizes
    # Original: 1 byte per pixel (8-bit grayscale)
    original_size = flat.size  # in bytes

    # Compressed: 2 bytes per run (1 byte value + 1 byte count)
    compressed_size = len(encoded) * 2  # in bytes

    return encoded, original_size, compressed_size


def perform_compression(grayscale, image_name, output_dir):
    """
    Perform RLE compression and display results.

    Parameters:
        grayscale (ndarray): Input grayscale image.
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 1: Image Compression (Run Length Encoding)")
    print(f"{'='*60}")

    # Perform RLE encoding
    encoded, original_size, compressed_size = run_length_encode(grayscale)

    # Calculate compression metrics
    compression_ratio = original_size / compressed_size if compressed_size > 0 else float('inf')
    storage_savings = (1 - compressed_size / original_size) * 100

    print(f"\n  Compression Results for {image_name}:")
    print(f"  {'-'*50}")
    print(f"  Original Size      : {original_size:,} bytes ({original_size / 1024:.1f} KB)")
    print(f"  Compressed Size    : {compressed_size:,} bytes ({compressed_size / 1024:.1f} KB)")
    print(f"  Compression Ratio  : {compression_ratio:.2f}:1")
    print(f"  Storage Savings    : {storage_savings:.1f}%")
    print(f"  Number of Runs     : {len(encoded):,}")
    print(f"  Avg Run Length     : {original_size / len(encoded):.2f} pixels")
    print(f"  {'-'*50}")

    if compression_ratio > 1:
        print(f"  Result: COMPRESSION ACHIEVED — {storage_savings:.1f}% space saved!")
    else:
        print(f"  Result: No compression benefit — image has high detail variation.")
        print(f"  Note: RLE works best on images with large uniform regions.")

    # Verify lossless: decode and compare
    decoded = rle_decode(encoded, grayscale.shape)
    is_lossless = np.array_equal(grayscale, decoded)
    print(f"\n  Lossless Verification: {'PASSED (OK)' if is_lossless else 'FAILED (ERROR)'}")

    # Visualize a portion of the RLE encoding
    print(f"\n  Sample RLE Encoding (first 10 runs):")
    print(f"  {'Run':<6} {'Value':<8} {'Length':<8}")
    for i, (val, cnt) in enumerate(encoded[:10]):
        print(f"  {i+1:<6} {val:<8} {cnt:<8}")

    # Save the RLE output as a text file
    rle_path = os.path.join(output_dir, f"{image_name}_rle_encoding.txt")
    with open(rle_path, 'w') as f:
        f.write(f"RLE Encoding for {image_name}\n")
        f.write(f"Original Size: {original_size} bytes\n")
        f.write(f"Compressed Size: {compressed_size} bytes\n")
        f.write(f"Compression Ratio: {compression_ratio:.2f}:1\n")
        f.write(f"Storage Savings: {storage_savings:.1f}%\n\n")
        f.write("Run#, Value, Length\n")
        for i, (val, cnt) in enumerate(encoded):
            f.write(f"{i+1}, {val}, {cnt}\n")
    print(f"\n  [SAVED] RLE data: {rle_path}")

    return compression_ratio, storage_savings


def rle_decode(encoded, shape):
    """
    Decode RLE encoded data back to an image.

    Parameters:
        encoded (list): List of (value, count) tuples.
        shape (tuple): Shape of the original image (height, width).

    Returns:
        decoded (ndarray): Reconstructed image.
    """
    flat = []
    for value, count in encoded:
        flat.extend([value] * count)
    decoded = np.array(flat, dtype=np.uint8).reshape(shape)
    return decoded


# ============================================================================
# TASK 2: Image Segmentation
# ============================================================================

def perform_segmentation(grayscale, image_name, output_dir):
    """
    Segment the medical image using Global and Otsu's thresholding.

    Segmentation separates regions of interest (bones, organs, tumors)
    from the background. In medical images:
    - X-rays: bones appear bright, soft tissue appears gray
    - MRI: different tissues have different intensities
    - CT: Hounsfield units distinguish tissue types

    Parameters:
        grayscale (ndarray): Input grayscale image.
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.

    Returns:
        global_thresh (ndarray): Globally thresholded image.
        otsu_thresh (ndarray): Otsu's thresholded image.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 2: Image Segmentation")
    print(f"{'='*60}")

    # 1. Global Thresholding
    # Uses a fixed threshold (mean intensity) to separate foreground/background
    global_threshold_value = int(grayscale.mean())
    _, global_thresh = cv2.threshold(grayscale, global_threshold_value,
                                     255, cv2.THRESH_BINARY)
    print(f"\n  Global Thresholding:")
    print(f"    Threshold Value : {global_threshold_value} (image mean)")
    print(f"    Foreground Pixels: {np.count_nonzero(global_thresh):,}")
    print(f"    Background Pixels: {global_thresh.size - np.count_nonzero(global_thresh):,}")

    # 2. Otsu's Thresholding
    # Automatically finds the optimal threshold that minimizes
    # intra-class variance (maximizes inter-class variance)
    otsu_value, otsu_thresh = cv2.threshold(grayscale, 0, 255,
                                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"\n  Otsu's Thresholding:")
    print(f"    Optimal Threshold: {otsu_value:.0f} (automatically computed)")
    print(f"    Foreground Pixels: {np.count_nonzero(otsu_thresh):,}")
    print(f"    Background Pixels: {otsu_thresh.size - np.count_nonzero(otsu_thresh):,}")

    # Create comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Image Segmentation - {image_name}", fontsize=14, fontweight='bold')

    axes[0].imshow(grayscale, cmap='gray')
    axes[0].set_title("Original Grayscale")
    axes[0].axis('off')

    axes[1].imshow(global_thresh, cmap='gray')
    axes[1].set_title(f"Global Threshold (T={global_threshold_value})")
    axes[1].axis('off')

    axes[2].imshow(otsu_thresh, cmap='gray')
    axes[2].set_title(f"Otsu's Threshold (T={otsu_value:.0f})")
    axes[2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_segmentation.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] {save_path}")

    # Save individual segmented images
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_global_thresh.png"), global_thresh)
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_otsu_thresh.png"), otsu_thresh)

    return global_thresh, otsu_thresh


# ============================================================================
# TASK 3: Morphological Processing
# ============================================================================

def perform_morphological_processing(segmented_image, method_name,
                                      image_name, output_dir):
    """
    Apply morphological operations to refine segmented regions.

    Dilation: Expands bright regions (fills small gaps in boundaries).
    Erosion: Shrinks bright regions (removes small noise).

    In medical imaging:
    - Dilation fills small holes within tissue boundaries
    - Erosion removes small noise spots (false positives)
    - Combination (closing/opening) produces clean segmentation

    Parameters:
        segmented_image (ndarray): Binary segmented image.
        method_name (str): "Global" or "Otsu" (for labeling).
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.

    Returns:
        dilated (ndarray): Dilated image.
        eroded (ndarray): Eroded image.
    """
    print(f"\n  Morphological Processing on {method_name} segmentation:")

    # Create structuring element (kernel)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL_SIZE)
    print(f"    Kernel Type : Rectangular ({MORPH_KERNEL_SIZE[0]}x{MORPH_KERNEL_SIZE[1]})")

    # Apply Dilation
    # Dilation adds pixels to the boundaries of objects
    dilated = cv2.dilate(segmented_image, kernel, iterations=1)
    print(f"    Dilation    : Applied (expands object boundaries)")
    print(f"      Foreground pixels: {np.count_nonzero(segmented_image):,} "
          f"-> {np.count_nonzero(dilated):,}")

    # Apply Erosion
    # Erosion removes pixels from object boundaries
    eroded = cv2.erode(segmented_image, kernel, iterations=1)
    print(f"    Erosion     : Applied (shrinks object boundaries)")
    print(f"      Foreground pixels: {np.count_nonzero(segmented_image):,} "
          f"-> {np.count_nonzero(eroded):,}")

    # Create comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Morphological Processing ({method_name}) - {image_name}",
                 fontsize=14, fontweight='bold')

    axes[0].imshow(segmented_image, cmap='gray')
    axes[0].set_title(f"{method_name} Segmentation")
    axes[0].axis('off')

    axes[1].imshow(dilated, cmap='gray')
    axes[1].set_title("After Dilation")
    axes[1].axis('off')

    axes[2].imshow(eroded, cmap='gray')
    axes[2].set_title("After Erosion")
    axes[2].axis('off')

    plt.tight_layout()
    mname = method_name.lower().replace("'", "")
    save_path = os.path.join(output_dir,
                             f"{image_name}_{mname}_morphology.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    [SAVED] {save_path}")

    # Save individual images
    cv2.imwrite(os.path.join(output_dir,
                f"{image_name}_{mname}_dilated.png"), dilated)
    cv2.imwrite(os.path.join(output_dir,
                f"{image_name}_{mname}_eroded.png"), eroded)

    return dilated, eroded


# ============================================================================
# TASK 4: Analysis and Interpretation
# ============================================================================

def print_analysis(image_name):
    """
    Print comparison of segmentation results and clinical relevance.

    Parameters:
        image_name (str): Name of the analyzed image.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 4: Analysis and Interpretation - {image_name}")
    print(f"{'='*60}")

    print("\n  --- SEGMENTATION COMPARISON ---")
    print()
    print("  1. Global Thresholding vs Otsu's Thresholding:")
    print("     - Global thresholding uses a fixed value (image mean) which")
    print("       may not be optimal for all medical images. It works well")
    print("       when the histogram is clearly bimodal.")
    print("     - Otsu's method automatically finds the optimal threshold")
    print("       by maximizing inter-class variance, making it more robust")
    print("       for varying image conditions.")
    print("     - Otsu's thresholding generally produces better segmentation")
    print("       for medical images because tissue histograms are often")
    print("       bimodal (tissue + background).")
    print()
    print("  2. Effect of Morphological Operations:")
    print("     - Dilation fills small gaps and holes within segmented regions,")
    print("       creating more complete and connected tissue boundaries.")
    print("       This is useful for ensuring complete organ/bone coverage.")
    print("     - Erosion removes small noise spots and thin protrusions,")
    print("       producing cleaner segmentation boundaries.")
    print("     - Combined use (closing = dilation + erosion) produces the")
    print("       most clinically useful segmentation results.")

    print("\n  --- CLINICAL RELEVANCE ---")
    print()
    print("  For X-RAY Images:")
    print("    - Segmentation isolates bone structures from soft tissue.")
    print("    - Helps identify fractures, bone density changes, or")
    print("      abnormal calcifications.")
    print("    - Compression enables efficient PACS storage and retrieval.")
    print()
    print("  For MRI Scans:")
    print("    - Segmentation differentiates gray matter, white matter,")
    print("      and cerebrospinal fluid (CSF).")
    print("    - Critical for tumor detection and volumetric analysis.")
    print("    - RLE compression helps manage large MRI dataset sizes.")
    print()
    print("  For CT Scans:")
    print("    - Segmentation identifies organs based on Hounsfield units.")
    print("    - Enables detection of tumors, cysts, and abnormal masses.")
    print("    - Efficient compression is essential as CT studies can")
    print("      contain hundreds of slices.")


def create_final_comparison(grayscale, global_thresh, otsu_thresh,
                             global_dilated, otsu_dilated,
                             image_name, output_dir):
    """
    Create a comprehensive final comparison figure.

    Parameters:
        grayscale (ndarray): Original grayscale image.
        global_thresh (ndarray): Global threshold result.
        otsu_thresh (ndarray): Otsu's threshold result.
        global_dilated (ndarray): Morphologically refined global thresh.
        otsu_dilated (ndarray): Morphologically refined Otsu's thresh.
        image_name (str): Name for the output file.
        output_dir (str): Directory to save the figure.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f"Complete Medical Image Analysis - {image_name}",
                 fontsize=16, fontweight='bold')

    # Row 1: Original, Global Thresh, Otsu Thresh
    axes[0, 0].imshow(grayscale, cmap='gray')
    axes[0, 0].set_title("Original Medical Image")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(global_thresh, cmap='gray')
    axes[0, 1].set_title("Global Thresholding")
    axes[0, 1].axis('off')

    axes[0, 2].imshow(otsu_thresh, cmap='gray')
    axes[0, 2].set_title("Otsu's Thresholding")
    axes[0, 2].axis('off')

    # Row 2: Histogram, Dilated Global, Dilated Otsu
    axes[1, 0].hist(grayscale.ravel(), bins=256, range=(0, 256),
                    color='steelblue', alpha=0.7)
    axes[1, 0].set_title("Intensity Histogram")
    axes[1, 0].set_xlabel("Pixel Intensity")
    axes[1, 0].set_ylabel("Frequency")

    axes[1, 1].imshow(global_dilated, cmap='gray')
    axes[1, 1].set_title("Global + Morphology (Dilated)")
    axes[1, 1].axis('off')

    axes[1, 2].imshow(otsu_dilated, cmap='gray')
    axes[1, 2].set_title("Otsu + Morphology (Dilated)")
    axes[1, 2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_complete_analysis.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] Complete analysis figure: {save_path}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def process_single_image(image_path, image_name, output_dir):
    """
    Run the complete medical image analysis pipeline on a single image.

    Parameters:
        image_path (str): Path to the input image.
        image_name (str): Descriptive name for the image.
        output_dir (str): Directory to save output images.
    """
    print(f"\n{'#'*70}")
    print(f"  Processing: {image_name}")
    print(f"  File: {image_path}")
    print(f"{'#'*70}")

    # Load and preprocess
    print(f"\n{'='*60}")
    print(f"  Image Loading & Preprocessing")
    print(f"{'='*60}")
    original, grayscale = load_and_preprocess(image_path)
    if original is None:
        return

    # Save original
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_original.png"), grayscale)

    # Task 1: Compression
    compression_ratio, savings = perform_compression(grayscale, image_name, output_dir)

    # Task 2: Segmentation
    global_thresh, otsu_thresh = perform_segmentation(grayscale, image_name, output_dir)

    # Task 3: Morphological Processing
    print(f"\n{'='*60}")
    print(f"  TASK 3: Morphological Processing")
    print(f"{'='*60}")

    global_dilated, global_eroded = perform_morphological_processing(
        global_thresh, "Global", image_name, output_dir)
    otsu_dilated, otsu_eroded = perform_morphological_processing(
        otsu_thresh, "Otsu", image_name, output_dir)

    # Task 4: Analysis
    print_analysis(image_name)

    # Create final comparison figure
    create_final_comparison(grayscale, global_thresh, otsu_thresh,
                            global_dilated, otsu_dilated,
                            image_name, output_dir)


def main():
    """Main function to run the Medical Image System."""

    # Welcome message
    print_welcome()

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Define input images for 3 sample runs
    input_images = [
        ("medical1_xray.png", "Chest_Xray"),
        ("medical2_mri.png", "Brain_MRI"),
        ("medical3_ct.png", "Abdominal_CT")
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
        print(f"  Please place medical images in: {INPUT_DIR}")
        sys.exit(1)

    # Process each image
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
    print(f"  Thank you for using the Medical Image System!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
