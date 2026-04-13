# ============================================================================
# Student Name  : Nishant Singh
# Roll No       : 2301010417
# Course        : BTech CSE G
# Unit          : Image Processing & Computer Vision
# Assignment    : Assignment 4 - Feature-Based Traffic Monitoring System
# Date          : 13-04-2026
# Description   : This program implements a feature-based traffic analysis
#                 system using edge detection (Sobel, Canny), object
#                 representation (contours, bounding boxes), and feature
#                 extraction (ORB, SIFT). It demonstrates how classical
#                 computer vision techniques support traffic monitoring.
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

# Edge detection parameters
CANNY_LOW_THRESHOLD = 50     # Lower threshold for Canny
CANNY_HIGH_THRESHOLD = 150   # Upper threshold for Canny

# Contour filtering parameters
MIN_CONTOUR_AREA = 500       # Minimum area to consider a valid object

# Feature detection parameters
ORB_FEATURES = 500           # Max number of ORB features
SIFT_FEATURES = 500          # Max number of SIFT features

# Input/output directories
INPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


# ============================================================================
# WELCOME MESSAGE
# ============================================================================

def print_welcome():
    """Display a welcome message describing the traffic monitoring system."""
    print("=" * 70)
    print("  FEATURE-BASED TRAFFIC MONITORING SYSTEM")
    print("=" * 70)
    print()
    print("  Course  : Image Processing & Computer Vision")
    print("  Student : Nishant Singh (2301010417)")
    print("  Section : BTech CSE G")
    print()
    print("  SYSTEM DESCRIPTION:")
    print("  -------------------")
    print("  Traffic monitoring systems rely on detecting vehicles, lanes,")
    print("  and pedestrians. Feature extraction and object representation")
    print("  are fundamental steps in modern intelligent transportation")
    print("  systems (ITS).")
    print()
    print("  This system implements:")
    print("    1. Edge Detection (Sobel & Canny)")
    print("    2. Object Representation (Contours & Bounding Boxes)")
    print("    3. Feature Extraction (ORB & SIFT)")
    print("    4. Comparative Analysis")
    print("=" * 70)
    print()


# ============================================================================
# IMAGE LOADING
# ============================================================================

def load_and_preprocess(image_path):
    """
    Load a traffic image, resize, and convert to grayscale.

    Parameters:
        image_path (str): Path to the traffic image.

    Returns:
        original (ndarray): Original color image resized.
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

    return original, grayscale


# ============================================================================
# TASK 1: Edge Detection
# ============================================================================

def apply_sobel_edge_detection(grayscale):
    """
    Apply Sobel operator for edge detection.

    The Sobel operator computes the gradient of the image intensity
    in the X and Y directions using convolution with 3x3 kernels:

    Sobel_X kernel:        Sobel_Y kernel:
    [-1  0  1]             [-1 -2 -1]
    [-2  0  2]             [ 0  0  0]
    [-1  0  1]             [ 1  2  1]

    The gradient magnitude gives edge strength at each pixel.
    In traffic images, Sobel detects vehicle boundaries, lane markings,
    and road edges.

    Parameters:
        grayscale (ndarray): Input grayscale image.

    Returns:
        sobel_combined (ndarray): Combined Sobel edge magnitude.
        sobel_x (ndarray): Horizontal edges.
        sobel_y (ndarray): Vertical edges.
    """
    # Compute gradients in X and Y directions
    # Using 64-bit float to avoid clipping negative values
    sobel_x = cv2.Sobel(grayscale, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(grayscale, cv2.CV_64F, 0, 1, ksize=3)

    # Take absolute values
    abs_sobel_x = np.uint8(np.absolute(sobel_x))
    abs_sobel_y = np.uint8(np.absolute(sobel_y))

    # Combine X and Y gradients using magnitude
    # magnitude = sqrt(Gx² + Gy²)
    sobel_combined = cv2.magnitude(sobel_x, sobel_y)
    sobel_combined = np.uint8(np.clip(sobel_combined, 0, 255))

    return sobel_combined, abs_sobel_x, abs_sobel_y


def apply_canny_edge_detection(grayscale):
    """
    Apply Canny edge detection algorithm.

    Canny is a multi-stage edge detector:
    1. Gaussian smoothing (noise reduction)
    2. Gradient computation (Sobel-like)
    3. Non-maximum suppression (thin edges)
    4. Double thresholding (strong/weak edges)
    5. Edge tracking by hysteresis

    Canny produces cleaner, thinner edges compared to Sobel,
    making it better for precise object boundary detection.

    Parameters:
        grayscale (ndarray): Input grayscale image.

    Returns:
        canny_edges (ndarray): Canny edge map (binary).
    """
    # Apply Gaussian blur first for noise reduction
    blurred = cv2.GaussianBlur(grayscale, (5, 5), 1.4)

    # Apply Canny edge detection
    canny_edges = cv2.Canny(blurred, CANNY_LOW_THRESHOLD, CANNY_HIGH_THRESHOLD)

    return canny_edges


def perform_edge_detection(grayscale, image_name, output_dir):
    """
    Perform edge detection using both Sobel and Canny, and compare.

    Parameters:
        grayscale (ndarray): Input grayscale image.
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.

    Returns:
        sobel_combined (ndarray): Sobel edge result.
        canny_edges (ndarray): Canny edge result.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 1: Edge Detection")
    print(f"{'='*60}")

    # Apply Sobel
    sobel_combined, sobel_x, sobel_y = apply_sobel_edge_detection(grayscale)
    sobel_edge_pixels = np.count_nonzero(sobel_combined > 30)
    print(f"\n  Sobel Edge Detection:")
    print(f"    Kernel Size  : 3x3")
    print(f"    Edge Pixels  : {sobel_edge_pixels:,} "
          f"({sobel_edge_pixels / grayscale.size * 100:.1f}%)")

    # Apply Canny
    canny_edges = apply_canny_edge_detection(grayscale)
    canny_edge_pixels = np.count_nonzero(canny_edges)
    print(f"\n  Canny Edge Detection:")
    print(f"    Low Threshold  : {CANNY_LOW_THRESHOLD}")
    print(f"    High Threshold : {CANNY_HIGH_THRESHOLD}")
    print(f"    Edge Pixels    : {canny_edge_pixels:,} "
          f"({canny_edge_pixels / grayscale.size * 100:.1f}%)")

    # Create comparison figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Edge Detection Comparison - {image_name}",
                 fontsize=14, fontweight='bold')

    axes[0, 0].imshow(grayscale, cmap='gray')
    axes[0, 0].set_title("Original Grayscale")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(sobel_x, cmap='gray')
    axes[0, 1].set_title("Sobel X (Horizontal Edges)")
    axes[0, 1].axis('off')

    axes[0, 2].imshow(sobel_y, cmap='gray')
    axes[0, 2].set_title("Sobel Y (Vertical Edges)")
    axes[0, 2].axis('off')

    axes[1, 0].imshow(sobel_combined, cmap='gray')
    axes[1, 0].set_title("Sobel Combined Magnitude")
    axes[1, 0].axis('off')

    axes[1, 1].imshow(canny_edges, cmap='gray')
    axes[1, 1].set_title(f"Canny Edges ({CANNY_LOW_THRESHOLD}/{CANNY_HIGH_THRESHOLD})")
    axes[1, 1].axis('off')

    # Edge comparison (overlay)
    axes[1, 2].imshow(grayscale, cmap='gray', alpha=0.5)
    axes[1, 2].imshow(canny_edges, cmap='Reds', alpha=0.5)
    axes[1, 2].set_title("Canny Edges Overlay")
    axes[1, 2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_edge_detection.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] {save_path}")

    # Save individual edge images
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_sobel_edges.png"), sobel_combined)
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_canny_edges.png"), canny_edges)

    return sobel_combined, canny_edges


# ============================================================================
# TASK 2: Object Representation
# ============================================================================

def perform_object_representation(original, grayscale, image_name, output_dir):
    """
    Detect contours, draw bounding boxes, and compute object properties.

    Contour detection finds the boundaries of objects in binary images.
    In traffic monitoring:
    - Each contour may represent a vehicle, pedestrian, or road feature
    - Bounding boxes help localize objects for tracking
    - Area/perimeter help classify object types (car vs truck vs person)

    Parameters:
        original (ndarray): Original color image.
        grayscale (ndarray): Grayscale image.
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.

    Returns:
        contours (list): Detected contours.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 2: Object Representation")
    print(f"{'='*60}")

    # Apply Otsu's thresholding for binary image
    _, binary = cv2.threshold(grayscale, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Apply morphological closing to fill gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Find contours
    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter contours by minimum area
    significant_contours = [c for c in contours if cv2.contourArea(c) >= MIN_CONTOUR_AREA]

    print(f"\n  Contour Detection:")
    print(f"    Total Contours Found    : {len(contours)}")
    print(f"    Min Area Filter         : {MIN_CONTOUR_AREA} pixels²")
    print(f"    Significant Contours    : {len(significant_contours)}")

    # Draw contours and bounding boxes
    contour_image = original.copy()
    bbox_image = original.copy()

    # Draw all significant contours in green
    cv2.drawContours(contour_image, significant_contours, -1, (0, 255, 0), 2)

    # Print object properties and draw bounding boxes
    print(f"\n  Detected Objects:")
    print(f"  {'Object':<10} {'Area (px²)':<12} {'Perimeter (px)':<15} "
          f"{'Bounding Box (x,y,w,h)'}")
    print(f"  {'-'*65}")

    for idx, contour in enumerate(significant_contours[:20]):  # Limit to 20
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        x, y, w, h = cv2.boundingRect(contour)

        # Draw bounding box in blue
        cv2.rectangle(bbox_image, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Add object number label
        cv2.putText(bbox_image, f"#{idx+1}", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

        print(f"  #{idx+1:<8} {area:<12.0f} {perimeter:<15.1f} "
              f"({x}, {y}, {w}, {h})")

    if len(significant_contours) > 20:
        print(f"  ... and {len(significant_contours) - 20} more objects")

    # Create comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Object Representation - {image_name}",
                 fontsize=14, fontweight='bold')

    axes[0].imshow(binary, cmap='gray')
    axes[0].set_title("Binary (Otsu Threshold)")
    axes[0].axis('off')

    axes[1].imshow(cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Contours ({len(significant_contours)} objects)")
    axes[1].axis('off')

    axes[2].imshow(cv2.cvtColor(bbox_image, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Bounding Boxes")
    axes[2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_object_representation.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] {save_path}")

    # Save individual images
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_contours.png"), contour_image)
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_bounding_boxes.png"), bbox_image)

    return significant_contours


# ============================================================================
# TASK 3: Feature Extraction
# ============================================================================

def perform_feature_extraction(original, grayscale, image_name, output_dir):
    """
    Extract features using ORB and SIFT detectors.

    ORB (Oriented FAST and Rotated BRIEF):
    - Fast, binary descriptor (patent-free)
    - Good for real-time applications
    - Rotation invariant, scale-aware

    SIFT (Scale-Invariant Feature Transform):
    - Scale and rotation invariant
    - More accurate but slower than ORB
    - Produces 128-dimensional float descriptors
    - Excellent for matching across viewpoints

    In traffic monitoring, features help:
    - Track vehicles across frames
    - Detect lane markings and road signs
    - Match objects for re-identification

    Parameters:
        original (ndarray): Original color image.
        grayscale (ndarray): Grayscale image.
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 3: Feature Extraction")
    print(f"{'='*60}")

    # --- ORB Feature Detection ---
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    orb_keypoints, orb_descriptors = orb.detectAndCompute(grayscale, None)

    # Draw ORB keypoints
    orb_image = cv2.drawKeypoints(
        original.copy(), orb_keypoints, None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    print(f"\n  ORB Feature Detection:")
    print(f"    Max Features  : {ORB_FEATURES}")
    print(f"    Keypoints Found: {len(orb_keypoints)}")
    if orb_descriptors is not None:
        print(f"    Descriptor Size: {orb_descriptors.shape}")
        print(f"    Descriptor Type: Binary (32 bytes per keypoint)")

    # --- SIFT Feature Detection ---
    sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
    sift_keypoints, sift_descriptors = sift.detectAndCompute(grayscale, None)

    # Draw SIFT keypoints
    sift_image = cv2.drawKeypoints(
        original.copy(), sift_keypoints, None,
        color=(0, 0, 255),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    print(f"\n  SIFT Feature Detection:")
    print(f"    Max Features  : {SIFT_FEATURES}")
    print(f"    Keypoints Found: {len(sift_keypoints)}")
    if sift_descriptors is not None:
        print(f"    Descriptor Size: {sift_descriptors.shape}")
        print(f"    Descriptor Type: Float (128 values per keypoint)")

    # Create comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Feature Extraction - {image_name}",
                 fontsize=14, fontweight='bold')

    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    axes[1].imshow(cv2.cvtColor(orb_image, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"ORB Keypoints ({len(orb_keypoints)})")
    axes[1].axis('off')

    axes[2].imshow(cv2.cvtColor(sift_image, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"SIFT Keypoints ({len(sift_keypoints)})")
    axes[2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_feature_extraction.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] {save_path}")

    # Save individual feature images
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_orb_features.png"), orb_image)
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_sift_features.png"), sift_image)


# ============================================================================
# TASK 4: Comparative Analysis
# ============================================================================

def print_comparative_analysis():
    """Print detailed comparison of edge detectors and feature extractors."""
    print(f"\n{'='*60}")
    print(f"  TASK 4: Comparative Analysis")
    print(f"{'='*60}")

    print("\n  --- EDGE DETECTOR COMPARISON ---")
    print()
    print("  +----------------+----------------------+----------------------+")
    print("  | Criterion      | Sobel                | Canny                |")
    print("  +----------------+----------------------+----------------------+")
    print("  | Type           | Gradient-based       | Multi-stage          |")
    print("  | Output         | Gradient magnitude   | Binary edge map      |")
    print("  | Edge Thickness | Thick (multi-pixel)  | Thin (single-pixel)  |")
    print("  | Noise Handling | Sensitive to noise    | Built-in smoothing   |")
    print("  | Parameters     | Kernel size only     | Two thresholds       |")
    print("  | Speed          | Very fast            | Moderate             |")
    print("  | Use Case       | Gradient analysis    | Object boundaries    |")
    print("  +----------------+----------------------+----------------------+")
    print()
    print("  For traffic monitoring, Canny is generally preferred because:")
    print("  - Thin, precise edges help in accurate vehicle boundary detection")
    print("  - Non-maximum suppression reduces false detections")
    print("  - Hysteresis thresholding connects broken edges from lane markings")

    print("\n  --- FEATURE EXTRACTOR COMPARISON ---")
    print()
    print("  +----------------+----------------------+----------------------+")
    print("  | Criterion      | ORB                  | SIFT                 |")
    print("  +----------------+----------------------+----------------------+")
    print("  | Speed          | Very fast            | Slower               |")
    print("  | Descriptor     | Binary (32 bytes)    | Float (512 bytes)    |")
    print("  | Scale Invariant| Limited              | Excellent            |")
    print("  | Rotation Inv.  | Yes                  | Yes                  |")
    print("  | Matching Speed | Hamming dist(fast)   | L2 distance (slow)   |")
    print("  | Accuracy       | Good                 | Excellent            |")
    print("  | Patent         | Free                 | Free (since 2020)    |")
    print("  +----------------+----------------------+----------------------+")
    print()
    print("  For traffic monitoring, both have valuable applications:")
    print("  - ORB: Real-time vehicle tracking (speed is critical)")
    print("  - SIFT: License plate matching, sign recognition (accuracy matters)")

    print("\n  --- HOW FEATURES SUPPORT TRAFFIC MONITORING ---")
    print()
    print("  1. Vehicle Detection & Counting:")
    print("     - Edges define vehicle boundaries for detection")
    print("     - Contours + bounding boxes localize each vehicle")
    print("     - Area/perimeter classify vehicle types (car/truck/bike)")
    print()
    print("  2. Vehicle Tracking:")
    print("     - Feature descriptors (ORB/SIFT) enable matching the same")
    print("       vehicle across consecutive frames")
    print("     - This allows speed estimation and trajectory analysis")
    print()
    print("  3. Lane Detection:")
    print("     - Sobel horizontal edges detect lane markings")
    print("     - Canny provides precise lane boundary positions")
    print()
    print("  4. Traffic Sign Recognition:")
    print("     - SIFT features are robust to viewpoint changes, making")
    print("       them ideal for recognizing signs from different angles")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def process_single_image(image_path, image_name, output_dir):
    """
    Run the complete traffic monitoring pipeline on a single image.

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

    # Task 1: Edge Detection
    sobel_edges, canny_edges = perform_edge_detection(
        grayscale, image_name, output_dir)

    # Task 2: Object Representation
    contours = perform_object_representation(
        original, grayscale, image_name, output_dir)

    # Task 3: Feature Extraction
    perform_feature_extraction(original, grayscale, image_name, output_dir)


def main():
    """Main function to run the Traffic Monitoring system."""

    # Welcome message
    print_welcome()

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Define input images for 3 sample runs
    input_images = [
        ("traffic1.png", "Road_Intersection"),
        ("traffic2.png", "Highway"),
        ("traffic3.png", "Pedestrian_Crossing")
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
        print(f"  Please place traffic images in: {INPUT_DIR}")
        sys.exit(1)

    # Process each image
    for image_path, image_name in available_images:
        process_single_image(image_path, image_name, OUTPUT_DIR)

    # Task 4: Comparative Analysis (printed once at the end)
    print_comparative_analysis()

    # Final summary
    print(f"\n{'='*70}")
    print(f"  PROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"  Images Processed : {len(available_images)}")
    print(f"  Output Directory : {OUTPUT_DIR}")
    print(f"  Files Generated  : {len(os.listdir(OUTPUT_DIR))}")
    print(f"\n  All output images have been saved successfully.")
    print(f"  Thank you for using the Traffic Monitoring System!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
