# ============================================================================
# Student Name  : Nishant Singh
# Roll No       : 2301010417
# Course        : BTech CSE G
# Unit          : Image Processing & Computer Vision
# Assignment    : Assignment 2 - Noise Modeling and Image Restoration
# Date          : 13-04-2026
# Description   : This program simulates real-world surveillance camera noise
#                 (Gaussian and Salt-and-Pepper) and restores image quality
#                 using classical spatial filtering techniques (Mean, Median,
#                 Gaussian). Performance is evaluated using MSE and PSNR.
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

# Noise parameters
GAUSSIAN_MEAN = 0       # Mean of Gaussian noise (sensor noise)
GAUSSIAN_SIGMA = 25     # Standard deviation of Gaussian noise
SALT_PEPPER_AMOUNT = 0.05  # Proportion of pixels corrupted (5%)

# Filter kernel size
KERNEL_SIZE = 5

# Input/output directories
INPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


# ============================================================================
# TASK 1: Welcome Message & System Introduction
# ============================================================================

def print_welcome():
    """Display a welcome message describing the image restoration system."""
    print("=" * 70)
    print("  IMAGE RESTORATION FOR SURVEILLANCE CAMERA SYSTEMS")
    print("=" * 70)
    print()
    print("  Course  : Image Processing & Computer Vision")
    print("  Student : Nishant Singh (2301010417)")
    print("  Section : BTech CSE G")
    print()
    print("  SYSTEM DESCRIPTION:")
    print("  -------------------")
    print("  Surveillance cameras operate in low-light, rain, fog, and")
    print("  dusty environments. Captured images are often corrupted by")
    print("  noise, making it difficult to identify people or vehicles.")
    print()
    print("  This system simulates real-world surveillance noise and")
    print("  restores image quality using classical filtering techniques.")
    print()
    print("  Processing Pipeline:")
    print("    1. Image Preprocessing (Load & Grayscale)")
    print("    2. Noise Modeling (Gaussian + Salt-and-Pepper)")
    print("    3. Image Restoration (Mean, Median, Gaussian Filters)")
    print("    4. Performance Evaluation (MSE & PSNR)")
    print("    5. Analytical Discussion & Comparison")
    print("=" * 70)
    print()


# ============================================================================
# TASK 1: Image Selection and Preprocessing
# ============================================================================

def load_and_preprocess(image_path):
    """
    Load a surveillance-style image, resize, and convert to grayscale.

    Parameters:
        image_path (str): Path to the input image.

    Returns:
        original (ndarray): Original color image resized to STANDARD_SIZE.
        grayscale (ndarray): Grayscale version of the image.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 1: Image Selection and Preprocessing")
    print(f"{'='*60}")

    # Load the image
    original = cv2.imread(image_path)
    if original is None:
        print(f"  [ERROR] Could not load image: {image_path}")
        return None, None

    # Print image metadata
    print(f"  Source File    : {os.path.basename(image_path)}")
    print(f"  Original Size  : {original.shape[1]} x {original.shape[0]} pixels")
    print(f"  Channels       : {original.shape[2] if len(original.shape) == 3 else 1}")

    # Resize to standard size
    original = cv2.resize(original, STANDARD_SIZE, interpolation=cv2.INTER_LINEAR)
    print(f"  Resized To     : {STANDARD_SIZE[0]} x {STANDARD_SIZE[1]}")

    # Convert to grayscale
    grayscale = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    print(f"  Grayscale      : Converted (Single channel)")
    print(f"  Intensity Range: [{grayscale.min()}, {grayscale.max()}]")
    print(f"  Mean Intensity : {grayscale.mean():.2f}")

    return original, grayscale


# ============================================================================
# TASK 2: Noise Modeling
# ============================================================================

def add_gaussian_noise(image, mean=GAUSSIAN_MEAN, sigma=GAUSSIAN_SIGMA):
    """
    Add Gaussian noise to simulate sensor noise in surveillance cameras.

    Gaussian noise is caused by sensor imperfections and electronic
    interference. It affects all pixels with random intensity variations
    following a normal distribution.

    Parameters:
        image (ndarray): Input grayscale image.
        mean (float): Mean of the Gaussian distribution.
        sigma (float): Standard deviation of the Gaussian distribution.

    Returns:
        noisy (ndarray): Image with Gaussian noise added.
    """
    # Generate random Gaussian noise with same shape as image
    noise = np.random.normal(mean, sigma, image.shape).astype(np.float64)

    # Add noise to image and clip to valid range [0, 255]
    noisy = np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)

    return noisy


def add_salt_pepper_noise(image, amount=SALT_PEPPER_AMOUNT):
    """
    Add Salt-and-Pepper noise to simulate transmission errors.

    Salt-and-Pepper noise randomly sets pixels to either maximum
    (255, salt/white) or minimum (0, pepper/black) values. This
    simulates digital transmission errors or faulty sensor pixels.

    Parameters:
        image (ndarray): Input grayscale image.
        amount (float): Proportion of pixels to corrupt (0 to 1).

    Returns:
        noisy (ndarray): Image with Salt-and-Pepper noise.
    """
    noisy = image.copy()
    total_pixels = image.size

    # Add salt (white) noise
    num_salt = int(total_pixels * amount / 2)
    salt_coords = [np.random.randint(0, dim, num_salt) for dim in image.shape]
    noisy[salt_coords[0], salt_coords[1]] = 255

    # Add pepper (black) noise
    num_pepper = int(total_pixels * amount / 2)
    pepper_coords = [np.random.randint(0, dim, num_pepper) for dim in image.shape]
    noisy[pepper_coords[0], pepper_coords[1]] = 0

    return noisy


def perform_noise_modeling(grayscale, image_name, output_dir):
    """
    Apply both noise models and display results.

    Parameters:
        grayscale (ndarray): Clean grayscale image.
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.

    Returns:
        gaussian_noisy (ndarray): Image with Gaussian noise.
        sp_noisy (ndarray): Image with Salt-and-Pepper noise.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 2: Noise Modeling")
    print(f"{'='*60}")

    # Apply Gaussian noise
    gaussian_noisy = add_gaussian_noise(grayscale)
    print(f"\n  Gaussian Noise Applied:")
    print(f"    Mean  = {GAUSSIAN_MEAN}")
    print(f"    Sigma = {GAUSSIAN_SIGMA}")
    print(f"    This simulates electronic sensor noise in surveillance cameras.")

    # Apply Salt-and-Pepper noise
    sp_noisy = add_salt_pepper_noise(grayscale)
    print(f"\n  Salt-and-Pepper Noise Applied:")
    print(f"    Amount = {SALT_PEPPER_AMOUNT * 100:.1f}% of pixels")
    print(f"    This simulates transmission errors or dead pixels.")

    # Display noisy images
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Noise Modeling - {image_name}", fontsize=14, fontweight='bold')

    axes[0].imshow(grayscale, cmap='gray')
    axes[0].set_title("Original (Clean)")
    axes[0].axis('off')

    axes[1].imshow(gaussian_noisy, cmap='gray')
    axes[1].set_title(f"Gaussian Noise (σ={GAUSSIAN_SIGMA})")
    axes[1].axis('off')

    axes[2].imshow(sp_noisy, cmap='gray')
    axes[2].set_title(f"Salt & Pepper ({SALT_PEPPER_AMOUNT*100:.0f}%)")
    axes[2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{image_name}_noisy_images.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [SAVED] {save_path}")

    # Save individual noisy images
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_gaussian_noisy.png"), gaussian_noisy)
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_sp_noisy.png"), sp_noisy)

    return gaussian_noisy, sp_noisy


# ============================================================================
# TASK 3: Image Restoration Techniques
# ============================================================================

def apply_restoration_filters(noisy_image, noise_type, image_name, output_dir):
    """
    Apply Mean, Median, and Gaussian filters to restore noisy image.

    Parameters:
        noisy_image (ndarray): Noisy input image.
        noise_type (str): "Gaussian" or "Salt-and-Pepper".
        image_name (str): Name for output files.
        output_dir (str): Directory to save outputs.

    Returns:
        results (dict): Dictionary mapping filter names to restored images.
    """
    print(f"\n  Restoring {noise_type} Noise:")

    results = {}

    # 1. Mean Filter (Averaging Filter)
    # Replaces each pixel with the average of its neighborhood.
    # Good for reducing Gaussian noise but blurs edges.
    mean_filtered = cv2.blur(noisy_image, (KERNEL_SIZE, KERNEL_SIZE))
    results["Mean Filter"] = mean_filtered
    print(f"    Mean Filter ({KERNEL_SIZE}x{KERNEL_SIZE})    : Applied")

    # 2. Median Filter
    # Replaces each pixel with the median of its neighborhood.
    # Excellent for salt-and-pepper noise as it ignores outliers.
    median_filtered = cv2.medianBlur(noisy_image, KERNEL_SIZE)
    results["Median Filter"] = median_filtered
    print(f"    Median Filter ({KERNEL_SIZE}x{KERNEL_SIZE})  : Applied")

    # 3. Gaussian Filter
    # Weighted averaging where closer pixels have more influence.
    # Better edge preservation than mean filter for Gaussian noise.
    gaussian_filtered = cv2.GaussianBlur(noisy_image, (KERNEL_SIZE, KERNEL_SIZE), 0)
    results["Gaussian Filter"] = gaussian_filtered
    print(f"    Gaussian Filter ({KERNEL_SIZE}x{KERNEL_SIZE}): Applied")

    # Save individual restored images
    for filter_name, filtered_img in results.items():
        fname = filter_name.lower().replace(" ", "_")
        save_path = os.path.join(output_dir,
                                 f"{image_name}_{noise_type.lower().replace('-', '')}_{fname}.png")
        cv2.imwrite(save_path, filtered_img)

    return results


def display_restoration_results(grayscale, noisy_img, results,
                                 noise_type, image_name, output_dir):
    """
    Create a comparison figure showing noisy image and all restored versions.

    Parameters:
        grayscale (ndarray): Original clean image.
        noisy_img (ndarray): Noisy image.
        results (dict): Filter name -> restored image mapping.
        noise_type (str): Type of noise applied.
        image_name (str): Name for output file.
        output_dir (str): Directory to save the figure.
    """
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    fig.suptitle(f"Restoration of {noise_type} Noise - {image_name}",
                 fontsize=14, fontweight='bold')

    axes[0].imshow(grayscale, cmap='gray')
    axes[0].set_title("Original (Clean)")
    axes[0].axis('off')

    axes[1].imshow(noisy_img, cmap='gray')
    axes[1].set_title(f"Noisy ({noise_type})")
    axes[1].axis('off')

    for idx, (filter_name, filtered_img) in enumerate(results.items()):
        axes[idx + 2].imshow(filtered_img, cmap='gray')
        axes[idx + 2].set_title(f"Restored: {filter_name}")
        axes[idx + 2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir,
                             f"{image_name}_{noise_type.lower().replace('-', '')}_restoration.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [SAVED] {save_path}")


# ============================================================================
# TASK 4: Performance Evaluation
# ============================================================================

def compute_mse(original, restored):
    """
    Compute Mean Squared Error between original and restored images.

    MSE measures the average squared difference between pixel values.
    Lower MSE = better restoration quality.

    Formula: MSE = (1/MN) * Σ(original[i,j] - restored[i,j])²

    Parameters:
        original (ndarray): Original clean image.
        restored (ndarray): Restored image.

    Returns:
        float: MSE value.
    """
    mse = np.mean((original.astype(np.float64) - restored.astype(np.float64)) ** 2)
    return mse


def compute_psnr(original, restored):
    """
    Compute Peak Signal-to-Noise Ratio between original and restored images.

    PSNR measures the ratio between maximum possible signal power and
    noise power. Higher PSNR = better restoration quality.

    Formula: PSNR = 10 * log10(MAX² / MSE)
    For 8-bit images, MAX = 255.

    Parameters:
        original (ndarray): Original clean image.
        restored (ndarray): Restored image.

    Returns:
        float: PSNR value in dB.
    """
    mse = compute_mse(original, restored)
    if mse == 0:
        return float('inf')  # Perfect restoration
    max_pixel = 255.0
    psnr = 10 * np.log10((max_pixel ** 2) / mse)
    return psnr


def evaluate_performance(grayscale, noisy_img, results, noise_type, image_name):
    """
    Compute and display MSE and PSNR for all restoration results.

    Parameters:
        grayscale (ndarray): Original clean image.
        noisy_img (ndarray): Noisy image.
        results (dict): Filter name -> restored image mapping.
        noise_type (str): Type of noise applied.
        image_name (str): Name of the image being analyzed.

    Returns:
        metrics (dict): Performance metrics for each filter.
    """
    print(f"\n  Performance Metrics for {noise_type} Noise ({image_name}):")
    print(f"  {'-'*55}")
    print(f"  {'Method':<20} {'MSE':>10} {'PSNR (dB)':>12}")
    print(f"  {'-'*55}")

    metrics = {}

    # Metrics for noisy image (baseline)
    noisy_mse = compute_mse(grayscale, noisy_img)
    noisy_psnr = compute_psnr(grayscale, noisy_img)
    print(f"  {'Noisy Image':<20} {noisy_mse:>10.2f} {noisy_psnr:>12.2f}")
    metrics["Noisy Image"] = {"MSE": noisy_mse, "PSNR": noisy_psnr}

    # Metrics for each filter
    for filter_name, filtered_img in results.items():
        mse = compute_mse(grayscale, filtered_img)
        psnr = compute_psnr(grayscale, filtered_img)
        print(f"  {filter_name:<20} {mse:>10.2f} {psnr:>12.2f}")
        metrics[filter_name] = {"MSE": mse, "PSNR": psnr}

    print(f"  {'-'*55}")

    # Identify best filter (highest PSNR)
    best_filter = max(
        [(name, m["PSNR"]) for name, m in metrics.items() if name != "Noisy Image"],
        key=lambda x: x[1]
    )
    print(f"  Best Filter: {best_filter[0]} (PSNR = {best_filter[1]:.2f} dB)")

    return metrics


# ============================================================================
# TASK 5: Analytical Discussion
# ============================================================================

def print_analytical_discussion(all_metrics):
    """
    Print comprehensive filter-wise performance comparison and analysis.

    Parameters:
        all_metrics (dict): All performance metrics from evaluations.
    """
    print(f"\n{'='*60}")
    print(f"  TASK 5: Analytical Discussion")
    print(f"{'='*60}")

    print("\n  --- FILTER-WISE PERFORMANCE COMPARISON ---")
    print()
    print("  1. MEAN FILTER (Averaging):")
    print("     - Mechanism: Replaces each pixel with the average of its")
    print("       neighbors within the kernel window.")
    print("     - Strengths: Effective at reducing Gaussian noise uniformly.")
    print("     - Weaknesses: Blurs edges and fine details significantly.")
    print("     - Best for: Gaussian noise with acceptable detail loss.")
    print()
    print("  2. MEDIAN FILTER:")
    print("     - Mechanism: Replaces each pixel with the median value of")
    print("       its neighborhood, effectively ignoring extreme outliers.")
    print("     - Strengths: Excellent at removing salt-and-pepper noise")
    print("       while preserving edges much better than mean filter.")
    print("     - Weaknesses: Less effective for Gaussian noise; can")
    print("       remove fine texture details.")
    print("     - Best for: Salt-and-pepper noise (impulse noise).")
    print()
    print("  3. GAUSSIAN FILTER:")
    print("     - Mechanism: Weighted averaging where weights follow a")
    print("       Gaussian distribution — closer pixels contribute more.")
    print("     - Strengths: Better edge preservation than mean filter")
    print("       while still reducing Gaussian noise effectively.")
    print("     - Weaknesses: Less effective against salt-and-pepper noise")
    print("       as extreme values still influence the weighted average.")
    print("     - Best for: Gaussian noise with better edge retention.")

    print("\n  --- BEST RESTORATION METHOD PER NOISE TYPE ---")
    print()
    print("  For GAUSSIAN Noise:")
    print("    -> Gaussian Filter is generally the best choice.")
    print("    -> It reduces noise while preserving edges better than")
    print("       mean filter, as the weighted kernel gives more")
    print("       importance to nearby pixels.")
    print()
    print("  For SALT-AND-PEPPER Noise:")
    print("    -> Median Filter is clearly the best choice.")
    print("    -> The median operation inherently rejects outlier values")
    print("       (pure black/white pixels), making it ideal for")
    print("       impulse noise removal.")
    print()
    print("  --- THEORETICAL JUSTIFICATION ---")
    print()
    print("  The superiority of median filter for S&P noise is rooted in")
    print("  order statistics — the median is robust to outliers, while")
    print("  the mean is heavily influenced by extreme values. For Gaussian")
    print("  noise, linear filters (Gaussian blur) are optimal because")
    print("  Gaussian noise has zero mean and the averaging operation")
    print("  effectively cancels out the random variations.")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def process_single_image(image_path, image_name, output_dir):
    """
    Run the complete restoration pipeline on a single image.

    Parameters:
        image_path (str): Path to the input image.
        image_name (str): Descriptive name for the image.
        output_dir (str): Directory to save output images.
    """
    print(f"\n{'#'*70}")
    print(f"  Processing: {image_name}")
    print(f"  File: {image_path}")
    print(f"{'#'*70}")

    # Task 1: Load and preprocess
    original, grayscale = load_and_preprocess(image_path)
    if original is None:
        return

    # Save original grayscale
    cv2.imwrite(os.path.join(output_dir, f"{image_name}_original.png"), grayscale)

    # Task 2: Noise modeling
    gaussian_noisy, sp_noisy = perform_noise_modeling(grayscale, image_name, output_dir)

    # Task 3: Image restoration
    print(f"\n{'='*60}")
    print(f"  TASK 3: Image Restoration Techniques")
    print(f"{'='*60}")

    # Restore Gaussian noise
    gaussian_results = apply_restoration_filters(
        gaussian_noisy, "Gaussian", image_name, output_dir)
    display_restoration_results(
        grayscale, gaussian_noisy, gaussian_results,
        "Gaussian", image_name, output_dir)

    # Restore Salt-and-Pepper noise
    sp_results = apply_restoration_filters(
        sp_noisy, "Salt-and-Pepper", image_name, output_dir)
    display_restoration_results(
        grayscale, sp_noisy, sp_results,
        "Salt-and-Pepper", image_name, output_dir)

    # Task 4: Performance evaluation
    print(f"\n{'='*60}")
    print(f"  TASK 4: Performance Evaluation")
    print(f"{'='*60}")

    all_metrics = {}
    all_metrics["Gaussian"] = evaluate_performance(
        grayscale, gaussian_noisy, gaussian_results, "Gaussian", image_name)
    all_metrics["Salt-and-Pepper"] = evaluate_performance(
        grayscale, sp_noisy, sp_results, "Salt-and-Pepper", image_name)

    return all_metrics


def main():
    """Main function to run the Image Restoration system."""

    # Welcome message
    print_welcome()

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Define input images for 3 sample runs
    input_images = [
        ("surveillance1.png", "Street_View"),
        ("surveillance2.png", "Parking_Area"),
        ("surveillance3.png", "Corridor")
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
        print(f"  Please place surveillance images in: {INPUT_DIR}")
        sys.exit(1)

    # Process each image
    for image_path, image_name in available_images:
        process_single_image(image_path, image_name, OUTPUT_DIR)

    # Task 5: Analytical Discussion (printed once at the end)
    print_analytical_discussion(None)

    # Final summary
    print(f"\n{'='*70}")
    print(f"  PROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"  Images Processed : {len(available_images)}")
    print(f"  Output Directory : {OUTPUT_DIR}")
    print(f"  Files Generated  : {len(os.listdir(OUTPUT_DIR))}")
    print(f"\n  All output images have been saved successfully.")
    print(f"  Thank you for using the Image Restoration System!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
