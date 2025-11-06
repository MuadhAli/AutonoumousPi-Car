"""
Image Processing Utilities

Helper functions for image preprocessing and enhancement.
Optimized for line detection on Raspberry Pi 4.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


def enhance_contrast(image: np.ndarray, alpha: float = 1.2, beta: int = 10) -> np.ndarray:
    """
    Enhance image contrast and brightness.
    
    Args:
        image: Input grayscale image
        alpha: Contrast control (1.0-3.0)
        beta: Brightness control (0-100)
        
    Returns:
        numpy.ndarray: Enhanced image
    """
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def adaptive_threshold(image: np.ndarray, max_value: int = 255, 
                      adaptive_method: int = cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                      threshold_type: int = cv2.THRESH_BINARY_INV,
                      block_size: int = 11, c: int = 2) -> np.ndarray:
    """
    Apply adaptive thresholding for varying lighting conditions.
    
    Args:
        image: Input grayscale image
        max_value: Maximum value assigned to pixel
        adaptive_method: Adaptive method (GAUSSIAN_C or MEAN_C)
        threshold_type: Threshold type
        block_size: Size of neighborhood area for threshold calculation
        c: Constant subtracted from mean
        
    Returns:
        numpy.ndarray: Thresholded binary image
    """
    return cv2.adaptiveThreshold(image, max_value, adaptive_method, 
                                threshold_type, block_size, c)


def remove_noise(binary_image: np.ndarray, kernel_size: int = 3, 
                iterations: int = 1) -> np.ndarray:
    """
    Remove noise from binary image using morphological operations.
    
    Args:
        binary_image: Input binary image
        kernel_size: Size of morphological kernel
        iterations: Number of iterations
        
    Returns:
        numpy.ndarray: Cleaned binary image
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    
    # Remove small noise (opening)
    cleaned = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel, iterations=iterations)
    
    # Fill small gaps (closing)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    
    return cleaned


def create_roi_mask(image_shape: Tuple[int, int], roi_height_ratio: float = 0.6,
                   roi_width_ratio: float = 1.0) -> np.ndarray:
    """
    Create region of interest mask.
    
    Args:
        image_shape: (height, width) of the image
        roi_height_ratio: Ratio of height to include (0.0 to 1.0)
        roi_width_ratio: Ratio of width to include (0.0 to 1.0)
        
    Returns:
        numpy.ndarray: Binary mask for ROI
    """
    height, width = image_shape
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Calculate ROI boundaries
    roi_top = int(height * (1 - roi_height_ratio))
    roi_left = int(width * (1 - roi_width_ratio) / 2)
    roi_right = int(width * (1 + roi_width_ratio) / 2)
    
    # Create rectangular ROI
    mask[roi_top:height, roi_left:roi_right] = 255
    
    return mask


def apply_roi(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Apply region of interest mask to image.
    
    Args:
        image: Input image
        mask: Binary ROI mask
        
    Returns:
        numpy.ndarray: Image with ROI applied
    """
    return cv2.bitwise_and(image, mask)


def detect_edges_canny(image: np.ndarray, low_threshold: int = 50, 
                      high_threshold: int = 150, aperture_size: int = 3) -> np.ndarray:
    """
    Detect edges using Canny edge detector.
    
    Args:
        image: Input grayscale image
        low_threshold: Lower threshold for edge linking
        high_threshold: Upper threshold for edge linking
        aperture_size: Aperture size for Sobel operator
        
    Returns:
        numpy.ndarray: Binary edge image
    """
    return cv2.Canny(image, low_threshold, high_threshold, apertureSize=aperture_size)


def preprocess_for_line_detection(frame: np.ndarray, config: dict) -> Tuple[np.ndarray, dict]:
    """
    Complete preprocessing pipeline for line detection.
    
    Args:
        frame: Input BGR frame
        config: Configuration dictionary with preprocessing parameters
        
    Returns:
        tuple: (processed_binary_image, processing_info)
    """
    processing_info = {}
    
    # Extract configuration parameters
    blur_kernel = config.get('blur_kernel_size', 5)
    binary_threshold = config.get('binary_threshold', 127)
    use_adaptive_threshold = config.get('use_adaptive_threshold', False)
    enhance_contrast = config.get('enhance_contrast', False)
    roi_height_ratio = config.get('roi_height_ratio', 0.6)
    
    # Step 1: Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    processing_info['grayscale_shape'] = gray.shape
    
    # Step 2: Enhance contrast if enabled
    if enhance_contrast:
        gray = enhance_contrast(gray, alpha=1.2, beta=10)
        processing_info['contrast_enhanced'] = True
    
    # Step 3: Apply Gaussian blur
    if blur_kernel > 1:
        blurred = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
        processing_info['blur_applied'] = True
    else:
        blurred = gray
        processing_info['blur_applied'] = False
    
    # Step 4: Apply thresholding
    if use_adaptive_threshold:
        binary = adaptive_threshold(blurred)
        processing_info['threshold_type'] = 'adaptive'
    else:
        _, binary = cv2.threshold(blurred, binary_threshold, 255, cv2.THRESH_BINARY_INV)
        processing_info['threshold_type'] = 'fixed'
        processing_info['threshold_value'] = binary_threshold
    
    # Step 5: Remove noise
    cleaned = remove_noise(binary, kernel_size=3, iterations=1)
    processing_info['noise_removal'] = True
    
    # Step 6: Apply ROI
    roi_mask = create_roi_mask(cleaned.shape, roi_height_ratio)
    roi_applied = apply_roi(cleaned, roi_mask)
    processing_info['roi_applied'] = True
    processing_info['roi_height_ratio'] = roi_height_ratio
    
    return roi_applied, processing_info


def visualize_preprocessing_steps(frame: np.ndarray, config: dict) -> dict:
    """
    Visualize each step of the preprocessing pipeline for debugging.
    
    Args:
        frame: Input BGR frame
        config: Configuration dictionary
        
    Returns:
        dict: Dictionary containing images from each processing step
    """
    steps = {}
    
    # Original frame
    steps['original'] = frame.copy()
    
    # Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    steps['grayscale'] = gray
    
    # Blurred
    blur_kernel = config.get('blur_kernel_size', 5)
    if blur_kernel > 1:
        blurred = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
    else:
        blurred = gray
    steps['blurred'] = blurred
    
    # Thresholded
    binary_threshold = config.get('binary_threshold', 127)
    _, binary = cv2.threshold(blurred, binary_threshold, 255, cv2.THRESH_BINARY_INV)
    steps['binary'] = binary
    
    # Noise removed
    cleaned = remove_noise(binary)
    steps['cleaned'] = cleaned
    
    # ROI applied
    roi_height_ratio = config.get('roi_height_ratio', 0.6)
    roi_mask = create_roi_mask(cleaned.shape, roi_height_ratio)
    roi_applied = apply_roi(cleaned, roi_mask)
    steps['roi_applied'] = roi_applied
    
    return steps