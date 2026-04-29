"""
=============================================================================
PROJECT ANTIGRAVITY - Phase 1: ROI Calibration Script
=============================================================================

PURPOSE:
    This script is the "surgical cut" - it extracts only the Regions of Interest
    (ROIs) from EasyPaisa receipts where forgeries actually happen, ignoring the
    95% of static UI that causes CNN overfitting.

HOW IT WORKS:
    1. CARD DETECTION: Finds the white receipt card within the dark background
       using adaptive thresholding + contour detection. This gives us the card's
       bounding box regardless of image resolution or device frame.
    
    2. RATIO-BASED ROI EXTRACTION: Once the card is found, we use fixed ratios
       (percentages of the card height/width) to slice out 4 regions:
       
       - ROI 1: DATE / TIME + TRANSACTION ID (top of content area)
       - ROI 2: AMOUNT field (the primary forgery target)
       - ROI 3: TOTAL AMOUNT field (secondary consistency check)
       - ROI 4: FULL CONTENT ZONE (Date -> Total, captures all editable fields)
    
    3. CALIBRATION OUTPUT: Draws colored rectangles on the original image and
       saves to calibration.png for human verification before training.

WHY THESE RATIOS?
    Analyzed across 3 receipt types (Money Transfer, M-Tag, Mobile Bundle):
    - The "Transaction Successful" header always ends at ~22-25% of card height
    - Date/ID always starts at ~25% and ends at ~32%
    - Amount field lives at ~62-75% of card height
    - Total Amount lives at ~75-88% of card height
    - Content occupies x: 5% to 95% of card width (left-aligned text)

USAGE:
    python roi_calibration.py
    -> Saves calibration.png with annotated ROI boxes
    -> Prints exact pixel coordinates for verification
=============================================================================
"""

import cv2
import numpy as np
import os
import glob
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = r"C:\codes\Last"
DATASET_DIR = os.path.join(BASE_DIR, "Dataset_Raw")
CALIBRATION_OUTPUT = os.path.join(BASE_DIR, "calibration.png")

# ROI definitions as ratios of the CARD bounding box (not the full image).
# Format: (y_start_ratio, y_end_ratio, x_start_ratio, x_end_ratio)
# These were calculated by analyzing multiple receipt types across the dataset.

ROI_CONFIG = {
    "date_id": {
        "label": "DATE / TRANSACTION ID",
        "color": (0, 165, 255),      # Orange
        "ratios": (0.23, 0.33, 0.05, 0.95),
        "description": "Captures date, time, and transaction ID lines"
    },
    "amount": {
        "label": "AMOUNT",
        "color": (0, 0, 255),         # Red - highest priority target
        "ratios": (0.60, 0.76, 0.05, 0.85),
        "description": "The primary forgery target - amount value field"
    },
    "total_amount": {
        "label": "TOTAL AMOUNT",
        "color": (255, 0, 255),       # Magenta
        "ratios": (0.74, 0.90, 0.05, 0.85),
        "description": "Total amount - must be consistent with Amount + Fee"
    },
    "content_zone": {
        "label": "FULL CONTENT ZONE",
        "color": (0, 255, 0),         # Green
        "ratios": (0.23, 0.90, 0.03, 0.97),
        "description": "Everything from Date to Total - the entire editable region"
    }
}


# ============================================================================
# CORE FUNCTIONS
# ============================================================================

def detect_card_boundary(image):
    """
    Detects the white receipt card within the dark background.
    
    LOGIC:
    - Convert to grayscale
    - Threshold to find bright (white) regions
    - Find the largest contour - that's the card
    - Return its bounding box (x, y, w, h)
    
    WHY NOT JUST USE FIXED COORDINATES?
    Because images come from different devices with different status bars,
    navigation bars, and aspect ratios. The card position shifts, but its
    internal layout ratios stay constant.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Threshold: The card is white (high brightness) on a dark background
    # Using a generous threshold to handle both bright and slightly dim cards
    _, thresh = cv2.threshold(blurred, 180, 255, cv2.THRESH_BINARY)
    
    # Morphological closing to fill gaps within the card
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        # Fallback: If no card detected, use the whole image with padding
        h, w = image.shape[:2]
        print("  [WARN] No card boundary detected - using full image with 5% padding")
        pad_x, pad_y = int(w * 0.05), int(h * 0.05)
        return (pad_x, pad_y, w - 2 * pad_x, h - 2 * pad_y)
    
    # Find the largest contour by area (the card)
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    
    # Sanity check: Card should be at least 30% of image area
    img_area = image.shape[0] * image.shape[1]
    card_area = w * h
    if card_area < 0.30 * img_area:
        print(f"  [WARN] Detected card is too small ({card_area/img_area:.1%} of image). Using full image.")
        h_img, w_img = image.shape[:2]
        pad_x, pad_y = int(w_img * 0.05), int(h_img * 0.05)
        return (pad_x, pad_y, w_img - 2 * pad_x, h_img - 2 * pad_y)
    
    return (x, y, w, h)


def extract_roi(image, card_bbox, roi_ratios):
    """
    Extracts a single ROI from the image using ratio-based coordinates
    relative to the card bounding box.
    
    LOGIC:
    - card_bbox gives us (x, y, w, h) of the white card
    - roi_ratios gives us (y_start%, y_end%, x_start%, x_end%) within that card
    - We compute absolute pixel coordinates and crop
    
    WHY RATIOS?
    A 480px wide card and a 720px wide card have the same layout.
    Using ratios (e.g., \"Amount starts at 62% of card height\") works
    regardless of resolution.
    """
    cx, cy, cw, ch = card_bbox
    y_start_r, y_end_r, x_start_r, x_end_r = roi_ratios
    
    # Convert ratios to absolute pixel coordinates within the card
    abs_y_start = int(cy + ch * y_start_r)
    abs_y_end = int(cy + ch * y_end_r)
    abs_x_start = int(cx + cw * x_start_r)
    abs_x_end = int(cx + cw * x_end_r)
    
    # Clamp to image boundaries
    h, w = image.shape[:2]
    abs_y_start = max(0, min(abs_y_start, h - 1))
    abs_y_end = max(0, min(abs_y_end, h))
    abs_x_start = max(0, min(abs_x_start, w - 1))
    abs_x_end = max(0, min(abs_x_end, w))
    
    roi = image[abs_y_start:abs_y_end, abs_x_start:abs_x_end]
    
    return roi, (abs_x_start, abs_y_start, abs_x_end, abs_y_end)


def draw_calibration_overlay(image, card_bbox, roi_config):
    """
    Draws colored ROI rectangles on the image for human verification.
    
    Each ROI gets:
    - A colored rectangle border (3px thick)
    - A label with the ROI name
    - Semi-transparent fill for visibility
    """
    overlay = image.copy()
    output = image.copy()
    
    # Draw card boundary first (white dashed)
    cx, cy, cw, ch = card_bbox
    cv2.rectangle(overlay, (cx, cy), (cx + cw, cy + ch), (255, 255, 255), 2)
    
    rois_drawn = {}
    
    for roi_name, config in roi_config.items():
        _, coords = extract_roi(image, card_bbox, config["ratios"])
        x1, y1, x2, y2 = coords
        color = config["color"]
        label = config["label"]
        
        # Draw filled rectangle with transparency
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        
        # Draw border on the output
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
        
        # Add label
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 2
        text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
        
        # Label background
        label_y = max(y1 - 5, text_size[1] + 5)
        cv2.rectangle(output, (x1, label_y - text_size[1] - 5),
                      (x1 + text_size[0] + 10, label_y + 5), color, -1)
        cv2.putText(output, label, (x1 + 5, label_y),
                    font, font_scale, (255, 255, 255), thickness)
        
        rois_drawn[roi_name] = coords
    
    # Blend overlay with output for semi-transparent fill
    alpha = 0.15
    result = cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0)
    
    return result, rois_drawn


def run_calibration():
    """
    Main calibration function.
    
    Picks sample images from both Real and Fake sets, draws ROI boxes,
    and creates a side-by-side calibration image for verification.
    """
    print("=" * 70)
    print("PROJECT ANTIGRAVITY - ROI Calibration")
    print("=" * 70)
    
    # Select sample images - one from each category and type
    samples = [
        ("REAL (Money Transfer)", os.path.join(DATASET_DIR, "Real", "original_img.jpeg")),
        ("REAL (M-Tag / FWO)", os.path.join(DATASET_DIR, "Real", "fwo_v1_bright.jpeg")),
        ("FAKE (Name Edit)", os.path.join(DATASET_DIR, "Fake", "fake_1_name_only.jpeg")),
        ("FAKE (Realistic)", os.path.join(DATASET_DIR, "Fake", "realistic_easypaisa_fake.jpeg")),
    ]
    
    calibration_panels = []
    
    for title, img_path in samples:
        if not os.path.exists(img_path):
            print(f"  [SKIP] {img_path} not found")
            continue
        
        print(f"\n{'-' * 50}")
        print(f"  Processing: {title}")
        print(f"  File: {os.path.basename(img_path)}")
        
        image = cv2.imread(img_path)
        if image is None:
            print(f"  [ERROR] Could not read image")
            continue
        
        h, w = image.shape[:2]
        print(f"  Image size: {w}x{h}")
        
        # Step 1: Detect card boundary
        card_bbox = detect_card_boundary(image)
        cx, cy, cw, ch = card_bbox
        print(f"  Card detected: x={cx}, y={cy}, w={cw}, h={ch}")
        print(f"  Card area: {(cw*ch)/(w*h):.1%} of image")
        
        # Step 2: Draw ROI overlay
        annotated, rois = draw_calibration_overlay(image, card_bbox, ROI_CONFIG)
        
        # Step 3: Print ROI coordinates
        for roi_name, coords in rois.items():
            x1, y1, x2, y2 = coords
            config = ROI_CONFIG[roi_name]
            print(f"  ROI [{config['label']}]: ({x1},{y1}) -> ({x2},{y2}) | "
                  f"{x2-x1}x{y2-y1}px")
        
        # Add title to panel
        title_bar = np.zeros((40, annotated.shape[1], 3), dtype=np.uint8)
        cv2.putText(title_bar, title, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        panel = np.vstack([title_bar, annotated])
        calibration_panels.append(panel)
    
    if not calibration_panels:
        print("\n[FATAL] No images processed. Check dataset path.")
        return
    
    # Resize all panels to same height for side-by-side display
    max_height = max(p.shape[0] for p in calibration_panels)
    target_width = 400  # Each panel width
    
    resized_panels = []
    for panel in calibration_panels:
        h, w = panel.shape[:2]
        scale = target_width / w
        new_h = int(h * scale)
        resized = cv2.resize(panel, (target_width, new_h))
        
        # Pad to max height if needed
        if new_h < max_height:
            pad = np.zeros((max_height - new_h, target_width, 3), dtype=np.uint8)
            resized = np.vstack([resized, pad])
        else:
            resized = resized[:max_height]
        
        resized_panels.append(resized)
    
    # Stack horizontally: 2 columns
    if len(resized_panels) >= 4:
        row1 = np.hstack(resized_panels[:2])
        row2 = np.hstack(resized_panels[2:4])
        final = np.vstack([row1, row2])
    elif len(resized_panels) >= 2:
        final = np.hstack(resized_panels[:2])
    else:
        final = resized_panels[0]
    
    # Add master title
    master_title = np.zeros((50, final.shape[1], 3), dtype=np.uint8)
    cv2.putText(master_title, "ANTIGRAVITY ROI CALIBRATION - Verify boxes cover text fields",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    final = np.vstack([master_title, final])
    
    # Save
    cv2.imwrite(CALIBRATION_OUTPUT, final)
    print(f"\n{'=' * 70}")
    print(f"  CALIBRATION IMAGE SAVED: {CALIBRATION_OUTPUT}")
    print(f"  Please open and verify that ROI boxes correctly cover:")
    print(f"    [ORANGE]  = Date / Transaction ID")
    print(f"    [RED]     = Amount field")
    print(f"    [MAGENTA] = Total Amount field")
    print(f"    [GREEN]   = Full Content Zone")
    print(f"{'=' * 70}")
    
    # Also save individual ROI crops for debugging
    debug_dir = os.path.join(BASE_DIR, "roi_debug")
    os.makedirs(debug_dir, exist_ok=True)
    
    # Use the first real image for debug crops
    real_img = cv2.imread(samples[0][1])
    if real_img is not None:
        card = detect_card_boundary(real_img)
        for roi_name, config in ROI_CONFIG.items():
            roi_crop, _ = extract_roi(real_img, card, config["ratios"])
            if roi_crop.size > 0:
                debug_path = os.path.join(debug_dir, f"roi_{roi_name}.png")
                cv2.imwrite(debug_path, roi_crop)
                print(f"  Debug crop saved: {debug_path}")
    
    return True


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    run_calibration()
