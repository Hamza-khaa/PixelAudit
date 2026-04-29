"""
=============================================================================
PROJECT ANTIGRAVITY - Phase 1.5: Dynamic ROI Anchoring (V2)
=============================================================================

PURPOSE:
    Upgraded alignment logic. Instead of fixed ratios, this version uses
    horizontal projections to find actual text lines. This fixes the issue
    where "Long Screenshots" or different resolutions caused the model to
    look at white space instead of the Amount field.

HOW IT WORKS:
    1. CARD DETECTION: Finds the white receipt card.
    2. TEXT LINE DETECTION: Uses horizontal intensity gradients to find 
       where text actually exists.
    3. DYNAMIC ANCHORING:
       - Date/ID: Anchored to the first 2 text lines after the header.
       - Amount: Anchored to the primary numeric field in the lower 30%.
       - Total: Anchored to the final bold field.
=============================================================================
"""

import cv2
import numpy as np
import os
import glob

BASE_DIR = r"C:\codes\Last"
DATASET_DIR = os.path.join(BASE_DIR, "Dataset_Raw")
CALIBRATION_OUTPUT = os.path.join(BASE_DIR, "calibration_v2.png")

def detect_card_boundary_v2(image):
    """
    Improved card detection: finds the white receipt body and crops
    out status bars/backgrounds.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # We look for the main white body
    _, thresh = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, image.shape[1], image.shape[0]
        
    largest = max(contours, key=cv2.contourArea)
    return cv2.boundingRect(largest)

def find_text_lines(card_img):
    """
    Uses horizontal projection to find lines of text within the card.
    Returns a list of (y_start, y_end) for each detected line.
    """
    gray = cv2.cvtColor(card_img, cv2.COLOR_BGR2GRAY)
    
    # Adaptive threshold to highlight text
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # Horizontal projection
    projection = np.sum(thresh, axis=1)
    
    # Find segments where projection > threshold
    line_thresh = np.mean(projection) * 0.2
    lines = []
    in_line = False
    start_y = 0
    
    for y, val in enumerate(projection):
        if val > line_thresh and not in_line:
            start_y = y
            in_line = True
        elif val <= line_thresh and in_line:
            if y - start_y > 5: # Minimum line height
                lines.append((start_y, y))
            in_line = False
            
    return lines

def extract_dynamic_rois(image):
    """
    Detects the card, finds text lines, and anchors ROIs to specific lines.
    """
    x, y, w, h = detect_card_boundary_v2(image)
    card_img = image[y:y+h, x:x+w]
    
    lines = find_text_lines(card_img)
    rois = {}
    
    if len(lines) < 5:
        # Fallback to ratios if line detection fails
        return {
            "date_id": (x + int(w*0.05), y + int(h*0.23), x + int(w*0.95), y + int(h*0.33)),
            "amount": (x + int(w*0.05), y + int(h*0.62), x + int(w*0.85), y + int(h*0.75)),
            "total_amount": (x + int(w*0.05), y + int(h*0.75), x + int(w*0.85), y + int(h*0.88)),
            "card_bbox": (x, y, w, h)
        }

    # Date/ID is usually the first 2-3 lines of the body content
    # In EasyPaisa, the header (Logo/Success) takes ~20% of height.
    # We look for lines after 20% height.
    body_lines = [l for l in lines if l[0] > h * 0.15]
    
    if len(body_lines) >= 1:
        # Date/ID: Lines 1-2 of body
        l1 = body_lines[0]
        l2 = body_lines[1] if len(body_lines) > 1 else l1
        rois["date_id"] = (x + 5, y + l1[0] - 5, x + w - 5, y + l2[1] + 5)
        
    # Amount is usually in the bottom half
    bottom_lines = [l for l in lines if l[0] > h * 0.55]
    if len(bottom_lines) >= 2:
        # Amount: The first line in the bottom section
        la = bottom_lines[0]
        rois["amount"] = (x + 5, y + la[0] - 10, x + w - 5, y + la[1] + 10)
        
        # Total Amount: The last line in the bottom section (before buttons)
        lt = bottom_lines[-1]
        # If last line is too close to bottom, take the one before it
        if lt[1] > h * 0.95 and len(bottom_lines) > 1:
            lt = bottom_lines[-2]
        rois["total_amount"] = (x + 5, y + lt[0] - 10, x + w - 5, y + lt[1] + 10)
    else:
        # Fallback for bottom section
        rois["amount"] = (x + int(w*0.05), y + int(h*0.65), x + int(w*0.85), y + int(h*0.75))
        rois["total_amount"] = (x + int(w*0.05), y + int(h*0.78), x + int(w*0.85), y + int(h*0.88))

    rois["card_bbox"] = (x, y, w, h)
    return rois

def run_v2_calibration():
    print("=" * 70)
    print("PROJECT ANTIGRAVITY - V2 Dynamic Calibration")
    print("=" * 70)
    
    samples = [
        ("Money Transfer", os.path.join(DATASET_DIR, "Real", "original_img.jpeg")),
        ("Long Screenshot (Fake)", os.path.join(DATASET_DIR, "Fake", "screenshot_fake_s15_max_stress.jpeg")),
    ]
    
    panels = []
    for title, path in samples:
        img = cv2.imread(path)
        if img is None: continue
        
        rois = extract_dynamic_rois(img)
        
        # Draw
        out = img.copy()
        for name, coords in rois.items():
            if name == "card_bbox": continue
            x1, y1, x2, y2 = coords
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(out, name.upper(), (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Add card border
        cx, cy, cw, ch = rois["card_bbox"]
        cv2.rectangle(out, (cx, cy), (cx+cw, cy+ch), (255, 255, 255), 2)
        
        # Resize for display
        h, w = out.shape[:2]
        scale = 500 / h
        out = cv2.resize(out, (int(w*scale), 500))
        panels.append(out)
        
    if panels:
        final = np.hstack(panels)
        cv2.imwrite(CALIBRATION_OUTPUT, final)
        print(f"Calibration V2 saved: {CALIBRATION_OUTPUT}")

if __name__ == "__main__":
    run_v2_calibration()
