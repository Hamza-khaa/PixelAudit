"""
=============================================================================
PROJECT ANTIGRAVITY - Phase 1.6: Bottom-Up Dynamic Anchoring (V3)
=============================================================================

PURPOSE:
    Final evolution of the alignment logic. Instead of top-down ratios, 
    we use "Bottom-Up" indexing. The Amount and Total fields are 
    structurally fixed relative to the bottom buttons in all EasyPaisa layouts.

LOGIC:
    1. Detect Card.
    2. Extract all horizontal text lines.
    3. TOTAL AMOUNT = 2nd line from bottom (ignoring button icons).
    4. AMOUNT = 4th line from bottom.
    5. DATE/ID = 1st & 2nd lines from top (excluding logo).
=============================================================================
"""

import cv2
import numpy as np
import os

def detect_card_v3(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 200, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return 0, 0, image.shape[1], image.shape[0]
    return cv2.boundingRect(max(contours, key=cv2.contourArea))

def find_text_lines_v3(card_img):
    gray = cv2.cvtColor(card_img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    projection = np.sum(thresh, axis=1)
    line_thresh = np.mean(projection) * 0.15
    lines = []
    in_line = False
    start_y = 0
    for y, val in enumerate(projection):
        if val > line_thresh and not in_line:
            start_y, in_line = y, True
        elif val <= line_thresh and in_line:
            if y - start_y > 3: lines.append((start_y, y))
            in_line = False
    return lines

def extract_dynamic_rois_v3(image):
    x, y, w, h = detect_card_v3(image)
    card_img = image[y:y+h, x:x+w]
    lines = find_text_lines_v3(card_img)
    
    # Filter out very thin lines or noise
    lines = [l for l in lines if (l[1]-l[0]) > h * 0.01]
    
    # Remove the very top (Logo) and very bottom (Buttons)
    # Buttons are usually in the bottom 10%
    content_lines = [l for l in lines if l[0] > h * 0.15 and l[1] < h * 0.92]
    
    rois = {}
    if len(content_lines) >= 4:
        # Bottom-Up logic
        # -1: Total Amount (usually)
        # -2: Fee/Charge
        # -3: Amount
        # -4: Sent by / From
        
        # Total Amount
        lt = content_lines[-1]
        rois["total_amount"] = (x + 5, y + lt[0] - 5, x + w - 5, y + lt[1] + 5)
        
        # Amount
        la = content_lines[-3]
        rois["amount"] = (x + 5, y + la[0] - 5, x + w - 5, y + la[1] + 5)
        
        # Date/ID (Top-Down from content start)
        ld = content_lines[0]
        rois["date_id"] = (x + 5, y + ld[0] - 5, x + w - 5, y + ld[1] + 40) # Multi-line
    else:
        # Fallback to standard ratios
        rois["date_id"] = (x + 5, y + int(h*0.23), x + w - 5, y + int(h*0.33))
        rois["amount"] = (x + 5, y + int(h*0.62), x + w - 5, y + int(h*0.75))
        rois["total_amount"] = (x + 5, y + int(h*0.75), x + w - 5, y + int(h*0.88))
        
    rois["card_bbox"] = (x, y, w, h)
    return rois

# Helper to integrate this into the main pipeline
def get_roi_v3(image, roi_name):
    rois = extract_dynamic_rois_v3(image)
    if roi_name in rois:
        x1, y1, x2, y2 = rois[roi_name]
        return image[y1:y2, x1:x2]
    return None
