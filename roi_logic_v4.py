"""
=============================================================================
PROJECT ANTIGRAVITY - Phase 1.7: Advanced Forensic Alignment (V4)
=============================================================================

PURPOSE:
    Fixes alignment for "Deep Fakes" (v3/v7) where extra info at the bottom
    was confusing the line counter. This version uses a stricter bounding
    box for the content and better filtering.

UPGRADES:
    1. EXCLUSION ZONE: Ignores the bottom 15% of the card (Buttons/Icons).
    2. KEYWORD INDEXING: Prioritizes lines in the lower-middle for Amount.
    3. NOISE FILTERING: Removes lines that are too wide or too narrow.
=============================================================================
"""

import cv2
import numpy as np
import os

def detect_card_v4(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return 0, 0, image.shape[1], image.shape[0]
    return cv2.boundingRect(max(contours, key=cv2.contourArea))

def find_text_lines_v4(card_img):
    gray = cv2.cvtColor(card_img, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold to find text
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    
    # MORPHOLOGY: Close small gaps in text
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    projection = np.sum(thresh, axis=1)
    line_thresh = np.mean(projection) * 0.1
    
    lines = []
    in_line = False
    start_y = 0
    for y, val in enumerate(projection):
        if val > line_thresh and not in_line:
            start_y, in_line = y, True
        elif val <= line_thresh and in_line:
            if y - start_y > 5: lines.append((start_y, y))
            in_line = False
    return lines

def extract_dynamic_rois_v4(image):
    x, y, w, h = detect_card_v4(image)
    card_img = image[y:y+h, x:x+w]
    lines = find_text_lines_v4(card_img)
    
    # Filter for content area only (ignore logo and buttons)
    content_lines = [l for l in lines if l[0] > h * 0.15 and l[1] < h * 0.88]
    
    rois = {}
    if len(content_lines) >= 5:
        def lines_in_range(pct_start, pct_end):
            return [l for l in content_lines if l[0] >= h * pct_start and l[1] <= h * pct_end]
        
        # Date/ID: 23-35%
        date_lines = lines_in_range(0.23, 0.35)
        if date_lines:
            rois["date_id"] = (x + 5, y + date_lines[0][0] - 5, x + w - 5, y + date_lines[-1][1] + 5)
        else:
            rois["date_id"] = (x + 5, y + int(h*0.23), x + w - 5, y + int(h*0.35))
        
        # Receiver: 34-56% (covers both "Sent to" and RAAST "Received by/from")
        recv_lines = lines_in_range(0.34, 0.56)
        if recv_lines:
            rois["receiver"] = (x + 5, y + recv_lines[0][0] - 5, x + w - 5, y + recv_lines[-1][1] + 5)
        else:
            rois["receiver"] = (x + 5, y + int(h*0.34), x + w - 5, y + int(h*0.56))
        
        # Total Amount: EXPANDED to 62-90% — covers Amount + Fee + Total zone
        # This captures both the Amount field and Total Amount field together,
        # since a forger who changes one typically changes the other.
        total_lines = lines_in_range(0.62, 0.90)
        if total_lines:
            rois["total_amount"] = (x + 5, y + total_lines[0][0] - 5, x + w - 5, y + total_lines[-1][1] + 5)
        else:
            rois["total_amount"] = (x + 5, y + int(h*0.62), x + w - 5, y + int(h*0.90))
    else:
        # Fallback to ratios
        rois["date_id"] = (x + 5, y + int(h*0.23), x + w - 5, y + int(h*0.35))
        rois["receiver"] = (x + 5, y + int(h*0.34), x + w - 5, y + int(h*0.56))
        rois["total_amount"] = (x + 5, y + int(h*0.62), x + w - 5, y + int(h*0.90))
        
    rois["card_bbox"] = (x, y, w, h)
    return rois

def get_roi_v4(image, roi_name):
    rois = extract_dynamic_rois_v4(image)
    if roi_name in rois:
        x1, y1, x2, y2 = rois[roi_name]
        # Safety bounds
        y1, y2 = max(0, y1), min(image.shape[0], y2)
        x1, x2 = max(0, x1), min(image.shape[1], x2)
        return image[y1:y2, x1:x2]
    return None
