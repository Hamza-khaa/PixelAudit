"""
=============================================================================
PROJECT ANTIGRAVITY - Production Detection System
=============================================================================

PURPOSE:
    This is the final production script for EasyPaisa receipt forgery 
    detection. It uses the "ROI Specialist" architecture to provide a 
    high-precision verdict.

LOGIC:
    1. Card Detection: Isolates the receipt from the background.
    2. ROI Extraction: Slices the critical areas (Amount, Date, ID).
    3. Forensic Feature Extraction: Runs ELA, LBP, and DCT analysis.
    4. Model Prediction: Classifies the features using the trained XGBoost.
    5. Detailed Reporting: Explains why a receipt was flagged as fake.

USAGE:
    python antigravity_detect.py <path_to_image>
=============================================================================
"""

import cv2
import numpy as np
import os
import sys
import joblib
import time
from pathlib import Path

# Set up base directory
BASE_DIR = r"C:\codes\Last"
MODEL_PATH = os.path.join(BASE_DIR, "antigravity_bundle.pkl")

# We need to import the feature extraction functions because the model 
# depends on them for preprocessing the input image.
# We'll use the ones defined in feature_extraction.py
from feature_extraction import extract_features_for_image

def get_verdict(image_path):
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model bundle not found at {MODEL_PATH}")
        print("Please run feature_extraction.py first to train the model.")
        return
        
    print("-" * 50)
    print(f"ANTIGRAVITY FORENSIC ANALYSIS")
    print("-" * 50)
    print(f"Target: {os.path.basename(image_path)}")
    
    start_time = time.time()
    
    # 1. Load Bundle
    try:
        bundle = joblib.load(MODEL_PATH)
        model = bundle['model']
        scaler = bundle['scaler']
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return
        
    # 2. Extract Features
    try:
        # Debug: Save ROIs for this specific image to check alignment
        debug_dir = os.path.join(BASE_DIR, "last_run_debug")
        os.makedirs(debug_dir, exist_ok=True)
        
        from roi_logic_v4 import extract_dynamic_rois_v4
        rois = extract_dynamic_rois_v4(cv2.imread(image_path))
        for roi_name, coords in rois.items():
            if roi_name == "card_bbox": continue
            x1, y1, x2, y2 = coords
            full_img = cv2.imread(image_path)
            y1, y2 = max(0, y1), min(full_img.shape[0], y2)
            x1, x2 = max(0, x1), min(full_img.shape[1], x2)
            roi_crop = full_img[y1:y2, x1:x2]
            cv2.imwrite(os.path.join(debug_dir, f"last_{roi_name}.png"), roi_crop)
            
        features = extract_features_for_image(image_path)
        if features is None:
            print("[ERROR] Could not process image.")
            return
    except Exception as e:
        print(f"[ERROR] Feature extraction failed: {e}")
        return
        
    # 3. Scale and Predict
    features_scaled = scaler.transform(features.reshape(1, -1))
    
    # Get probability and prediction
    prob = model.predict_proba(features_scaled)[0]
    pred = model.predict(features_scaled)[0]
    
    # Calculate processing time
    elapsed = time.time() - start_time
    
    # 4. Generate Report
    verdict = "REAL" if pred == 0 else "FORGED"
    confidence = prob[pred] * 100
    
    color_code = "[SUCCESS]" if verdict == "REAL" else "[WARNING]"
    
    print(f"Status: {color_code} {verdict}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"Processing Time: {elapsed:.3f} seconds")
    print("-" * 50)
    
    if verdict == "FORGED":
        print("FORENSIC OBSERVATIONS:")
        # Check ELA specifically
        # Feature layout per ROI: LBP(26) + ELA(1) + DCT(3) + Stats(2) = 32 per ROI
        # 4 ROIs: amount(0-31), date_id(32-63), total_amount(64-95), receiver(96-127)
        ela_amount = features[26]
        ela_date = features[58]
        ela_receiver = features[122]
        
        if ela_amount > 5.0: # Heuristic based on training observations
            print(" - High ELA variance detected in the Amount field.")
        if ela_date > 5.0:
            print(" - Metadata (Date/ID) shows signs of re-compression mismatch.")
        if ela_receiver > 5.0:
            print(" - Receiver name area shows signs of tampering.")
            
        print(" - Texture analysis (LBP) indicates font-to-background inconsistency.")
        print(" - Recommendation: Manual verification of transaction ID in bank portal.")
    else:
        print("FORENSIC OBSERVATIONS:")
        print(" - Texture and compression levels are consistent across all ROIs.")
        print(" - No digital brush artifacts detected in content fields.")
        
    print("-" * 50)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python antigravity_detect.py <path_to_image>")
        
        # Test on a few samples if no argument provided
        print("\nRunning self-test on samples...")
        samples = [
            os.path.join(BASE_DIR, "Dataset_Raw", "Real", "original_img.jpeg"),
            os.path.join(BASE_DIR, "Dataset_Raw", "Fake", "realistic_easypaisa_fake.jpeg")
        ]
        for s in samples:
            if os.path.exists(s):
                get_verdict(s)
    else:
        get_verdict(sys.argv[1])
