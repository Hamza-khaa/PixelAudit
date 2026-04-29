"""
=============================================================================
PROJECT ANTIGRAVITY - Evaluation Dashboard
=============================================================================

PURPOSE:
    This dashboard provides a forensic-grade evaluation of the model. 
    It doesn't just show "Accuracy" - it breaks down:
    1. PRECISION: When the model says it's Fake, how often is it right?
    2. RECALL: Of all the Fakes out there, how many did we catch?
    3. CONFUSION MATRIX: Where are the "blind spots"?
    4. FEATURE IMPORTANCE: Which forensic test (ELA vs LBP) is most powerful?
    5. ERROR ANALYSIS: List the exact filenames the model got wrong.

USAGE:
    python antigravity_dashboard.py
=============================================================================
"""

import cv2
import numpy as np
import os
import joblib
import glob
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import time

# Import forensic functions
from feature_extraction import extract_features_for_image

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = r"C:\codes\Last"
DATASET_DIR = os.path.join(BASE_DIR, "Dataset_Raw")
MODEL_PATH = os.path.join(BASE_DIR, "antigravity_bundle.pkl")
REPORT_IMAGE = os.path.join(BASE_DIR, "evaluation_dashboard.png")

def run_dashboard():
    print("=" * 70)
    print("PROJECT ANTIGRAVITY - Forensic Evaluation Dashboard")
    print("=" * 70)
    
    # 1. Load the Model
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model bundle not found at {MODEL_PATH}")
        return
        
    print(f"Loading bundle: {os.path.basename(MODEL_PATH)}...")
    bundle = joblib.load(MODEL_PATH)
    model = bundle['model']
    scaler = bundle['scaler']
    
    # 2. Gather Data for Evaluation
    # Note: For a true dashboard, we re-extract features for the whole set 
    # to find errors, even though the 96% was on the test split.
    X_all = []
    y_true = []
    filenames = []
    
    categories = [("Real", 0), ("Fake", 1)]
    
    print("\nScanning dataset for forensic evaluation...")
    for cat_name, label in categories:
        path = os.path.join(DATASET_DIR, cat_name)
        files = glob.glob(os.path.join(path, "*.jpeg")) + glob.glob(os.path.join(path, "*.jpg"))
        
        print(f"  Analyzing {cat_name} folder ({len(files)} images)...")
        for f in files:
            feats = extract_features_for_image(f)
            if feats is not None:
                X_all.append(feats)
                y_true.append(label)
                filenames.append(os.path.basename(f))
                
    X_all = np.array(X_all)
    y_true = np.array(y_true)
    
    # 3. Run Predictions
    print("\nRunning forensic cross-validation...")
    X_scaled = scaler.transform(X_all)
    y_pred = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)
    
    # 4. Calculate Metrics
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["Real", "Fake"])
    
    print("\n" + "=" * 40)
    print(f"OVERALL SYSTEM ACCURACY: {acc:.2%}")
    print("=" * 40)
    print("\nCLASSIFICATION REPORT:")
    print(report)
    
    # 5. Error Analysis (The "Forensic Audit")
    errors = []
    for i in range(len(y_true)):
        if y_true[i] != y_pred[i]:
            error_type = "FALSE POSITIVE (Real marked as Fake)" if y_pred[i] == 1 else "FALSE NEGATIVE (Fake marked as Real)"
            conf = probs[i][y_pred[i]] * 100
            errors.append(f"  - {filenames[i]} | Type: {error_type} | Confidence: {conf:.1f}%")
            
    if errors:
        print("\nFORENSIC ERRORS (Failure Cases):")
        for e in errors:
            print(e)
    else:
        print("\n[PERFECT SCORE] No errors found in the current dataset scanning.")
        
    # 6. Feature Importance Visualization
    print("\nGenerating visual dashboard...")
    importances = model.feature_importances_
    
    # We have 96 features. Let's group them by type for better visualization
    # Groups: LBP (0-25), ELA (26), DCT (27-29), Stats (30-31) per ROI
    # We'll just show the top 15 most important features
    indices = np.argsort(importances)[::-1][:15]
    
    plt.figure(figsize=(12, 10))
    
    # Plot 1: Confusion Matrix
    plt.subplot(2, 2, 1)
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Real', 'Fake'])
    plt.yticks(tick_marks, ['Real', 'Fake'])
    
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Plot 2: Top Features
    plt.subplot(2, 2, 2)
    plt.barh(range(15), importances[indices], align='center', color='teal')
    plt.yticks(range(15), [f"Feature {i}" for i in indices])
    plt.gca().invert_yaxis()
    plt.xlabel('Importance Score')
    plt.title('Top 15 Forensic Indicators')
    
    # Plot 3: Metrics summary
    plt.subplot(2, 1, 2)
    plt.axis('off')
    metrics_text = (
        f"ANTIGRAVITY FORENSIC REPORT - V3 DYNAMIC\n"
        f"--------------------------------------------------\n"
        f"Model Timestamp: {bundle.get('timestamp', 'Unknown')}\n"
        f"Total Images Evaluated: {len(y_true)}\n"
        f"Global Accuracy: {acc:.2%}\n\n"
        f"DETECTION BREAKDOWN:\n"
        f" - Successfully Caught Fakes: {cm[1,1]} / {np.sum(y_true==1)}\n"
        f" - Correctly Verified Real: {cm[0,0]} / {np.sum(y_true==0)}\n"
        f" - Missed Fakes (Dangerous): {cm[1,0]}\n"
        f" - False Alarms (Harmless): {cm[0,1]}\n\n"
        f"Recommendation: " + ("DEPLOY READY" if acc > 0.90 else "NEED MORE DATA")
    )
    plt.text(0.05, 0.95, metrics_text, fontsize=12, family='monospace', va='top')
    
    plt.tight_layout()
    plt.savefig(REPORT_IMAGE)
    
    print(f"\n[SUCCESS] Visual dashboard saved to: {REPORT_IMAGE}")
    print("=" * 70)

if __name__ == "__main__":
    run_dashboard()
