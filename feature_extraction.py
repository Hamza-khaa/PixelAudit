"""
=============================================================================
PROJECT ANTIGRAVITY - Phase 2: Feature Engineering & Model Training
=============================================================================

PURPOSE:
    This script extracts forensic features from the calibrated ROIs and
    trains an XGBoost classifier to detect EasyPaisa receipt forgeries.

FORENSIC FEATURES:
    1. ELA (Error Level Analysis): Detects re-compression artifacts. Edited text
       blocks usually stand out as brighter or darker regions in the ELA map.
    2. LBP (Local Binary Patterns): Captures texture information. Digital fonts
       inserted into a compressed JPG background create texture discontinuities.
    3. DCT Variance: Analyzes the Discrete Cosine Transform blocks to find 
       unnatural smoothing or "dead" blocks typical of digital brushes.
    4. Statistical Measures: Mean, standard deviation, and kurtosis of pixel
       intensities in the target regions.

MODEL:
    - XGBoost Classifier: Robust, handles small datasets (150 images) better
      than CNNs, and provides feature importance for explainability.
=============================================================================
"""

import cv2
import numpy as np
import os
import re
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from skimage.feature import local_binary_pattern
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

# Import ROI detection logic from Phase 4
from roi_logic_v4 import get_roi_v4

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = r"C:\codes\Last"
DATASET_DIR = os.path.join(BASE_DIR, "Dataset_Raw")
MODEL_PATH = os.path.join(BASE_DIR, "antigravity_bundle.pkl")

# Feature Parameters
LBP_RADIUS = 3
LBP_POINTS = 8 * LBP_RADIUS
ELA_QUALITY = 90
ELA_SCALE = 15

# ============================================================================
# FEATURE EXTRACTION FUNCTIONS
# ============================================================================

from PIL import Image, ImageChops, ImageEnhance
import tempfile

def get_ela_map(image, quality=ELA_QUALITY, scale=ELA_SCALE):
    """
    Computes the Error Level Analysis (ELA) map of an image.
    """
    # Use a proper temp file to avoid CWD issues when called from Streamlit/etc.
    fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    
    try:
        # Ensure image is in RGB for PIL
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        pil_img.save(tmp_path, "JPEG", quality=quality)
        
        resaved_img = Image.open(tmp_path)
        resaved_img.load()          # force full read before we delete the file
        ela_img = ImageChops.difference(pil_img, resaved_img)
        
        extrema = ela_img.getextrema()
        max_diff = max([ex[1] for ex in extrema])
        if max_diff == 0:
            max_diff = 1
        
        scale_factor = 255.0 / max_diff
        
        # Use ImageEnhance to scale the brightness (difference)
        ela_img = ImageEnhance.Brightness(ela_img).enhance(scale_factor)
        
        ela_map = np.array(ela_img)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        
    return cv2.cvtColor(ela_map, cv2.COLOR_RGB2GRAY)

def get_lbp_features(image):
    """
    Extracts LBP histogram features from a grayscale image.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        
    lbp = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method="uniform")
    (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, LBP_POINTS + 3), range=(0, LBP_POINTS + 2))
    
    # Normalize histogram
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    return hist

def get_dct_features(image):
    """
    Computes DCT variance features — fast version using numpy vectorization.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        
    h, w = gray.shape
    new_w = w - (w % 8)
    new_h = h - (h % 8)
    if new_w < 8 or new_h < 8:
        return np.array([0.0, 0.0, 0.0])
    gray_resized = cv2.resize(gray, (new_w, new_h)).astype(np.float32)
    
    # Reshape into 8x8 blocks and compute DCT variance per block
    # This is much faster than explicit Python loops
    n_blocks_h = new_h // 8
    n_blocks_w = new_w // 8
    blocks = gray_resized.reshape(n_blocks_h, 8, n_blocks_w, 8).transpose(0, 2, 1, 3)
    blocks = blocks.reshape(-1, 8, 8)
    
    variances = np.zeros(len(blocks))
    for idx in range(len(blocks)):
        dct_block = cv2.dct(blocks[idx])
        variances[idx] = np.var(dct_block)
        
    return np.array([np.mean(variances), np.std(variances), np.max(variances)])


def get_noise_level(image):
    """
    Estimate noise floor via Laplacian variance.
    Paint's JPEG encoder vs phone's encoder leave different noise signatures.
    Higher = more texture/noise, Lower = smoother (digitally drawn regions).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def get_edge_sharpness(image):
    """
    Mean gradient magnitude via Sobel.
    Paint text has different anti-aliasing than phone-rendered text.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    return float(np.mean(magnitude))


def get_jpeg_blockiness(image):
    """
    Measure 8x8 JPEG block boundary discontinuities.
    Different JPEG encoders (phone vs Paint vs Photoshop) produce different blocking.
    Fast vectorized implementation.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    h, w = gray.shape
    if h < 16 or w < 16:
        return 0.0
    
    gray_f = gray.astype(np.float64)
    
    # Vectorized: get all horizontal boundary rows at once
    h_rows = np.arange(8, h - 1, 8)
    if len(h_rows) > 0:
        h_diff = np.mean(np.abs(gray_f[h_rows, :] - gray_f[h_rows - 1, :]))
    else:
        h_diff = 0.0
    
    # Vectorized: get all vertical boundary columns at once
    v_cols = np.arange(8, w - 1, 8)
    if len(v_cols) > 0:
        v_diff = np.mean(np.abs(gray_f[:, v_cols] - gray_f[:, v_cols - 1]))
    else:
        v_diff = 0.0
    
    return float((h_diff + v_diff) / 2.0)


def get_highfreq_energy_ratio(image):
    """
    Ratio of high-frequency energy to total energy using full-image 2D DCT.
    Fast implementation — avoids slow block iteration.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    h, w = gray.shape
    if h < 8 or w < 8:
        return 0.0
    
    # Use full-image DCT (much faster than block-by-block)
    gray_f = gray.astype(np.float32)
    dct_full = cv2.dct(gray_f)
    
    sq = dct_full ** 2
    total_energy = float(np.sum(sq))
    if total_energy == 0:
        return 0.0
    
    # High-freq = bottom-right quadrant (both high horizontal and vertical freq)
    mid_h, mid_w = h // 2, w // 2
    high_freq_energy = float(np.sum(sq[mid_h:, mid_w:]))
    
    return high_freq_energy / total_energy

def extract_features_for_image(image_path):
    """
    Full pipeline: 
    1. Detect Card
    2. Extract ROIs (Date/ID, Total Amount, Receiver) — 3 ROIs
    3. Extract Forensic features for each ROI
    4. Concatenate into a single feature vector
    
    Per ROI: LBP(26) + ELA(1) + DCT(3) + Stats(2) + Noise(1) + Edge(1) + Blockiness(1) + HighFreq(1) = 36
    Total: 3 ROIs × 36 = 108 features
    """
    image = cv2.imread(image_path)
    if image is None:
        return None
        
    feature_vector = []
    target_rois = ["date_id", "total_amount", "receiver"]
    FEATURES_PER_ROI = LBP_POINTS + 2 + 1 + 3 + 2 + 4  # 36
    
    for roi_name in target_rois:
        roi_img = get_roi_v4(image, roi_name)
        
        if roi_img is None or roi_img.size == 0:
            feature_vector.extend([0] * FEATURES_PER_ROI)
            continue
            
        # 1. LBP Features (26)
        lbp_hist = get_lbp_features(roi_img)
        feature_vector.extend(lbp_hist)
        
        # 2. ELA Features (1)
        ela_map = get_ela_map(roi_img)
        feature_vector.append(np.mean(ela_map))
        
        # 3. DCT Features (3)
        dct_feats = get_dct_features(roi_img)
        feature_vector.extend(dct_feats)
        
        # 4. Intensity Stats (2)
        gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        feature_vector.append(np.mean(gray))
        feature_vector.append(np.std(gray))
        
        # 5. NEW: Noise Level (1) — Laplacian variance
        feature_vector.append(get_noise_level(roi_img))
        
        # 6. NEW: Edge Sharpness (1) — Sobel magnitude
        feature_vector.append(get_edge_sharpness(roi_img))
        
        # 7. NEW: JPEG Blockiness (1) — block boundary discontinuity
        feature_vector.append(get_jpeg_blockiness(roi_img))
        
        # 8. NEW: High-frequency energy ratio (1)
        feature_vector.append(get_highfreq_energy_ratio(roi_img))
        
    return np.array(feature_vector)

# ============================================================================
# TRAINING PIPELINE
# ============================================================================

def _get_base_name(filepath):
    """Extract base image name, stripping _aug_N suffixes for group-aware splitting."""
    name = os.path.splitext(os.path.basename(filepath))[0]
    name = re.sub(r'_aug_\d+$', '', name)
    return name

def build_model():
    print("=" * 70)
    print("AEROCHECK - Building Forensic Model")
    print("=" * 70)
    
    X = []
    y = []
    groups = []
    
    # Process Real Images
    real_dir = os.path.join(DATASET_DIR, "Real")
    print(f"Processing Real images in {real_dir}...")
    real_files = glob.glob(os.path.join(real_dir, "*.jpeg")) + glob.glob(os.path.join(real_dir, "*.jpg")) + glob.glob(os.path.join(real_dir, "*.png"))
    for img_path in real_files:
        feats = extract_features_for_image(img_path)
        if feats is not None:
            X.append(feats)
            y.append(0)
            groups.append(_get_base_name(img_path))
            
    # Process Fake Images
    fake_dir = os.path.join(DATASET_DIR, "Fake")
    print(f"Processing Fake images in {fake_dir}...")
    fake_files = glob.glob(os.path.join(fake_dir, "*.jpeg")) + glob.glob(os.path.join(fake_dir, "*.jpg")) + glob.glob(os.path.join(fake_dir, "*.png"))
    for img_path in fake_files:
        feats = extract_features_for_image(img_path)
        if feats is not None:
            X.append(feats)
            y.append(1)
            groups.append(_get_base_name(img_path))
            
    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Classes distribution: Real={np.sum(y==0)}, Fake={np.sum(y==1)}")
    unique_groups = len(set(groups))
    print(f"Unique base images: {unique_groups} (augmented copies grouped together)")
    
    # ---- GROUP-AWARE SPLIT (no augmentation leakage) ----
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]
    
    print(f"Train: {len(X_train)} samples ({len(set(groups_train))} groups)")
    print(f"Test:  {len(X_test)} samples ({len(set(groups[test_idx]))} groups)")
    print(f"No augmentation leakage: train/test groups are disjoint")
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # XGBoost Classifier (regularized to prevent overfitting on small dataset)
    print("\nTraining XGBoost Classifier (regularized)...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=5,
        gamma=0.5,
        reg_alpha=1.0,
        reg_lambda=3.0,
        scale_pos_weight=np.sum(y==0)/np.sum(y==1),
        eval_metric='logloss',
        random_state=42
    )
    
    # Cross-validation on training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='accuracy')
    print(f"5-Fold CV Accuracy: {cv_scores.mean():.2%} (+/- {cv_scores.std():.2%})")
    print(f"Per-fold scores: {[f'{s:.2%}' for s in cv_scores]}")
    
    start_time = time.time()
    model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_test_scaled, y_test)],
        verbose=False
    )
    best_iteration = model.best_iteration if hasattr(model, 'best_iteration') and model.best_iteration else model.n_estimators
    print(f"Training completed in {time.time() - start_time:.2f} seconds.")
    print(f"Best iteration: {best_iteration} / {model.n_estimators}")
    
    # ---- EVALUATION: Train + Test accuracy ----
    y_pred_train = model.predict(X_train_scaled)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print("\n" + "=" * 40)
    print(f"MODEL PERFORMANCE")
    print("=" * 40)
    print(f"Train Accuracy: {train_acc:.2%}")
    print(f"Test Accuracy:  {test_acc:.2%}")
    print(f"ROC-AUC Score:  {roc_auc:.4f}")
    overfit_gap = train_acc - test_acc
    if overfit_gap > 0.10:
        print(f"WARNING Overfit gap: {overfit_gap:.2%} (train >> test)")
    else:
        print(f"Overfit gap: {overfit_gap:.2%} (healthy)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # ---- ROC-AUC CURVE ----
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='#00ff88', linewidth=2, label=f'AeroCheck (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1, label='Random (AUC = 0.500)')
    plt.fill_between(fpr, tpr, alpha=0.1, color='#00ff88')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('AeroCheck - ROC Curve', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_path = os.path.join(BASE_DIR, "roc_auc_curve.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()
    print(f"\n[SAVED] ROC-AUC curve -> {roc_path}")
    
    # ---- FEATURE IMPORTANCE CHART ----
    importances = model.feature_importances_
    roi_names = ["date_id", "total_amount", "receiver"]
    feat_types = ["LBP"] * 26 + ["ELA"] + ["DCT"] * 3 + ["Stats"] * 2 + ["Noise"] + ["Edge"] + ["Block"] + ["HiFreq"]
    FEATURES_PER_ROI = 36
    
    roi_importance = {}
    for i, roi in enumerate(roi_names):
        start_idx = i * FEATURES_PER_ROI
        end_idx = start_idx + FEATURES_PER_ROI
        roi_importance[roi] = float(np.sum(importances[start_idx:end_idx]))
    
    type_importance = {"LBP": 0, "ELA": 0, "DCT": 0, "Stats": 0, "Noise": 0, "Edge": 0, "Block": 0, "HiFreq": 0}
    for i in range(3):
        offset = i * FEATURES_PER_ROI
        for j, ft in enumerate(feat_types):
            if offset + j < len(importances):
                type_importance[ft] += float(importances[offset + j])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    colors_roi = ['#ffd93d', '#6bcb77', '#4d96ff']
    ax1.bar(roi_importance.keys(), roi_importance.values(), color=colors_roi, edgecolor='black', linewidth=0.5)
    ax1.set_title('Feature Importance by ROI', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Cumulative Importance')
    for i, (k, v) in enumerate(roi_importance.items()):
        ax1.text(i, v + 0.005, f'{v:.3f}', ha='center', fontsize=10)
    
    colors_ft = ['#a855f7', '#ec4899', '#f97316', '#06b6d4', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6']
    ax2.bar(type_importance.keys(), type_importance.values(), color=colors_ft[:len(type_importance)], edgecolor='black', linewidth=0.5)
    ax2.set_title('Feature Importance by Type', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Cumulative Importance')
    for i, (k, v) in enumerate(type_importance.items()):
        ax2.text(i, v + 0.005, f'{v:.3f}', ha='center', fontsize=10)
    
    plt.suptitle('AeroCheck - XGBoost Feature Importance', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    feat_path = os.path.join(BASE_DIR, "feature_importance.png")
    plt.savefig(feat_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] Feature importance chart -> {feat_path}")
    
    # ---- DATA-DRIVEN ELA THRESHOLD ----
    real_train_mask = (y_train == 0)
    # ELA is at index 26 within each 36-feature ROI block
    # 3 ROIs: date_id[26], total_amount[62], receiver[98]
    ela_indices = [26, 62, 98]
    real_ela_values = X_train[real_train_mask][:, ela_indices].flatten()
    ela_mean = float(np.mean(real_ela_values))
    ela_std = float(np.std(real_ela_values))
    ela_threshold = ela_mean + 2 * ela_std
    print(f"\n[ELA] Real image ELA stats: mean={ela_mean:.2f}, std={ela_std:.2f}")
    print(f"[ELA] Data-driven threshold: {ela_threshold:.2f} (mean + 2 sigma)")
    print(f"[ELA] Replaces hardcoded 5.0")
    
    # Save the bundle
    bundle = {
        'model': model,
        'scaler': scaler,
        'features': ['LBP', 'ELA', 'DCT', 'Intensity'],
        'ela_threshold': ela_threshold,
        'ela_mean': ela_mean,
        'ela_std': ela_std,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'roc_auc': roc_auc,
        'cv_scores': cv_scores.tolist(),
        'timestamp': time.ctime()
    }
    
    joblib.dump(bundle, MODEL_PATH)
    print(f"\n[SUCCESS] Forensic model saved to: {MODEL_PATH}")
    
    return test_acc

if __name__ == "__main__":
    import glob
    build_model()
