
# 🚀 AeroCheck — Hybrid Forensic Receipt Detection System(group project)

A hybrid forensic system that detects forged EasyPaisa transaction receipts using image forensics (XGBoost) + independent visual AI verification (Gemini 2.5 Pro).

**3 ROIs · 108 Features · 685 Images · 94.2% Accuracy · ROC-AUC 0.99**

📖 **[Read the full interactive technical deep dive →](https://69f25a5d3a8009b88c369928--zesty-fenglisu-2a2bc6.netlify.app/)**

---

## 🎯 What Is This Project?

Project Antigravity (AeroCheck) is a system that looks at a screenshot of an EasyPaisa transaction receipt and tells you whether it's **real** (the person actually made that payment) or **fake** (someone edited the screenshot to change the amount, date, name, etc. using apps like Paint, Photoshop, or PixArt).

Think of it like a counterfeit money detector at a bank — but for digital screenshots.

| Metric | Value |
|--------|-------|
| Test Accuracy | **94.2%** |
| Training Images | **685** |
| AI Tiers | **2** (XGBoost + Gemini) |
| Forensic Tests | **8** |
| ROC-AUC | **0.99** |

---

## 🧭 The Research Journey (CNN → XGBoost → LLM Hybrid)

| Attempt | Approach | Result |
|---------|----------|--------|
| 1 — Failed | CNN on ELA + raw images | ~50% accuracy (random guessing), overfitted on UI layout |
| 2 — Failed | EXIF/Metadata analysis | Screenshots have no EXIF, WhatsApp strips everything |
| 3 — Partial | ROI + Hand-Crafted Features + XGBoost | 94.2% but misses Paint-style uniform re-encoding edits |
| 4 — Final | Hybrid: XGBoost (Tier 1) + Gemini LLM (Tier 2) | Best of both worlds |

**Key insight:** CNNs learn "what the image SHOWS" (semantic content). We needed to detect "HOW the pixels were ENCODED" (compression forensics). These are fundamentally different tasks.

---

## 🚨 The Problem

EasyPaisa is one of the most popular mobile payment apps in Pakistan. Scammers take a real receipt screenshot, edit the amount (e.g., Rs. 500 → Rs. 50,000) using Paint/Photoshop/PixArt, and send the fake to trick victims into thinking they've been paid.

With MS Paint alone, a scammer can produce a fake that's indistinguishable to the human eye AND bypasses most pixel-analysis tools because the entire image is uniformly re-compressed.

---

## 🧱 Why XGBoost Alone Can't Solve This

When someone edits in MS Paint and re-saves:
- **ELA becomes flat** — every region shows same compression level
- **DCT is uniform** — all 8×8 blocks have same characteristics
- **Noise floor is uniform** — entire image has Paint's noise signature
- **LBP can't distinguish** — texture is consistently re-processed everywhere

This is why we need Gemini as a second tier — it catches font mismatches, alignment issues, and math errors that pixel statistics cannot detect.

---

## 📸 The Dataset (685 Images)

| Split | Count | Details |
|-------|-------|---------|
| ✅ Real | 289 | 85 originals + 204 augmented (brightness/contrast ×3) |
| 🚨 Fake | 396 | 102 originals + 46 synthetic Paint fakes + 248 augmented |

> ⚠️ **Dataset not included** due to privacy concerns (contains real EasyPaisa transaction screenshots with personal information — phone numbers, account numbers, names).

**Anti-Leakage:** GroupShuffleSplit ensures an image and its augmented copies are never split between train and test. 198 unique groups → 158 train, 40 test.

---

## ✂️ ROI — Region of Interest (3 Zones)

Instead of analyzing the entire screenshot, we extract 3 specific zones where forgers actually make changes:

| ROI | Zone | Position | What's There |
|-----|------|----------|--------------|
| 📅 Date/ID | Top | 23-35% of card | Date, time, Transaction ID |
| 👤 Receiver | Middle | 34-56% of card | "Sent to" / "Received by" name and account |
| 💰 Total Amount | Bottom | 62-90% of card | Amount + Total Amount fields (#1 forgery target) |

**Card Detection:** Grayscale → Blur → Threshold at 200/255 → Morphological Closing → Largest contour = receipt card.

---

## 🔬 Forensic Features (8 Tests × 3 ROIs = 108 Features)

| Feature | Per ROI | What It Measures |
|---------|---------|------------------|
| LBP Histogram | 26 | Texture fingerprint (24 neighbors, radius 3) |
| ELA Mean | 1 | Compression inconsistency (re-save at Q=90, diff) |
| DCT Variance | 3 | Blocking artifacts (mean, std, max of 8×8 blocks) |
| Pixel Stats | 2 | Mean + std of brightness |
| Noise Level | 1 | Laplacian variance (encoder noise signature) |
| Edge Sharpness | 1 | Sobel gradient magnitude (text anti-aliasing) |
| JPEG Blockiness | 1 | Pixel discontinuity at 8px boundaries |
| High-Freq Energy | 1 | Ratio of high-frequency DCT content |
| **Total** | **36** | |

**3 ROIs × 36 features = 108 features per image**

---

## 🌳 XGBoost Configuration

| Parameter | Value | Purpose |
|-----------|-------|---------|
| n_estimators | 200 | 200 trees |
| max_depth | 3 | Shallow trees (strong regularization) |
| learning_rate | 0.05 | Each tree contributes only 5% |
| subsample | 0.7 | Each tree sees 70% of data |
| colsample_bytree | 0.7 | Each tree sees 70% of features |
| min_child_weight | 5 | Min 5 samples per leaf |
| gamma | 0.5 | Pruning threshold |
| reg_alpha (L1) | 1.0 | Sparse feature selection |
| reg_lambda (L2) | 3.0 | Weight penalty |

---

## 🔀 The Hybrid Pipeline (V5)

```
IF XGBoost confidence ≥ 75% FAKE  →  VERDICT: FAKE (local)
ELSE IF XGBoost confidence ≥ 92% REAL  →  VERDICT: REAL (local)
ELSE (Gray Zone)  →  Send to Gemini 2.5 Pro
```

**Tier 1 (XGBoost):** Fast, free, offline. Handles clear cases instantly.  
**Tier 2 (Gemini):** Receives ONLY the raw image. No ML stats, no ELA scores. Performs independent visual forensics.

---

## 🤖 Gemini's 7 Visual Checks

1. **Ghosting** — Faint remnants of original text beneath current text
2. **Font Weight/Style** — Comparing suspect field against all other text
3. **Rs. Alignment** — Currency symbol aligned with numbers?
4. **Math** — Amount + Fee = Total?
5. **Background Discontinuity** — Subtle white patches, brightness differences
6. **Text Baseline** — Lines at unusual heights?
7. **Anti-aliasing** — Edited text has different edge smoothness

---

## 📊 Model Results

| Metric | Value |
|--------|-------|
| Test Accuracy | 94.2% |
| Train Accuracy | 97.3% |
| Overfit Gap | 3.05% |
| ROC-AUC | 0.99 |

**Classification Report:**

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| Real | 0.91 | 0.94 | 0.92 | 51 |
| Fake | 0.96 | 0.94 | 0.95 | 87 |

**5-Fold Cross-Validation:** 84.64% (±3.18%)

---

## 📁 Project Structure

| File | Purpose |
|------|---------|
| `feature_extraction.py` | All 8 forensic functions + model training pipeline (108 features) |
| `roi_logic_v4.py` | ROI extraction engine — card detection + 3 zone extraction |
| `antigravity_pipeline_v5.py` | Main hybrid decision pipeline (XGBoost → Gemini) |
| `app.py` | Streamlit web app — dark-themed forensic dashboard |
| `generate_paint_fakes.py` | Generates synthetic Paint-style fakes (46 images) |
| `augment_data.py` | Data augmentation (brightness/contrast/noise variants) |
| `roi_calibration_v2.py` | ROI calibration utilities |
| `antigravity_detect.py` | Single image detection script |
| `antigravity_dashboard.py` | Dashboard utilities |
| `index.html` | Full technical write-up (hosted on Netlify) |

---

## 🌐 Live Demo

**[→ Full Interactive Technical Deep Dive (Netlify)](https://69f25a5d3a8009b88c369928--zesty-fenglisu-2a2bc6.netlify.app/)**

---

## Tech Stack

- Python, OpenCV, scikit-image, scikit-learn
- XGBoost (Gradient Boosting)
- Streamlit (Web UI)
- Google Gemini 2.5 Pro (Visual AI — Tier 2)
- ELA / LBP / DCT / Noise / Edge / Blockiness / High-Freq forensic analysis

---

*Built with XGBoost · OpenCV · scikit-learn · Streamlit · Gemini 2.5 Pro*
