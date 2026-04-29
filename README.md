# 🚀 PROJECT ANTIGRAVITY: Forensic Blueprint
### High-Precision Forgery Detection for EasyPaisa Receipts

---

## 1. PROJECT CONTEXT & SCOPE
**Objective:** To develop a robust, field-deployable system capable of distinguishing between authentic EasyPaisa transaction receipts and digitally manipulated forgeries.

**The Challenge:** Digital forgeries are becoming increasingly sophisticated. Using simple mobile apps like PixArt or Photoshop, bad actors can change the "Amount," "Transaction ID," or "Date" with high visual fidelity. Standard AI models (CNNs) often fail here because they "memorize" the UI instead of analyzing the underlying pixel integrity.

---

## 2. THE DATASET (Small but High-Value)
The system was developed using a restricted dataset of **157 high-resolution images**:
*   **Real (80 images):** Authentic screenshots taken from various devices (Samsung, iPhone, etc.) with varied lighting and resolutions.
*   **Fake (77 images):** Manipulated samples including "stress tests" with absurd values, long screenshots, and high-quality font overlays.

---

## 3. CORE ARCHITECTURE: THE "ROI SPECIALIST"
Instead of analyzing the entire image, Project Antigravity uses a **Surgical Cut** methodology.

### Why not a CNN?
Our initial attempt with a Dual-Stream CNN achieved 100% training accuracy but failed in production. **Root Cause:** The model overfitted on the static UI elements (the green EasyPaisa header). It didn't learn how to spot a fake; it just learned what a receipt looked like.

### The Solution: Hand-Crafted Forensics
We switched to a **Forensic Feature Extraction + XGBoost** architecture.
*   **XGBoost:** A Gradient Boosting model that excels at finding patterns in structured numerical data.
*   **Small Dataset Optimization:** By reducing an image (millions of pixels) into a few dozen "Forensic Signatures," we prevent the model from memorizing the image and force it to learn the "Physics of Forgery."

---

## 4. BACKEND LOGIC: THE ROI PIPELINE (V4)
The "ROI (Region of Interest) Specialist" architecture is the heart of the system. It functions in three distinct stages:

### A. Dynamic Alignment (The V4 Engine)
To handle "Long Screenshots" or varied resolutions, the system uses **Horizontal Intensity Projections**.
1.  It locates the white receipt body.
2.  It counts text lines from the **bottom-up**.
3.  It anchors the forensic analysis on specific coordinates:
    *   **Amount:** 4th line from the bottom.
    *   **Total Amount:** 2nd line from the bottom.
    *   **Date/ID:** Top header section.

### B. Forensic Feature Extraction
Inside each ROI, we run three specific forensic tests:
1.  **ELA (Error Level Analysis):** Detects if the ROI has been resaved at a different compression level. Original pixels and "pasted" pixels react differently to JPEG re-compression.
2.  **LBP (Local Binary Patterns):** Analyzes the micro-texture. Real font characters have a specific "grain" against the white background. Digitally inserted fonts create a texture mismatch.
3.  **DCT Variance:** Looks for "blocking artifacts" in the Discrete Cosine Transform space, catching digital brush strokes and unnatural smoothing.

---

## 5. PROBLEM-SOLVING JOURNEY
The project underwent four major evolutionary shifts to reach its current state:

| Phase | Problem | Solution | Result |
| :--- | :--- | :--- | :--- |
| **V1** | CNN Overfitting | Switched to XGBoost + ROI | Accuracy moved from 0% to 70% |
| **V2** | Fixed Ratios | Ratio-based cropping (65% height) | Handled different resolutions |
| **V3** | Long Screenshots | Bottom-Up line counting | Solved alignment for scroll-captures |
| **V4** | High-Quality Fakes | Ingesting failing images + LBP upgrade | **93%+ Accuracy** reached |

---

## 6. HOW 90%+ ACCURACY IS POSSIBLE ON 150 IMAGES
Usually, AI needs 10,000+ images. We achieved **93% on 157 images** by using **Domain Knowledge Injection**:
1.  **Feature Reduction:** We don't ask the model to look at the "color" or "content." We only give it the **Forensic Noise**.
2.  **Data Ingestion:** When the model fails on a specific forgery (like `v3` or `v7`), we don't just fix the code—we put those images *into* the training set so the model "witnesses" the new technique.
3.  **Validation:** We use an 80/20 train-test split, meaning the 93% score is based on images the model **never saw during training**.

---

## 7. NEXT STEPS: THE DUAL-LAYER PIPELINE
To reach 100% reliability, the project is moving toward a **Hybrid AI Architecture**:
*   **Layer 1 (The Specialist):** Antigravity XGBoost runs forensic tests.
*   **Layer 2 (The Thinker):** If Confidence is < 88%, the image is sent to **Gemini 1.5 Pro** for a logical/semantic check against reference images.

---
**Project Antigravity** represents a shift from "Generic AI" to "Surgical Forensics." It is a tool designed to find the truth hidden within the pixels.
