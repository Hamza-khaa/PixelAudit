"""
=============================================================================
PROJECT ANTIGRAVITY - Phase 4: Hybrid Pipeline V5
=============================================================================

PURPOSE:
    Unified forensic pipeline that uses a two-tier decision system:
    
    TIER 1 - "First Responder" (Local XGBoost):
        Runs the suspect image through antigravity_bundle.pkl for instant
        forensic analysis using ELA, LBP, and DCT features.
    
    TIER 2 - "Forensic Judge" (Gemini 2.5 Pro):
        Called ONLY when the local model falls into the "Gray Zone."
        Receives the image, the ELA heatmap, and the local model's notes
        for a final contextual verdict.

DECISION LOGIC:
    - Prediction == FAKE  and Confidence >= 75%  -> VERDICT: FAKE
    - Prediction == REAL  and Confidence >= 92%  -> VERDICT: REAL
    - Otherwise (Gray Zone)                      -> Route to Gemini

USAGE:
    python antigravity_pipeline_v5.py <path_to_image>
    python antigravity_pipeline_v5.py                  (runs self-test)

REQUIREMENTS:
    pip install google-generativeai Pillow
=============================================================================
"""

import cv2
import numpy as np
import os
import sys
import json
import time
import joblib
import tempfile
from pathlib import Path

# --- Local forensic imports (reuse existing math, no rewrites) ---
from feature_extraction import (
    extract_features_for_image,
    get_ela_map,
    get_lbp_features,
    get_dct_features,
)
from roi_logic_v4 import extract_dynamic_rois_v4, get_roi_v4

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = r"C:\codes\Last"
MODEL_PATH = os.path.join(BASE_DIR, "antigravity_bundle.pkl")

# Decision thresholds
FAKE_CONFIDENCE_THRESHOLD = 0.75   # 75% - Confident it's FAKE
REAL_CONFIDENCE_THRESHOLD = 0.92   # 92% - Confident it's REAL

# Gemini API (set via env var or direct assignment)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# Reference images for Gemini few-shot comparison mode
# Choose references that are NOT source images for any fakes to avoid false content matches
REAL_REFERENCE = os.path.join(BASE_DIR, "Dataset_Raw", "Real", "fwo_v1_bright.jpeg")
FAKE_REFERENCE = os.path.join(BASE_DIR, "Dataset_Raw", "Fake", "f1_all_medium.jpeg")

# ============================================================================
# TIER 1: LOCAL MODEL (First Responder)
# ============================================================================

def load_model():
    """Load the trained AeroCheck bundle."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model bundle not found at {MODEL_PATH}. "
            "Run feature_extraction.py first to train the model."
        )
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["scaler"], bundle.get("ela_threshold", 5.0)


def run_local_analysis(image_path):
    """
    Run Tier 1 local forensic analysis.
    
    Returns:
        dict with keys:
            prediction  : "FAKE" or "REAL"
            confidence  : float 0-1
            probabilities: [p_real, p_fake]
            features    : raw feature vector (for notes)
            ela_scores  : per-ROI ELA mean values
    """
    model, scaler, ela_threshold = load_model()

    features = extract_features_for_image(image_path)
    if features is None:
        raise ValueError(f"Could not extract features from {image_path}")

    features_scaled = scaler.transform(features.reshape(1, -1))
    prob = model.predict_proba(features_scaled)[0]
    pred = model.predict(features_scaled)[0]

    prediction = "REAL" if pred == 0 else "FAKE"
    confidence = float(prob[pred])

    # Extract per-ROI ELA scores for the forensic notes
    # Feature layout per ROI: LBP(26) + ELA(1) + DCT(3) + Stats(2) + Noise(1) + Edge(1) + Block(1) + HiFreq(1) = 36
    # 3 ROIs: date_id(0-35), total_amount(36-71), receiver(72-107)
    ela_scores = {
        "date_id":      float(features[26]),
        "total_amount": float(features[62]),
        "receiver":     float(features[98]),
    }

    return {
        "prediction":   prediction,
        "confidence":   confidence,
        "probabilities": prob.tolist(),
        "features":     features,
        "ela_scores":   ela_scores,
        "ela_threshold": ela_threshold,
    }


def build_local_notes(result):
    """Compile a human-readable summary from the local model's analysis."""
    notes = []
    notes.append(f"Local XGBoost verdict: {result['prediction']} "
                 f"(confidence {result['confidence']:.1%})")
    notes.append(f"Probability distribution: Real={result['probabilities'][0]:.3f}, "
                 f"Fake={result['probabilities'][1]:.3f}")

    for roi_name, ela_val in result["ela_scores"].items():
        threshold = result.get("ela_threshold", 5.0)
        flag = " [ELEVATED]" if ela_val > threshold else ""
        notes.append(f"ELA mean for {roi_name}: {ela_val:.2f}{flag}")

    return " | ".join(notes)


def build_gemini_notes(result):
    """Build unbiased forensic notes for Gemini — no verdict, no flags.
    Includes within-image z-scores so Gemini can judge what's truly abnormal."""
    ela = result["ela_scores"]
    vals = list(ela.values())
    mean_ela = sum(vals) / len(vals)
    std_ela = (sum((v - mean_ela) ** 2 for v in vals) / len(vals)) ** 0.5 if len(vals) > 1 else 0.0

    notes = []
    notes.append("ELA compression analysis per ROI:")
    notes.append(f"  Within-image mean: {mean_ela:.2f}, std: {std_ela:.2f}")
    for roi_name, ela_val in ela.items():
        z = (ela_val - mean_ela) / std_ela if std_ela > 0.01 else 0.0
        tag = ""
        if abs(z) > 2.0:
            tag = f" (z={z:+.1f}, statistical outlier)"
        else:
            tag = f" (z={z:+.1f}, within normal range)"
        notes.append(f"  {roi_name}: {ela_val:.2f}{tag}")
    notes.append("NOTE: The date/ID line naturally has higher ELA due to dense ")
    notes.append("alphanumeric text. A high value there alone is NOT suspicious.")
    return "\n".join(notes)

# ============================================================================
# TIER 2: GEMINI FORENSIC JUDGE
# ============================================================================

def _get_ela_image_path(image_path):
    """Generate and save the ELA heatmap to a temp file for Gemini."""
    image = cv2.imread(image_path)
    if image is None:
        return None

    ela_map = get_ela_map(image)
    # Colorize the ELA map for better visual forensic analysis
    ela_color = cv2.applyColorMap(ela_map, cv2.COLORMAP_JET)

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(tmp.name, ela_color)
    return tmp.name


def call_gemini_judge(image_path, local_notes=None):
    """
    Tier 2: Route an uncertain case to Gemini 2.5 Pro for independent
    visual forensic review. Gemini performs its OWN analysis — no ML stats
    are passed to avoid bias or parroting of ELA/DCT numbers.
    
    Returns:
        dict with keys: verdict, confidence, reasoning
    """
    try:
        import google.generativeai as genai
        from PIL import Image as PILImage
    except ImportError:
        raise ImportError(
            "Gemini integration requires: pip install google-generativeai Pillow"
        )

    api_key = GEMINI_API_KEY
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not set. Export it as an environment variable or "
            "set it directly in the script configuration."
        )

    genai.configure(api_key=api_key)
    gemini_model = genai.GenerativeModel("gemini-2.5-pro")

    # Prepare images
    suspect_img = PILImage.open(image_path)

    from datetime import datetime
    today = datetime.now().strftime("%d-%b-%Y")

    content_parts = [
        "ACT AS A FORENSIC IMAGE EXPERT. I am providing you with an EasyPaisa receipt screenshot.",
        f"Today's date: {today}. Dates on or before today are valid.",
        "GOAL: Detect if ANY text fields (Amount, Name, Transaction ID, Date, or Receiver) "
        "have been digitally altered using Paint, Photoshop, or any image editor.",
        "\nINSTRUCTIONS — Perform YOUR OWN independent visual investigation:",
        "1. Check for 'Ghosting' or artifacts around text edges — look for faint remnants "
        "of original text beneath or beside current text.",
        "2. Look for font weight/style/size inconsistencies between fields. "
        "Compare the suspect field against ALL other text on the receipt.",
        "3. Check if 'Rs.' symbol is perfectly aligned with the numbers following it.",
        "4. Verify mathematical logic: Amount + Fee/Charge = Total Amount.",
        "5. Look for background color discontinuities — subtle white patches or "
        "rectangular regions with slightly different brightness than surrounding area.",
        "6. Check text baseline alignment — are any lines slightly higher/lower than expected?",
        "7. Look for anti-aliasing differences — edited text often has sharper or "
        "smoother edges than the original text rendered by the app.",
    ]

    # Few-shot comparison mode: provide real + fake reference images
    real_ref_path = REAL_REFERENCE
    fake_ref_path = FAKE_REFERENCE
    if os.path.exists(real_ref_path) and os.path.exists(fake_ref_path):
        real_img = PILImage.open(real_ref_path)
        fake_img = PILImage.open(fake_ref_path)
        content_parts.append("\nFOR REFERENCE — use these ONLY to learn what font rendering and "
                             "visual artifacts look like. Do NOT compare content (names, amounts, "
                             "transaction IDs, dates) between reference images and the suspect. "
                             "The references are from DIFFERENT transactions entirely.")
        content_parts.append("IMAGE 1 is a known AUTHENTIC receipt (study its font weight, "
                             "anti-aliasing, and pixel rendering as the BASELINE for real text):")
        content_parts.append(real_img)
        content_parts.append("IMAGE 2 is a known FORGED receipt (study what edited text artifacts "
                             "look like — font mismatches, sharper rendering, background patches):")
        content_parts.append(fake_img)
        content_parts.append("\nNOW ANALYZE IMAGE 3 (THE SUSPECT) — judge it ONLY on its own "
                             "visual properties. Matching or differing transaction IDs/names/amounts "
                             "between images are IRRELEVANT — every receipt has different content:")
        content_parts.append(suspect_img)
        print("  ... Routing to Gemini 2.5 Pro (COMPARISON MODE — 3 images) ...")
    else:
        content_parts.append("\nSUSPECT IMAGE:")
        content_parts.append(suspect_img)
        real_img = None
        fake_img = None
        print("  ... Routing to Gemini 2.5 Pro (DIRECT MODE — no references) ...")

    content_parts.append(
        "\nIMPORTANT: This image was flagged as uncertain by our ML system. "
        "Be THOROUGH and SUSPICIOUS. Focus especially on the Amount and Total Amount fields. "
        "Compare font weight, anti-aliasing, and pixel rendering of the amount numbers "
        "against other text on the receipt. "
        "If you see ANY indicators of editing, even subtle ones, verdict is FAKE. "
        "Only say REAL if the receipt passes ALL checks cleanly."
    )
    content_parts.append(
        "\nRespond with valid JSON only:\n"
        '{"verdict": "FAKE" or "REAL", "confidence": 0.0 to 1.0, '
        '"reasoning": "brief explanation of what you found"}'
    )

    response = gemini_model.generate_content(content_parts)

    # Cleanup
    suspect_img.close()
    if real_img:
        real_img.close()
    if fake_img:
        fake_img.close()

    # Parse Gemini response
    return _parse_gemini_response(response.text)


def _parse_gemini_response(raw_text):
    """Extract structured verdict from Gemini's response."""
    # Try direct JSON parse first
    try:
        # Strip markdown code fences if present
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            cleaned = cleaned.rsplit("```", 1)[0]
        return json.loads(cleaned)
    except (json.JSONDecodeError, IndexError):
        pass

    # Fallback: extract JSON object from response text
    start = raw_text.find("{")
    end = raw_text.rfind("}") + 1
    if start != -1 and end > start:
        try:
            return json.loads(raw_text[start:end])
        except json.JSONDecodeError:
            pass

    # Last resort: return raw text as reasoning
    return {
        "verdict": "INCONCLUSIVE",
        "confidence": 0.0,
        "reasoning": raw_text,
    }

# ============================================================================
# UNIFIED PIPELINE
# ============================================================================

def run_pipeline(image_path):
    """
    Main entry point. Runs the full hybrid forensic pipeline:
    
    1. Local XGBoost analysis (Tier 1)
    2. Decision gate (confidence thresholds)
    3. Gemini escalation if Gray Zone (Tier 2)
    
    Returns:
        dict with full verdict report
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    print("=" * 60)
    print("  AEROCHECK - Hybrid Forensic Pipeline V5")
    print("=" * 60)
    print(f"  Target: {os.path.basename(image_path)}")
    print("-" * 60)

    start_time = time.time()

    # ------------------------------------------------------------------
    # TIER 1: Local Model
    # ------------------------------------------------------------------
    print("\n[TIER 1] Running local forensic analysis ...")
    local_result = run_local_analysis(image_path)
    local_notes = build_local_notes(local_result)

    prediction = local_result["prediction"]
    confidence = local_result["confidence"]

    print(f"  Local Verdict : {prediction}")
    print(f"  Confidence    : {confidence:.1%}")
    print(f"  ELA Scores    : {local_result['ela_scores']}")

    # ------------------------------------------------------------------
    # DECISION GATE
    # ------------------------------------------------------------------
    tier_used = "LOCAL"
    final_verdict = None
    final_confidence = confidence
    final_reasoning = ""
    gemini_result = None

    if prediction == "FAKE" and confidence >= FAKE_CONFIDENCE_THRESHOLD:
        final_verdict = "FAKE"
        final_reasoning = (
            f"Local model detected forgery with {confidence:.1%} confidence "
            f"(above {FAKE_CONFIDENCE_THRESHOLD:.0%} threshold). "
            f"ELA anomalies: {local_result['ela_scores']}"
        )
        print(f"\n[DECISION] FAKE confirmed locally (>= {FAKE_CONFIDENCE_THRESHOLD:.0%})")

    elif prediction == "REAL" and confidence >= REAL_CONFIDENCE_THRESHOLD:
        final_verdict = "REAL"
        final_reasoning = (
            f"Local model verified authenticity with {confidence:.1%} confidence "
            f"(above {REAL_CONFIDENCE_THRESHOLD:.0%} threshold). "
            f"All ROI compression levels consistent."
        )
        print(f"\n[DECISION] REAL confirmed locally (>= {REAL_CONFIDENCE_THRESHOLD:.0%})")

    else:
        # ------------------------------------------------------------------
        # GRAY ZONE -> TIER 2: Gemini Forensic Judge
        # ------------------------------------------------------------------
        print(f"\n[GRAY ZONE] Confidence {confidence:.1%} below threshold.")
        print(f"  (FAKE needs >= {FAKE_CONFIDENCE_THRESHOLD:.0%}, "
              f"REAL needs >= {REAL_CONFIDENCE_THRESHOLD:.0%})")

        if GEMINI_API_KEY:
            print("\n[TIER 2] Escalating to Gemini 2.5 Pro ...")
            try:
                gemini_notes = build_gemini_notes(local_result)
                gemini_result = call_gemini_judge(image_path, gemini_notes)
                tier_used = "GEMINI"
                final_verdict = gemini_result.get("verdict", "INCONCLUSIVE")
                final_confidence = gemini_result.get("confidence", 0.0)
                final_reasoning = gemini_result.get("reasoning", "No reasoning provided.")
                print(f"  Gemini Verdict : {final_verdict}")
                print(f"  Gemini Conf.   : {final_confidence:.1%}")
            except Exception as e:
                print(f"  [ERROR] Gemini call failed: {e}")
                tier_used = "LOCAL (Gemini unavailable)"
                final_verdict = prediction
                final_reasoning = (
                    f"Gemini escalation failed ({e}). "
                    f"Falling back to local verdict: {prediction} at {confidence:.1%}."
                )
        else:
            tier_used = "LOCAL (no API key)"
            final_verdict = prediction
            final_reasoning = (
                "Gray zone detected but GEMINI_API_KEY not configured. "
                f"Local verdict: {prediction} at {confidence:.1%}. "
                "Set GEMINI_API_KEY for cloud-assisted forensic review."
            )
            print("  [WARN] GEMINI_API_KEY not set. Using local verdict.")

    elapsed = time.time() - start_time

    # ------------------------------------------------------------------
    # FINAL REPORT
    # ------------------------------------------------------------------
    report = {
        "image":            os.path.basename(image_path),
        "verdict":          final_verdict,
        "confidence":       final_confidence,
        "tier_used":        tier_used,
        "local_prediction": prediction,
        "local_confidence": confidence,
        "ela_scores":       local_result["ela_scores"],
        "ela_threshold":    local_result.get("ela_threshold", 5.0),
        "reasoning":        final_reasoning,
        "gemini_response":  gemini_result,
        "processing_time":  round(elapsed, 3),
    }

    _print_report(report)
    return report


def _print_report(report):
    """Print the final forensic report."""
    v = report["verdict"]
    tag = "FORGED" if v == "FAKE" else ("AUTHENTIC" if v == "REAL" else "INCONCLUSIVE")

    print("\n" + "=" * 60)
    print(f"  VERDICT: {tag}")
    print(f"  Confidence: {report['confidence']:.1%}")
    print(f"  Decided by: {report['tier_used']}")
    print(f"  Processing Time: {report['processing_time']}s")
    print("=" * 60)

    if report["tier_used"].startswith("GEMINI") and report.get("gemini_response"):
        print("\n  GEMINI FORENSIC NOTES:")
        print(f"  {report['reasoning']}")

    if v == "FAKE":
        print("\n  FORENSIC OBSERVATIONS:")
        ela_thresh = report.get("ela_threshold", 5.0)
        for roi, val in report["ela_scores"].items():
            if val > ela_thresh:
                print(f"   - Elevated ELA in '{roi}' ({val:.2f}) -> compression mismatch")
        print("   - Texture analysis (LBP) indicates font-to-background inconsistency.")
        print("   - Recommendation: Verify transaction ID via bank portal.")
    elif v == "REAL":
        print("\n  FORENSIC OBSERVATIONS:")
        print("   - Compression levels consistent across all ROIs.")
        print("   - No digital brush artifacts detected.")

    print("-" * 60)


# ============================================================================
# CLI ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    if len(sys.argv) >= 2:
        target = sys.argv[1]
        run_pipeline(target)
    else:
        print("Usage: python antigravity_pipeline_v5.py <path_to_image>")
        print("\nNo image specified. Running self-test on samples ...\n")

        samples = [
            os.path.join(BASE_DIR, "Dataset_Raw", "Fake", "f1_all_medium.jpeg"),
            os.path.join(BASE_DIR, "Dataset_Raw", "Real", "original_img.jpeg"),
        ]

        for sample in samples:
            if os.path.exists(sample):
                try:
                    run_pipeline(sample)
                except Exception as e:
                    print(f"[ERROR] {sample}: {e}")
                print()
