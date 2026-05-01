"""
main_api.py — FastAPI backend for Pancreatic Tumor Detection & Localization.
Serves the frontend (frontend/index.html) and exposes REST endpoints for
single-scan inference, batch inference, and AI diagnosis via Groq.
"""

import base64
import io
import os
import sys
from pathlib import Path

import albumentations as A
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches
import numpy as np
import torch
import groq as groq_lib
from albumentations.pytorch import ToTensorV2
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from typing import List, Optional

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main import HybridGATUNet

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent / "run_pancreas_m3"
_model_in_project = PROJECT_ROOT / "best_gat_unet.pth"
_model_in_root = Path(__file__).resolve().parent / "best_gat_unet.pth"
MODEL_PATH = _model_in_project if _model_in_project.exists() else _model_in_root
IMAGE_SIZE = 256

GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
GROQ_TEXT_MODEL = "llama-3.3-70b-versatile"

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="Pancreatic Tumor Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model loading ─────────────────────────────────────────────────────────────
_model = None
_device = None


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_model():
    global _model, _device
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Model not found at {MODEL_PATH}")
        _device = get_device()
        _model = HybridGATUNet().to(_device)
        _model.load_state_dict(
            torch.load(str(MODEL_PATH), map_location=_device, weights_only=True)
        )
        _model.eval()
        print(f"Model loaded on {_device}")
    return _model, _device


# Pre-load model at startup
@app.on_event("startup")
async def startup_event():
    try:
        get_model()
    except Exception as e:
        print(f"Warning: Could not load model at startup: {e}")


# ── Helpers ───────────────────────────────────────────────────────────────────

def preprocess(image_gray: np.ndarray) -> torch.Tensor:
    image_rgb = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2RGB)
    transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ToTensorV2(),
    ])
    return transform(image=image_rgb)["image"].unsqueeze(0).float()


def run_inference(model, tensor: torch.Tensor, device) -> np.ndarray:
    with torch.no_grad():
        logits = model(tensor.to(device))
    return torch.sigmoid(logits).squeeze().cpu().numpy()


def compute_metrics(gt_mask: np.ndarray, pred_binary: np.ndarray) -> dict:
    g = gt_mask.flatten()
    p = pred_binary.flatten()
    inter = (g * p).sum()
    dice = (2.0 * inter) / (g.sum() + p.sum() + 1e-8)
    iou = inter / (g.sum() + p.sum() - inter + 1e-8)
    tp = int(((g == 1) & (p == 1)).sum())
    tn = int(((g == 0) & (p == 0)).sum())
    fp = int(((g == 0) & (p == 1)).sum())
    fn = int(((g == 1) & (p == 0)).sum())
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    return {
        "dice": float(dice), "iou": float(iou),
        "accuracy": float(accuracy), "sensitivity": float(sensitivity),
        "specificity": float(specificity), "precision": float(precision),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "gt_pixels": int(g.sum()), "pred_pixels": int(p.sum()),
    }


def get_contours(mask: np.ndarray):
    m = (mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def draw_contours_on_ax(ax, contours, color, linewidth=2, label=None):
    for i, cnt in enumerate(contours):
        if len(cnt) < 3:
            continue
        pts = cnt.squeeze()
        if pts.ndim != 2:
            continue
        ax.add_patch(matplotlib.patches.Polygon(
            pts, closed=True, fill=False, edgecolor=color,
            linewidth=linewidth, label=label if i == 0 else None
        ))


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def build_report_figure(ct, gt_mask, pred_binary, heatmap, title, metrics):
    gt_contours = get_contours(gt_mask)
    pred_contours = get_contours(pred_binary)
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    axes[0, 0].imshow(ct, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("(a) Input CT Scan", fontsize=12, fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(ct, cmap="gray", vmin=0, vmax=1)
    overlay = np.zeros((*ct.shape, 4))
    overlay[gt_mask > 0] = [1.0, 0.0, 0.0, 0.45]
    axes[0, 1].imshow(overlay)
    draw_contours_on_ax(axes[0, 1], gt_contours, "lime", 2.5, "Tumor Boundary")
    axes[0, 1].set_title("(b) Ground Truth Tumor on CT", fontsize=12, fontweight="bold")
    axes[0, 1].axis("off")
    if gt_contours:
        axes[0, 1].legend(loc="upper right", fontsize=8, framealpha=0.8)

    axes[1, 0].imshow(ct, cmap="gray", vmin=0, vmax=1)
    im = axes[1, 0].imshow(heatmap, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    axes[1, 0].set_title("(c) Prediction Heatmap on CT", fontsize=12, fontweight="bold")
    axes[1, 0].axis("off")
    cbar = plt.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)
    cbar.set_label("Tumor Probability", fontsize=9)

    axes[1, 1].imshow(ct, cmap="gray", vmin=0, vmax=1)
    pred_ov = np.zeros((*ct.shape, 4))
    pred_ov[pred_binary > 0] = [0.0, 0.8, 1.0, 0.3]
    axes[1, 1].imshow(pred_ov)
    draw_contours_on_ax(axes[1, 1], gt_contours, "lime", 2.5, "Ground Truth")
    draw_contours_on_ax(axes[1, 1], pred_contours, "cyan", 2.5, "Prediction")
    axes[1, 1].set_title("(d) GT vs Prediction Comparison", fontsize=12, fontweight="bold")
    axes[1, 1].axis("off")
    if gt_contours or pred_contours:
        axes[1, 1].legend(loc="upper right", fontsize=9, framealpha=0.8)
    if metrics:
        axes[1, 1].text(
            0.02, 0.02,
            f"Dice: {metrics['dice']:.2%}\nIoU:  {metrics['iou']:.2%}\n"
            f"GT pixels: {metrics['gt_pixels']}\nPred pixels: {metrics['pred_pixels']}",
            transform=axes[1, 1].transAxes, fontsize=9, color="white",
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="black", alpha=0.75),
        )
    plt.tight_layout()
    return fig


def build_inference_only_figure(ct, heatmap, pred_binary):
    pred_contours = get_contours(pred_binary)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Tumor Detection & Localization Result", fontsize=14, fontweight="bold")

    axes[0].imshow(ct, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Input CT Scan", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(ct, cmap="gray", vmin=0, vmax=1)
    im = axes[1].imshow(heatmap, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    axes[1].set_title("Prediction Heatmap", fontsize=12, fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04).set_label("Probability", fontsize=9)

    axes[2].imshow(ct, cmap="gray", vmin=0, vmax=1)
    pred_ov = np.zeros((*ct.shape, 4))
    pred_ov[pred_binary > 0] = [0.0, 1.0, 0.5, 0.4]
    axes[2].imshow(pred_ov)
    draw_contours_on_ax(axes[2], pred_contours, "lime", 2.5)
    axes[2].set_title("Tumor Localization", fontsize=12, fontweight="bold")
    axes[2].axis("off")
    tumor_pct = pred_binary.sum() / pred_binary.size * 100
    axes[2].text(
        0.02, 0.02,
        f"Tumor pixels: {int(pred_binary.sum())}\n"
        f"Coverage: {tumor_pct:.2f}%\n"
        f"Max confidence: {heatmap.max():.2%}",
        transform=axes[2].transAxes, fontsize=9, color="white",
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="black", alpha=0.75),
    )
    plt.tight_layout()
    return fig


def get_groq_client():
    api_key = os.environ.get("GROQ_API_KEY", "")
    if api_key:
        return groq_lib.Groq(api_key=api_key)
    return None


def pil_to_base64(pil_image: Image.Image) -> str:
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def build_diagnosis_prompt(tumor_detected, tumor_pixels, coverage_pct,
                            max_confidence, threshold, metrics=None, bbox=None):
    parts = [
        "You are an expert radiologist AI assistant specializing in pancreatic imaging. ",
        "A CT scan slice of the abdomen has been analyzed by a Hybrid GAT U-Net deep-learning "
        "model trained on the Medical Segmentation Decathlon Task07 Pancreas dataset.\n\n",
        "## Model Analysis Results\n",
        f"- **Tumor Detected**: {'Yes' if tumor_detected else 'No'}\n",
        f"- **Tumor Pixels**: {tumor_pixels:,}\n",
        f"- **Tumor Coverage**: {coverage_pct:.2f}% of the slice\n",
        f"- **Maximum Confidence**: {max_confidence:.1%}\n",
        f"- **Detection Threshold**: {threshold}\n",
    ]
    if bbox:
        parts.append(
            f"- **Bounding Box**: X [{bbox['col_min']}-{bbox['col_max']}], "
            f"Y [{bbox['row_min']}-{bbox['row_max']}], "
            f"Size {bbox['width']}x{bbox['height']} px\n"
        )
    if metrics:
        parts.append("\n## Segmentation Accuracy (vs Ground Truth)\n")
        parts.append(f"- **Dice Score**: {metrics['dice']:.2%}\n")
        parts.append(f"- **IoU (Jaccard)**: {metrics['iou']:.2%}\n")
        parts.append(f"- **Sensitivity (Recall)**: {metrics['sensitivity']:.2%}\n")
        parts.append(f"- **Precision**: {metrics['precision']:.2%}\n")
        parts.append(f"- **Specificity**: {metrics['specificity']:.2%}\n")
        parts.append(f"- **Accuracy**: {metrics['accuracy']:.2%}\n")
        parts.append(f"- **True Positives**: {metrics['tp']}\n")
        parts.append(f"- **False Positives**: {metrics['fp']}\n")
        parts.append(f"- **False Negatives**: {metrics['fn']}\n")
    parts.append(
        "\n## Instructions\n"
        "Based on the CT scan image and the model's analysis above, provide:\n"
        "1. **Clinical Assessment**: Interpret the findings.\n"
        "2. **Possible Diagnoses**: List the most probable diagnoses with brief reasoning.\n"
        "3. **Severity Estimation**: Low / Moderate / High concern, and why.\n"
        "4. **Recommended Next Steps**: Additional imaging, labs, or procedures.\n"
        "5. **Model Confidence Commentary**: Comment on model confidence and caveats.\n\n"
        "**Important**: Clearly state this is an AI-assisted preliminary analysis "
        "and NOT a substitute for professional medical diagnosis.\n"
        "Format your response with clear headings and bullet points."
    )
    return "".join(parts)


# ── API Endpoints ─────────────────────────────────────────────────────────────

@app.get("/")
async def serve_frontend():
    frontend_path = Path(__file__).resolve().parent / "frontend" / "index.html"
    if frontend_path.exists():
        return FileResponse(str(frontend_path))
    return JSONResponse({"message": "Pancreatic Tumor Detection API is running."})


@app.get("/health")
async def health():
    model_exists = MODEL_PATH.exists()
    groq_configured = bool(os.environ.get("GROQ_API_KEY", ""))
    device = str(get_device())
    return {
        "status": "ok",
        "model_loaded": model_exists,
        "model_path": str(MODEL_PATH),
        "device": device,
        "groq_configured": groq_configured,
    }


@app.post("/api/analyze")
async def analyze_single(
    ct_file: UploadFile = File(...),
    mask_file: Optional[UploadFile] = File(None),
    threshold: float = Form(0.5),
):
    """Run inference on a single CT scan slice."""
    try:
        model, device = get_model()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    # Read CT image
    ct_bytes = await ct_file.read()
    ct_arr = np.frombuffer(ct_bytes, np.uint8)
    ct_raw = cv2.imdecode(ct_arr, cv2.IMREAD_GRAYSCALE)
    if ct_raw is None:
        raise HTTPException(status_code=400, detail="Could not decode CT image.")

    # Run inference
    input_tensor = preprocess(ct_raw)
    heatmap = run_inference(model, input_tensor, device)
    pred_binary = (heatmap > threshold).astype(np.float32)
    ct_resized = cv2.resize(ct_raw, (IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32) / 255.0

    tumor_detected = bool(pred_binary.sum() > 0)
    tumor_pct = float(pred_binary.sum() / pred_binary.size * 100)
    max_conf = float(heatmap.max())

    # Optional ground truth mask
    gt_mask = None
    metrics = None
    if mask_file is not None:
        mask_bytes = await mask_file.read()
        mask_arr = np.frombuffer(mask_bytes, np.uint8)
        mask_raw = cv2.imdecode(mask_arr, cv2.IMREAD_GRAYSCALE)
        if mask_raw is not None:
            gt_mask = cv2.resize(mask_raw, (IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32) / 255.0
            gt_mask = (gt_mask > 0.5).astype(np.float32)
            metrics = compute_metrics(gt_mask, pred_binary)

    # Build figure
    if gt_mask is not None and metrics is not None:
        fig = build_report_figure(
            ct_resized, gt_mask, pred_binary, heatmap,
            f"Analysis: {ct_file.filename}", metrics
        )
    else:
        fig = build_inference_only_figure(ct_resized, heatmap, pred_binary)

    report_b64 = fig_to_base64(fig)
    plt.close(fig)

    # Bounding box
    bbox = None
    if tumor_detected:
        coords = np.where(pred_binary > 0)
        bbox = {
            "row_min": int(coords[0].min()), "row_max": int(coords[0].max()),
            "col_min": int(coords[1].min()), "col_max": int(coords[1].max()),
            "width": int(coords[1].max() - coords[1].min() + 1),
            "height": int(coords[0].max() - coords[0].min() + 1),
        }

    return JSONResponse({
        "tumor_detected": tumor_detected,
        "tumor_pixels": int(pred_binary.sum()),
        "coverage_pct": round(tumor_pct, 4),
        "max_confidence": round(max_conf, 4),
        "threshold": threshold,
        "metrics": metrics,
        "bbox": bbox,
        "report_image": report_b64,
        "filename": ct_file.filename,
    })


@app.post("/api/batch")
async def analyze_batch(
    ct_files: List[UploadFile] = File(...),
    mask_files: Optional[List[UploadFile]] = File(None),
    threshold: float = Form(0.5),
):
    """Run inference on multiple CT scan slices."""
    try:
        model, device = get_model()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    mask_lookup = {}
    if mask_files:
        for mf in mask_files:
            mask_lookup[mf.filename] = mf

    results = []
    for ct_f in ct_files:
        ct_bytes = await ct_f.read()
        ct_arr = np.frombuffer(ct_bytes, np.uint8)
        ct_raw = cv2.imdecode(ct_arr, cv2.IMREAD_GRAYSCALE)
        if ct_raw is None:
            continue

        input_tensor = preprocess(ct_raw)
        heatmap = run_inference(model, input_tensor, device)
        pred_binary = (heatmap > threshold).astype(np.float32)
        ct_resized = cv2.resize(ct_raw, (IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32) / 255.0

        tumor_detected = bool(pred_binary.sum() > 0)
        max_conf = float(heatmap.max())
        metrics = None

        if ct_f.filename in mask_lookup:
            mf = mask_lookup[ct_f.filename]
            await mf.seek(0)
            mb = await mf.read()
            mr = cv2.imdecode(np.frombuffer(mb, np.uint8), cv2.IMREAD_GRAYSCALE)
            if mr is not None:
                gt = cv2.resize(mr, (IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32) / 255.0
                gt = (gt > 0.5).astype(np.float32)
                metrics = compute_metrics(gt, pred_binary)

        results.append({
            "name": ct_f.filename,
            "detected": tumor_detected,
            "pixels": int(pred_binary.sum()),
            "confidence": round(max_conf, 4),
            "dice": round(metrics["dice"], 4) if metrics else None,
            "iou": round(metrics["iou"], 4) if metrics else None,
            "sensitivity": round(metrics["sensitivity"], 4) if metrics else None,
        })

    detected_count = sum(1 for r in results if r["detected"])
    dices = [r["dice"] for r in results if r["dice"] is not None]
    mean_dice = float(np.mean(dices)) if dices else None

    return JSONResponse({
        "total": len(results),
        "detected_count": detected_count,
        "mean_dice": round(mean_dice, 4) if mean_dice is not None else None,
        "results": results,
    })


@app.post("/api/diagnose")
async def ai_diagnose(
    ct_file: UploadFile = File(...),
    tumor_detected: bool = Form(...),
    tumor_pixels: int = Form(...),
    coverage_pct: float = Form(...),
    max_confidence: float = Form(...),
    threshold: float = Form(0.5),
    metrics_json: Optional[str] = Form(None),
    bbox_json: Optional[str] = Form(None),
):
    """Get AI diagnosis from Groq for a single scan."""
    groq_client = get_groq_client()
    if not groq_client:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY not configured. Set it in your environment."
        )

    import json
    metrics = json.loads(metrics_json) if metrics_json else None
    bbox = json.loads(bbox_json) if bbox_json else None

    ct_bytes = await ct_file.read()
    ct_arr = np.frombuffer(ct_bytes, np.uint8)
    ct_raw = cv2.imdecode(ct_arr, cv2.IMREAD_GRAYSCALE)
    if ct_raw is None:
        raise HTTPException(status_code=400, detail="Could not decode CT image.")

    ct_resized = cv2.resize(ct_raw, (IMAGE_SIZE, IMAGE_SIZE))
    ct_rgb = cv2.cvtColor(ct_resized, cv2.COLOR_GRAY2RGB)
    ct_pil = Image.fromarray(ct_rgb)
    img_b64 = pil_to_base64(ct_pil)

    prompt = build_diagnosis_prompt(
        tumor_detected=tumor_detected,
        tumor_pixels=tumor_pixels,
        coverage_pct=coverage_pct,
        max_confidence=max_confidence,
        threshold=threshold,
        metrics=metrics,
        bbox=bbox,
    )

    try:
        response = groq_client.chat.completions.create(
            model=GROQ_VISION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/png;base64,{img_b64}"
                    }},
                ],
            }],
            temperature=0.3,
            max_tokens=2048,
        )
        diagnosis = response.choices[0].message.content
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Groq API error: {exc}")

    return JSONResponse({"diagnosis": diagnosis})


@app.post("/api/batch-diagnose")
async def batch_ai_diagnose(
    total: int = Form(...),
    detected_count: int = Form(...),
    mean_dice: Optional[float] = Form(None),
    results_json: str = Form(...),
):
    """Get AI batch summary from Groq."""
    groq_client = get_groq_client()
    if not groq_client:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY not configured."
        )

    import json
    results = json.loads(results_json)

    summary_lines = [
        "You are an expert radiologist AI assistant. A batch of CT scan slices "
        "was analyzed by a Hybrid GAT U-Net model trained on the MSD Task07 "
        "Pancreas dataset. Here is the summary:\n\n",
        f"- **Total Scans**: {total}\n",
        f"- **Tumors Detected**: {detected_count}/{total}\n",
    ]
    if mean_dice is not None:
        summary_lines.append(f"- **Mean Dice Score**: {mean_dice:.2%}\n")
    summary_lines.append("\n## Per-Scan Results\n")
    for r in results:
        line = (
            f"- **{r['name']}**: "
            f"{'TUMOR' if r['detected'] else 'CLEAR'}, "
            f"{r['pixels']:,} tumor pixels, "
            f"confidence {r['confidence']:.1%}"
        )
        if r.get("dice") is not None:
            line += f", Dice {r['dice']:.2%}, IoU {r['iou']:.2%}"
        summary_lines.append(line + "\n")
    summary_lines.append(
        "\n## Instructions\n"
        "Based on this batch analysis:\n"
        "1. Provide an overall clinical assessment of the batch.\n"
        "2. Flag which scans are most concerning and why.\n"
        "3. Suggest priority ordering for radiologist review.\n"
        "4. Note any patterns across slices.\n"
        "5. Recommend next steps for the patient.\n\n"
        "**Important**: State this is AI-assisted analysis, not a "
        "substitute for professional medical diagnosis.\n"
        "Format with clear headings and bullet points."
    )

    try:
        response = groq_client.chat.completions.create(
            model=GROQ_TEXT_MODEL,
            messages=[{"role": "user", "content": "".join(summary_lines)}],
            temperature=0.3,
            max_tokens=2048,
        )
        diagnosis = response.choices[0].message.content
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Groq API error: {exc}")

    return JSONResponse({"diagnosis": diagnosis})


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main_api:app", host="0.0.0.0", port=port, reload=False)
