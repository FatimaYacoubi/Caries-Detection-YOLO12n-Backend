# backend/main.py
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
import numpy as np
import cv2
import base64
from pathlib import Path
import random
import os

app = FastAPI()

origins = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- Paths ----------------
BASE_DIR = Path(__file__).resolve().parent
TEST_IMAGES_DIR = BASE_DIR / "images_with_non_empty_labels"
GROUND_TRUTH_DIR = BASE_DIR / "test_ground_truth"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Serve test images for mosaic
if TEST_IMAGES_DIR.exists():
    app.mount("/test-images", StaticFiles(directory=str(TEST_IMAGES_DIR)), name="test-images")

# ---------------- Model ----------------
model = YOLO(str(BASE_DIR / "bestyolo12n.pt"))

# ---------------- Utils ----------------
def b64_png(img_bgr) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG")
    return base64.b64encode(buf.tobytes()).decode("utf-8")

def b64_bytes(data: bytes) -> str:
    return base64.b64encode(data).decode("utf-8")

def mime_from_suffix(sfx: str) -> str:
    sfx = sfx.lower()
    if sfx == ".png":
        return "image/png"
    if sfx in [".jpg", ".jpeg"]:
        return "image/jpeg"
    if sfx == ".webp":
        return "image/webp"
    return "application/octet-stream"

def find_gt_for_filename(name: str):
    safe_name = Path(name).name
    stem = Path(safe_name).stem

    candidates = [
        GROUND_TRUTH_DIR / safe_name,
        GROUND_TRUTH_DIR / f"{stem}.png",
        GROUND_TRUTH_DIR / f"{stem}.jpg",
        GROUND_TRUTH_DIR / f"{stem}.jpeg",
        GROUND_TRUTH_DIR / f"{stem}.webp",
    ]

    gt_path = next((p for p in candidates if p.exists() and p.is_file()), None)
    if not gt_path:
        return None, None

    gt_b64 = b64_bytes(gt_path.read_bytes())
    gt_mime = mime_from_suffix(gt_path.suffix)
    return gt_b64, gt_mime

def run_inference_on_bgr(img_bgr, conf: float):
    results = model(img_bgr, conf=conf)
    r0 = results[0]

    annotated_bgr = r0.plot()
    pred_b64 = b64_png(annotated_bgr)

    dets = []
    if r0.boxes is not None and len(r0.boxes) > 0:
        boxes = r0.boxes.xyxy.cpu().numpy().tolist()
        confs = r0.boxes.conf.cpu().numpy().tolist()
        clss = r0.boxes.cls.cpu().numpy().tolist()
        names = r0.names
        for b, c, k in zip(boxes, confs, clss):
            k_int = int(k)
            dets.append({
                "class_id": k_int,
                "class_name": names.get(k_int, str(k_int)),
                "confidence": float(c),
                "xyxy": [float(x) for x in b],
            })

    return pred_b64, dets

def list_test_images():
    if not TEST_IMAGES_DIR.exists():
        return []
    return [
        p.name for p in TEST_IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]

# ---------------- Routes ----------------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/samples")
def samples(k: int = 16):
    """
    Returns k random filenames from test/images for the mosaic.
    Default: 15 random images each call.
    """
    files = list_test_images()
    if not files:
        return {"samples": [], "error": f"Missing or empty folder: {TEST_IMAGES_DIR}"}

    k = max(1, min(int(k), 50))
    if len(files) <= k:
        random.shuffle(files)
        return {"samples": files}

    return {"samples": random.sample(files, k)}

@app.get("/predict_sample")
def predict_sample(name: str = Query(...), conf: float = 0.25):
    """
    Predict using an existing file from test/images (selected from mosaic).
    """
    safe_name = Path(name).name
    img_path = TEST_IMAGES_DIR / safe_name
    if not img_path.exists() or not img_path.is_file():
        return {"error": "Sample not found"}

    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return {"error": "Could not read image"}

    pred_b64, dets = run_inference_on_bgr(img_bgr, conf=conf)
    gt_b64, gt_mime = find_gt_for_filename(safe_name)

    return {
        "pred_png_b64": pred_b64,
        "gt_b64": gt_b64,
        "gt_mime": gt_mime,
        "detections": dets,
        "filename": safe_name
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = 0.25):
    """
    Predict using an uploaded image (upload button).
    """
    data = await file.read()
    np_img = np.frombuffer(data, dtype=np.uint8)
    img_bgr = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return {"error": "Could not decode image"}

    pred_b64, dets = run_inference_on_bgr(img_bgr, conf=conf)

    safe_name = Path(file.filename).name
    gt_b64, gt_mime = find_gt_for_filename(safe_name)

    return {
        "pred_png_b64": pred_b64,
        "gt_b64": gt_b64,
        "gt_mime": gt_mime,
        "detections": dets,
        "filename": safe_name
    }
