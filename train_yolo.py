"""
Train YOLOv8s on the downloaded Roboflow license plate dataset.
After training, copies best.pt → yolo_plates.pt in the project root.

Usage:
    py -3.11 train_yolo.py
"""

import os, shutil
from pathlib import Path

BASE_DIR    = r"C:\Users\AZ\Desktop\uae_plates"
DATASET_DIR = os.path.join(BASE_DIR, "plate_dataset")
DATA_YAML   = os.path.join(DATASET_DIR, "data.yaml")
OUTPUT_PT   = os.path.join(BASE_DIR, "yolo_plates.pt")

if __name__ == '__main__':
    # ── Verify dataset exists ──────────────────────────────────────────
    if not os.path.exists(DATA_YAML):
        print(f"[✗] data.yaml not found at: {DATA_YAML}")
        exit(1)

    print(f"[✓] Dataset found: {DATA_YAML}")

    # ── Train ──────────────────────────────────────────────────────────
    from ultralytics import YOLO

    print("\n[*] Loading YOLOv8s base model...")
    model = YOLO("yolov8s.pt")

    print("[*] Starting training (this takes ~20-40 minutes on GPU)...\n")
    results = model.train(
        data     = DATA_YAML,
        epochs   = 60,
        imgsz    = 640,
        batch    = 16,
        device   = 0,
        workers  = 0,        # fixes Windows multiprocessing error
        project  = os.path.join(BASE_DIR, "yolo_runs"),
        name     = "plate_det",
        exist_ok = True,
        verbose  = True,
    )

    # ── Copy best weights ──────────────────────────────────────────────
    best_pt = Path(BASE_DIR) / "yolo_runs" / "plate_det" / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy(str(best_pt), OUTPUT_PT)
        print(f"\n[✓] Done! Model saved to: {OUTPUT_PT}")
        print("[*] Restart the Streamlit app — YOLO will auto-load the fine-tuned model.")
    else:
        print(f"\n[✗] best.pt not found at: {best_pt}")
