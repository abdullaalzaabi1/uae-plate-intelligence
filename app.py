import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import sqlite3, os, re, cv2
import numpy as np
from datetime import datetime
import pandas as pd

BASE_DIR   = r"C:\Users\AZ\Desktop\uae_plates"
MODEL_PATH = os.path.join(BASE_DIR, "model.pt")
DB_PATH    = os.path.join(BASE_DIR, "plates.db")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

AD_CODES  = [str(i) for i in range(1, 51)]
DXB_CODES = [chr(i) for i in range(ord('A'), ord('Z') + 1)]

st.set_page_config(page_title="UAE Plate Intelligence", page_icon="🇦🇪",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Outfit:wght@300;400;500;600&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
html,body,[class*="css"],.stApp{font-family:'Outfit',sans-serif!important;background:#070709!important;color:#d4d2cc!important}
#MainMenu,footer,header{visibility:hidden}
.block-container{padding:0 2.5rem 3rem!important;max-width:1440px!important}
[data-testid="stSidebar"]{background:#0c0c10!important;border-right:1px solid rgba(255,255,255,0.05)!important;padding-top:0!important}
[data-testid="stSidebar"]>div{padding:0!important}
.sl{padding:2rem 1.5rem 1.5rem;border-bottom:1px solid rgba(255,255,255,0.05);margin-bottom:1.5rem}
.sl-t{font-family:'Bebas Neue',sans-serif;font-size:1.6rem;letter-spacing:.08em;color:#fff;line-height:1}
.sl-s{font-size:.65rem;letter-spacing:.2em;text-transform:uppercase;color:#3a3a4a;margin-top:4px}
.sp{display:flex;align-items:center;gap:8px;padding:.6rem 1rem;margin:0 1rem .5rem;background:rgba(255,255,255,.02);border:1px solid rgba(255,255,255,.05);border-radius:8px;font-size:.78rem;color:#888}
.sd{width:6px;height:6px;border-radius:50%;flex-shrink:0}
.don{background:#22c55e;box-shadow:0 0 8px #22c55e80}.dof{background:#ef4444;box-shadow:0 0 8px #ef444480}
.sp b{color:#ccc;font-weight:500}.sp small{color:#444;font-size:.68rem;display:block;margin-top:1px}
.sc{padding:1rem 1.5rem;border-top:1px solid rgba(255,255,255,.04);margin-top:1rem}
.cr{display:flex;justify-content:space-between;align-items:center;padding:.3rem 0;font-size:.75rem;color:#444;border-bottom:1px solid rgba(255,255,255,.03)}
.cr:last-child{border-bottom:none}
.cv{font-family:'Bebas Neue',sans-serif;font-size:1rem;letter-spacing:.05em}
[data-testid="stRadio"]>div{gap:0!important;padding:0 .75rem}
[data-testid="stRadio"] label{padding:.55rem .75rem!important;border-radius:6px!important;font-size:.82rem!important;color:#555!important;cursor:pointer!important;width:100%!important}
[data-testid="stRadio"] label:hover{background:rgba(255,255,255,.04)!important;color:#aaa!important}
[data-testid="stRadio"] [aria-checked="true"]{background:rgba(255,255,255,.06)!important;color:#fff!important}
[data-testid="stRadio"] [data-baseweb="radio"]>div:first-child{display:none!important}
.hero{position:relative;padding:3.5rem 3rem;margin-bottom:2.5rem;overflow:hidden;border-bottom:1px solid rgba(255,255,255,.05)}
.hbg{position:absolute;inset:0;background:radial-gradient(ellipse 60% 80% at 80% 50%,rgba(220,38,38,.06) 0%,transparent 60%),radial-gradient(ellipse 40% 60% at 20% 50%,rgba(37,99,235,.05) 0%,transparent 60%);pointer-events:none}
.hey{font-size:.68rem;letter-spacing:.25em;text-transform:uppercase;color:#dc2626;margin-bottom:.75rem;font-weight:500}
.ht{font-family:'Bebas Neue',sans-serif;font-size:clamp(2.5rem,5vw,4rem);letter-spacing:.06em;color:#fff;line-height:.95;margin-bottom:1rem}
.ht span{color:#dc2626}
.hd{font-size:.9rem;color:#555;font-weight:300;letter-spacing:.02em;max-width:480px}
.hb{display:inline-flex;align-items:center;gap:6px;padding:4px 12px;background:rgba(34,197,94,.08);border:1px solid rgba(34,197,94,.2);border-radius:20px;font-size:.68rem;color:#22c55e;letter-spacing:.08em;text-transform:uppercase;margin-bottom:1.5rem}
.st{font-family:'Bebas Neue',sans-serif;font-size:1rem;letter-spacing:.15em;color:#333;text-transform:uppercase;margin-bottom:.75rem;display:flex;align-items:center;gap:.75rem}
.st::after{content:'';flex:1;height:1px;background:rgba(255,255,255,.04)}
.rc{border-radius:16px;padding:2rem 2rem 1.5rem;margin-bottom:1rem;position:relative;overflow:hidden}
.rc::before{content:'';position:absolute;inset:0;opacity:.4;pointer-events:none}
.rc.ad{background:linear-gradient(145deg,#0a1a0e,#0d2414);border:1px solid rgba(34,197,94,.2)}
.rc.ad::before{background:radial-gradient(ellipse at top right,rgba(34,197,94,.12),transparent 60%)}
.rc.dxb{background:linear-gradient(145deg,#1a0a0a,#240d0d);border:1px solid rgba(220,38,38,.2)}
.rc.dxb::before{background:radial-gradient(ellipse at top right,rgba(220,38,38,.12),transparent 60%)}
.rt{font-size:.62rem;letter-spacing:.2em;text-transform:uppercase;font-weight:600;margin-bottom:.75rem;display:inline-block;padding:3px 10px;border-radius:4px}
.rt.ad{color:#22c55e;background:rgba(34,197,94,.1)}.rt.dxb{color:#ef4444;background:rgba(239,68,68,.1)}
.re{font-family:'Bebas Neue',sans-serif;font-size:1.4rem;letter-spacing:.15em;margin-bottom:.25rem}
.re.ad{color:#22c55e}.re.dxb{color:#ef4444}
.rco{font-family:'Bebas Neue',sans-serif;font-size:5rem;letter-spacing:.05em;color:#fff;line-height:.9;margin:.25rem 0 .75rem}
.rn{font-size:.72rem;color:#333;letter-spacing:.05em}
.rb{height:2px;background:rgba(255,255,255,.05);border-radius:1px;margin-top:1.25rem;overflow:hidden}
.rf{height:100%;border-radius:1px}
.cfr{display:flex;align-items:center;gap:.75rem;margin-bottom:.6rem}
.cfl{font-size:.72rem;color:#444;min-width:90px;letter-spacing:.04em}
.cft{flex:1;height:4px;background:rgba(255,255,255,.04);border-radius:2px;overflow:hidden}
.cff{height:100%;border-radius:2px}
.cfp{font-size:.7rem;color:#333;min-width:38px;text-align:right}
.ht2{background:#0c0c10;border:1px solid rgba(255,255,255,.05);border-radius:14px;overflow:hidden}
.hr{display:grid;grid-template-columns:2.5fr 1fr .8fr .8fr 1.4fr;gap:1rem;padding:.7rem 1.25rem;border-bottom:1px solid rgba(255,255,255,.03);align-items:center;font-size:.8rem}
.hr:last-child{border-bottom:none}
.hr.hdr{font-size:.62rem;letter-spacing:.12em;text-transform:uppercase;color:#2a2a3a;padding-bottom:.6rem;border-bottom:1px solid rgba(255,255,255,.05)}
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:.62rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase}
.bad{background:rgba(34,197,94,.08);color:#22c55e;border:1px solid rgba(34,197,94,.15)}
.bdxb{background:rgba(220,38,38,.08);color:#ef4444;border:1px solid rgba(220,38,38,.15)}
.buk{background:rgba(255,255,255,.04);color:#444;border:1px solid rgba(255,255,255,.06)}
.mg{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:2rem}
.mc{background:#0c0c10;border:1px solid rgba(255,255,255,.05);border-radius:12px;padding:1.25rem 1.5rem;position:relative;overflow:hidden}
.mc::after{content:'';position:absolute;bottom:0;left:0;right:0;height:1px}
.mc.blue::after{background:linear-gradient(90deg,transparent,#2563eb,transparent)}
.mc.green::after{background:linear-gradient(90deg,transparent,#22c55e,transparent)}
.mc.red::after{background:linear-gradient(90deg,transparent,#dc2626,transparent)}
.mc.amber::after{background:linear-gradient(90deg,transparent,#f59e0b,transparent)}
.ml{font-size:.62rem;letter-spacing:.15em;text-transform:uppercase;color:#333;margin-bottom:.5rem}
.mv{font-family:'Bebas Neue',sans-serif;font-size:2.5rem;letter-spacing:.05em;color:#fff;line-height:1}
.ms{font-size:.68rem;color:#2a2a3a;margin-top:.3rem}
.qs{background:#0c0c10;border:1px solid rgba(255,255,255,.05);border-radius:12px;padding:1.5rem}
.qn{font-family:'Bebas Neue',sans-serif;font-size:2.5rem;color:rgba(255,255,255,.08);margin-bottom:.75rem;line-height:1}
.qt{font-size:.85rem;color:#aaa;font-weight:500;margin-bottom:.4rem}
.qd{font-size:.75rem;color:#333;line-height:1.6}
.stButton>button{background:#dc2626!important;color:#fff!important;border:none!important;border-radius:8px!important;font-family:'Outfit',sans-serif!important;font-weight:600!important;font-size:.85rem!important;padding:.7rem 1.5rem!important;width:100%!important}
hr{border-color:rgba(255,255,255,.04)!important;margin:1.5rem 0!important}
.svc{display:flex;align-items:center;gap:8px;padding:.65rem 1rem;background:rgba(34,197,94,.06);border:1px solid rgba(34,197,94,.12);border-radius:8px;font-size:.75rem;color:#22c55e;margin-top:1rem}
.yolo-box{background:#0c0c10;border:1px solid rgba(255,165,0,.15);border-radius:12px;padding:1rem 1.25rem;margin-bottom:1rem;font-size:.75rem}
.yolo-box .yolo-label{font-size:.62rem;letter-spacing:.15em;text-transform:uppercase;color:#f59e0b;margin-bottom:.4rem}
.yolo-box .yolo-val{font-family:'Bebas Neue',sans-serif;font-size:1.1rem;letter-spacing:.05em;color:#fff}
::-webkit-scrollbar{width:4px}::-webkit-scrollbar-track{background:transparent}::-webkit-scrollbar-thumb{background:#1a1a2a;border-radius:2px}
</style>
""", unsafe_allow_html=True)


# ── DATABASE ───────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS plates(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_path TEXT, image_name TEXT, emirate TEXT,
        plate_code TEXT, confidence REAL, source TEXT DEFAULT 'upload', created_at TEXT)""")
    conn.commit()
    return conn

def save_to_db(name, emirate, code, conf, source='upload'):
    conn = get_db()
    conn.execute(
        "INSERT INTO plates(image_path,image_name,emirate,plate_code,confidence,source,created_at) VALUES(?,?,?,?,?,?,?)",
        (os.path.join(UPLOAD_DIR, name), name, emirate, code, round(conf, 4), source,
         datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()

def get_history(limit=100, ef=None):
    conn = get_db()
    if ef and ef != 'all':
        rows = conn.execute(
            "SELECT * FROM plates WHERE emirate=? ORDER BY created_at DESC LIMIT ?",
            (ef, limit)).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM plates ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_stats():
    conn = get_db()
    t  = conn.execute("SELECT COUNT(*) FROM plates").fetchone()[0]
    a  = conn.execute("SELECT COUNT(*) FROM plates WHERE emirate='abu_dhabi'").fetchone()[0]
    d  = conn.execute("SELECT COUNT(*) FROM plates WHERE emirate='dubai'").fetchone()[0]
    td = conn.execute("SELECT COUNT(*) FROM plates WHERE created_at LIKE ?",
                      (datetime.now().strftime("%Y-%m-%d") + "%",)).fetchone()[0]
    conn.close()
    return t, a, d, td


# ── MODEL ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, 0
    ckpt = torch.load(MODEL_PATH, map_location='cpu')
    m = models.efficientnet_b0(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, 2))
    m.load_state_dict(ckpt['model_state_dict'])
    m.eval()
    return m, round(ckpt.get('val_acc', 0), 1)

@st.cache_resource
def load_ocr():
    try:
        import ssl, easyocr
        ssl._create_default_https_context = ssl._create_unverified_context
        return easyocr.Reader(['en'], gpu=False)
    except:
        return None

@st.cache_resource
def load_yolo():
    """
    Load YOLOv8 detector. Priority:
      1. Fine-tuned plate model at BASE_DIR/yolo_plates.pt
      2. Generic yolov8s.pt (downloaded automatically on first run)
    Returns (model, model_name) or (None, 'unavailable').
    """
    try:
        from ultralytics import YOLO
        custom = os.path.join(BASE_DIR, "yolo_plates.pt")
        if os.path.exists(custom):
            return YOLO(custom), "fine-tuned"
        return YOLO("yolov8s.pt"), "yolov8s"
    except Exception:
        return None, "unavailable"


# ── YOLO PLATE CROP ────────────────────────────────────────────────────
def detect_plate_crops(image_path: str, conf_thresh: float = 0.25):
    """
    Run YOLO on image_path and return a list of cropped PIL Images.

    For a fine-tuned plate model   → looks for class 0 (plate).
    For the generic yolov8s model  → looks for class 2 (car) as a proxy;
                                     the crop is still the vehicle region
                                     which contains the plate, much better
                                     than passing the whole scene.

    Always falls back to the full image if nothing is detected above
    conf_thresh so the pipeline never silently breaks.

    Returns:
        crops   : list[PIL.Image]   — one crop per detection (or full image)
        boxes   : list[tuple]       — (x1,y1,x2,y2) for each crop
        used_yolo: bool             — False when fallback was used
    """
    yolo, yolo_name = load_yolo()

    if yolo is None:
        img = Image.open(image_path).convert("RGB")
        return [img], [], False

    try:
        results  = yolo(image_path, verbose=False)[0]
        img_bgr  = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError("cv2 could not read image")

        ih, iw = img_bgr.shape[:2]
        crops   = []
        boxes   = []

        for box in results.boxes:
            score = float(box.conf[0])
            cls   = int(box.cls[0])

            # Fine-tuned model → class 0 = plate
            # Generic model    → class 2 = car, class 7 = truck
            if yolo_name == "fine-tuned":
                if cls != 0 or score < conf_thresh:
                    continue
            else:
                if cls not in (2, 7) or score < conf_thresh:
                    continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            pad = 8
            x1  = max(0, x1 - pad)
            y1  = max(0, y1 - pad)
            x2  = min(iw, x2 + pad)
            y2  = min(ih, y2 + pad)

            crop_bgr = img_bgr[y1:y2, x1:x2]
            if crop_bgr.size == 0:
                continue

            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            crops.append(Image.fromarray(crop_rgb))
            boxes.append((x1, y1, x2, y2))

        if crops:
            return crops, boxes, True

    except Exception:
        pass

    # Fallback → full image
    img = Image.open(image_path).convert("RGB")
    return [img], [], False


# ── OCR ────────────────────────────────────────────────────────────────
def enhance_for_ocr(img_bgr):
    """CLAHE contrast enhancement — helps read digits from UAE plate banners."""
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe   = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

def run_ocr(img_bgr, enhance=False):
    ocr = load_ocr()
    if ocr is None:
        return ""
    if enhance:
        img_bgr = enhance_for_ocr(img_bgr)
    h, w = img_bgr.shape[:2]
    # Scale so the width is ~1000px — big enough for small text, won't OOM
    scale = min(8, max(1, 1000 // max(w, 1)))
    if scale > 1:
        img_bgr = cv2.resize(img_bgr, (w * scale, h * scale),
                              interpolation=cv2.INTER_CUBIC)
    try:
        results = ocr.readtext(img_bgr, detail=0)
        return re.sub(r'[^A-Z0-9 ]', '', " ".join(results).upper()).strip()
    except Exception:
        return ""


def extract_code(image_path, emirate):
    """Returns (series_code, plate_number). Each is '?' if not found."""
    fname  = os.path.basename(image_path).upper()
    series = ""

    if emirate == 'dubai':
        m = re.search(r'_([A-Z]{1,2})_DXB', fname)
        if m and m.group(1) in DXB_CODES: series = m.group(1)
        if not series:
            m = re.search(r'_([A-Z])_\d', fname)
            if m and m.group(1) in DXB_CODES: series = m.group(1)
    elif emirate == 'abu_dhabi':
        m = re.search(r'_0*(\d{1,2})[_\.]', fname)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 50: series = str(n)

    img = cv2.imread(image_path)
    if img is None:
        return series or "?", "?"
    h, w = img.shape[:2]

    IGNORE = {'UAE', 'AE', 'DXB', 'DUBAI', 'DUBAY', 'THE', 'FOR',
              'CAR', 'NO', 'AN', 'IN', 'OF', 'TO', 'AD', 'UAEAD', 'ABU'}

    raw_text  = run_ocr(img)
    # Strip Arabic/garbage chars EasyOCR emits for non-Latin text
    full_text = re.sub(r'[^A-Z0-9 ]', ' ', raw_text).strip()

    def find_plate_num(text):
        """Find plate number; stitch fragmented digits only as last resort."""
        # UAE plate numbers are 3-6 digits — reject runs longer than 6
        nums = [n for n in re.findall(r'\d{3,}', text) if len(n) <= 6]
        if nums:
            return max(nums, key=len)
        # Fallback: join adjacent digit fragments e.g. "1 49" -> "149"
        stitched = re.sub(r'(?<=\d) (?=\d)', '', text)
        nums_s = [n for n in re.findall(r'\d{3,}', stitched) if len(n) <= 6]
        return max(nums_s, key=len) if nums_s else ""

    if emirate == 'abu_dhabi':
        if not series:
            # Left strip — catches colored-box format (e.g. red "1" box on left)
            left     = img[:, :max(1, int(w * 0.32))]
            left_raw = run_ocr(left, enhance=True)
            left_text = re.sub(r'[^0-9 ]', ' ', left_raw)
            for n in re.findall(r'(?<!\d)(\d{1,2})(?!\d)', left_text):
                if 1 <= int(n) <= 50: series = str(int(n)); break
        if not series:
            # Top banner full-width — catches centered banner format (e.g. "13" at top)
            banner      = img[:max(1, int(h * 0.45)), :] if h >= 50 else img
            banner_raw  = run_ocr(banner, enhance=True)
            banner_text = re.sub(r'[^0-9 ]', ' ', banner_raw)
            for n in re.findall(r'(?<!\d)(\d{1,2})(?!\d)', banner_text):
                if 1 <= int(n) <= 50: series = str(int(n)); break
        if not series:
            # Fallback: remove plate number, look for 1-2 digit category code
            plate_candidates = re.findall(r'\d{4,}', full_text)
            plate_str = max(plate_candidates, key=len) if plate_candidates else ""
            clean_text = full_text.replace(plate_str, ' ') if plate_str else full_text
            for n in re.findall(r'(?<!\d)(\d{1,2})(?!\d)', clean_text):
                if 1 <= int(n) <= 50: series = str(int(n)); break
        # Plate number is always on the right side — skip left 30% to avoid reading category box
        right      = img[:, max(0, int(w * 0.30)):]
        right_raw  = run_ocr(right)
        right_text = re.sub(r'[^0-9 ]', ' ', right_raw).strip()
        plate = find_plate_num(right_text) or find_plate_num(full_text)
        return series or "?", plate or "?"

    elif emirate == 'dubai':
        if not series:
            region      = img[:max(1, int(h * 0.55)), :] if w >= 150 and h >= 50 else img
            region_raw  = run_ocr(region)
            region_text = re.sub(r'[^A-Z0-9 ]', ' ', region_raw)
            tokens      = region_text.split()
            for t in tokens:
                if len(t) == 1 and t in DXB_CODES: series = t; break
            if not series:
                for t in tokens:
                    if len(t) == 2 and t not in IGNORE and t[0] in DXB_CODES:
                        series = t[0]; break
            if not series:
                for l in re.findall(r'(?<![A-Z0-9])([A-Z])(?![A-Z0-9])', region_text):
                    if l in DXB_CODES: series = l; break
        if not series:
            tokens = full_text.split()
            for t in tokens:
                if len(t) == 1 and t in DXB_CODES: series = t; break
            if not series:
                for t in tokens:
                    if len(t) == 2 and t not in IGNORE and t[0] in DXB_CODES:
                        series = t[0]; break
        plate = find_plate_num(full_text)
        return series or "?", plate or "?"

    return "?", "?"


def extract_code_from_pil(pil_image: Image.Image, image_path: str, emirate: str):
    """
    Same as extract_code but accepts a PIL crop directly (from YOLO).
    Saves the crop to a temp file so the existing cv2-based OCR pipeline
    can process it without changes.
    """
    tmp_crop = image_path + "_yolocrop.jpg"
    try:
        pil_image.save(tmp_crop)
        return extract_code(tmp_crop, emirate)
    finally:
        try:
            os.remove(tmp_crop)
        except:
            pass


# ── AI PREDICT (with YOLO) ─────────────────────────────────────────────
def predict_image(image: Image.Image, image_path: str, model):
    """
    Full prediction pipeline:
      1. YOLO detects plate region(s) and crops the best one.
      2. EfficientNet classifies the crop → Abu Dhabi / Dubai.
      3. OCR runs on the same tight crop → plate code.

    Returns:
        emirate, label, cls, code, conf, adc, dxbc,
        crop_pil (the image that was actually classified),
        yolo_used (bool), num_detections (int)
    """
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    # ── Step 1: YOLO detection ─────────────────────────────────────────
    crops, boxes, yolo_used = detect_plate_crops(image_path, conf_thresh=0.1)
    num_detections          = len(boxes)

    # Use the first (highest-confidence) crop for classification
    plate_crop = crops[0]

    # ── Step 2: EfficientNet classification on the crop ────────────────
    with torch.no_grad():
        probs = torch.softmax(
            model(tf(plate_crop).unsqueeze(0)), dim=1
        )[0]

    top     = probs.argmax().item()
    emirate = ['abu_dhabi', 'dubai'][top]
    conf    = probs[top].item() * 100
    adc     = probs[0].item() * 100
    dxbc    = probs[1].item() * 100

    # ── Step 3: OCR on the tight crop ─────────────────────────────────
    if yolo_used:
        series_code, plate_number = extract_code_from_pil(plate_crop, image_path, emirate)
    else:
        series_code, plate_number = extract_code(image_path, emirate)

    label = "ABU DHABI" if emirate == 'abu_dhabi' else "DUBAI"
    cls   = "ad"        if emirate == 'abu_dhabi' else "dxb"

    return emirate, label, cls, series_code, plate_number, conf, adc, dxbc, plate_crop, yolo_used, num_detections


# ── VIDEO ──────────────────────────────────────────────────────────────
def process_video(video_path, model, sample_every=30):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 0, 30
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dets  = []
    seen  = set()
    fidx  = 0
    tf    = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if fidx % sample_every == 0:
            try:
                tmp = video_path + f"_f{fidx}.jpg"
                cv2.imwrite(tmp, frame)

                # ── YOLO crop on video frame ───────────────────────────
                crops, boxes, yolo_used = detect_plate_crops(tmp, conf_thresh=0.1)
                plate_pil               = crops[0]

                with torch.no_grad():
                    probs = torch.softmax(
                        model(tf(plate_pil).unsqueeze(0)), dim=1
                    )[0]

                top     = probs.argmax().item()
                emirate = ['abu_dhabi', 'dubai'][top]
                conf    = probs[top].item() * 100

                if conf > 70:
                    if yolo_used:
                        series_code, plate_number = extract_code_from_pil(plate_pil, tmp, emirate)
                    else:
                        series_code, plate_number = extract_code(tmp, emirate)

                    key = f"{emirate}_{plate_number}"
                    ts  = fidx / fps

                    if key not in seen:
                        seen.add(key)
                        dets.append({
                            'frame':        fidx,
                            'time':         f"{int(ts//60):02d}:{int(ts%60):02d}",
                            'emirate':      emirate,
                            'label':        "ABU DHABI" if emirate == 'abu_dhabi' else "DUBAI",
                            'series_code':  series_code,
                            'plate_number': plate_number,
                            'confidence':   round(conf, 1),
                            'frame_img':    frame.copy(),
                            'yolo_used':    yolo_used,
                        })

                try:
                    os.remove(tmp)
                except:
                    pass

            except Exception:
                pass

        fidx += 1

    cap.release()
    return dets, total, fps


# ── RABBITMQ ───────────────────────────────────────────────────────────
def check_rmq():
    try:
        import pika
        c = pika.BlockingConnection(
            pika.ConnectionParameters('localhost', heartbeat=2,
                                      blocked_connection_timeout=2))
        c.close()
        return True
    except:
        return False

def publish_rmq(path):
    try:
        import pika
        c  = pika.BlockingConnection(pika.ConnectionParameters('localhost'))
        ch = c.channel()
        ch.queue_declare(queue='plate_jobs', durable=True)
        ch.basic_publish(exchange='', routing_key='plate_jobs', body=path,
                         properties=pika.BasicProperties(delivery_mode=2))
        c.close()
        return True
    except:
        return False


# ══════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════
model, model_acc         = load_model()
yolo_model, yolo_name    = load_yolo()
rmq_ok                   = check_rmq()
model_ok                 = model is not None
yolo_ok                  = yolo_model is not None
total, ad_t, dxb_t, tdy  = get_stats()

with st.sidebar:
    st.markdown(f"""
    <div class='sl'>
        <div class='sl-t'>UAE PLATE</div>
        <div class='sl-s'>Intelligence System v3 · YOLO</div>
    </div>
    <div class='sp'>
        <div class='sd {"don" if rmq_ok else "dof"}'></div>
        <div><b>RabbitMQ</b>
        <small>{"Connected · localhost:5672" if rmq_ok else "Offline"}</small></div>
    </div>
    <div class='sp'>
        <div class='sd {"don" if model_ok else "dof"}'></div>
        <div><b>AI Model</b>
        <small>{"EfficientNet-B0 · " + str(model_acc) + "% acc" if model_ok else "Not found"}</small></div>
    </div>
    <div class='sp'>
        <div class='sd {"don" if yolo_ok else "dof"}'></div>
        <div><b>YOLO Detector</b>
        <small>{"YOLOv8 · " + yolo_name if yolo_ok else "Not installed — pip install ultralytics"}</small></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
    page = st.radio("", ["Predict", "Video", "History", "Analytics", "Queue"],
                    label_visibility="collapsed")
    st.markdown(f"""
    <div class='sc'>
        <div class='cr'><span>Total</span>
            <span class='cv' style='color:#fff'>{total:,}</span></div>
        <div class='cr'><span>Today</span>
            <span class='cv' style='color:#888'>{tdy}</span></div>
        <div class='cr'><span>Abu Dhabi</span>
            <span class='cv' style='color:#22c55e'>{ad_t:,}</span></div>
        <div class='cr'><span>Dubai</span>
            <span class='cv' style='color:#ef4444'>{dxb_t:,}</span></div>
    </div>
    """, unsafe_allow_html=True)


# ── HERO ───────────────────────────────────────────────────────────────
st.markdown(f"""
<div class='hero'><div class='hbg'></div>
<div class='hey'>Emirates Plate Recognition</div>
<div class='ht'>UAE PLATE<br><span>INTELLIGENCE</span></div>
<div class='hb'>
    <div class='sd don' style='width:5px;height:5px'></div>
    System Online · {model_acc}% Accuracy · YOLO {"Active" if yolo_ok else "Inactive"}
</div>
<div class='hd'>AI-powered license plate classification for Abu Dhabi &amp; Dubai.
YOLO detection + EfficientNet classification + EasyOCR. RabbitMQ async processing.</div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  PREDICT
# ══════════════════════════════════════════════════════════════════════
if page == "Predict":
    if not model_ok:
        st.error("Model not found. Run: py -3.11 train_model.py")
        st.stop()

    cl, cr = st.columns([1, 1], gap="large")

    with cl:
        st.markdown("<div class='st'>Upload Plate Image</div>",
                    unsafe_allow_html=True)
        up = st.file_uploader("", type=["jpg", "jpeg", "png", "bmp", "webp"],
                              label_visibility="collapsed")
        uq = st.toggle("Process via RabbitMQ queue", value=False)

        if up:
            img = Image.open(up).convert("RGB")
            st.image(img, width=580)
            st.markdown("<div style='height:.5rem'></div>",
                        unsafe_allow_html=True)

            if st.button("ANALYZE PLATE"):
                sp = os.path.join(UPLOAD_DIR, up.name)
                img.save(sp)

                if uq:
                    if publish_rmq(sp):
                        st.success("✓ Sent to RabbitMQ queue")
                    else:
                        st.warning("RabbitMQ offline — running direct")
                        uq = False

                if not uq:
                    with st.spinner("Detecting & analyzing plate..."):
                        emirate, label, cls, series_code, plate_number, \
                            conf, adc, dxbc, crop_pil, yolo_used, num_dets = \
                            predict_image(img, sp, model)
                        save_to_db(up.name, emirate, plate_number, conf)

                    with cr:
                        st.markdown("<div class='st'>Analysis Result</div>",
                                    unsafe_allow_html=True)

                        # ── YOLO info banner ───────────────────────────
                        if yolo_used:
                            st.markdown(f"""
                            <div class='yolo-box'>
                                <div class='yolo-label'>YOLO Detection</div>
                                <div class='yolo-val'>
                                    {num_dets} plate region{"s" if num_dets != 1 else ""} detected
                                </div>
                                <div style='font-size:.68rem;color:#555;margin-top:.3rem'>
                                    Classified on cropped plate region · better OCR accuracy
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            # Show the actual crop that was classified
                            st.image(crop_pil,
                                     caption="YOLO crop used for classification",
                                     width=280)
                        else:
                            st.markdown("""
                            <div class='yolo-box' style='border-color:rgba(255,255,255,.06)'>
                                <div class='yolo-label' style='color:#444'>YOLO Detection</div>
                                <div style='font-size:.72rem;color:#333'>
                                    No plate region detected — classified full image
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                        ac       = "#22c55e" if cls == "ad" else "#ef4444"
                        num_ok   = plate_number and plate_number != "?"
                        ser_ok   = series_code  and series_code  != "?"
                        num_show = plate_number if num_ok else "—"
                        ser_show = series_code  if ser_ok  else "?"
                        ser_note = "Detected ✓" if ser_ok else "Not detected"
                        num_note = "Detected ✓" if num_ok else "Not detected"
                        summary  = label + " · " + ser_show + " · " + num_show

                        st.markdown(f"""
                        <div class='rc {cls}'>
                            <div class='rt {cls}'>Step 01 · AI Classification</div>
                            <div class='re {cls}'>{label}</div>
                            <div style='font-size:.75rem;color:#333;margin-bottom:.75rem'>
                                Model confidence</div>
                            <div class='rb'>
                                <div class='rf'
                                     style='width:{min(conf,100):.0f}%;background:{ac}'>
                                </div>
                            </div>
                            <div style='display:flex;justify-content:space-between;
                                        margin-top:.5rem;font-size:.72rem;color:#333'>
                                <span>0%</span>
                                <span style='color:{ac};font-weight:600'>{conf:.1f}%</span>
                                <span>100%</span>
                            </div>
                        </div>
                        <div class='rc {cls}'>
                            <div class='rt {cls}'>Step 02 · Plate Details</div>
                            <div class='re {cls}'>{label}</div>
                            <div style='display:grid;grid-template-columns:1fr 1fr;gap:1.5rem;margin:.75rem 0'>
                                <div>
                                    <div style='font-size:.62rem;letter-spacing:.15em;text-transform:uppercase;color:#444;margin-bottom:.5rem'>Category Code</div>
                                    <div style='font-family:Bebas Neue,sans-serif;font-size:3.5rem;letter-spacing:.05em;color:{ac};line-height:1'>{ser_show}</div>
                                    <div style='font-size:.65rem;color:#333;margin-top:.25rem'>{ser_note}</div>
                                </div>
                                <div>
                                    <div style='font-size:.62rem;letter-spacing:.15em;text-transform:uppercase;color:#444;margin-bottom:.5rem'>Plate Number</div>
                                    <div style='font-family:Bebas Neue,sans-serif;font-size:3.5rem;letter-spacing:.05em;color:#fff;line-height:1'>{num_show}</div>
                                    <div style='font-size:.65rem;color:#333;margin-top:.25rem'>{num_note}</div>
                                </div>
                            </div>
                            <div style='font-size:.72rem;color:#2a2a3a;margin-top:.5rem'>{summary}</div>
                        </div>
                        <div style='background:#0c0c10;border:1px solid rgba(255,255,255,.05);
                                    border-radius:12px;padding:1.25rem'>
                            <div class='cfr'>
                                <div class='cfl'>Abu Dhabi</div>
                                <div class='cft'>
                                    <div class='cff'
                                         style='width:{adc:.0f}%;background:#22c55e'>
                                    </div>
                                </div>
                                <div class='cfp'>{adc:.1f}%</div>
                            </div>
                            <div class='cfr' style='margin-bottom:0'>
                                <div class='cfl'>Dubai</div>
                                <div class='cft'>
                                    <div class='cff'
                                         style='width:{dxbc:.0f}%;background:#ef4444'>
                                    </div>
                                </div>
                                <div class='cfp'>{dxbc:.1f}%</div>
                            </div>
                        </div>
                        <div class='svc'>
                            ✓ Saved · {datetime.now().strftime("%H:%M:%S")} ·
                            {up.name[:35]}
                        </div>
                        """, unsafe_allow_html=True)
        else:
            with cr:
                st.markdown("""
                <div style='background:#0c0c10;border:1px dashed rgba(255,255,255,.06);
                            border-radius:16px;padding:4rem 2rem;text-align:center'>
                    <div style='font-family:Bebas Neue,sans-serif;font-size:1.5rem;
                                letter-spacing:.1em;color:#1a1a2a;margin-bottom:.5rem'>
                        AWAITING INPUT</div>
                    <div style='font-size:.78rem;color:#222'>
                        Upload a plate image to begin analysis</div>
                </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  VIDEO
# ══════════════════════════════════════════════════════════════════════
elif page == "Video":
    if not model_ok:
        st.error("Model not found. Run: py -3.11 train_model.py")
        st.stop()

    st.markdown("<div class='st'>Video Plate Detection</div>",
                unsafe_allow_html=True)
    st.markdown("""
    <div style='background:#0c0c10;border:1px solid rgba(255,255,255,.05);
                border-radius:12px;padding:1rem 1.5rem;margin-bottom:1.5rem;
                font-size:.82rem;color:#555'>
        Upload a video — YOLO detects plate regions per frame, AI classifies each crop.
    </div>""", unsafe_allow_html=True)

    cl, cr = st.columns([1, 1], gap="large")
    with cl:
        st.markdown("<div class='st'>Upload Video</div>",
                    unsafe_allow_html=True)
        vid = st.file_uploader("", type=["mp4", "avi", "mov", "mkv"],
                               label_visibility="collapsed")
        sr = st.slider("Sample every N frames", 5, 60, 15)

        if vid:
            tmp_vid = os.path.join(UPLOAD_DIR, vid.name)
            with open(tmp_vid, 'wb') as f:
                f.write(vid.read())
            st.video(tmp_vid)

            if st.button("SCAN VIDEO FOR PLATES"):
                with st.spinner("Scanning with YOLO + EfficientNet..."):
                    dets, total_f, fps = process_video(tmp_vid, model, sr)

                with cr:
                    st.markdown("<div class='st'>Detection Results</div>",
                                unsafe_allow_html=True)
                    if not dets:
                        st.markdown("""
                        <div style='background:#0c0c10;border:1px solid rgba(255,255,255,.05);
                                    border-radius:12px;padding:2rem;text-align:center;color:#333'>
                            No plates detected above 70% confidence
                        </div>""", unsafe_allow_html=True)
                    else:
                        yolo_hits = sum(1 for d in dets if d.get('yolo_used'))
                        st.markdown(
                            f'<div style="font-size:.72rem;color:#2a2a3a;margin-bottom:1rem">'
                            f'{len(dets)} UNIQUE PLATES · {yolo_hits} via YOLO crop</div>',
                            unsafe_allow_html=True)
                        for det in dets:
                            cls2    = "ad" if det['emirate'] == 'abu_dhabi' else "dxb"
                            num2    = det['plate_number'] if det['plate_number'] != "?" else "—"
                            ser2    = det['series_code']  if det['series_code']  != "?" else ""
                            ac2     = "#22c55e" if cls2 == "ad" else "#ef4444"
                            ser_html = (f"<div style='font-size:.72rem;color:#555;"
                                        f"margin-bottom:.25rem'>Series "
                                        f"<span style='color:{ac2};font-weight:600'>"
                                        f"{ser2}</span></div>") if ser2 else ""
                            yolo_badge = (
                                "<span style='font-size:.6rem;color:#f59e0b;"
                                "background:rgba(245,158,11,.08);border:1px solid "
                                "rgba(245,158,11,.15);border-radius:4px;padding:1px 6px;"
                                "margin-left:6px'>YOLO</span>"
                                if det.get('yolo_used') else ""
                            )
                            fc1, fc2 = st.columns([1, 1])
                            with fc1:
                                st.image(
                                    Image.fromarray(
                                        cv2.cvtColor(det['frame_img'],
                                                     cv2.COLOR_BGR2RGB)),
                                    width=250,
                                    caption=f"@ {det['time']}")
                            with fc2:
                                st.markdown(f"""
                                <div class='rc {cls2}' style='margin-top:0'>
                                    <div class='rt {cls2}'>{det['label']}{yolo_badge}</div>
                                    {ser_html}
                                    <div class='rco'>{num2}</div>
                                    <div class='rn'>⏱ {det['time']} ·
                                        {det['confidence']}%</div>
                                </div>""", unsafe_allow_html=True)
                            save_to_db(
                                f"{vid.name}_f{det['frame']}",
                                det['emirate'], det['plate_number'],
                                det['confidence'] / 100, 'video')
                        st.markdown(
                            f'<div class="svc">✓ {len(dets)} plates saved</div>',
                            unsafe_allow_html=True)
        else:
            with cr:
                st.markdown("""
                <div style='background:#0c0c10;border:1px dashed rgba(255,255,255,.06);
                            border-radius:16px;padding:4rem 2rem;text-align:center'>
                    <div style='font-family:Bebas Neue,sans-serif;font-size:1.5rem;
                                letter-spacing:.1em;color:#1a1a2a;margin-bottom:.5rem'>
                        UPLOAD A VIDEO</div>
                    <div style='font-size:.78rem;color:#222'>
                        Supports MP4, AVI, MOV, MKV</div>
                </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  HISTORY
# ══════════════════════════════════════════════════════════════════════
elif page == "History":
    st.markdown("<div class='st'>Prediction History</div>",
                unsafe_allow_html=True)
    f1, f2, _ = st.columns([1, 1, 2])
    with f1:
        ef = st.selectbox(
            "Filter", ["all", "abu_dhabi", "dubai"],
            format_func=lambda x: {"all": "All", "abu_dhabi": "Abu Dhabi",
                                    "dubai": "Dubai"}[x])
    with f2:
        lim = st.selectbox("Show", [25, 50, 100, 200], index=1)

    history = get_history(limit=lim, ef=ef)
    if not history:
        st.markdown(
            '<div style="text-align:center;padding:4rem;color:#222">'
            'No predictions yet</div>',
            unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div style="font-size:.72rem;color:#2a2a3a;margin-bottom:.75rem">'
            f'{len(history)} RECORDS</div>',
            unsafe_allow_html=True)
        st.markdown(
            '<div class="ht2">'
            '<div class="hr hdr"><span>Filename</span><span>Emirate</span>'
            '<span>Code</span><span>Confidence</span><span>Time</span></div>',
            unsafe_allow_html=True)
        for r in history:
            e  = r['emirate'] or 'unknown'
            bc = {"abu_dhabi": "bad", "dubai": "bdxb"}.get(e, "buk")
            el = {"abu_dhabi": "Abu Dhabi", "dubai": "Dubai"}.get(e, "Unknown")
            cv = r['confidence'] or 0
            cp = cv * 100 if cv <= 1 else cv
            st.markdown(f"""
            <div class='hr'>
                <span style='color:#444;font-size:.75rem;white-space:nowrap;
                             overflow:hidden;text-overflow:ellipsis'>
                    {(r['image_name'] or '—')[:35]}</span>
                <span><span class='badge {bc}'>{el}</span></span>
                <span style='font-family:Bebas Neue,sans-serif;font-size:1rem;
                             color:#ccc'>{r['plate_code'] or '—'}</span>
                <span style='color:#333;font-size:.75rem'>{cp:.1f}%</span>
                <span style='color:#2a2a3a;font-size:.72rem'>
                    {r['created_at'] or '—'}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  ANALYTICS
# ══════════════════════════════════════════════════════════════════════
elif page == "Analytics":
    st.markdown("<div class='st'>System Analytics</div>",
                unsafe_allow_html=True)
    total, at, dt, td = get_stats()
    ap = at / total * 100 if total else 0
    dp = dt / total * 100 if total else 0

    st.markdown(f"""
    <div class='mg'>
        <div class='mc blue'>
            <div class='ml'>Total Scanned</div>
            <div class='mv'>{total:,}</div>
            <div class='ms'>All time</div>
        </div>
        <div class='mc green'>
            <div class='ml'>Abu Dhabi</div>
            <div class='mv'>{at:,}</div>
            <div class='ms'>{ap:.1f}% of total</div>
        </div>
        <div class='mc red'>
            <div class='ml'>Dubai</div>
            <div class='mv'>{dt:,}</div>
            <div class='ms'>{dp:.1f}% of total</div>
        </div>
        <div class='mc amber'>
            <div class='ml'>Today</div>
            <div class='mv'>{td}</div>
            <div class='ms'>{datetime.now().strftime("%d %b %Y")}</div>
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<div class='st'>Training Data</div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        st.markdown(
            "<div style='font-size:.72rem;color:#333;text-transform:uppercase;"
            "letter-spacing:.1em;margin-bottom:.5rem'>Abu Dhabi — by code</div>",
            unsafe_allow_html=True)
        d = os.path.join(BASE_DIR, "data", "abu_dhabi")
        if os.path.exists(d):
            cnts = {f: len(os.listdir(os.path.join(d, f)))
                    for f in os.listdir(d)
                    if f != "unknown"
                    and os.path.isdir(os.path.join(d, f))
                    and len(os.listdir(os.path.join(d, f))) > 0}
            if cnts:
                df = pd.DataFrame(list(cnts.items()), columns=["Code", "Count"])
                df["Code"] = pd.to_numeric(df["Code"], errors='coerce')
                st.bar_chart(df.sort_values("Code").set_index("Code"),
                             color="#22c55e")

    with c2:
        st.markdown(
            "<div style='font-size:.72rem;color:#333;text-transform:uppercase;"
            "letter-spacing:.1em;margin-bottom:.5rem'>Dubai — by letter</div>",
            unsafe_allow_html=True)
        d = os.path.join(BASE_DIR, "data", "dubai")
        if os.path.exists(d):
            cnts = {f: len(os.listdir(os.path.join(d, f)))
                    for f in os.listdir(d)
                    if f != "unknown"
                    and os.path.isdir(os.path.join(d, f))
                    and len(os.listdir(os.path.join(d, f))) > 0}
            if cnts:
                df = pd.DataFrame(list(cnts.items()), columns=["Code", "Count"])
                st.bar_chart(df.sort_values("Code").set_index("Code"),
                             color="#ef4444")


# ══════════════════════════════════════════════════════════════════════
#  QUEUE
# ══════════════════════════════════════════════════════════════════════
elif page == "Queue":
    st.markdown("<div class='st'>RabbitMQ Queue</div>",
                unsafe_allow_html=True)
    col = "#22c55e" if rmq_ok else "#ef4444"
    dot = "don"     if rmq_ok else "dof"
    msg = "RabbitMQ connected · localhost:5672" if rmq_ok \
          else "RabbitMQ offline"
    bg  = "rgba(34,197,94,.06)"  if rmq_ok else "rgba(220,38,38,.06)"
    br  = "rgba(34,197,94,.15)"  if rmq_ok else "rgba(220,38,38,.15)"

    st.markdown(f"""
    <div style='display:flex;align-items:center;gap:10px;padding:.9rem 1.25rem;
                background:{bg};border:1px solid {br};border-radius:10px;
                margin-bottom:1.5rem;font-size:.82rem;color:{col}'>
        <div class='sd {dot}'></div>{msg}
    </div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    for col2, (num, color, title, desc) in zip(
        [c1, c2, c3],
        [("01", "#2563eb", "Upload",
          "Upload plate image with queue toggle ON on Predict page"),
         ("02", "#f59e0b", "Enqueue",
          "Image path published to plate_jobs queue in RabbitMQ"),
         ("03", "#22c55e", "Process",
          "worker.py consumes job, runs YOLO+AI prediction, saves to DB")]
    ):
        with col2:
            st.markdown(f"""
            <div class='qs'>
                <div class='qn'>{num}</div>
                <div style='width:24px;height:2px;background:{color};
                            margin-bottom:.75rem;border-radius:1px'></div>
                <div class='qt'>{title}</div>
                <div class='qd'>{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
    st.markdown("<div class='st'>Start Worker</div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='background:#0c0c10;border:1px solid rgba(255,255,255,.05);
                border-radius:12px;padding:1.25rem 1.5rem'>
        <div style='font-size:.72rem;color:#333;letter-spacing:.1em;
                    text-transform:uppercase;margin-bottom:.75rem'>
            Terminal Commands</div>
        <div style='font-family:monospace;font-size:.9rem;color:#888;
                    background:rgba(255,255,255,.03);padding:.75rem 1rem;
                    border-radius:8px;border:1px solid rgba(255,255,255,.05);
                    margin-bottom:.5rem'>
            pip install ultralytics
        </div>
        <div style='font-family:monospace;font-size:.9rem;color:#888;
                    background:rgba(255,255,255,.03);padding:.75rem 1rem;
                    border-radius:8px;border:1px solid rgba(255,255,255,.05)'>
            py -3.11 worker.py
        </div>
    </div>""", unsafe_allow_html=True)