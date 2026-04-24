import os, re, time
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import sqlite3
import cv2
from datetime import datetime

# Support both local and Docker
BASE_DIR   = os.environ.get('BASE_DIR', r'C:\Users\AZ\Desktop\uae_plates')
MODEL_PATH = os.path.join(BASE_DIR, 'model.pt')
DB_PATH    = os.path.join(BASE_DIR, 'plates.db')
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
RMQ_HOST   = os.environ.get('RABBITMQ_HOST', 'localhost')
QUEUE_NAME = 'plate_jobs'

AD_CODES  = [str(i) for i in range(1, 51)]
DXB_CODES = [chr(i) for i in range(ord('A'), ord('Z') + 1)]

os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Wait for RabbitMQ to be ready (important in Docker) ────────────────
def wait_for_rabbitmq(retries=10, delay=5):
    import pika
    for i in range(retries):
        try:
            c = pika.BlockingConnection(pika.ConnectionParameters(RMQ_HOST))
            c.close()
            print(f"✓ Connected to RabbitMQ at {RMQ_HOST}")
            return True
        except Exception as e:
            print(f"Waiting for RabbitMQ... ({i+1}/{retries})")
            time.sleep(delay)
    return False

# ── Load model ─────────────────────────────────────────────────────────
print("Loading model...")
ckpt    = torch.load(MODEL_PATH, map_location='cpu')
classes = ['abu_dhabi', 'dubai']
model   = models.efficientnet_b0(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.classifier[1].in_features, 2)
)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f"Model loaded. Val accuracy: {ckpt.get('val_acc', 0):.1f}%\n")

# ── Load OCR ───────────────────────────────────────────────────────────
print("Loading OCR...")
import easyocr
reader = easyocr.Reader(['en'], gpu=False)
print("OCR ready!\n")

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

IGNORE = {'UAE','AE','DXB','DUBAI','DUBAY','THE','FOR','CAR',
          'NO','AN','IN','OF','TO','AD','UAEAD','ABU'}

# ── YOLO ───────────────────────────────────────────────────────────────
_yolo_model = None
_yolo_name  = None

def load_yolo():
    global _yolo_model, _yolo_name
    if _yolo_model is not None:
        return _yolo_model, _yolo_name
    try:
        from ultralytics import YOLO
        custom = os.path.join(BASE_DIR, "yolo_plates.pt")
        if os.path.exists(custom):
            _yolo_model, _yolo_name = YOLO(custom), "fine-tuned"
        else:
            _yolo_model, _yolo_name = YOLO("yolov8s.pt"), "yolov8s"
        print(f"✓ YOLO loaded: {_yolo_name}")
    except Exception as e:
        print(f"YOLO unavailable: {e}")
        _yolo_model, _yolo_name = None, "unavailable"
    return _yolo_model, _yolo_name

def detect_plate_crops(image_path, conf_thresh=0.25):
    yolo, yolo_name = load_yolo()
    if yolo is None:
        return [Image.open(image_path).convert("RGB")], [], False
    try:
        results = yolo(image_path, verbose=False)[0]
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError("cv2 could not read image")
        ih, iw = img_bgr.shape[:2]
        crops, boxes = [], []
        for box in results.boxes:
            score = float(box.conf[0])
            cls   = int(box.cls[0])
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
            crops.append(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)))
            boxes.append((x1, y1, x2, y2))
        if crops:
            return crops, boxes, True
    except Exception:
        pass
    return [Image.open(image_path).convert("RGB")], [], False


def run_ocr(img_bgr, tmp_path):
    h, w = img_bgr.shape[:2]
    scale   = max(10, 500 // max(w, 1))
    resized = cv2.resize(img_bgr, (w*scale, h*scale), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(tmp_path, resized)
    try:
        results = reader.readtext(tmp_path, detail=0)
        return re.sub(r'[^A-Z0-9 ]', '', " ".join(results).upper()).strip()
    except:
        return ""


def extract_code(image_path, emirate):
    fname = os.path.basename(image_path).upper()
    if emirate == 'dubai':
        m = re.search(r'_([A-Z]{1,2})_DXB', fname)
        if m and m.group(1) in DXB_CODES: return m.group(1)
        m = re.search(r'_([A-Z])_\d', fname)
        if m and m.group(1) in DXB_CODES: return m.group(1)
    elif emirate == 'abu_dhabi':
        m = re.search(r'_0*(\d{1,2})[_\.]', fname)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 50: return str(n)

    img = cv2.imread(image_path)
    if img is None: return "?"
    h, w = img.shape[:2]
    tmp  = image_path + "_ocr.jpg"

    if emirate == 'abu_dhabi':
        region = img[:int(h*0.65), :int(w*0.45)] if w >= 150 and h >= 50 else img
        text   = run_ocr(region, tmp)
        for n in re.findall(r'\b(\d{1,2})\b', text):
            if 1 <= int(n) <= 50: return str(int(n))
        text = run_ocr(img, tmp)
        for n in re.findall(r'\b(\d{1,2})\b', text):
            if 1 <= int(n) <= 50: return str(int(n))

    elif emirate == 'dubai':
        region = img[:int(h*0.55), :] if w >= 150 and h >= 50 else img
        text   = run_ocr(region, tmp)
        tokens = text.split()
        for t in tokens:
            if len(t) == 1 and t in DXB_CODES: return t
        for t in tokens:
            if len(t) == 2 and t not in IGNORE and t[0] in DXB_CODES: return t[0]
        for l in re.findall(r'(?<![A-Z0-9])([A-Z])(?![A-Z0-9])', text):
            if l in DXB_CODES: return l
        text   = run_ocr(img, tmp)
        tokens = text.split()
        for t in tokens:
            if len(t) == 1 and t in DXB_CODES: return t
        for t in tokens:
            if len(t) == 2 and t not in IGNORE and t[0] in DXB_CODES: return t[0]

    try: os.remove(tmp)
    except: pass
    return "?"


def extract_code_from_pil(pil_image, image_path, emirate):
    tmp = image_path + "_yolocrop.jpg"
    try:
        pil_image.save(tmp)
        return extract_code(tmp, emirate)
    finally:
        try:
            os.remove(tmp)
        except:
            pass

def predict(image_path):
    crops, _, yolo_used = detect_plate_crops(image_path)
    plate_pil = crops[0]
    with torch.no_grad():
        probs = torch.softmax(model(tf(plate_pil).unsqueeze(0)), dim=1)[0]
    top     = probs.argmax().item()
    emirate = classes[top]
    conf    = probs[top].item() * 100
    if yolo_used:
        code = extract_code_from_pil(plate_pil, image_path, emirate)
    else:
        code = extract_code(image_path, emirate)
    return emirate, code, conf


def save_to_db(image_path, emirate, code, confidence):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS plates(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_path TEXT, image_name TEXT, emirate TEXT,
        plate_code TEXT, confidence REAL, source TEXT DEFAULT 'queue', created_at TEXT)""")
    conn.execute(
        "INSERT INTO plates(image_path,image_name,emirate,plate_code,confidence,source,created_at) VALUES(?,?,?,?,?,?,?)",
        (image_path, os.path.basename(image_path), emirate, code,
         round(confidence, 4), 'queue', datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()


def callback(ch, method, properties, body):
    image_path = body.decode('utf-8').strip()
    print(f"[→] Processing: {os.path.basename(image_path)}")
    try:
        if not os.path.exists(image_path):
            print(f"[✗] File not found: {image_path}")
            ch.basic_ack(delivery_tag=method.delivery_tag)
            return
        emirate, code, conf = predict(image_path)
        save_to_db(image_path, emirate, code, conf)
        label = "Abu Dhabi" if emirate == 'abu_dhabi' else "Dubai"
        print(f"[✓] {os.path.basename(image_path)} → {label} | Code: {code} | {conf:.1f}%")
    except Exception as e:
        print(f"[✗] Error: {e}")
    ch.basic_ack(delivery_tag=method.delivery_tag)


# ── Start consuming ────────────────────────────────────────────────────
if not wait_for_rabbitmq():
    print("Could not connect to RabbitMQ. Exiting.")
    exit(1)

import pika
connection = pika.BlockingConnection(pika.ConnectionParameters(RMQ_HOST))
channel    = connection.channel()
channel.queue_declare(queue=QUEUE_NAME, durable=True)
channel.basic_qos(prefetch_count=1)
channel.basic_consume(queue=QUEUE_NAME, on_message_callback=callback)

print(f"[*] Worker ready. Listening on '{QUEUE_NAME}'...")
print("[*] Press CTRL+C to stop\n")
channel.start_consuming()