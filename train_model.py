import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
import json
import random

# ── PATHS ──────────────────────────────────────────────────────────────
DATA_DIR    = r"C:\Users\AZ\Desktop\uae_plates\data"
MODEL_PATH  = r"C:\Users\AZ\Desktop\uae_plates\model.pt"
LABELS_PATH = r"C:\Users\AZ\Desktop\uae_plates\labels.json"
# ───────────────────────────────────────────────────────────────────────

IMG_SIZE   = 224
BATCH_SIZE = 64
EPOCHS     = 10
LR         = 0.001
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

# Only 2 classes now
CLASSES = ['abu_dhabi', 'dubai']


class PlateDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert("RGB")
        except:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (128, 128, 128))
        if self.transform:
            img = self.transform(img)
        return img, label


def load_samples():
    samples = []
    for label_idx, emirate in enumerate(CLASSES):
        emirate_dir = os.path.join(DATA_DIR, emirate)
        if not os.path.exists(emirate_dir):
            continue
        for folder in os.listdir(emirate_dir):
            full = os.path.join(emirate_dir, folder)
            if not os.path.isdir(full):
                continue
            for f in Path(full).iterdir():
                if f.suffix.lower() in EXTENSIONS:
                    samples.append((str(f), label_idx))
    random.shuffle(samples)
    return samples


def split_samples(samples, val_ratio=0.2):
    from collections import defaultdict
    by_class = defaultdict(list)
    for item in samples:
        by_class[item[1]].append(item)
    train, val = [], []
    for cls, items in by_class.items():
        random.shuffle(items)
        split = max(1, int(len(items) * val_ratio))
        val.extend(items[:split])
        train.extend(items[split:])
    random.shuffle(train)
    random.shuffle(val)
    return train, val


def build_model():
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    )
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 2)  # only 2 classes
    )
    return model


def train():
    print("=" * 50)
    print("  UAE PLATE CLASSIFIER — AD vs DXB")
    print("=" * 50)

    random.seed(42)
    samples = load_samples()

    ad_count  = sum(1 for _, l in samples if l == 0)
    dxb_count = sum(1 for _, l in samples if l == 1)

    print(f"\n  Abu Dhabi : {ad_count:,} photos")
    print(f"  Dubai     : {dxb_count:,} photos")
    print(f"  Total     : {len(samples):,} photos")

    if len(samples) < 10:
        print("ERROR: Not enough images!")
        return

    # Save labels
    with open(LABELS_PATH, 'w') as f:
        json.dump({
            'classes': CLASSES,
            'class_to_idx': {c: i for i, c in enumerate(CLASSES)},
            'idx_to_class': {str(i): c for i, c in enumerate(CLASSES)},
            'mode': '2class'
        }, f, indent=2)
    print(f"  Labels saved: {LABELS_PATH}")

    train_samples, val_samples = split_samples(samples)
    print(f"  Train / Val : {len(train_samples):,} / {len(val_samples):,}\n")

    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    train_ds = PlateDataset(train_samples, train_tf)
    val_ds   = PlateDataset(val_samples,   val_tf)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}\n")

    # Balanced class weights (sklearn-style: n_samples / (n_classes * n_class_samples))
    total = ad_count + dxb_count
    class_weights = torch.tensor([
        total / (2.0 * ad_count),    # abu_dhabi ≈ 1.19
        total / (2.0 * dxb_count)    # dubai     ≈ 0.86
    ], dtype=torch.float32).to(device)

    model = build_model().to(device)

    # Freeze backbone — only train the classifier head (much faster)
    for param in model.features.parameters():
        param.requires_grad = False

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    best_val_acc = 0.0
    print("Epoch  Train Loss  Train Acc  Val Acc")
    print("-" * 42)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t_loss = t_correct = t_total = 0
        for imgs, labels in train_dl:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            t_loss    += loss.item()
            t_correct += (out.argmax(1) == labels).sum().item()
            t_total   += labels.size(0)

        model.eval()
        v_correct = v_total = 0
        with torch.no_grad():
            for imgs, labels in val_dl:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                v_correct += (out.argmax(1) == labels).sum().item()
                v_total   += labels.size(0)

        t_acc = t_correct / t_total * 100
        v_acc = v_correct / v_total * 100
        scheduler.step()

        marker = " << best" if v_acc > best_val_acc else ""
        print(f"  {epoch:02d}     {t_loss/len(train_dl):.3f}      "
              f"{t_acc:.1f}%     {v_acc:.1f}%{marker}")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save({
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'val_acc':          v_acc,
                'classes':          CLASSES,
                'num_classes':      2,
                'mode':             '2class'
            }, MODEL_PATH)

    print(f"\n{'='*50}")
    print(f"  TRAINING COMPLETE")
    print(f"  Best Val Accuracy : {best_val_acc:.1f}%")
    print(f"  Model saved to    : {MODEL_PATH}")
    print(f"{'='*50}")


if __name__ == "__main__":
    train()