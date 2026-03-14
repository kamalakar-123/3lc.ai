import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import tlc
from tqdm import tqdm
from pathlib import Path
import random
import numpy as np
import os

# ============================================================
# CONFIG
# ============================================================

EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 0.0001
RANDOM_SEED = 42

PROJECT_NAME = "Chihuahua-Muffin"
DATASET_NAME = "chihuahua-muffin"

NUM_CLASSES = 2
CLASS_NAMES = ["chihuahua", "muffin", "undefined"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print("ResNet-18: random init (no pretrained weights — competition rules)")


# ============================================================
# SEED
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[OK] Random seed set to {seed}")


# ============================================================
# MODEL
# ============================================================

class ResNet18Classifier(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        self.resnet = models.resnet18(weights=None)

        features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()

        self.classifier = nn.Sequential(
            nn.Linear(features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        features = self.resnet(x)
        return self.classifier(features)


# ============================================================
# TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize(128),
    transforms.RandomCrop(128),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(128),
    transforms.CenterCrop(128),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])


# ============================================================
# DATA FUNCTIONS
# ============================================================

def train_fn(sample):

    image = Image.open(sample["image"])

    if image.mode != "RGB":
        image = image.convert("RGB")

    label = sample["label"]

    return train_transform(image), label


def val_fn(sample):

    image = Image.open(sample["image"])

    if image.mode != "RGB":
        image = image.convert("RGB")

    label = sample["label"]

    return val_transform(image), label


# ============================================================
# TRAIN
# ============================================================

BEST_MODEL_FILENAME = "best_model.pth"


def train():

    set_seed(RANDOM_SEED)

    base_path = Path(__file__).parent

    tlc.register_project_url_alias(
        token="CHIHUAHUA_MUFFIN_DATA",
        path=str(base_path.absolute()),
        project=PROJECT_NAME,
    )

    print(f"[OK] Registered data path: {base_path.absolute()}")

    print("\nLoading 3LC tables...")

    train_table = tlc.Table.from_names(
        project_name=PROJECT_NAME,
        dataset_name=DATASET_NAME,
        table_name="train",
    ).latest()

    val_table = tlc.Table.from_names(
        project_name=PROJECT_NAME,
        dataset_name=DATASET_NAME,
        table_name="val",
    ).latest()

    print(f"Train: {len(train_table)}")
    print(f"Val:   {len(val_table)}")

    train_table.map(train_fn)
    val_table.map(val_fn)

    train_sampler = train_table.create_sampler(exclude_zero_weights=True)

    train_loader = DataLoader(
        train_table,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        num_workers=0
    )

    val_loader = DataLoader(
        val_table,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = ResNet18Classifier(NUM_CLASSES).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=5,
        gamma=0.1
    )

    best_val_acc = 0

    print("\n========================")
    print("Starting Training")
    print("========================")

    for epoch in range(EPOCHS):

        model.train()

        for images, labels in tqdm(train_loader,
                                   desc=f"Epoch {epoch+1}/{EPOCHS}"):

            images = images.to(device)

            # 🔧 FIX
            labels = labels.long().to(device)

            labels = torch.clamp(labels,0,1)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

        # ======================
        # VALIDATION
        # ======================

        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)

                labels = labels.long().to(device)

                labels = torch.clamp(labels,0,1)

                outputs = model(images)

                preds = outputs.argmax(1)

                correct += (preds == labels).sum().item()

                total += labels.size(0)

        val_acc = 100 * correct / total

        scheduler.step()

        print(f"Epoch {epoch+1}/{EPOCHS}  Val Accuracy: {val_acc:.2f}%")

        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(model.state_dict(),
                       base_path / BEST_MODEL_FILENAME)

            print("✅ New Best Model Saved")

    print("\n========================")
    print(f"Best Val Accuracy: {best_val_acc:.2f}%")
    print("========================")


# ============================================================

if __name__ == "__main__":
    train()