# pip install datasets timm scikit-learn matplotlib seaborn

import os
import random
import copy
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import timm
from datasets import load_dataset
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.decomposition import PCA


SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


NUM_TRAIN   = 30000
NUM_VAL     = 5000
NUM_TEST    = 5000
IMG_SIZE    = 224
BATCH_SIZE  = 64
NUM_EPOCHS  = 15
LEARNING_RATE = 3e-3
EMBED_DIM   = 768

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


print("Loading dataset...")
train_raw = load_dataset("zacharielegault/PatchCamelyon", split="train")
val_raw   = load_dataset("zacharielegault/PatchCamelyon", split="validation")
test_raw  = load_dataset("zacharielegault/PatchCamelyon", split="test")

train_raw = train_raw.shuffle(seed=SEED)
val_raw   = val_raw.shuffle(seed=SEED)
test_raw  = test_raw.shuffle(seed=SEED)

train_split = train_raw.select(range(NUM_TRAIN))
val_split   = val_raw.select(range(NUM_VAL))
test_split  = test_raw.select(range(NUM_TEST))

print(f"Train: {len(train_split)} | Val: {len(val_split)} | Test: {len(test_split)}")

labels = [ex["label"] for ex in train_split]
print(f"Class balance -> 0: {labels.count(0)} | 1: {labels.count(1)}")


train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class PatchCamelyonDataset(Dataset):
    def __init__(self, hf_data, transform=None):
        self.data      = hf_data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item  = self.data[idx]
        image = item["image"]
        label = int(item["label"])

        if not isinstance(image, Image.Image):
            image = Image.fromarray(image).convert("RGB")
        else:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


train_dataset = PatchCamelyonDataset(train_split, transform=train_transform)
val_dataset   = PatchCamelyonDataset(val_split,   transform=eval_transform)
test_dataset  = PatchCamelyonDataset(test_split,  transform=eval_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)


backbone = timm.create_model("vit_base_patch16_224", pretrained=True)

for param in backbone.parameters():
    param.requires_grad = False

backbone.head = nn.Sequential(
    nn.Linear(EMBED_DIM, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 2)
)

for param in backbone.head.parameters():
    param.requires_grad = True

model = backbone.to(device)

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters     : {total_params:,}")
print(f"Trainable parameters : {trainable_params:,}")
print(f"Trainable percentage : {100 * trainable_params / total_params:.4f}%")


class_weights = torch.tensor([1.0, 1.3]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
optimizer = optim.Adam(model.head.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  eval ", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs     = model(images)
        loss        = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, desc="  predict", leave=False):
        images  = images.to(device)
        outputs = model(images)
        preds   = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_preds)


history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val_acc = 0.0
best_state   = None

print("\nLinear Probing Training")
print("=" * 50)

for epoch in range(1, NUM_EPOCHS + 1):
    print(f"\nEpoch {epoch:02d}/{NUM_EPOCHS}")

    tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    vl_loss, vl_acc = evaluate(model, val_loader, criterion, device)
    scheduler.step()

    history["train_loss"].append(tr_loss)
    history["val_loss"].append(vl_loss)
    history["train_acc"].append(tr_acc)
    history["val_acc"].append(vl_acc)

    print(f"  Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc*100:.2f}%")
    print(f"  Val   Loss: {vl_loss:.4f} | Val   Acc: {vl_acc*100:.2f}%")

    if vl_acc > best_val_acc:
        best_val_acc = vl_acc
        best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"  Best val acc: {best_val_acc*100:.2f}%")

model.load_state_dict(best_state)
model.to(device)
print(f"\nBest Validation Accuracy: {best_val_acc*100:.2f}%")


y_true_lp, y_pred_lp = get_predictions(model, test_loader, device)
lp_test_acc = accuracy_score(y_true_lp, y_pred_lp)

print(f"\nLinear Probing Test Accuracy: {lp_test_acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_true_lp, y_pred_lp, target_names=["Non-tumor", "Tumor"]))


def plot_training_curves(history, title):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   "r-o", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], "b-o", label="Train Acc")
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]],   "r-o", label="Val Acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(True)
    axes[1].set_ylim([50, 100])

    plt.tight_layout()
    plt.savefig(f"curves_{title.replace(' ', '_').lower()}.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Non-tumor", "Tumor"],
                yticklabels=["Non-tumor", "Tumor"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"cm_{title.replace(' ', '_').lower()}.png", dpi=150, bbox_inches="tight")
    plt.show()


plot_training_curves(history, "Linear Probing")
plot_confusion_matrix(y_true_lp, y_pred_lp, "Linear Probing")


@torch.no_grad()
def extract_embeddings(model, loader, device, max_samples=500):
    model.eval()
    embeddings_list, labels_list = [], []
    count = 0
    captured = {}

    def hook_fn(module, input, output):
        captured["embedding"] = input[0].cpu()

    hook = model.head.register_forward_hook(hook_fn)

    for images, labels in loader:
        if count >= max_samples:
            break
        images = images.to(device)
        _      = model(images)

        batch_emb = captured["embedding"]
        n         = min(batch_emb.size(0), max_samples - count)
        embeddings_list.append(batch_emb[:n])
        labels_list.extend(labels[:n].numpy())
        count += n

    hook.remove()
    return torch.cat(embeddings_list, dim=0).numpy(), np.array(labels_list)


print(f"\nEmbedding dimension: {EMBED_DIM}")
embed_matrix, embed_labels = extract_embeddings(model, test_loader, device, max_samples=500)

pca = PCA(n_components=2, random_state=SEED)
embed_2d = pca.fit_transform(embed_matrix)
print(f"PCA explained variance: {pca.explained_variance_ratio_}")

fig, ax = plt.subplots(figsize=(8, 6))
for cls, color, name in [(0, "#4e79a7", "Non-tumor"), (1, "#f28e2b", "Tumor")]:
    mask = embed_labels == cls
    ax.scatter(embed_2d[mask, 0], embed_2d[mask, 1],
               c=color, label=name, alpha=0.6, s=20, edgecolors="none")

ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
ax.set_title("PCA of ViT-B/16 Embeddings (Test Set)", fontweight="bold")
ax.legend(markerscale=2)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("pca_embeddings.png", dpi=150, bbox_inches="tight")
plt.show()


ft_model = copy.deepcopy(model)
ft_model = ft_model.to(device)

for param in ft_model.parameters():
    param.requires_grad = True

FT_EPOCHS  = 5
FT_LR_BACKBONE = 5e-6
FT_LR_HEAD     = 1e-4

optimizer_ft = optim.Adam([
    {"params": ft_model.patch_embed.parameters(), "lr": FT_LR_BACKBONE},
    {"params": ft_model.blocks.parameters(),      "lr": FT_LR_BACKBONE},
    {"params": ft_model.norm.parameters(),        "lr": FT_LR_BACKBONE},
    {"params": ft_model.head.parameters(),        "lr": FT_LR_HEAD},
], weight_decay=1e-4)

scheduler_ft = optim.lr_scheduler.CosineAnnealingLR(optimizer_ft, T_max=FT_EPOCHS)
criterion_ft = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

history_ft    = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_ft_acc   = 0.0
best_ft_state = None

print("\nFine-Tuning")
print("=" * 50)
print(f"Backbone LR : {FT_LR_BACKBONE} | Head LR : {FT_LR_HEAD}")

for epoch in range(1, FT_EPOCHS + 1):
    print(f"\nEpoch {epoch:02d}/{FT_EPOCHS}")

    tr_loss, tr_acc = train_one_epoch(ft_model, train_loader, criterion_ft, optimizer_ft, device)
    vl_loss, vl_acc = evaluate(ft_model, val_loader, criterion_ft, device)
    scheduler_ft.step()

    history_ft["train_loss"].append(tr_loss)
    history_ft["val_loss"].append(vl_loss)
    history_ft["train_acc"].append(tr_acc)
    history_ft["val_acc"].append(vl_acc)

    print(f"  Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc*100:.2f}%")
    print(f"  Val   Loss: {vl_loss:.4f} | Val   Acc: {vl_acc*100:.2f}%")

    if vl_acc > best_ft_acc:
        best_ft_acc   = vl_acc
        best_ft_state = {k: v.cpu().clone() for k, v in ft_model.state_dict().items()}
        print(f"  Best val acc: {best_ft_acc*100:.2f}%")

ft_model.load_state_dict(best_ft_state)
ft_model.to(device)

y_true_ft, y_pred_ft = get_predictions(ft_model, test_loader, device)
ft_test_acc = accuracy_score(y_true_ft, y_pred_ft)

print(f"\nFine-Tuning Test Accuracy: {ft_test_acc*100:.2f}%")
print("\nClassification Report (Fine-Tuning):")
print(classification_report(y_true_ft, y_pred_ft, target_names=["Non-tumor", "Tumor"]))

plot_training_curves(history_ft, "Fine Tuning")
plot_confusion_matrix(y_true_ft, y_pred_ft, "Fine Tuning")


print("\n" + "=" * 50)
print("FINAL RESULTS")
print("=" * 50)
print(f"Linear Probing Test Accuracy : {lp_test_acc*100:.2f}%")
print(f"Fine-Tuning Test Accuracy    : {ft_test_acc*100:.2f}%")
print(f"Accuracy Gain                : {(ft_test_acc - lp_test_acc)*100:+.2f}%")
print()
print("Interpretation:")
print(f"Linear probing accuracy of {lp_test_acc*100:.1f}% demonstrates that ViT-B/16 pretrained")
print("on ImageNet encodes transferable visual features applicable to histopathology.")
print("The improvement from fine-tuning confirms a domain gap between natural images")
print("and H&E-stained tissue slides. Closing this gap fully requires domain-specific")
print("pretraining on large-scale pathology datasets, as seen in foundation models")
print("such as UNI and CONCH which achieve 95%+ on PCam via linear probing alone.")
