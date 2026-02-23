# 1. Experimental Environment Setup
# Dependencies: datasets, timm, scikit-learn, matplotlib, seaborn
import subprocess
subprocess.run(["pip", "install", "datasets", "timm", "-q"], check=True)

import os
import random
import copy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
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
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, roc_curve, auc, precision_recall_curve
)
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
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# 2. Dataset Partitioning: 30k/5k/5k Experimental Split
import logging
from datasets import load_dataset, disable_progress_bar

disable_progress_bar()
logging.getLogger("datasets").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

NUM_TRAIN  = 30000
NUM_VAL    = 5000
NUM_TEST   = 5000
IMG_SIZE   = 224
BATCH_SIZE = 64
EMBED_DIM  = 768

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_raw = load_dataset("zacharielegault/PatchCamelyon", split="train")
val_raw   = load_dataset("zacharielegault/PatchCamelyon", split="validation")
test_raw  = load_dataset("zacharielegault/PatchCamelyon", split="test")

train_raw = train_raw.shuffle(seed=SEED)
val_raw   = val_raw.shuffle(seed=SEED)
test_raw  = test_raw.shuffle(seed=SEED)

train_split = train_raw.select(range(NUM_TRAIN))
val_split   = val_raw.select(range(NUM_VAL))
test_split  = test_raw.select(range(NUM_TEST))

train_labels = [ex["label"] for ex in train_split]

print("Dataset loaded successfully.")
print(f"Train samples      : {len(train_split):,}")
print(f"Validation samples : {len(val_split):,}")
print(f"Test samples       : {len(test_split):,}")
print(f"Class distribution :")
print(f"  Class 0          : {train_labels.count(0):,}")
print(f"  Class 1          : {train_labels.count(1):,}")

# 3. Data pipeline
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

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

print(f"Batches -> train: {len(train_loader)} | val: {len(val_loader)} | test: {len(test_loader)}")

# 4. Model Architecture:Frozen ViT-B/16 with Multilayer Perceptron(MLP) Classification Head
import logging

logging.getLogger("timm").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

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

print("Model loaded successfully.")
print(f"Model size           : 346M/346M")
print(f"Total parameters     : {total_params:,}")
print(f"Trainable parameters : {trainable_params:,}")
print(f"Trainable percentage : {100 * trainable_params / total_params:.4f}%")

# 5. Linear probing training pipeline 
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="  train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs     = model(images)
        loss        = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(dim=1) == labels).sum().item()
        total      += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="  eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs     = model(images)
        loss        = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(dim=1) == labels).sum().item()
        total      += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for images, labels in tqdm(loader, desc="  predict", leave=False):
        images  = images.to(device)
        outputs = model(images)
        probs   = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
        preds   = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
        all_probs.extend(probs)
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


NUM_EPOCHS_LP = 6
LR_LP         = 3e-3

class_weights = torch.tensor([1.0, 1.3]).to(device)
criterion_lp  = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
optimizer_lp  = optim.Adam(model.head.parameters(), lr=LR_LP, weight_decay=1e-4)
scheduler_lp  = optim.lr_scheduler.CosineAnnealingLR(optimizer_lp, T_max=NUM_EPOCHS_LP)

history_lp    = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_lp_acc   = 0.0
best_lp_state = None

print("\nLinear Probing Training")
print("=" * 50)

for epoch in range(1, NUM_EPOCHS_LP + 1):
    print(f"\nEpoch {epoch:02d}/{NUM_EPOCHS_LP}")
    tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion_lp, optimizer_lp, device)
    vl_loss, vl_acc = evaluate(model, val_loader, criterion_lp, device)
    scheduler_lp.step()

    history_lp["train_loss"].append(tr_loss)
    history_lp["val_loss"].append(vl_loss)
    history_lp["train_acc"].append(tr_acc)
    history_lp["val_acc"].append(vl_acc)

    print(f"  Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc*100:.2f}%")
    print(f"  Val   Loss: {vl_loss:.4f} | Val   Acc: {vl_acc*100:.2f}%")

    if vl_acc > best_lp_acc:
        best_lp_acc   = vl_acc
        best_lp_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"  Best val acc: {best_lp_acc*100:.2f}%")

model.load_state_dict(best_lp_state)
model.to(device)
print(f"\nBest Validation Accuracy (Linear Probing): {best_lp_acc*100:.2f}%")

# 6. Test Set Evaluation: Linear Probing Model
print("\nEvaluating on test set (Linear Probing)...")
y_true_lp, y_pred_lp, y_prob_lp = get_predictions(model, test_loader, device)
lp_test_acc = accuracy_score(y_true_lp, y_pred_lp)
print(f"Linear Probing Test Accuracy: {lp_test_acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_true_lp, y_pred_lp, target_names=["Non-tumor", "Tumor"]))

# 7. Fine-Tuning with Differential Learning Rates and Final Evaluation
ft_model = copy.deepcopy(model)
ft_model = ft_model.to(device)

for param in ft_model.parameters():
    param.requires_grad = True

NUM_EPOCHS_FT  = 5
FT_LR_BACKBONE = 5e-6
FT_LR_HEAD     = 1e-4

criterion_ft = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
optimizer_ft = optim.Adam([
    {"params": ft_model.patch_embed.parameters(), "lr": FT_LR_BACKBONE},
    {"params": ft_model.blocks.parameters(),      "lr": FT_LR_BACKBONE},
    {"params": ft_model.norm.parameters(),        "lr": FT_LR_BACKBONE},
    {"params": ft_model.head.parameters(),        "lr": FT_LR_HEAD},
], weight_decay=1e-4)

scheduler_ft = optim.lr_scheduler.CosineAnnealingLR(optimizer_ft, T_max=NUM_EPOCHS_FT)

history_ft    = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_ft_acc   = 0.0
best_ft_state = None

print("\nFine-Tuning (differential LR)")
print("=" * 50)
print(f"Backbone LR: {FT_LR_BACKBONE} | Head LR: {FT_LR_HEAD}")

for epoch in range(1, NUM_EPOCHS_FT + 1):
    print(f"\nEpoch {epoch:02d}/{NUM_EPOCHS_FT}")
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

print("\nEvaluating on test set (Fine-Tuning)...")
y_true_ft, y_pred_ft, y_prob_ft = get_predictions(ft_model, test_loader, device)
ft_test_acc = accuracy_score(y_true_ft, y_pred_ft)
print(f"Fine-Tuning Test Accuracy: {ft_test_acc*100:.2f}%")
print("\nClassification Report (Fine-Tuning):")
print(classification_report(y_true_ft, y_pred_ft, target_names=["Non-tumor", "Tumor"]))

# 8. Convergence Analysis of Linear Probe and Fine-Tuned Models
plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {
    "blue":  "#2563EB",
    "red":   "#DC2626",
    "green": "#059669",
    "amber": "#D97706",
    "gray":  "#64748B",
    "light": "#F1F5F9",
}

epochs_lp = range(1, len(history_lp["train_loss"]) + 1)
epochs_ft = range(1, len(history_ft["train_loss"]) + 1)

fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.suptitle("Training Curves — Linear Probing and Fine-Tuning", fontsize=16, fontweight="bold", y=1.01)

axes[0, 0].plot(epochs_lp, history_lp["train_loss"], color=COLORS["blue"],  lw=2.5, marker="o", markersize=4, label="Train")
axes[0, 0].plot(epochs_lp, history_lp["val_loss"],   color=COLORS["red"],   lw=2.5, marker="s", markersize=4, label="Validation")
axes[0, 0].set_title("Linear Probing — Loss", fontweight="bold", fontsize=13)
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("Loss")
axes[0, 0].legend(fontsize=11)
axes[0, 0].grid(True, alpha=0.4)

axes[0, 1].plot(epochs_lp, [a*100 for a in history_lp["train_acc"]], color=COLORS["blue"],  lw=2.5, marker="o", markersize=4, label="Train")
axes[0, 1].plot(epochs_lp, [a*100 for a in history_lp["val_acc"]],   color=COLORS["red"],   lw=2.5, marker="s", markersize=4, label="Validation")
axes[0, 1].axhline(y=best_lp_acc*100, color=COLORS["green"], lw=1.5, ls="--", label=f"Best Val {best_lp_acc*100:.2f}%")
axes[0, 1].set_title("Linear Probing — Accuracy", fontweight="bold", fontsize=13)
axes[0, 1].set_xlabel("Epoch")
axes[0, 1].set_ylabel("Accuracy (%)")
axes[0, 1].set_ylim([75, 100])
axes[0, 1].legend(fontsize=11)
axes[0, 1].grid(True, alpha=0.4)

axes[1, 0].plot(epochs_ft, history_ft["train_loss"], color=COLORS["amber"], lw=2.5, marker="o", markersize=5, label="Train")
axes[1, 0].plot(epochs_ft, history_ft["val_loss"],   color=COLORS["red"],   lw=2.5, marker="s", markersize=5, label="Validation")
axes[1, 0].set_title("Fine-Tuning — Loss", fontweight="bold", fontsize=13)
axes[1, 0].set_xlabel("Epoch")
axes[1, 0].set_ylabel("Loss")
axes[1, 0].legend(fontsize=11)
axes[1, 0].grid(True, alpha=0.4)

axes[1, 1].plot(epochs_ft, [a*100 for a in history_ft["train_acc"]], color=COLORS["amber"], lw=2.5, marker="o", markersize=5, label="Train")
axes[1, 1].plot(epochs_ft, [a*100 for a in history_ft["val_acc"]],   color=COLORS["red"],   lw=2.5, marker="s", markersize=5, label="Validation")
axes[1, 1].axhline(y=best_ft_acc*100, color=COLORS["green"], lw=1.5, ls="--", label=f"Best Val {best_ft_acc*100:.2f}%")
axes[1, 1].set_title("Fine-Tuning — Accuracy", fontweight="bold", fontsize=13)
axes[1, 1].set_xlabel("Epoch")
axes[1, 1].set_ylabel("Accuracy (%)")
axes[1, 1].set_ylim([75, 100])
axes[1, 1].legend(fontsize=11)
axes[1, 1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=200, bbox_inches="tight")
plt.show()

# 9. Confusion Matrix Comparison: Linear Probing vs Fine-Tuning
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Confusion Matrices", fontsize=16, fontweight="bold")

for ax, y_true, y_pred, title in [
    (axes[0], y_true_lp, y_pred_lp, "Linear Probing"),
    (axes[1], y_true_ft, y_pred_ft, "Fine-Tuning"),
]:
    cm   = confusion_matrix(y_true, y_pred)
    cm_n = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    sns.heatmap(cm, annot=False, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Non-tumor", "Tumor"],
                yticklabels=["Non-tumor", "Tumor"],
                linewidths=0.5, linecolor="white",
                cbar_kws={"shrink": 0.8})

    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.38, str(cm[i, j]),
                    ha="center", va="center", fontsize=18, fontweight="bold",
                    color="white" if cm_n[i, j] > 0.6 else "black")
            ax.text(j + 0.5, i + 0.65, f"({cm_n[i,j]*100:.1f}%)",
                    ha="center", va="center", fontsize=11,
                    color="white" if cm_n[i, j] > 0.6 else COLORS["gray"])

    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(title, fontweight="bold", fontsize=14)

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=200, bbox_inches="tight")
plt.show()

# 10. Threshold Independent Performane Analysis(ROC-AUC & PR-AUC)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("ROC Curve and Precision-Recall Curve", fontsize=16, fontweight="bold")

fpr_lp, tpr_lp, _ = roc_curve(y_true_lp, y_prob_lp)
fpr_ft, tpr_ft, _ = roc_curve(y_true_ft, y_prob_ft)
auc_lp = auc(fpr_lp, tpr_lp)
auc_ft = auc(fpr_ft, tpr_ft)

axes[0].plot(fpr_lp, tpr_lp, color=COLORS["blue"],  lw=2.5, label=f"Linear Probing (AUC = {auc_lp:.4f})")
axes[0].plot(fpr_ft, tpr_ft, color=COLORS["amber"], lw=2.5, label=f"Fine-Tuning     (AUC = {auc_ft:.4f})")
axes[0].plot([0, 1], [0, 1], color=COLORS["gray"],  lw=1.5, ls="--", label="Random Classifier")
axes[0].fill_between(fpr_lp, tpr_lp, alpha=0.08, color=COLORS["blue"])
axes[0].fill_between(fpr_ft, tpr_ft, alpha=0.08, color=COLORS["amber"])
axes[0].set_xlabel("False Positive Rate", fontsize=12)
axes[0].set_ylabel("True Positive Rate", fontsize=12)
axes[0].set_title("ROC Curve", fontweight="bold", fontsize=14)
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.4)

prec_lp, rec_lp, _ = precision_recall_curve(y_true_lp, y_prob_lp)
prec_ft, rec_ft, _ = precision_recall_curve(y_true_ft, y_prob_ft)
pr_auc_lp = auc(rec_lp, prec_lp)
pr_auc_ft = auc(rec_ft, prec_ft)

axes[1].plot(rec_lp, prec_lp, color=COLORS["blue"],  lw=2.5, label=f"Linear Probing (AUC = {pr_auc_lp:.4f})")
axes[1].plot(rec_ft, prec_ft, color=COLORS["amber"], lw=2.5, label=f"Fine-Tuning     (AUC = {pr_auc_ft:.4f})")
axes[1].axhline(y=0.5, color=COLORS["gray"], lw=1.5, ls="--", label="Random Classifier")
axes[1].fill_between(rec_lp, prec_lp, alpha=0.08, color=COLORS["blue"])
axes[1].fill_between(rec_ft, prec_ft, alpha=0.08, color=COLORS["amber"])
axes[1].set_xlabel("Recall", fontsize=12)
axes[1].set_ylabel("Precision", fontsize=12)
axes[1].set_title("Precision-Recall Curve", fontweight="bold", fontsize=14)
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("roc_pr_curves.png", dpi=200, bbox_inches="tight")
plt.show()

print(f"Linear Probing ROC-AUC : {auc_lp:.4f}")
print(f"Fine-Tuning    ROC-AUC : {auc_ft:.4f}")

# 11. Comparative Embedding Visualization(PCA Projection)
@torch.no_grad()
def extract_embeddings(model, loader, device, max_samples=1000):
    model.eval()
    embeddings_list = []
    labels_list     = []
    count           = 0
    captured        = {}

    def hook_fn(module, input, output):
        captured["embedding"] = input[0].cpu()

    hook = model.head.register_forward_hook(hook_fn)

    for images, labels in loader:
        if count >= max_samples:
            break
        images    = images.to(device)
        _         = model(images)
        batch_emb = captured["embedding"]
        n         = min(batch_emb.size(0), max_samples - count)
        embeddings_list.append(batch_emb[:n])
        labels_list.extend(labels[:n].numpy())
        count += n

    hook.remove()
    return torch.cat(embeddings_list, dim=0).numpy(), np.array(labels_list)


print("Extracting embeddings (linear probing model)...")
embed_lp, embed_labels_lp = extract_embeddings(model,    test_loader, device, max_samples=1000)
print("Extracting embeddings (fine-tuned model)...")
embed_ft, embed_labels_ft = extract_embeddings(ft_model, test_loader, device, max_samples=1000)

print(f"Embedding shape: {embed_lp.shape}")

pca_lp   = PCA(n_components=2, random_state=SEED)
pca_ft   = PCA(n_components=2, random_state=SEED)
emb2d_lp = pca_lp.fit_transform(embed_lp)
emb2d_ft = pca_ft.fit_transform(embed_ft)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("PCA of ViT-B/16 Embeddings — 1000 Test Samples", fontsize=16, fontweight="bold")

class_colors = {0: "#2563EB", 1: "#DC2626"}
class_names  = {0: "Non-tumor", 1: "Tumor"}

for ax, emb2d, labels, pca_obj, title in [
    (axes[0], emb2d_lp, embed_labels_lp, pca_lp, "Linear Probing Representations"),
    (axes[1], emb2d_ft, embed_labels_ft, pca_ft, "Fine-Tuned Representations"),
]:
    for cls in [0, 1]:
        mask = labels == cls
        ax.scatter(emb2d[mask, 0], emb2d[mask, 1],
                   c=class_colors[cls], label=f"{class_names[cls]} (n={mask.sum()})",
                   alpha=0.55, s=18, edgecolors="none")

    ev = pca_obj.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% variance)", fontsize=12)
    ax.set_title(title, fontweight="bold", fontsize=13)
    ax.legend(fontsize=11, markerscale=2)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("pca_embeddings.png", dpi=200, bbox_inches="tight")
plt.show()

# 12. Multi-Metric Evaluation of Classifiaction Performance
from sklearn.metrics import matthews_corrcoef

def compute_metrics(y_true, y_pred, y_prob):
    cm              = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp  = cm.ravel()
    report          = classification_report(y_true, y_pred, target_names=["Non-tumor", "Tumor"], output_dict=True)
    roc_auc         = auc(*roc_curve(y_true, y_prob)[:2])
    pr_auc          = auc(*precision_recall_curve(y_true, y_prob)[1::-1])
    mcc             = matthews_corrcoef(y_true, y_pred)
    specificity     = tn / (tn + fp)
    sensitivity     = tp / (tp + fn)
    return {
        "Accuracy (%)":           accuracy_score(y_true, y_pred) * 100,
        "Sensitivity/Recall (%)": sensitivity * 100,
        "Specificity (%)":        specificity * 100,
        "Precision (%)":          report["Tumor"]["precision"] * 100,
        "F1 Score (Tumor)":       report["Tumor"]["f1-score"],
        "Macro F1":               report["macro avg"]["f1-score"],
        "ROC-AUC":                roc_auc,
        "PR-AUC":                 pr_auc,
        "MCC":                    mcc,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    }


metrics_lp = compute_metrics(y_true_lp, y_pred_lp, y_prob_lp)
metrics_ft = compute_metrics(y_true_ft, y_pred_ft, y_prob_ft)

print("\n" + "=" * 65)
print(f"{'Metric':<30} {'Linear Probing':>15} {'Fine-Tuning':>15}")
print("=" * 65)
metric_keys = ["Accuracy (%)", "Sensitivity/Recall (%)", "Specificity (%)",
               "Precision (%)", "F1 Score (Tumor)", "Macro F1", "ROC-AUC", "PR-AUC", "MCC"]
for k in metric_keys:
    print(f"  {k:<28} {metrics_lp[k]:>15.4f} {metrics_ft[k]:>15.4f}")
print("=" * 65)
print(f"  {'TP':<28} {metrics_lp['TP']:>15} {metrics_ft['TP']:>15}")
print(f"  {'TN':<28} {metrics_lp['TN']:>15} {metrics_ft['TN']:>15}")
print(f"  {'FP':<28} {metrics_lp['FP']:>15} {metrics_ft['FP']:>15}")
print(f"  {'FN':<28} {metrics_lp['FN']:>15} {metrics_ft['FN']:>15}")
print("=" * 65)

#CELL 13
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Per-Class Metrics Comparison", fontsize=16, fontweight="bold")

display_metrics = ["Accuracy (%)", "Sensitivity/Recall (%)", "Specificity (%)",
                   "Precision (%)", "ROC-AUC", "PR-AUC"]
display_labels  = ["Accuracy", "Sensitivity", "Specificity", "Precision", "ROC-AUC", "PR-AUC"]

lp_vals      = [metrics_lp[k] for k in display_metrics]
ft_vals      = [metrics_ft[k] for k in display_metrics]
lp_vals_norm = [v / 100 if "%" in k else v for k, v in zip(display_metrics, lp_vals)]
ft_vals_norm = [v / 100 if "%" in k else v for k, v in zip(display_metrics, ft_vals)]

x     = np.arange(len(display_labels))
width = 0.35

bars1 = axes[0].bar(x - width/2, lp_vals_norm, width, label="Linear Probing",
                    color=COLORS["blue"], alpha=0.85, edgecolor="white", linewidth=0.8)
bars2 = axes[0].bar(x + width/2, ft_vals_norm, width, label="Fine-Tuning",
                    color=COLORS["amber"], alpha=0.85, edgecolor="white", linewidth=0.8)

for bar in bars1:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                 f"{bar.get_height():.3f}", ha="center", va="bottom",
                 fontsize=9, color=COLORS["blue"], fontweight="bold")
for bar in bars2:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                 f"{bar.get_height():.3f}", ha="center", va="bottom",
                 fontsize=9, color=COLORS["amber"], fontweight="bold")

axes[0].set_xticks(x)
axes[0].set_xticklabels(display_labels, rotation=15, ha="right", fontsize=11)
axes[0].set_ylabel("Score (0-1)", fontsize=12)
axes[0].set_ylim([0.6, 1.05])
axes[0].set_title("All Metrics Comparison", fontweight="bold", fontsize=13)
axes[0].legend(fontsize=11)
axes[0].grid(True, axis="y", alpha=0.4)

gain_vals  = [ft - lp for lp, ft in zip(lp_vals_norm, ft_vals_norm)]
bar_colors = [COLORS["green"] if g >= 0 else COLORS["red"] for g in gain_vals]
bars_gain  = axes[1].bar(x, gain_vals, color=bar_colors,
                         alpha=0.85, edgecolor="white", linewidth=0.8)

for bar, val in zip(bars_gain, gain_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.001 if val >= 0 else bar.get_height() - 0.003,
                 f"{val:+.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

axes[1].axhline(y=0, color="black", lw=1.0)
axes[1].set_xticks(x)
axes[1].set_xticklabels(display_labels, rotation=15, ha="right", fontsize=11)
axes[1].set_ylabel("Gain (Fine-Tuning - Linear Probing)", fontsize=12)
axes[1].set_title("Improvement from Fine-Tuning", fontweight="bold", fontsize=13)
axes[1].grid(True, axis="y", alpha=0.4)

plt.tight_layout()
plt.savefig("metrics_comparison.png", dpi=200, bbox_inches="tight")
plt.show()




