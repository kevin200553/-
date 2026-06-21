# -*- coding: utf-8 -*-
"""
MedViT Pretrained + WeightedRandomSampler + LDAM-DRW
加入功能：
1. WeightedRandomSampler
2. LDAM-DRW
3. AMP 混合精度训练
4. tqdm 训练进度条
5. checkpoint 断点续训
6. Early Stopping 早停
7. 保存训练曲线、分类报告、混淆矩阵、测试集预测详情
"""

import os
import random
import copy
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

import matplotlib.pyplot as plt
from tqdm import tqdm

warnings.filterwarnings("ignore")


# =========================
# 1. 基本配置
# =========================

SEED = 42
NUM_CLASSES = 8
IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 30
LR = 1e-4
WEIGHT_DECAY = 1e-4

# DRW 从第几轮开始启用类别权重
DRW_START_EPOCH = 15

# Windows 下先用 0 最稳，跑通后可以改成 2 或 4
NUM_WORKERS = 0

# 是否使用 AMP 混合精度
USE_AMP = True

# 是否自动从断点继续训练
RESUME_TRAINING = True

# 早停设置
EARLY_STOP_PATIENCE = 8
EARLY_STOP_DELTA = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIN_MEMORY = torch.cuda.is_available()

# ====== 按你的实际路径修改 ======
DATA_ROOT = r"E:\data_HAM"
IMAGE_DIR = r"E:\data_HAM"
METADATA_PATH = r"E:\data_HAM\ham10000_metadata_2026-05-18.csv"
PRETRAIN_PATH = r"E:\data_HAM\pretrained\MedViT_small_im1k.pth"

SAVE_DIR = r"E:\data_HAM\results_medvit_pretrained_wrs_ldam_drw"
os.makedirs(SAVE_DIR, exist_ok=True)

CHECKPOINT_PATH = os.path.join(SAVE_DIR, "last_checkpoint.pth")
BEST_MODEL_PATH = os.path.join(SAVE_DIR, "best_model.pth")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# =========================
# 2. 类别名称
# =========================

CLASS_NAMES = [
    "Basal cell carcinoma",
    "Dermatofibroma",
    "Melanoma, NOS",
    "Nevus",
    "Pigmented benign keratosis",
    "Solar or actinic keratosis",
    "Squamous cell carcinoma, NOS",
    "Vascular lesion"
]

class_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
idx_to_class = {i: name for name, i in class_to_idx.items()}


# =========================
# 3. 数据处理
# =========================

def build_image_map(image_dir):
    """
    根据 isic_id 递归匹配图像路径。
    例如 isic_id = ISIC_0000000，对应图像名一般为 ISIC_0000000.jpg。
    """
    image_map = {}

    for root, _, files in os.walk(image_dir):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                name = os.path.splitext(file)[0]
                image_map[name] = os.path.join(root, file)

    return image_map


def build_label(row):
    """
    标签构建逻辑：
    1. 优先使用 diagnosis_3
    2. 如果 diagnosis_3 为空，且 diagnosis_2 中包含 vascular，则补充为 Vascular lesion
    """
    d3 = row.get("diagnosis_3", None)
    d2 = row.get("diagnosis_2", None)

    if pd.notna(d3) and str(d3).strip() != "":
        return str(d3).strip()

    if pd.notna(d2) and "vascular" in str(d2).lower():
        return "Vascular lesion"

    return None


def load_dataframe():
    print("========== 读取 metadata ==========")

    df = pd.read_csv(METADATA_PATH)
    print("metadata 原始数量:", len(df))

    image_map = build_image_map(IMAGE_DIR)
    print("递归找到图像文件数量:", len(image_map))

    df["label_name"] = df.apply(build_label, axis=1)

    # 只保留 8 类
    df = df[df["label_name"].isin(CLASS_NAMES)].copy()

    # 根据 isic_id 匹配图像路径
    df["image_path"] = df["isic_id"].map(image_map)

    # 删除图像不存在的样本
    df = df[df["image_path"].notna()].copy()

    # 转换为数字标签
    df["label"] = df["label_name"].map(class_to_idx)

    df = df.reset_index(drop=True)

    print("清洗后样本数量:", len(df))
    print("\n类别分布:")
    print(df["label_name"].value_counts())

    return df


# =========================
# 4. Dataset
# =========================

class SkinLesionDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image_path = row["image_path"]
        label = int(row["label"])

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# =========================
# 5. 图像预处理与增强
# =========================

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15,
        hue=0.03
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================
# 6. WeightedRandomSampler
# =========================

def build_weighted_sampler(train_labels):
    """
    WeightedRandomSampler:
    少数类采样概率更高，多数类采样概率更低。
    使用 1/sqrt(n) 比 1/n 更平滑，避免少数类过度采样。
    """
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)

    class_sample_weights = 1.0 / np.sqrt(class_counts)
    sample_weights = class_sample_weights[train_labels]

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )

    return sampler, class_counts


# =========================
# 7. LDAM Loss + DRW
# =========================

class LDAMLoss(nn.Module):
    """
    LDAM Loss:
    样本越少的类别 margin 越大；
    样本越多的类别 margin 越小。
    """

    def __init__(self, class_counts, max_m=0.5, s=30, weight=None):
        super().__init__()

        class_counts = np.array(class_counts, dtype=np.float32)

        margins = 1.0 / np.sqrt(np.sqrt(class_counts))
        margins = margins * (max_m / margins.max())

        self.margins = torch.tensor(margins, dtype=torch.float32)
        self.s = s
        self.weight = weight

    def forward(self, logits, targets):
        margins = self.margins.to(logits.device)

        batch_margins = margins[targets].view(-1, 1)

        one_hot = torch.zeros_like(logits)
        one_hot.scatter_(1, targets.view(-1, 1), 1)

        # 只对真实类别的 logit 减去 margin
        logits_m = logits - one_hot * batch_margins

        loss = F.cross_entropy(
            self.s * logits_m,
            targets,
            weight=self.weight
        )

        return loss


def get_drw_weights(epoch, class_counts, drw_start_epoch=15):
    """
    DRW:
    前期不启用类别权重，让模型先学习稳定特征；
    后期启用类别权重，让模型进一步关注少数类。
    """
    if epoch < drw_start_epoch:
        return None

    class_counts = np.array(class_counts, dtype=np.float32)

    # 与 WRS 联合时，不建议权重过猛，所以用 1/sqrt(n)
    weights = 1.0 / np.sqrt(class_counts)
    weights = weights / weights.mean()

    return torch.tensor(weights, dtype=torch.float32)


# =========================
# 8. Early Stopping
# =========================

class EarlyStopping:
    """
    以验证集 Macro F1 为监控指标。
    如果连续 patience 轮提升小于 delta，则停止训练。
    """

    def __init__(self, patience=8, delta=1e-4):
        self.patience = patience
        self.delta = delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def step(self, score):
        if self.best_score is None:
            self.best_score = score
            return False

        if score < self.best_score + self.delta:
            self.counter += 1
            print(f"EarlyStopping: {self.counter}/{self.patience}")

            if self.counter >= self.patience:
                self.early_stop = True
                return True
        else:
            self.best_score = score
            self.counter = 0

        return False


# =========================
# 9. checkpoint 保存与加载
# =========================

def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    scheduler,
    scaler,
    best_val_f1,
    best_epoch,
    history
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_val_f1": best_val_f1,
        "best_epoch": best_epoch,
        "history": history
    }

    torch.save(checkpoint, path)


def load_checkpoint(path, model, optimizer, scheduler, scaler):
    if not os.path.exists(path):
        print("未找到断点文件，从头开始训练")
        return 1, -1.0, 0, None

    print("========== 加载断点继续训练 ==========")
    print(path)

    checkpoint = torch.load(path, map_location=DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    start_epoch = checkpoint["epoch"] + 1
    best_val_f1 = checkpoint["best_val_f1"]
    best_epoch = checkpoint["best_epoch"]
    history = checkpoint["history"]

    print(f"从 Epoch {start_epoch} 继续训练")
    print(f"当前最佳 Val Macro F1 = {best_val_f1:.4f}, Best Epoch = {best_epoch}")

    return start_epoch, best_val_f1, best_epoch, history


# =========================
# 10. 构建 MedViT-small 模型
# =========================

def build_medvit_model():
    """
    你的 MedViT.py 文件就在 E:\\data_HAM 目录下，
    所以直接从 MedViT.py 中导入 MedViT_small。
    """
    from MedViT import MedViT_small

    model = MedViT_small(num_classes=NUM_CLASSES)

    return model


def load_pretrained_weights(model, pretrained_path):
    """
    加载 MedViT ImageNet 预训练权重。
    如果分类头维度不一致，会自动跳过不匹配的参数。
    """
    if not os.path.exists(pretrained_path):
        print("未找到预训练权重，将使用随机初始化模型:")
        print(pretrained_path)
        return model

    print("========== 加载预训练权重 ==========")
    print(pretrained_path)

    checkpoint = torch.load(pretrained_path, map_location="cpu")

    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model_dict = model.state_dict()
    load_dict = {}

    for k, v in state_dict.items():
        new_k = k.replace("module.", "")

        if new_k in model_dict and model_dict[new_k].shape == v.shape:
            load_dict[new_k] = v

    model_dict.update(load_dict)
    model.load_state_dict(model_dict, strict=True)

    print("成功加载参数数量:", len(load_dict))
    print("模型总参数数量:", len(model_dict))

    return model


# =========================
# 11. 评价函数
# =========================

def evaluate_model(model, dataloader):
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    total_loss = 0.0
    total_num = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        eval_bar = tqdm(
            dataloader,
            desc="Evaluating",
            ncols=100,
            leave=False
        )

        for images, labels in eval_bar:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.cuda.amp.autocast(
                enabled=(USE_AMP and torch.cuda.is_available())
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_num += batch_size

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    acc = accuracy_score(all_labels, all_preds)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    try:
        macro_auc = roc_auc_score(
            all_labels,
            all_probs,
            multi_class="ovr",
            average="macro"
        )
    except Exception:
        macro_auc = 0.0

    avg_loss = total_loss / total_num

    metrics = {
        "loss": avg_loss,
        "acc": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "macro_auc": macro_auc
    }

    return metrics, all_labels, all_preds, all_probs


# =========================
# 12. 绘图函数
# =========================

def plot_curve(history, key, save_path, title):
    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history[f"train_{key}"], label=f"train_{key}")
    plt.plot(history["epoch"], history[f"val_{key}"], label=f"val_{key}")
    plt.xlabel("Epoch")
    plt.ylabel(key)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_confusion_matrix(cm, save_path):
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(NUM_CLASSES)
    plt.xticks(tick_marks, CLASS_NAMES, rotation=45, ha="right")
    plt.yticks(tick_marks, CLASS_NAMES)

    thresh = cm.max() / 2.0

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# =========================
# 13. 主函数
# =========================

def main():
    print("当前设备:", DEVICE)
    print("是否使用 AMP:", USE_AMP and torch.cuda.is_available())

    df = load_dataframe()

    # 70% train, 15% val, 15% test
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=SEED,
        stratify=df["label"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_df["label"]
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print("\n========== 数据集划分 ==========")
    print("训练集:", len(train_df))
    print("验证集:", len(val_df))
    print("测试集:", len(test_df))

    train_labels = train_df["label"].values
    sampler, class_counts = build_weighted_sampler(train_labels)

    print("\n========== 训练集类别数量 ==========")
    for i, count in enumerate(class_counts):
        print(f"{CLASS_NAMES[i]}: {count}")

    train_dataset = SkinLesionDataset(train_df, transform=train_transform)
    val_dataset = SkinLesionDataset(val_df, transform=val_test_transform)
    test_dataset = SkinLesionDataset(test_df, transform=val_test_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    model = build_medvit_model()
    model = load_pretrained_weights(model, PRETRAIN_PATH)
    model = model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=(USE_AMP and torch.cuda.is_available())
    )

    early_stopping = EarlyStopping(
        patience=EARLY_STOP_PATIENCE,
        delta=EARLY_STOP_DELTA
    )

    best_val_f1 = -1.0
    best_epoch = 0
    start_epoch = 1

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "train_macro_precision": [],
        "train_macro_recall": [],
        "train_macro_f1": [],
        "train_macro_auc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_precision": [],
        "val_macro_recall": [],
        "val_macro_f1": [],
        "val_macro_auc": []
    }

    # 断点续训
    if RESUME_TRAINING and os.path.exists(CHECKPOINT_PATH):
        start_epoch, best_val_f1, best_epoch, loaded_history = load_checkpoint(
            CHECKPOINT_PATH,
            model,
            optimizer,
            scheduler,
            scaler
        )

        if loaded_history is not None:
            history = loaded_history

    print("\n========== 开始训练：MedViT Pretrained + WRS + LDAM-DRW ==========")

    for epoch in range(start_epoch, EPOCHS + 1):
        start_time = time.time()

        model.train()

        drw_weights = get_drw_weights(
            epoch=epoch,
            class_counts=class_counts,
            drw_start_epoch=DRW_START_EPOCH
        )

        if drw_weights is not None:
            drw_weights = drw_weights.to(DEVICE)
            print(f"\nEpoch {epoch}: 启用 DRW 类别权重")
        else:
            print(f"\nEpoch {epoch}: 未启用 DRW 类别权重")

        criterion = LDAMLoss(
            class_counts=class_counts,
            max_m=0.5,
            s=30,
            weight=drw_weights
        ).to(DEVICE)

        train_labels_all = []
        train_preds_all = []
        train_probs_all = []

        train_loss_sum = 0.0
        train_num = 0

        train_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{EPOCHS}",
            ncols=100
        )

        for images, labels in train_bar:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(
                enabled=(USE_AMP and torch.cuda.is_available())
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            probs = torch.softmax(logits.detach(), dim=1)
            preds = torch.argmax(probs, dim=1)

            batch_size = images.size(0)
            train_loss_sum += loss.item() * batch_size
            train_num += batch_size

            train_labels_all.extend(labels.cpu().numpy())
            train_preds_all.extend(preds.cpu().numpy())
            train_probs_all.extend(probs.cpu().numpy())

            train_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}"
            })

        scheduler.step()

        train_labels_all = np.array(train_labels_all)
        train_preds_all = np.array(train_preds_all)
        train_probs_all = np.array(train_probs_all)

        train_loss = train_loss_sum / train_num
        train_acc = accuracy_score(train_labels_all, train_preds_all)

        train_p, train_r, train_f1, _ = precision_recall_fscore_support(
            train_labels_all,
            train_preds_all,
            average="macro",
            zero_division=0
        )

        try:
            train_auc = roc_auc_score(
                train_labels_all,
                train_probs_all,
                multi_class="ovr",
                average="macro"
            )
        except Exception:
            train_auc = 0.0

        val_metrics, _, _, _ = evaluate_model(model, val_loader)

        history["epoch"].append(epoch)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_macro_precision"].append(train_p)
        history["train_macro_recall"].append(train_r)
        history["train_macro_f1"].append(train_f1)
        history["train_macro_auc"].append(train_auc)

        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["acc"])
        history["val_macro_precision"].append(val_metrics["macro_precision"])
        history["val_macro_recall"].append(val_metrics["macro_recall"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])
        history["val_macro_auc"].append(val_metrics["macro_auc"])

        elapsed = time.time() - start_time

        print(
            f"Epoch [{epoch}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.4f} "
            f"Train F1: {train_f1:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} "
            f"Val Acc: {val_metrics['acc']:.4f} "
            f"Val F1: {val_metrics['macro_f1']:.4f} "
            f"Val AUC: {val_metrics['macro_auc']:.4f} "
            f"Time: {elapsed:.1f}s"
        )

        # 保存验证集 Macro F1 最优模型
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH
            )

            print(f"保存最优模型：Epoch {best_epoch}, Val Macro F1 = {best_val_f1:.4f}")

        # 每轮保存断点
        save_checkpoint(
            CHECKPOINT_PATH,
            epoch,
            model,
            optimizer,
            scheduler,
            scaler,
            best_val_f1,
            best_epoch,
            history
        )

        # 每轮保存训练历史，防止中途断电丢失
        pd.DataFrame(history).to_csv(
            os.path.join(SAVE_DIR, "training_history_medvit_pretrained_wrs_ldam_drw.csv"),
            index=False,
            encoding="utf-8-sig"
        )

        # 早停判断
        if early_stopping.step(val_metrics["macro_f1"]):
            print("验证集 Macro F1 连续多轮未明显提升，触发早停")
            break

    print("\n========== 训练完成 ==========")
    print("最佳 Epoch:", best_epoch)
    print("最佳 Val Macro F1:", best_val_f1)

    # 保存最终训练历史
    history_df = pd.DataFrame(history)
    history_df.to_csv(
        os.path.join(SAVE_DIR, "training_history_medvit_pretrained_wrs_ldam_drw.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # 绘制曲线
    if len(history["epoch"]) > 0:
        plot_curve(
            history,
            "loss",
            os.path.join(SAVE_DIR, "loss_curve_medvit_pretrained_wrs_ldam_drw.png"),
            "Loss Curve"
        )

        plot_curve(
            history,
            "acc",
            os.path.join(SAVE_DIR, "accuracy_curve_medvit_pretrained_wrs_ldam_drw.png"),
            "Accuracy Curve"
        )

        plot_curve(
            history,
            "macro_f1",
            os.path.join(SAVE_DIR, "f1_curve_medvit_pretrained_wrs_ldam_drw.png"),
            "Macro F1 Curve"
        )

    # =========================
    # 测试集评估
    # =========================

    print("\n========== 测试集评估 ==========")

    if os.path.exists(BEST_MODEL_PATH):
        print("加载最佳模型:", BEST_MODEL_PATH)
        model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
    else:
        print("未找到最佳模型，使用当前模型进行测试")

    test_metrics, y_true, y_pred, y_prob = evaluate_model(model, test_loader)

    print("Test Metrics:")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    summary_df = pd.DataFrame([{
        "model": "MedViT Pretrained + WRS + LDAM-DRW",
        "best_epoch": best_epoch,
        "test_loss": test_metrics["loss"],
        "test_acc": test_metrics["acc"],
        "test_macro_precision": test_metrics["macro_precision"],
        "test_macro_recall": test_metrics["macro_recall"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_macro_auc": test_metrics["macro_auc"]
    }])

    summary_df.to_csv(
        os.path.join(SAVE_DIR, "test_summary_medvit_pretrained_wrs_ldam_drw.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    # 分类报告
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        os.path.join(SAVE_DIR, "classification_report_medvit_pretrained_wrs_ldam_drw.csv"),
        encoding="utf-8-sig"
    )

    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)

    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        os.path.join(SAVE_DIR, "confusion_matrix_medvit_pretrained_wrs_ldam_drw.csv"),
        encoding="utf-8-sig"
    )

    plot_confusion_matrix(
        cm,
        os.path.join(SAVE_DIR, "confusion_matrix_medvit_pretrained_wrs_ldam_drw.png")
    )

    # 保存测试集预测详情
    pred_detail_df = test_df.copy()
    pred_detail_df["true_label"] = y_true
    pred_detail_df["pred_label"] = y_pred
    pred_detail_df["true_name"] = [idx_to_class[i] for i in y_true]
    pred_detail_df["pred_name"] = [idx_to_class[i] for i in y_pred]

    for i, name in enumerate(CLASS_NAMES):
        pred_detail_df[f"prob_{name}"] = y_prob[:, i]

    pred_detail_df.to_csv(
        os.path.join(SAVE_DIR, "test_prediction_details_medvit_pretrained_wrs_ldam_drw.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("\n结果已保存到:")
    print(SAVE_DIR)


if __name__ == "__main__":
    main()