import os
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from torchvision import transforms
from torchvision.models import resnet18

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)

import matplotlib.pyplot as plt
from tqdm import tqdm


# =========================================================
# 1. 基本配置
# =========================================================

DATA_ROOT = r"E:\data_HAM"
CSV_PATH = os.path.join(DATA_ROOT, "ham10000_metadata_2026-05-18.csv")

IMAGE_ID_COL = "isic_id"
LABEL_COL = "label"

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0

MIN_SAMPLES_PER_CLASS = 10

USE_AMP = True
RESUME_TRAINING = True

# 是否使用 ImageNet 预训练 ResNet18
USE_PRETRAINED_RESNET = True

# 类别感知遗忘门参数
FORGET_P_MIN = 0.05
FORGET_P_MAX = 0.35

SAVE_DIR = "results_resnet18_weighted_ce_sampler_forget_gate"
os.makedirs(SAVE_DIR, exist_ok=True)


# =========================================================
# 2. 固定随机种子
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(42)


# =========================================================
# 3. 设备设置
# =========================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("当前使用设备：", device)

if device.type == "cuda":
    torch.backends.cudnn.benchmark = True


# =========================================================
# 4. 自动查找图片路径
# =========================================================

def build_image_path_dict(root_dir):
    image_path_dict = {}
    valid_exts = [".jpg", ".jpeg", ".png"]

    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()

            if ext in valid_exts:
                image_id = os.path.splitext(filename)[0]
                image_path = os.path.join(dirpath, filename)
                image_path_dict[image_id] = image_path

    return image_path_dict


# =========================================================
# 5. Dataset
# =========================================================

class HAM10000Dataset(Dataset):
    def __init__(self, dataframe, image_path_dict, label_map, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_path_dict = image_path_dict
        self.label_map = label_map
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_id = row[IMAGE_ID_COL]
        label_name = row[LABEL_COL]

        image_path = self.image_path_dict[image_id]
        image = Image.open(image_path).convert("RGB")

        label = self.label_map[label_name]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# =========================================================
# 6. 数据增强与预处理
# =========================================================

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),

    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.8, 1.0),
        ratio=(0.9, 1.1)
    ),

    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),

    transforms.RandomRotation(degrees=15),

    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1,
        saturation=0.1,
        hue=0.02
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================================================
# 7. 类别感知遗忘门
# =========================================================

class ClassAwareForgetGate(nn.Module):
    """
    类别感知遗忘门：
    多数类样本数量多，遗忘概率更大；
    少数类样本数量少，遗忘概率更小。

    注意：
    训练阶段使用 labels 控制遗忘概率；
    验证和测试阶段不使用 labels，遗忘门自动关闭。
    """

    def __init__(self, class_counts, idx_to_label, p_min=0.05, p_max=0.35):
        super().__init__()

        counts = torch.tensor(class_counts, dtype=torch.float32)
        log_counts = torch.log(counts)

        forget_probs = p_min + (p_max - p_min) * (
            (log_counts - log_counts.min()) /
            (log_counts.max() - log_counts.min() + 1e-8)
        )

        self.register_buffer("forget_probs", forget_probs)

        print("\n类别感知遗忘概率：")
        for i, p in enumerate(forget_probs):
            print(f"{idx_to_label[i]}: forget probability = {p.item():.4f}")

    def forward(self, features, labels=None):
        if not self.training or labels is None:
            return features

        probs = self.forget_probs[labels].view(-1, 1)
        keep_probs = 1.0 - probs

        mask = torch.bernoulli(torch.ones_like(features) * keep_probs)

        # 保持特征期望不变，类似 Dropout 的缩放方式
        features = features * mask / keep_probs

        return features


# =========================================================
# 8. 带类别感知遗忘门的 ResNet18
# =========================================================

class ResNet18WithForgetGate(nn.Module):
    def __init__(
        self,
        num_classes,
        class_counts,
        idx_to_label,
        pretrained=True,
        p_min=0.05,
        p_max=0.35
    ):
        super().__init__()

        if pretrained:
            try:
                from torchvision.models import ResNet18_Weights
                self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
                print("\n使用 ImageNet 预训练 ResNet18")
            except Exception:
                self.backbone = resnet18(pretrained=True)
                print("\n使用 ImageNet 预训练 ResNet18")
        else:
            self.backbone = resnet18(weights=None)
            print("\n使用未预训练 ResNet18")

        in_features = self.backbone.fc.in_features

        # 去掉原来的 fc，保留特征提取部分
        self.backbone.fc = nn.Identity()

        self.forget_gate = ClassAwareForgetGate(
            class_counts=class_counts,
            idx_to_label=idx_to_label,
            p_min=p_min,
            p_max=p_max
        )

        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x, labels=None):
        features = self.backbone(x)

        # 训练阶段传入 labels，启用类别感知遗忘；
        # 验证/测试阶段不传 labels，遗忘门关闭。
        features = self.forget_gate(features, labels)

        logits = self.classifier(features)

        return logits


# =========================================================
# 9. 读取 metadata
# =========================================================

df = pd.read_csv(CSV_PATH)

print("\nCSV 总数量：", len(df))

print("\nCSV 所有列名：")
print(df.columns.tolist())

required_cols = [
    IMAGE_ID_COL,
    "diagnosis_1",
    "diagnosis_2",
    "diagnosis_3"
]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"找不到必要列：{col}，请检查 metadata 文件。")


# =========================================================
# 10. 构造最终标签
# =========================================================

df[LABEL_COL] = df["diagnosis_3"]

vascular_mask = (
    df[LABEL_COL].isna()
    & df["diagnosis_2"].astype(str).str.contains("Vascular", case=False, na=False)
)

df.loc[vascular_mask, LABEL_COL] = "Vascular lesion"

df = df.dropna(subset=[IMAGE_ID_COL, LABEL_COL]).reset_index(drop=True)

df[IMAGE_ID_COL] = df[IMAGE_ID_COL].astype(str)
df[LABEL_COL] = df[LABEL_COL].astype(str)

print("\n去除空标签后数据数量：", len(df))

print("\n初始类别分布：")
print(df[LABEL_COL].value_counts())


# =========================================================
# 11. 查找图片并过滤缺失图片
# =========================================================

image_path_dict = build_image_path_dict(DATA_ROOT)

print("\n找到图片数量：", len(image_path_dict))

exists_mask = df[IMAGE_ID_COL].isin(image_path_dict.keys())
missing_count = (~exists_mask).sum()

print("metadata 中找不到对应图片的数量：", missing_count)

if missing_count > 0:
    print("前 10 个缺失图片 ID：")
    print(df.loc[~exists_mask, IMAGE_ID_COL].head(10).tolist())
    print("将自动删除这些记录。")

df = df.loc[exists_mask].reset_index(drop=True)

print("\n过滤缺失图片后数据数量：", len(df))


# =========================================================
# 12. 删除样本数过少类别
# =========================================================

class_counts_all = df[LABEL_COL].value_counts()
valid_classes = class_counts_all[class_counts_all >= MIN_SAMPLES_PER_CLASS].index.tolist()

df = df[df[LABEL_COL].isin(valid_classes)].reset_index(drop=True)

print(f"\n删除样本数少于 {MIN_SAMPLES_PER_CLASS} 的类别后数据数量：", len(df))

print("\n最终类别分布：")
print(df[LABEL_COL].value_counts())


# =========================================================
# 13. 标签编码
# =========================================================

label_names = sorted(df[LABEL_COL].unique())

label_map = {label_name: idx for idx, label_name in enumerate(label_names)}
idx_to_label = {idx: label_name for label_name, idx in label_map.items()}

NUM_CLASSES = len(label_map)

print("\n标签映射：")
print(label_map)

print("\n类别数量：", NUM_CLASSES)


# =========================================================
# 14. 划分训练集 / 验证集 / 测试集
# =========================================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.3,
    random_state=42,
    stratify=df[LABEL_COL]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    stratify=temp_df[LABEL_COL]
)

print("\n训练集数量：", len(train_df))
print("验证集数量：", len(val_df))
print("测试集数量：", len(test_df))

print("\n训练集类别分布：")
print(train_df[LABEL_COL].value_counts())

print("\n验证集类别分布：")
print(val_df[LABEL_COL].value_counts())

print("\n测试集类别分布：")
print(test_df[LABEL_COL].value_counts())


# =========================================================
# 15. 计算 Weighted CE 类别权重
# =========================================================

def get_sqrt_class_weights(train_dataframe, label_map):
    labels = train_dataframe[LABEL_COL].map(label_map).values
    class_counts = np.bincount(labels, minlength=len(label_map))

    print("\n训练集每类样本数量：")
    for idx, count in enumerate(class_counts):
        print(f"{idx_to_label[idx]}: {count}")

    class_weights = 1.0 / np.sqrt(class_counts)

    # 归一化，使平均权重大约为 1
    class_weights = class_weights / class_weights.mean()

    return torch.tensor(class_weights, dtype=torch.float32), class_counts


class_weights, train_class_counts = get_sqrt_class_weights(train_df, label_map)
class_weights = class_weights.to(device)

print("\nWeighted CE 类别权重：")
print(class_weights)


# =========================================================
# 16. WeightedRandomSampler
# =========================================================

def build_weighted_sampler(train_dataframe, label_map):
    labels = train_dataframe[LABEL_COL].map(label_map).values
    class_counts = np.bincount(labels, minlength=len(label_map))

    # 温和采样权重：1 / sqrt(class_count)
    class_weights_np = 1.0 / np.sqrt(class_counts)
    sample_weights = class_weights_np[labels]

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )

    return sampler


train_sampler = build_weighted_sampler(train_df, label_map)


# =========================================================
# 17. DataLoader
# =========================================================

train_dataset = HAM10000Dataset(
    dataframe=train_df,
    image_path_dict=image_path_dict,
    label_map=label_map,
    transform=train_transform
)

val_dataset = HAM10000Dataset(
    dataframe=val_df,
    image_path_dict=image_path_dict,
    label_map=label_map,
    transform=test_transform
)

test_dataset = HAM10000Dataset(
    dataframe=test_df,
    image_path_dict=image_path_dict,
    label_map=label_map,
    transform=test_transform
)

pin_memory = True if device.type == "cuda" else False

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=train_sampler,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory
)


# =========================================================
# 18. 创建模型
# =========================================================

model = ResNet18WithForgetGate(
    num_classes=NUM_CLASSES,
    class_counts=train_class_counts,
    idx_to_label=idx_to_label,
    pretrained=USE_PRETRAINED_RESNET,
    p_min=FORGET_P_MIN,
    p_max=FORGET_P_MAX
)

model = model.to(device)

print("\n模型创建完成：ResNet18 + Weighted CE + Sampler + Class-aware Forget Gate")


# =========================================================
# 19. 损失函数、优化器、学习率调度器、AMP
# =========================================================

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=NUM_EPOCHS
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(USE_AMP and device.type == "cuda")
)


# =========================================================
# 20. 兼容加载模型
# =========================================================

def safe_torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# =========================================================
# 21. 训练一个 epoch
# =========================================================

def train_one_epoch(model, train_loader, criterion, optimizer, scaler):
    model.train()

    total_loss = 0.0
    all_labels = []
    all_preds = []

    for images, labels in tqdm(train_loader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        with torch.amp.autocast(
            "cuda",
            enabled=(USE_AMP and device.type == "cuda")
        ):
            # 训练阶段传入 labels，启用类别感知遗忘门
            outputs = model(images, labels)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)

        preds = torch.argmax(outputs.detach(), dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

    avg_loss = total_loss / len(train_loader.dataset)

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, acc, f1


# =========================================================
# 22. 验证函数
# =========================================================

def evaluate(model, data_loader, criterion):
    model.eval()

    total_loss = 0.0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            # 验证阶段不传 labels，遗忘门关闭
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            preds = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    avg_loss = total_loss / len(data_loader.dataset)

    acc = accuracy_score(all_labels, all_preds)

    precision = precision_score(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_preds,
        average="macro"
    )

    return avg_loss, acc, precision, recall, f1


# =========================================================
# 23. 详细测试函数
# =========================================================

def evaluate_with_details(model, data_loader, criterion):
    model.eval()

    total_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Detailed Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            # 测试阶段不传 labels，遗忘门关闭
            outputs = model(images)
            loss = criterion(outputs, labels)

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)

            total_loss += loss.item() * images.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(data_loader.dataset)

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    acc = accuracy_score(all_labels, all_preds)

    precision = precision_score(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_preds,
        average="macro"
    )

    try:
        auc = roc_auc_score(
            all_labels,
            all_probs,
            labels=list(range(NUM_CLASSES)),
            multi_class="ovr",
            average="macro"
        )
    except ValueError:
        auc = None

    return avg_loss, acc, precision, recall, f1, auc, all_labels, all_preds, all_probs


# =========================================================
# 24. 开始训练：支持断点续训
# =========================================================

best_val_f1 = -1.0

best_model_path = os.path.join(
    SAVE_DIR,
    "best_resnet18_weighted_ce_sampler_forget_gate.pth"
)

last_checkpoint_path = os.path.join(
    SAVE_DIR,
    "last_checkpoint_resnet18_weighted_ce_sampler_forget_gate.pth"
)

history = {
    "epoch": [],
    "lr": [],
    "train_loss": [],
    "train_acc": [],
    "train_f1": [],
    "val_loss": [],
    "val_acc": [],
    "val_precision": [],
    "val_recall": [],
    "val_f1": []
}

start_epoch = 0

if RESUME_TRAINING and os.path.exists(last_checkpoint_path):
    print("\n检测到断点文件，正在继续训练：")
    print(last_checkpoint_path)

    checkpoint = safe_torch_load(last_checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    start_epoch = checkpoint["epoch"] + 1
    best_val_f1 = checkpoint["best_val_f1"]
    history = checkpoint["history"]

    print(f"已恢复到第 {start_epoch + 1} 个 epoch")
    print(f"当前 best_val_f1 = {best_val_f1:.4f}")

else:
    print("\n没有检测到断点文件，将从头开始训练。")


for epoch in range(start_epoch, NUM_EPOCHS):
    print(f"\n========== Epoch {epoch + 1}/{NUM_EPOCHS} ==========")

    current_lr = optimizer.param_groups[0]["lr"]

    train_loss, train_acc, train_f1 = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        scaler
    )

    val_loss, val_acc, val_precision, val_recall, val_f1 = evaluate(
        model,
        val_loader,
        criterion
    )

    scheduler.step()

    print(
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Train F1: {train_f1:.4f}"
    )

    print(
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f} | "
        f"Val Precision: {val_precision:.4f} | "
        f"Val Recall: {val_recall:.4f} | "
        f"Val F1: {val_f1:.4f} | "
        f"LR: {current_lr:.8f}"
    )

    history["epoch"].append(epoch + 1)
    history["lr"].append(current_lr)
    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["train_f1"].append(train_f1)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["val_precision"].append(val_precision)
    history["val_recall"].append(val_recall)
    history["val_f1"].append(val_f1)

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1

        torch.save({
            "model_state_dict": model.state_dict(),
            "label_map": label_map,
            "idx_to_label": idx_to_label,
            "best_val_f1": best_val_f1,
            "image_id_col": IMAGE_ID_COL,
            "label_col": LABEL_COL,
            "loss": "WeightedCrossEntropyLoss",
            "class_weight_strategy": "1 / sqrt(class_count)",
            "sampler": "WeightedRandomSampler with 1 / sqrt(class_count)",
            "forget_gate": "ClassAwareForgetGate",
            "forget_p_min": FORGET_P_MIN,
            "forget_p_max": FORGET_P_MAX,
            "model": "ResNet18",
            "pretrained": USE_PRETRAINED_RESNET
        }, best_model_path)

        print("保存当前最佳模型：", best_model_path)

    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_f1": best_val_f1,
        "history": history,
        "label_map": label_map,
        "idx_to_label": idx_to_label,
        "loss": "WeightedCrossEntropyLoss",
        "class_weight_strategy": "1 / sqrt(class_count)",
        "sampler": "WeightedRandomSampler with 1 / sqrt(class_count)",
        "forget_gate": "ClassAwareForgetGate",
        "forget_p_min": FORGET_P_MIN,
        "forget_p_max": FORGET_P_MAX,
        "model": "ResNet18",
        "pretrained": USE_PRETRAINED_RESNET
    }, last_checkpoint_path)

    print("保存断点文件：", last_checkpoint_path)


# =========================================================
# 25. 保存训练日志
# =========================================================

history_df = pd.DataFrame(history)

history_csv_path = os.path.join(
    SAVE_DIR,
    "training_history_resnet18_weighted_ce_sampler_forget_gate.csv"
)

history_df.to_csv(history_csv_path, index=False, encoding="utf-8-sig")

print("\n训练日志已保存到：", history_csv_path)


# =========================================================
# 26. 绘制训练曲线
# =========================================================

def save_curve(x, y1, y2, xlabel, ylabel, title, label1, label2, save_path):
    plt.figure(figsize=(8, 5))
    plt.plot(x, y1, marker="o", label=label1)
    plt.plot(x, y2, marker="o", label=label2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


loss_curve_path = os.path.join(
    SAVE_DIR,
    "loss_curve_resnet18_weighted_ce_sampler_forget_gate.png"
)

save_curve(
    history["epoch"],
    history["train_loss"],
    history["val_loss"],
    "Epoch",
    "Loss",
    "ResNet18 + Weighted CE + Sampler + Forget Gate Loss",
    "Train Loss",
    "Val Loss",
    loss_curve_path
)


acc_curve_path = os.path.join(
    SAVE_DIR,
    "accuracy_curve_resnet18_weighted_ce_sampler_forget_gate.png"
)

save_curve(
    history["epoch"],
    history["train_acc"],
    history["val_acc"],
    "Epoch",
    "Accuracy",
    "ResNet18 + Weighted CE + Sampler + Forget Gate Accuracy",
    "Train Acc",
    "Val Acc",
    acc_curve_path
)


f1_curve_path = os.path.join(
    SAVE_DIR,
    "f1_curve_resnet18_weighted_ce_sampler_forget_gate.png"
)

save_curve(
    history["epoch"],
    history["train_f1"],
    history["val_f1"],
    "Epoch",
    "Macro F1-score",
    "ResNet18 + Weighted CE + Sampler + Forget Gate Macro F1",
    "Train Macro F1",
    "Val Macro F1",
    f1_curve_path
)

print("Loss 曲线已保存到：", loss_curve_path)
print("Accuracy 曲线已保存到：", acc_curve_path)
print("F1 曲线已保存到：", f1_curve_path)


# =========================================================
# 27. 加载最佳模型，在测试集上评估
# =========================================================

print("\n========== 使用最佳模型进行测试 ==========")

checkpoint = safe_torch_load(best_model_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])

test_loss, test_acc, test_precision, test_recall, test_f1, test_auc, y_true, y_pred, y_prob = evaluate_with_details(
    model,
    test_loader,
    criterion
)

print("\n最终测试结果：")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Acc: {test_acc:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test F1: {test_f1:.4f}")

if test_auc is not None:
    print(f"Test Macro AUC: {test_auc:.4f}")
else:
    print("Test Macro AUC: 无法计算，可能是测试集中某些类别缺失。")

print("\n标签对应关系：")
print(label_map)


# =========================================================
# 28. 保存测试总体指标
# =========================================================

summary_df = pd.DataFrame({
    "model": ["ResNet18 + Weighted CE + WeightedRandomSampler + ClassAwareForgetGate"],
    "pretrained": [USE_PRETRAINED_RESNET],
    "label_col": [LABEL_COL],
    "num_classes": [NUM_CLASSES],
    "loss": ["WeightedCrossEntropyLoss"],
    "class_weight_strategy": ["1 / sqrt(class_count)"],
    "sampler": ["WeightedRandomSampler with 1 / sqrt(class_count)"],
    "forget_gate": ["ClassAwareForgetGate"],
    "forget_p_min": [FORGET_P_MIN],
    "forget_p_max": [FORGET_P_MAX],
    "test_loss": [test_loss],
    "test_acc": [test_acc],
    "test_precision_macro": [test_precision],
    "test_recall_macro": [test_recall],
    "test_f1_macro": [test_f1],
    "test_auc_macro": [test_auc if test_auc is not None else np.nan],
    "best_val_f1": [best_val_f1]
})

summary_csv_path = os.path.join(
    SAVE_DIR,
    "test_summary_resnet18_weighted_ce_sampler_forget_gate.csv"
)

summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

print("\n测试总体指标已保存到：", summary_csv_path)


# =========================================================
# 29. 保存分类报告
# =========================================================

target_names = [idx_to_label[i] for i in range(NUM_CLASSES)]

report_dict = classification_report(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=target_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

report_csv_path = os.path.join(
    SAVE_DIR,
    "classification_report_resnet18_weighted_ce_sampler_forget_gate.csv"
)

report_df.to_csv(report_csv_path, encoding="utf-8-sig")

print("\n每个类别的分类结果：")
print(report_df)

print("\n分类报告已保存到：", report_csv_path)


# =========================================================
# 30. 绘制混淆矩阵
# =========================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

fig, ax = plt.subplots(figsize=(10, 10))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=target_names
)

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    xticks_rotation=45
)

plt.title("Confusion Matrix - ResNet18 + Weighted CE + Sampler + Forget Gate")
plt.tight_layout()

cm_path = os.path.join(
    SAVE_DIR,
    "confusion_matrix_resnet18_weighted_ce_sampler_forget_gate.png"
)

plt.savefig(cm_path, dpi=300, bbox_inches="tight")
plt.close()

print("\n混淆矩阵已保存到：", cm_path)


# =========================================================
# 31. 保存预测明细
# =========================================================

pred_result_df = pd.DataFrame({
    "true_label_id": y_true,
    "pred_label_id": y_pred,
    "true_label": [idx_to_label[i] for i in y_true],
    "pred_label": [idx_to_label[i] for i in y_pred]
})

for i in range(NUM_CLASSES):
    pred_result_df[f"prob_{idx_to_label[i]}"] = y_prob[:, i]

pred_result_csv_path = os.path.join(
    SAVE_DIR,
    "test_prediction_details_resnet18_weighted_ce_sampler_forget_gate.csv"
)

pred_result_df.to_csv(pred_result_csv_path, index=False, encoding="utf-8-sig")

print("\n测试集预测明细已保存到：", pred_result_csv_path)

print("\n========== 所有结果已保存完成 ==========")
print("结果文件夹：", SAVE_DIR)