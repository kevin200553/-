import os
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from torchvision.models import resnet18

try:
    from torchvision.models import ResNet18_Weights
    USE_NEW_TORCHVISION = True
except ImportError:
    USE_NEW_TORCHVISION = False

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

# 你的 metadata 中图片编号列叫 isic_id
IMAGE_ID_COL = "isic_id"

# 这里的 label 是我们后面根据 diagnosis_3 构造出来的新标签列
LABEL_COL = "label"

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4

SAVE_DIR = "results_resnet18"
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
# 3. 选择设备
# =========================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("当前使用设备：", device)


# =========================================================
# 4. 自动查找图片路径
# =========================================================

def build_image_path_dict(root_dir):
    """
    自动搜索 DATA_ROOT 下面所有 jpg / jpeg / png 图片。

    返回示例：
    {
        "ISIC_0024306": "E:/data_HAM/HAM10000_images/ISIC_0024306.jpg"
    }
    """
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
# 5. 自定义数据集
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
    transforms.RandomResizedCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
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
# 7. 读取 metadata.csv
# =========================================================

df = pd.read_csv(CSV_PATH)

print("\nCSV 总数量：", len(df))

print("\nCSV 所有列名：")
print(df.columns.tolist())

print("\nCSV 前 5 行：")
print(df.head())


# =========================================================
# 8. 检查必要列
# =========================================================

if IMAGE_ID_COL not in df.columns:
    raise ValueError(
        f"找不到图片编号列：{IMAGE_ID_COL}，请检查 metadata 文件。"
    )

if "diagnosis_1" not in df.columns:
    raise ValueError("找不到 diagnosis_1 列，请检查 metadata 文件。")

if "diagnosis_2" not in df.columns:
    raise ValueError("找不到 diagnosis_2 列，请检查 metadata 文件。")

if "diagnosis_3" not in df.columns:
    raise ValueError("找不到 diagnosis_3 列，请检查 metadata 文件。")


# =========================================================
# 9. 构造最终分类标签 label
# =========================================================
# 优先使用 diagnosis_3，因为它是更具体的疾病类别。
# 但是你的 metadata 中有些 vascular 相关样本 diagnosis_3 可能为空，
# 所以这里用 diagnosis_2 对血管类病变进行补充。

df[LABEL_COL] = df["diagnosis_3"]

vascular_mask = (
    df[LABEL_COL].isna()
    & df["diagnosis_2"].eq("Benign soft tissue proliferations - Vascular")
)

df.loc[vascular_mask, LABEL_COL] = "Vascular lesion"

# 如果还有空标签，就删除
df = df.dropna(subset=[IMAGE_ID_COL, LABEL_COL])

# 转成字符串
df[IMAGE_ID_COL] = df[IMAGE_ID_COL].astype(str)
df[LABEL_COL] = df[LABEL_COL].astype(str)

print("\n去除空值后数据数量：", len(df))

print("\n初始类别分布：")
print(df[LABEL_COL].value_counts())


# =========================================================
# 10. 查找图片，并过滤没有图片的记录
# =========================================================

image_path_dict = build_image_path_dict(DATA_ROOT)

print("\n找到图片数量：", len(image_path_dict))

exists_mask = df[IMAGE_ID_COL].isin(image_path_dict.keys())

missing_count = (~exists_mask).sum()
print("metadata 中找不到对应图片的数量：", missing_count)

if missing_count > 0:
    missing_ids = df.loc[~exists_mask, IMAGE_ID_COL].head(10).tolist()
    print("前 10 个缺失图片 ID：", missing_ids)
    print("将自动删除这些没有对应图片的记录。")

df = df.loc[exists_mask].reset_index(drop=True)

print("\n过滤缺失图片后数据数量：", len(df))

print("\n过滤后类别分布：")
print(df[LABEL_COL].value_counts())


# =========================================================
# 11. 删除样本数过少的类别
# =========================================================
# 因为后面要做 train/val/test 三部分分层划分，
# 如果某个类别样本太少，会导致 train_test_split 报错。
# 这里保留样本数不少于 10 的类别，更稳妥。

MIN_SAMPLES_PER_CLASS = 10

class_counts = df[LABEL_COL].value_counts()
valid_classes = class_counts[class_counts >= MIN_SAMPLES_PER_CLASS].index.tolist()

df = df[df[LABEL_COL].isin(valid_classes)].reset_index(drop=True)

print(f"\n删除样本数少于 {MIN_SAMPLES_PER_CLASS} 的类别后数据数量：", len(df))

print("\n最终类别分布：")
print(df[LABEL_COL].value_counts())


# =========================================================
# 12. 标签编码
# =========================================================

label_names = sorted(df[LABEL_COL].unique())

label_map = {label_name: idx for idx, label_name in enumerate(label_names)}
idx_to_label = {idx: label_name for label_name, idx in label_map.items()}

NUM_CLASSES = len(label_map)

print("\n标签映射：")
print(label_map)

print("\n类别数量：", NUM_CLASSES)


# =========================================================
# 13. 划分训练集、验证集、测试集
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
# 14. 创建 Dataset 和 DataLoader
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

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# =========================================================
# 15. 创建 ResNet18 模型
# =========================================================

if USE_NEW_TORCHVISION:
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
else:
    model = resnet18(pretrained=True)

# 修改最后一层，适配当前类别数
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, NUM_CLASSES)

model = model.to(device)


# =========================================================
# 16. 损失函数和优化器
# =========================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================================================
# 17. 训练一个 epoch
# =========================================================

def train_one_epoch(model, train_loader, criterion, optimizer):
    model.train()

    total_loss = 0.0
    all_labels = []
    all_preds = []

    for images, labels in tqdm(train_loader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        preds = torch.argmax(outputs, dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

    avg_loss = total_loss / len(train_loader.dataset)

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, acc, f1


# =========================================================
# 18. 验证函数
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
# 19. 详细测试函数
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
# 20. 开始训练
# =========================================================

best_val_f1 = -1.0
best_model_path = os.path.join(SAVE_DIR, "best_resnet18.pth")

history = {
    "epoch": [],
    "train_loss": [],
    "train_acc": [],
    "train_f1": [],
    "val_loss": [],
    "val_acc": [],
    "val_precision": [],
    "val_recall": [],
    "val_f1": []
}

for epoch in range(NUM_EPOCHS):
    print(f"\n========== Epoch {epoch + 1}/{NUM_EPOCHS} ==========")

    train_loss, train_acc, train_f1 = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    val_loss, val_acc, val_precision, val_recall, val_f1 = evaluate(
        model,
        val_loader,
        criterion
    )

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
        f"Val F1: {val_f1:.4f}"
    )

    history["epoch"].append(epoch + 1)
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
            "label_col": LABEL_COL
        }, best_model_path)

        print("保存当前最佳模型：", best_model_path)


# =========================================================
# 21. 保存训练日志
# =========================================================

history_df = pd.DataFrame(history)
history_csv_path = os.path.join(SAVE_DIR, "training_history_resnet18.csv")
history_df.to_csv(history_csv_path, index=False, encoding="utf-8-sig")

print("\n训练日志已保存到：", history_csv_path)


# =========================================================
# 22. 绘制训练曲线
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


loss_curve_path = os.path.join(SAVE_DIR, "loss_curve_resnet18.png")
save_curve(
    history["epoch"],
    history["train_loss"],
    history["val_loss"],
    "Epoch",
    "Loss",
    "ResNet18 Training and Validation Loss",
    "Train Loss",
    "Val Loss",
    loss_curve_path
)

acc_curve_path = os.path.join(SAVE_DIR, "accuracy_curve_resnet18.png")
save_curve(
    history["epoch"],
    history["train_acc"],
    history["val_acc"],
    "Epoch",
    "Accuracy",
    "ResNet18 Training and Validation Accuracy",
    "Train Acc",
    "Val Acc",
    acc_curve_path
)

f1_curve_path = os.path.join(SAVE_DIR, "f1_curve_resnet18.png")
save_curve(
    history["epoch"],
    history["train_f1"],
    history["val_f1"],
    "Epoch",
    "Macro F1-score",
    "ResNet18 Training and Validation Macro F1",
    "Train Macro F1",
    "Val Macro F1",
    f1_curve_path
)

print("Loss 曲线已保存到：", loss_curve_path)
print("Accuracy 曲线已保存到：", acc_curve_path)
print("F1 曲线已保存到：", f1_curve_path)


# =========================================================
# 23. 加载最佳模型，在测试集上评估
# =========================================================

print("\n========== 使用最佳模型进行测试 ==========")

checkpoint = torch.load(best_model_path, map_location=device)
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
# 24. 保存测试总体指标
# =========================================================

summary_df = pd.DataFrame({
    "model": ["ResNet18"],
    "label_col": [LABEL_COL],
    "num_classes": [NUM_CLASSES],
    "test_loss": [test_loss],
    "test_acc": [test_acc],
    "test_precision_macro": [test_precision],
    "test_recall_macro": [test_recall],
    "test_f1_macro": [test_f1],
    "test_auc_macro": [test_auc if test_auc is not None else np.nan],
    "best_val_f1": [best_val_f1]
})

summary_csv_path = os.path.join(SAVE_DIR, "test_summary_resnet18.csv")
summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

print("\n测试总体指标已保存到：", summary_csv_path)


# =========================================================
# 25. 保存每个类别的分类报告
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

report_csv_path = os.path.join(SAVE_DIR, "classification_report_resnet18.csv")
report_df.to_csv(report_csv_path, encoding="utf-8-sig")

print("\n每个类别的分类结果：")
print(report_df)

print("\n分类报告已保存到：", report_csv_path)


# =========================================================
# 26. 绘制混淆矩阵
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

plt.title("Confusion Matrix - ResNet18")
plt.tight_layout()

cm_path = os.path.join(SAVE_DIR, "confusion_matrix_resnet18.png")
plt.savefig(cm_path, dpi=300, bbox_inches="tight")
plt.close()

print("\n混淆矩阵已保存到：", cm_path)


# =========================================================
# 27. 保存测试集预测明细
# =========================================================

pred_result_df = pd.DataFrame({
    "true_label_id": y_true,
    "pred_label_id": y_pred,
    "true_label": [idx_to_label[i] for i in y_true],
    "pred_label": [idx_to_label[i] for i in y_pred]
})

for i in range(NUM_CLASSES):
    pred_result_df[f"prob_{idx_to_label[i]}"] = y_prob[:, i]

pred_result_csv_path = os.path.join(SAVE_DIR, "test_prediction_details_resnet18.csv")
pred_result_df.to_csv(pred_result_csv_path, index=False, encoding="utf-8-sig")

print("\n测试集预测明细已保存到：", pred_result_csv_path)


print("\n========== 所有结果已保存完成 ==========")
print("结果文件夹：", SAVE_DIR)