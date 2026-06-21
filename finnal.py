import os
import sys
import re
import random

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt
from tqdm import tqdm

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# =========================================================
# 1. 基本配置
# =========================================================

DATA_ROOT = r"E:\data_HAM"
CSV_PATH = os.path.join(DATA_ROOT, "ham10000_metadata_2026-05-18.csv")

# 这里加载你实验 5 训练好的最终模型
BEST_MODEL_PATH = r"E:\data_HAM\results_medvit_focal_aug\best_medvit_focal_aug.pth"

IMAGE_ID_COL = "isic_id"
LABEL_COL = "label"

IMAGE_SIZE = 224
BATCH_SIZE = 1
NUM_WORKERS = 0

MIN_SAMPLES_PER_CLASS = 10

# 生成多少张 Grad-CAM 图片
NUM_GRADCAM_IMAGES = 30

SAVE_DIR = r"E:\data_HAM\results_gradcam_medvit_focal_aug"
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

torch.backends.cudnn.benchmark = True


# =========================================================
# 4. 正确导入 MedViT_small
# =========================================================
# 注意：
# 这版不使用 importlib.util.spec_from_file_location，
# 避免 timm 的 @register_model 触发 KeyError: 'medvit_module'

def import_medvit_small():
    """
    支持两种结构：

    结构一：
    E:\\data_HAM
    ├── finnal.py
    ├── MedViT.py

    结构二：
    E:\\data_HAM
    ├── finnal.py
    ├── MedViT
    │   ├── MedViT.py
    │   └── utils.py
    """

    current_dir = os.path.dirname(os.path.abspath(__file__))

    candidate_dirs = [
        current_dir,
        os.path.join(current_dir, "MedViT")
    ]

    for medvit_dir in candidate_dirs:
        medvit_file = os.path.join(medvit_dir, "MedViT.py")

        if os.path.exists(medvit_file):
            print("检测到 MedViT.py：", medvit_file)

            if medvit_dir not in sys.path:
                sys.path.insert(0, medvit_dir)

            try:
                from MedViT import MedViT_small
                print("成功导入 MedViT_small")
                return MedViT_small

            except ImportError as e:
                print("找到 MedViT.py，但导入 MedViT_small 失败：")
                print(e)

    raise ImportError(
        "没有找到 MedViT_small。\n"
        "请确认 MedViT.py 已经放在 finnal.py 同级目录，"
        "或者放在 E:\\data_HAM\\MedViT\\MedViT.py。"
    )


MedViT_small = import_medvit_small()


# =========================================================
# 5. 兼容不同 PyTorch 版本加载模型
# =========================================================

def safe_torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def clean_state_dict(state_dict):
    """
    如果模型是 DataParallel 保存的，key 可能带 module. 前缀。
    这里统一去掉。
    """
    new_state_dict = {}

    for k, v in state_dict.items():
        if k.startswith("module."):
            new_key = k.replace("module.", "", 1)
        else:
            new_key = k

        new_state_dict[new_key] = v

    return new_state_dict


# =========================================================
# 6. 自动查找图片路径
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
# 7. 自定义 Dataset
# =========================================================

class HAM10000GradCAMDataset(Dataset):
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
            image_tensor = self.transform(image)
        else:
            image_tensor = image

        return image_tensor, label, image_id, image_path


# =========================================================
# 8. 测试集预处理
# =========================================================

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================================================
# 9. 读取 metadata，并构造 label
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


# 使用 diagnosis_3 作为细分类标签
df[LABEL_COL] = df["diagnosis_3"]

# 血管类样本 diagnosis_3 可能为空，用 diagnosis_2 补充
vascular_mask = (
    df[LABEL_COL].isna()
    & df["diagnosis_2"].astype(str).str.contains("Vascular", case=False, na=False)
)

df.loc[vascular_mask, LABEL_COL] = "Vascular lesion"

# 删除空标签
df = df.dropna(subset=[IMAGE_ID_COL, LABEL_COL]).reset_index(drop=True)

df[IMAGE_ID_COL] = df[IMAGE_ID_COL].astype(str)
df[LABEL_COL] = df[LABEL_COL].astype(str)

print("\n去除空标签后数据数量：", len(df))

print("\n初始类别分布：")
print(df[LABEL_COL].value_counts())


# =========================================================
# 10. 查找图片并过滤缺失图片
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


# =========================================================
# 11. 删除样本数太少的类别
# =========================================================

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

print("\n根据 metadata 构造的标签映射：")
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

print("\n测试集数量：", len(test_df))

print("\n测试集类别分布：")
print(test_df[LABEL_COL].value_counts())


# =========================================================
# 14. 加载训练好的最终模型
# =========================================================

if not os.path.exists(BEST_MODEL_PATH):
    raise FileNotFoundError(
        f"找不到模型文件：{BEST_MODEL_PATH}\n"
        "请确认你已经训练过实验 5，并生成 best_medvit_focal_aug.pth。"
    )

checkpoint = safe_torch_load(BEST_MODEL_PATH, map_location=device)

# 优先使用 checkpoint 中保存的 label_map，避免标签顺序不一致
if "label_map" in checkpoint:
    label_map = checkpoint["label_map"]
    label_map = {str(k): int(v) for k, v in label_map.items()}

    idx_to_label = {int(v): str(k) for k, v in label_map.items()}
    NUM_CLASSES = len(label_map)

    # 只保留模型支持的类别
    test_df = test_df[test_df[LABEL_COL].isin(label_map.keys())].reset_index(drop=True)

print("\n模型使用的类别数量：", NUM_CLASSES)

print("\n模型使用的标签映射：")
print(label_map)

model = MedViT_small(num_classes=NUM_CLASSES)

state_dict = checkpoint["model_state_dict"]
state_dict = clean_state_dict(state_dict)

model.load_state_dict(state_dict, strict=True)

model = model.to(device)
model.eval()

print("\n模型加载成功：", BEST_MODEL_PATH)


# =========================================================
# 15. 统一处理模型输出
# =========================================================

def get_logits(outputs):
    if isinstance(outputs, (tuple, list)):
        return outputs[0]
    return outputs


# =========================================================
# 16. 自动寻找 Grad-CAM 的目标层
# =========================================================

def find_last_spatial_layer(model, image_size=224):
    """
    自动寻找最后一个输出为 [B, C, H, W] 的模块。
    Grad-CAM 需要这种空间特征层。
    """

    model.eval()

    candidates = []
    hooks = []

    def make_hook(name, module):
        def hook_fn(module, input, output):
            out = output

            if isinstance(out, (tuple, list)):
                out = out[0]

            if torch.is_tensor(out):
                if out.dim() == 4 and out.shape[2] > 1 and out.shape[3] > 1:
                    candidates.append((name, module, tuple(out.shape)))

        return hook_fn

    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(make_hook(name, module)))

    dummy = torch.zeros(1, 3, image_size, image_size).to(device)

    with torch.no_grad():
        outputs = model(dummy)
        outputs = get_logits(outputs)

    for h in hooks:
        h.remove()

    if len(candidates) == 0:
        raise RuntimeError(
            "没有自动找到适合 Grad-CAM 的空间特征层。"
            "你需要手动指定 target_layer。"
        )

    print("\n找到的最后几个空间特征层：")
    for name, module, shape in candidates[-5:]:
        print(f"{name}: {shape}")

    target_name, target_module, target_shape = candidates[-1]

    print("\n最终使用的 Grad-CAM 目标层：")
    print(target_name, target_shape)

    return target_module, target_name


target_layer, target_layer_name = find_last_spatial_layer(model, IMAGE_SIZE)


# =========================================================
# 17. 创建 Grad-CAM 对象
# =========================================================

cam = GradCAM(
    model=model,
    target_layers=[target_layer]
)


# =========================================================
# 18. 工具函数
# =========================================================

def safe_filename(text):
    text = str(text)
    text = re.sub(r'[\\/:*?"<>|,\s]+', "_", text)
    return text[:120]


def load_rgb_image_for_cam(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

    rgb_img = np.array(image).astype(np.float32) / 255.0

    return rgb_img


# =========================================================
# 19. 从测试集中抽取样本
# =========================================================

if len(test_df) == 0:
    raise RuntimeError("测试集为空，无法生成 Grad-CAM。")

num_samples = min(NUM_GRADCAM_IMAGES, len(test_df))

cam_df = test_df.sample(
    n=num_samples,
    random_state=42
).reset_index(drop=True)

gradcam_dataset = HAM10000GradCAMDataset(
    dataframe=cam_df,
    image_path_dict=image_path_dict,
    label_map=label_map,
    transform=test_transform
)

gradcam_loader = DataLoader(
    gradcam_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)


# =========================================================
# 20. 生成 Grad-CAM
# =========================================================

records = []

for images, labels, image_ids, image_paths in tqdm(
    gradcam_loader,
    desc="Generating Grad-CAM"
):
    images = images.to(device)
    labels = labels.to(device)

    image_id = image_ids[0]
    image_path = image_paths[0]

    with torch.no_grad():
        outputs = model(images)
        outputs = get_logits(outputs)

        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        pred_prob = probs[0, pred_idx].item()

    true_idx = labels.item()

    true_label = idx_to_label[true_idx]
    pred_label = idx_to_label[pred_idx]

    targets = [ClassifierOutputTarget(pred_idx)]

    grayscale_cam = cam(
        input_tensor=images,
        targets=targets
    )

    grayscale_cam = grayscale_cam[0, :]

    rgb_img = load_rgb_image_for_cam(image_path)

    visualization = show_cam_on_image(
        rgb_img,
        grayscale_cam,
        use_rgb=True
    )

    correct = true_idx == pred_idx

    save_name = (
        f"{safe_filename(image_id)}"
        f"_true-{safe_filename(true_label)}"
        f"_pred-{safe_filename(pred_label)}"
        f"_prob-{pred_prob:.3f}"
        f".png"
    )

    save_path = os.path.join(SAVE_DIR, save_name)

    # 三图并排：原图、热力图、叠加图
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(rgb_img)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(grayscale_cam, cmap="jet")
    axes[1].set_title("CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(visualization)
    axes[2].set_title(
        f"True: {true_label}\nPred: {pred_label} ({pred_prob:.3f})"
    )
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    records.append({
        "image_id": image_id,
        "image_path": image_path,
        "true_label": true_label,
        "pred_label": pred_label,
        "pred_prob": pred_prob,
        "correct": correct,
        "target_layer": target_layer_name,
        "gradcam_path": save_path
    })


# =========================================================
# 21. 保存 Grad-CAM 结果记录
# =========================================================

records_df = pd.DataFrame(records)

csv_path = os.path.join(SAVE_DIR, "gradcam_results.csv")
records_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

print("\nGrad-CAM 结果记录已保存到：", csv_path)

print("\nGrad-CAM 图片已保存到文件夹：", SAVE_DIR)

print("\n========== Grad-CAM 可解释性分析完成 ==========")