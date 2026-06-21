import os
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from torchvision.models import resnet18, ResNet18_Weights


# =========================================================
# 1. 基本配置
# =========================================================

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_SIZE = 224
NUM_CLASSES = 8

SAVE_DIR = os.path.join(CURRENT_DIR, "tensorboard_resnet18_graph")
os.makedirs(SAVE_DIR, exist_ok=True)


# =========================================================
# 2. 选择设备
# =========================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("当前使用设备：", device)


# =========================================================
# 3. 创建 ResNet18 模型
# =========================================================

weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)

# 替换最后的全连接层，适配你的 8 分类任务
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, NUM_CLASSES)

model = model.to(device)
model.eval()


# =========================================================
# 4. 创建假输入
# =========================================================

dummy_input = torch.randn(
    1,
    3,
    IMAGE_SIZE,
    IMAGE_SIZE
).to(device)


# =========================================================
# 5. 写入 TensorBoard
# =========================================================

writer = SummaryWriter(log_dir=SAVE_DIR)

try:
    writer.add_graph(model, dummy_input)
    print("\nResNet18 模型结构图已保存到：")
    print(SAVE_DIR)

except Exception as e:
    print("\nResNet18 结构图生成失败，错误信息：")
    print(e)

finally:
    writer.close()