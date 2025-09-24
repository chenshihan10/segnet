import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from build_model import build_model
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


class DiceLoss(nn.Module):
    def __init__(self, num_classes):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes

    def forward(self, inputs, targets):
        smooth = 1e-5
        inputs = torch.softmax(inputs, dim=1)

        targets = torch.nn.functional.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()

        intersection = (inputs * targets).sum(dim=(2, 3))
        dice = (2. * intersection + smooth) / (inputs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + smooth)
        return 1 - dice.mean()


class CrossEntropyLoss(nn.Module):
    def __init__(self):
        super(CrossEntropyLoss, self).__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, inputs, targets):
        return self.criterion(inputs, targets)


class JointLoss(nn.Module):
    def __init__(self, num_classes, dice_weight, ce_weight):
        super(JointLoss, self).__init__()
        self.dice_loss = DiceLoss(num_classes)
        self.cross_entropy_loss = CrossEntropyLoss()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, inputs, targets):
        dice_loss = self.dice_loss(inputs, targets)
        cross_entropy_loss = self.cross_entropy_loss(inputs, targets)
        return self.dice_weight * dice_loss + self.ce_weight * cross_entropy_loss


# 数据集类
class BuildingDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_files = sorted(os.listdir(image_dir))
        self.mask_files = sorted(os.listdir(mask_dir))
        self.transform = transform

        # 检查两个列表的长度是否相等
        if len(self.image_files) != len(self.mask_files):
            raise ValueError("The number of images and masks must be equal.")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.image_files[idx])
        mask_path = os.path.join(self.mask_dir, self.mask_files[idx])

        image = cv2.imread(image_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # 将掩膜中的值从10, 20, 30转换为1（建筑物），0和40转换为0（背景）
        mask = np.where((mask == 10) | (mask == 20) | (mask == 30), 1, 0)

        if self.transform:
            image = self.transform(image)
        mask = torch.tensor(mask, dtype=torch.long)

        return image, mask


# 训练函数
def train_model(model, train_loader, criterion, optimizer, num_epochs, device):
    model.train()
    model.to(device)  # 将模型移动到指定设备

    # 初始化列表来存储损失值和epoch次数
    loss_values = []
    epochs = []

    for epoch in range(num_epochs):
        running_loss = 0.0
        epoch_progress = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{num_epochs}]")

        for images, masks in epoch_progress:
            images, masks = images.to(device), masks.to(device)  # 将数据移动到指定设备

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            epoch_progress.set_postfix({'Loss': running_loss / (epoch_progress.n + 1)})

        # 记录损失值和epoch次数
        epoch_loss = running_loss / len(train_loader)
        loss_values.append(epoch_loss)
        epochs.append(epoch + 1)

        print(f"Epoch [{epoch + 1}/{num_epochs}] completed, Loss: {epoch_loss}")

    # 训练完成后，使用matplotlib生成损失曲线图
    plt.plot(epochs, loss_values, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss vs Epoch')
    plt.legend()
    plt.savefig('training_loss.png')  # 保存图表为文件
    plt.close()  # 关闭图表，释放资源

    return model


if __name__ == '__main__':
    image_dir = r'E:\jianzhuwushibie\building_recognizer\data\imagedata\data7\png'
    mask_dir = r'E:\jianzhuwushibie\building_recognizer\data\imagedata\masks'
    output_model_dir = r'E:\jianzhuwushibie\building_recognizer\output\models'
    os.makedirs(output_model_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = BuildingDataset(image_dir, mask_dir, transform=transform)
    train_loader = DataLoader(dataset, batch_size=4, shuffle=True)

    num_classes = 2  # 背景、建筑物
    model = build_model(num_classes).to('cpu')  # 使用CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = JointLoss(num_classes=num_classes, dice_weight=0.5, ce_weight=0.5)  # 使用JointLoss
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 5
    trained_model = train_model(model, train_loader, criterion, optimizer, num_epochs, device)
    torch.save(trained_model.state_dict(), os.path.join(output_model_dir, 'segnet4.pth'))