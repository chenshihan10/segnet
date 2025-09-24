import os
import cv2
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from build_model import build_model
from tqdm import tqdm


class BuildingDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_files = sorted(os.listdir(image_dir))
        self.mask_files = sorted(os.listdir(mask_dir))
        self.transform = transform

        if len(self.image_files) != len(self.mask_files):
            raise ValueError("The number of images and masks must be equal.")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.image_files[idx])
        mask_path = os.path.join(self.mask_dir, self.mask_files[idx])

        image = cv2.imread(image_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if self.transform:
            image = self.transform(image)
            mask = torch.tensor(mask, dtype=torch.long)

        return image, mask


def calculate_metrics(outputs, masks, num_classes):
    outputs = torch.argmax(outputs, dim=1).cpu().numpy()
    masks = masks.cpu().numpy()

    iou_list = []
    for cls in range(num_classes):
        intersection = np.logical_and(outputs == cls, masks == cls).sum()
        union = np.logical_or(outputs == cls, masks == cls).sum()
        if union == 0:
            iou = float('nan')
        else:
            iou = intersection / union
        iou_list.append(iou)

    return np.nanmean(iou_list)


def evaluate_model(model, test_loader, num_classes):
    model.eval()
    total_iou = 0.0
    total_images = 0

    with torch.no_grad():
        pbar = tqdm(total=len(test_loader), desc="Evaluating")  # 创建进度条

        for images, masks in test_loader:
            images = images.to('cpu')
            masks = masks.to('cpu')

            outputs = model(images)

            iou = calculate_metrics(outputs, masks, num_classes)
            total_iou += iou
            total_images += 1

            pbar.update(1)  # 更新进度条

        pbar.close()  # 关闭进度条

    mean_iou = total_iou / total_images
    print(f'Mean IoU: {mean_iou:.4f}')


if __name__ == '__main__':
    image_dir = r'E:\jianzhuwushibie\building_recognizer\data\imagedata\data7\png'
    mask_dir = r'E:\jianzhuwushibie\building_recognizer\data\imagedata\masks'
    model_path = r'E:\jianzhuwushibie\building_recognizer\output\models\segnet4.pth'

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = BuildingDataset(image_dir, mask_dir, transform=transform)
    test_loader = DataLoader(dataset, batch_size=4, shuffle=False)

    num_classes = 2  # 背景、住宅、公共设施
    model = build_model(num_classes).to('cpu')
    model.load_state_dict(torch.load(model_path, map_location='cpu'))

    evaluate_model(model, test_loader, num_classes)