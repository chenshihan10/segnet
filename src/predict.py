import os
import torch
import cv2
import numpy as np
from torchvision import transforms
from build_model import build_model


def predict_image(model, image_path, transform):
    model.eval()

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found or unable to read: {image_path}")

    input_image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(input_image)
        _, predicted = torch.max(output, 1)

    predicted = predicted.squeeze().numpy()
    return predicted


def denoise_mask(mask, kernel_size=(5, 5), denoise_method='gaussian'):
    # 确保掩膜是uint8类型
    if mask.dtype != np.uint8:
        mask = (mask * 255).astype(np.uint8)

    # 根据用户选择的去噪方法应用去噪
    if denoise_method == 'gaussian':
        denoised = cv2.GaussianBlur(mask, kernel_size, 0)
    elif denoise_method == 'median':
        denoised = cv2.medianBlur(mask, kernel_size[0])
    else:
        raise ValueError(f"Unsupported denoise method: {denoise_method}")

    return denoised


def threshold_mask(mask, method=cv2.THRESH_OTSU):
    # 应用阈值化增强分割效果
    if method == cv2.THRESH_OTSU:
        _, thresh = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        # 可以选择其他阈值化方法或手动设置阈值
        thresh = cv2.threshold(mask, 128, 255, cv2.THRESH_BINARY)
    return thresh


def morphological_operations(mask, operation=cv2.MORPH_OPEN, kernel_size=(3, 3)):
    # 应用形态学操作
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    if operation == cv2.MORPH_OPEN:
        morphed = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    elif operation == cv2.MORPH_CLOSE:
        morphed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return morphed


def enhance_edges(mask, edge_kernel_size=(3, 3), edge_weight=0.5):
    # 确保掩膜是uint8类型
    mask = (mask * 255).astype(np.uint8)

    # 边缘检测
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, edge_kernel_size)
    edges = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, edge_kernel)

    # 边缘增强
    enhanced_mask = cv2.addWeighted(mask, 1.0, edges, edge_weight, 0)
    return enhanced_mask


if __name__ == '__main__':
    image_path = r'E:\jianzhuwushibie\building_recognizer\data\20250115193953.png'  # 替换为实际待预测图像路径
    model_path = r'E:\jianzhuwushibie\building_recognizer\output\models\segnet5.pth'
    output_predict_dir = r'E:\jianzhuwushibie\building_recognizer\output\predictions'
    os.makedirs(output_predict_dir, exist_ok=True)

    denoise_kernel_size = (5,5)  # 高斯模糊的核大小
    denoise_method = 'gaussian'  # 去噪方法，可以是'gaussian'或'median'

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    num_classes = 2  # 背景、建筑物
    model = build_model(num_classes)

    # 加载模型权重
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)

    predicted_mask = predict_image(model, image_path, transform)
    # 噪声处理
    denoised_mask = denoise_mask(predicted_mask, kernel_size=denoise_kernel_size, denoise_method=denoise_method)

    # 阈值化
    thresh_mask = threshold_mask(denoised_mask)

    # 形态学操作
    morphed_mask = morphological_operations(thresh_mask)

    # 边缘增强
    enhanced_mask = enhance_edges(morphed_mask)

    output_predict_path = os.path.join(output_predict_dir, 'predicted_mask.png')
    cv2.imwrite(output_predict_path, enhanced_mask)  # 现在enhanced_mask已经是uint8类型
    print(f"Predicted mask with enhanced edges saved to {output_predict_path}")
