import os
import json
import numpy as np
import cv2


def create_mask_from_LabelMe(json_path, image_shape):
    """根据LabelMe标注数据创建掩膜图像"""
    try:
        with open(json_path) as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading JSON file {json_path}: {e}")
        return None

    # 初始化掩膜
    mask = np.zeros(image_shape[:2], dtype=np.uint8)

    # 定义标签到ID的映射
    label_id_map = {
        ('building', 1): 10,  # 注意这里将'1'改为了1
        ('building', 2): 20,
        ('building', 3): 30,
        ('background', 0): 0,
        ('background', 4): 40,
    }

    # 检查是否有shapes字段
    if 'shapes' not in data:
        print("No 'shapes' field in JSON data.")
        return None

    for shape in data['shapes']:
        label = shape['label']
        group_id = shape.get('group_id', '0')  # 默认为'0'如果不存在
        points = np.array(shape['points'], dtype=np.int32)
        points = points.reshape((-1, 1, 2))  # 确保points是正确的格式

        # 打印调试信息
        print(f"Label: {label}, Group ID: {group_id}, Points: {points}")

        # 获取掩膜中的值
        value = label_id_map.get((label, group_id), None)
        if value is not None:
            print(f"Filling mask with value: {value}")
            cv2.fillPoly(mask, [points], value)
        else:
            print(f"Warning: No mapping found for label: {label}, group_id: {group_id}")

    # 检查掩膜中的唯一值
    unique_values = np.unique(mask)
    print(f"Unique values in mask: {unique_values}")

    if unique_values.size == 1 and unique_values[0] == 0:
        print("Warning: Mask is all zeros.")

    return mask

def ensure_directory_exists(directory):
    """检查目录是否存在，如果不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory {directory}")


def preprocess_data(image_base_dir, output_mask_dir, target_size=(256, 256)):
    """处理图像并生成掩膜图像，同时进行尺寸调整和标准化"""
    image_dir = os.path.join(image_base_dir, 'png')
    annotation_dir = os.path.join(image_base_dir, 'json')

    ensure_directory_exists(output_mask_dir)

    for img_file in os.listdir(image_dir):
        if img_file.endswith('.png'):
            img_path = os.path.join(image_dir, img_file)
            annotation_file = os.path.splitext(img_file)[0] + '.json'
            annotation_path = os.path.join(annotation_dir, annotation_file)

            # 检查图像路径和文件是否存在
            if not os.path.isfile(img_path):
                print(f"Warning: Image file {img_path} does not exist")
                continue

            if not os.path.isfile(annotation_path):
                print(f"Warning: Annotation file {annotation_path} does not exist")
                continue

            print(f"Reading image from {img_path}")
            image = cv2.imread(img_path)

            if image is None:
                print(f"Warning: Unable to read image {img_path}")
                continue

            print(f"Reading annotation from {annotation_path}")
            mask = create_mask_from_LabelMe(annotation_path, image.shape)

            if mask is None:
                continue

            # Resize mask to the target size
            mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)

            output_mask_path = os.path.join(output_mask_dir, os.path.splitext(img_file)[0] + '_mask.png')

            cv2.imwrite(output_mask_path, mask)
            print(f"Saved mask to {output_mask_path}")


if __name__ == '__main__':
    # 固定路径
    base_dir = r'E:\jianzhuwushibie\building_recognizer\data\imagedata\data7'
    output_mask_dir = r'E:\jianzhuwushibie\building_recognizer\data\imagedata\masks'

    # 预处理图像和掩码
    preprocess_data(base_dir, output_mask_dir, target_size=(1024, 1024))
