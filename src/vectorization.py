import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib

# 设置matplotlib使用AGG后端
matplotlib.use('AGG')


def linear_stretch(image):
    min_value = image.min()
    max_value = image.max()
    stretched_image = ((image - min_value) / (max_value - min_value) * 255).astype(np.uint8)
    return stretched_image


def raster_to_vector(input_image_path, output_shapefile_path):
    # 读取图像
    image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)

    # 线性拉伸
    stretched_image = linear_stretch(image)

    # 垂直翻转图像以匹配GIS坐标系统
    stretched_image = cv2.flip(stretched_image, 0)

    # 确保图像是二值图像
    _, binary_image = cv2.threshold(stretched_image, 127, 255, cv2.THRESH_BINARY)

    # 查找轮廓
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 创建多边形列表
    polygons = []
    for contour in contours:
        # 确保轮廓数组是二维的
        if contour.ndim == 3:
            contour = contour.squeeze(axis=1)
        # 检查轮廓的坐标数量
        if contour.shape[0] >= 4:
            # 将轮廓转换为多边形
            polygon = Polygon(contour)
            # 简化多边形
            simplified_polygon = polygon.simplify(1.0)
            polygons.append(simplified_polygon)

    # 尝试逐个合并多边形
    merged_polygon = polygons[0]
    for polygon in polygons[1:]:
        try:
            merged_polygon = unary_union([merged_polygon, polygon])
        except:
            pass

    # 创建GeoDataFrame
    gdf = gpd.GeoDataFrame(
        geometry=[merged_polygon] if isinstance(merged_polygon, Polygon) else list(merged_polygon.geoms))

    # 保存为Shapefile
    gdf.to_file(output_shapefile_path)

    return gdf


def draw_shapefile_on_image(shapefile, image_path, output_image_path):
    # 读取影像
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width, _ = image.shape
    # 创建绘图对象
    fig, ax = plt.subplots()
    ax.imshow(image)

    # 绘制Shapefile中的几何形状
    for geometry in shapefile.geometry:
        if isinstance(geometry, Polygon):
            coords = list(geometry.exterior.coords)
            xs, ys = zip(*coords)
            ys = [height - y for y in ys]
            ax.plot(xs, ys, 'r-')

    # 移除坐标轴
    ax.axis('off')
    ax.set_ylim(height, 0)
    # 保存图像
    plt.savefig(output_image_path, bbox_inches='tight', pad_inches=0, dpi=300)
    plt.close()


if __name__ == "__main__":
    # 硬编码输入和输出路径
    input_image_path = r'E:\jianzhuwushibie\building_recognizer\output\predictions\predicted_mask.png'
    output_shapefile_path = r'E:\jianzhuwushibie\building_recognizer\output\predictions\output.shp'

    # 用户指定的PNG影像路径
    user_image_path = r'E:\jianzhuwushibie\building_recognizer\data\20250115193953.png'
    # 用户指定的输出影像路径
    output_image_path = r'E:\jianzhuwushibie\building_recognizer\output\predictions'

    # 调用函数
    gdf = raster_to_vector(input_image_path, output_shapefile_path)
    draw_shapefile_on_image(gdf, user_image_path, output_image_path)
    print(f"Vectorization completed. Shapefile saved to {output_shapefile_path}")
    print(f"Overlay image saved to {output_image_path}")
