import cv2
import numpy as np
from PIL import Image

# 定义大图的四个角点
large_points = np.array([[3887, 1251], [3659, 839], [4133, 576], [4361, 988]], dtype=np.float32)

# # 加载大图并转换为 NumPy 数组
# img_path = "/media/guan/data/tianzhibei/base_map/1.TIF"
# large_image = Image.open(img_path)
# image_array = np.array(large_image)

# # 计算输出图像的宽度和高度
# width = int(max(
#     np.linalg.norm(large_points[0] - large_points[1]),  # 上边
#     np.linalg.norm(large_points[2] - large_points[3])   # 下边
# ))
# height = int(max(
#     np.linalg.norm(large_points[0] - large_points[3]),  # 左边
#     np.linalg.norm(large_points[1] - large_points[2])   # 右边
# ))

# # 定义目标矩形的四个顶点
# dst_points = np.array([
#     [0, 0],
#     [width, 0],
#     [width, height],
#     [0, height]
# ], dtype=np.float32)

# # 计算透视变换矩阵
# M = cv2.getPerspectiveTransform(large_points, dst_points)

# # 执行透视变换并裁剪图像
# cropped_image = cv2.warpPerspective(image_array, M, (width, height))

# # 将 NumPy 数组转换回 PIL 图像（如果需要）
# cropped_image_pil = Image.fromarray(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))

# # 显示裁剪后的图像
# cropped_image_pil.show()

# # 保存裁剪后的图像
# cropped_image_pil.save('cropped_image.jpg')

import numpy as np
from math import acos, degrees, sqrt

def is_rectangle(points, tolerance=5):
    """
    检查给定的四个点是否构成矩形，允许一定的容错率。
    
    :param points: 形状为 (4, 2) 的 NumPy 数组，包含四个点的坐标 [x, y]
    :param tolerance: 容许的角度误差（以度为单位），默认为5度
    :return: 如果四个点构成矩形则返回 True，否则返回 False
    """

    def distance(p1, p2):
        """ 计算两点之间的欧几里得距离 """
        return sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def angle_between(v1, v2):
        """ 计算两个向量之间的夹角（以度为单位）"""
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        angle_rad = acos(np.clip(cos_angle, -1.0, 1.0))  # 防止数值溢出
        return degrees(angle_rad)

    # 确保输入的点是 float32 类型
    points = np.array(points, dtype=np.float32)
    
    # 计算四条边的长度
    d1 = distance(points[0], points[1])
    d2 = distance(points[1], points[2])
    d3 = distance(points[2], points[3])
    d4 = distance(points[3], points[0])

    # 计算对角线的长度
    d_diagonal_1 = distance(points[0], points[2])
    d_diagonal_2 = distance(points[1], points[3])

    # 检查对边长度是否相等（允许一定的容差）
    if not (abs(d1 - d3) < tolerance and abs(d2 - d4) < tolerance):
        return False

    # 检查对角线长度是否相等（允许一定的容差）
    if abs(d_diagonal_1 - d_diagonal_2) > tolerance:
        return False

    # 计算相邻边的向量夹角
    v1 = points[1] - points[0]
    v2 = points[3] - points[0]
    angle_1 = angle_between(v1, v2)

    v3 = points[2] - points[1]
    v4 = points[0] - points[1]
    angle_2 = angle_between(v3, v4)

    v5 = points[3] - points[2]
    v6 = points[1] - points[2]
    angle_3 = angle_between(v5, v6)

    v7 = points[0] - points[3]
    v8 = points[2] - points[3]
    angle_4 = angle_between(v7, v8)

    # 检查角度是否接近90度（允许一定的容差）
    angles = [angle_1, angle_2, angle_3, angle_4]
    for angle in angles:
        if not (90 - tolerance <= angle <= 90 + tolerance):
            return False

    return True

# 示例使用
large_points = np.array([[3887, 1251], [3659, 839], [4133, 576], [4361, 988]], dtype=np.float32)

if is_rectangle(large_points, tolerance=5):
    print("这四个点构成一个矩形。")
else:
    print("这四个点不构成一个矩形。")

