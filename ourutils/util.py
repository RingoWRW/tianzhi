from PIL import Image
import h5py
import numpy as np
import numpy as np
from math import acos, degrees, sqrt

def get_descriptors(path, img_path):
    
    # 保持与crop_size一致
    crop_size = [512, 1024]
    rot = [0]
    global_feature_name = {}
    temp_class = img_path.split('/')[-1].split('.')[0]
    img = Image.open(img_path)
    width, height = img.size
    index = 0
    for temp_crop in crop_size:
       
        step = temp_crop // 4
        num_crops_width = width // step + 1
        num_crops_height = height // step + 1
        for i in range(num_crops_width):
            for j in range(num_crops_height):
                for rot_temp  in rot:
                    name = f'{temp_class}_crop{i}+{j}_size{temp_crop}_rot{rot_temp}'
                    global_feature_name[name] = index
                    index += 1
    desc = []
    
    for index,n in enumerate(global_feature_name.keys()):
        with h5py.File(path, "r", libver="latest") as fd:
            desc.append(fd[n][str(index)].__array__())

    return global_feature_name, np.stack(desc, 0)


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