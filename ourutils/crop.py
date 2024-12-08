
import numpy as np
import cv2
from PIL import Image

def four_point_crop(dbimg, large_points, width, height):

    db_img_array = np.array(dbimg)

        # 计算输出图像的宽度和高度
    # width = int(max(
    #     np.linalg.norm(large_points[0] - large_points[1]),  # 上边
    #     np.linalg.norm(large_points[2] - large_points[3])   # 下边
    # ))
    # height = int(max(
    #     np.linalg.norm(large_points[0] - large_points[3]),  # 左边
    #     np.linalg.norm(large_points[1] - large_points[2])   # 右边
    # ))

    dst_points = np.array([
    [0, 0],
    [width, 0],
    [width, height],
    [0, height]
], dtype=np.float32)

    # 计算透视变换矩阵
    M = cv2.getPerspectiveTransform(large_points, dst_points)

    # 执行透视变换并裁剪图像
    cropped_image = cv2.warpPerspective(db_img_array, M, (width, height))

    # 将 NumPy 数组转换回 PIL 图像（如果需要）
    cropped_image_pil = Image.fromarray(cropped_image)

    return cropped_image_pil