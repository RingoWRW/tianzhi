import cv2
import numpy as np
from PIL import Image
import random
import matplotlib.pyplot as plt

# 读取大图
large_image = Image.open("/media/guan/新加卷/km2-online-data/base_map/1.TIF")
image_width, image_height = large_image.size
# 随机生成四个点，满足矩形关系
crop_width, crop_height = 300, 400
x1 = random.randint(0, image_width - crop_width)
y1 = random.randint(0, image_height - crop_height)
x2 = x1 + crop_width
y2 = y1 + crop_height
# 绕中心旋转 45 度
M = cv2.getRotationMatrix2D(((x1+x2)/2, (y1+y2)/2), 45, 1)

ori_points = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
ones_ori = np.ones((ori_points.shape[0], 1))
ori_points_homogeneous = np.hstack([ori_points, ones_ori])

# 通过矩阵乘法计算新的点
ori_transformed_points = ori_points_homogeneous.dot(M.T)
transformed_points = ori_transformed_points[:, :2]

image_array = np.array(large_image)
plt.figure(figsize=(10, 10))
plt.imshow(image_array)
plt.scatter(transformed_points[:, 0], transformed_points[:, 1], c='red', label="Transformed Points", s=100, marker='o')
# 保存可视化结果
plt.savefig("transformed_image_with_points.jpg")

# 所有像素点
y_coords, x_coords = np.meshgrid(np.arange(y1, y2), np.arange(x1, x2), indexing='ij')
grid_points = np.vstack([x_coords.ravel(), y_coords.ravel()]).T
ones = np.ones((grid_points.shape[0], 1))
points_homogeneous = np.hstack([grid_points, ones])
transformed_points = points_homogeneous.dot(M.T)
image_array = np.array(large_image)

# 提取变换后的点
transformed_points = transformed_points[:, :2]
transformed_points = transformed_points.reshape(crop_height, crop_width, 2)

# 使用cv2.remap进行插值
map_x = transformed_points[..., 0] 
map_y = transformed_points[..., 1]  

remapped_image = cv2.remap(image_array, map_x.astype(np.float32), map_y.astype(np.float32), interpolation=cv2.INTER_LINEAR)

# 将新图像保存
remapped_image_pil = Image.fromarray(remapped_image)
remapped_image_pil.save("transformed_image.jpg")

# 显示结果
# remapped_image_pil.show()