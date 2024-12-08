import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 加载图像
image = cv2.imread('/media/guan/data/tianzhibei/transformed_masked_crop.jpg', cv2.IMREAD_COLOR)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 转换为Tensor
image_tensor = torch.from_numpy(image).float().unsqueeze(0).permute(0, 3, 1, 2) / 255.0  # (1, C, H, W)

# 获取图像的高度和宽度
H, W = image.shape[:2]

# 通过图像的非零部分生成掩模
mask = (image_tensor[0] > 0).float().sum(dim=0) > 0  # 找到非零区域 (H, W)

# 获取非零区域的坐标 (y, x)
non_zero_coords = np.column_stack(np.where(mask > 0))  # (y, x)

# 创建一个新的网格 (1, H, W, 2)，初始化为零
H, W = image_tensor.shape[2], image_tensor.shape[3]
new_grid = torch.zeros(1, H, W, 2).float()  # 初始化网格，(1, H, W, 2)

# 将非零区域的坐标映射到新的网格
for coord in non_zero_coords:
    y, x = coord
    new_grid[0, y, x] = torch.tensor([y / H * 2 - 1, x / W * 2 - 1])  # 将坐标映射到 [-1, 1] 范围

# 使用 grid_sample 进行变换，映射非零部分到新的位置
output = F.grid_sample(image_tensor, new_grid, mode='bilinear', align_corners=True)

# 将结果转换回图像并显示
output_image = output.squeeze().permute(1, 2, 0).detach().numpy()
output_image = np.clip(output_image * 255, 0, 255).astype(np.uint8)

# 显示原图和变换后的图像
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(image)

plt.subplot(1, 2, 2)
plt.title("Mapped Image")
plt.imshow(output_image)

plt.show()
