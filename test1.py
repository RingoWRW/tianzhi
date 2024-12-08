import cv2
import numpy as np

# 假设你已经加载了原始图像 `image`，并且有四个输入点 `pts`
# image.shape == (height, width, 3)

# 1. 输入的四个点（按照左上、右上、右下、左下顺序）
pts = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], dtype='float32')

# 2. 目标矩形的四个角点（矩形的目标坐标，这里假设我们提取的矩形为一个标准的矩形，边长为 max_width, max_height）
max_width = 500  # 目标矩形宽度
max_height = 500  # 目标矩形高度

# 目标矩形四个点 (左上、右上、右下、左下)
dst_pts = np.array([[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]], dtype='float32')

# 3. 计算透视变换矩阵
matrix = cv2.getPerspectiveTransform(pts, dst_pts)

# 4. 应用透视变换
warped_image = cv2.warpPerspective(image, matrix, (max_width, max_height))

# 5. 保存或显示结果
cv2.imwrite("cropped_image.jpg", warped_image)  # 保存结果
cv2.imshow("Warped Image", warped_image)  # 显示结果
cv2.waitKey(0)
cv2.destroyAllWindows()

