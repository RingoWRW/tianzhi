import cv2
import numpy as np

# 读取旋转后的图像
image = cv2.imread('/media/guan/新加卷/km2-online-data/test_image/1.TIF')  # 替换为你的图像路径

# 检查图像是否成功加载
if image is None:
    raise ValueError("图像加载失败，请检查路径是否正确。")

# 转换为灰度图
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 二值化处理：将非黑色区域设为白色，黑色区域设为黑色
# 这里使用阈值1，因为黑色是0，非黑色大于0
_, thresh = cv2.threshold(gray, 2, 255, cv2.THRESH_BINARY)

# 查找轮廓
# 在 OpenCV 4.x 中，findContours 返回三个值；在 3.x 中返回两个值
contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

if not contours:
    raise ValueError("未检测到任何轮廓，请检查图像内容。")

# 假设面积最大的轮廓是我们需要的区域
contour = max(contours, key=cv2.contourArea)

# 近似轮廓为多边形，目标是四边形
epsilon = 0.02 * cv2.arcLength(contour, True)
approx = cv2.approxPolyDP(contour, epsilon, True)

# 如果近似后的多边形有四个顶点，则直接使用
if len(approx) == 4:
    vertices = approx.reshape(4, 2)
else:
    # 如果不是四边形，可以使用最小外接矩形获取四个顶点
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    vertices = np.int0(box)

# # 打印顶点坐标
# print("非黑色区域的四个顶点坐标：")
# for i, vertex in enumerate(vertices):
#     print(f"顶点 {i+1}: (x={vertex[0]}, y={vertex[1]})")

# # 可选：在图像上绘制顶点以验证
for vertex in vertices:
    cv2.circle(image, tuple(vertex), 5, (0, 0, 255), -1)  # 红色圆点

# 显示结果图像
cv2.imshow('Vertices', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
