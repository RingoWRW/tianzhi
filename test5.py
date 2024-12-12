import cv2
import numpy as np

def invert_rotation(rot_img, oriwidth, oriheight, angle):
    # 获取原始图像中心点
    center = (oriwidth // 2, oriheight // 2)

    # 创建逆向旋转矩阵
    M_inv = cv2.getRotationMatrix2D(center, angle, 1.0)

    # 计算原始图像的边界尺寸
    abs_cos = abs(M_inv[0, 0])
    abs_sin = abs(M_inv[0, 1])

    # 注意这里我们用的是原始图像的宽度和高度
    bound_w = oriwidth
    bound_h = oriheight

    # 调整逆旋转矩阵中的平移部分以适应原始图像尺寸
    M_inv[0, 2] += (bound_w / 2) - center[0]
    M_inv[1, 2] += (bound_h / 2) - center[1]

    # 应用逆向旋转
    inverted_image = cv2.warpAffine(rot_img, M_inv, (bound_w, bound_h))

    return inverted_image


# 假设 'rot_img' 是你的旋转后的图像
# 'ori_img' 是原始图像，用于获取原始尺寸和中心点
ori_img = cv2.imread('rot_image/157.jpg')
rot_img = cv2.imread('test_image1/157.jpg')

# 提取旋转角度和缩放因子（如果有的话）
angle = -85  # 如果你知道确切的角度，请替换此值
scale = 1.0  # 如果你应用了不同的缩放，请替换此值

# 首先尝试将图像恢复到原始尺寸
# 这里假设你在最初旋转时保存了原始图像的尺寸
(h, w) = ori_img.shape[:2]

# 反转旋转矩阵
# 调用函数反转旋转
inverted_image = invert_rotation(rot_img,  w, h, angle)


# 创建一个与原始图像相同大小的空白画布
blank_canvas = np.zeros_like(ori_img)

# 应用逆向旋转


# 显示或保存反转后的图像
cv2.imshow('Inverted Image', inverted_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 如果需要保存反转后的图像
cv2.imwrite('inverted_image.jpg', inverted_image)