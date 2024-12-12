import cv2
import numpy as np

def rotate_image(image, angle, scale=1.0):
    # 获取图像的尺寸
    (h, w) = image.shape[:2]
    (cX, cY) = (w // 2, h // 2)

    # 计算旋转矩阵
    M = cv2.getRotationMatrix2D((cX, cY), angle, scale)

    # 计算新的边界
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    # 新的宽度和高度
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))

    # 调整旋转矩阵中的平移部分
    M[0, 2] += (nW / 2) - cX
    M[1, 2] += (nH / 2) - cY

    # 执行旋转
    rotated = cv2.warpAffine(image, M, (nW, nH))

    return rotated

# 假设 'image_path' 是你的图像路径
image_path = 'rotated_image.jpg'
# 读取图像
image = cv2.imread(image_path)

if image is None:
    print("无法加载图像，请检查路径")
else:
    # 设置旋转角度
    angle = -85  # 你可以根据需要更改这个值

    # 调用函数旋转图像
    rotated_image = rotate_image(image, angle)

    # 显示结果图像
    cv2.imshow('Rotated Image', rotated_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 如果需要保存旋转后的图像
    cv2.imwrite('rotated_image1.jpg', rotated_image)