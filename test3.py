import cv2
import numpy as np

# 假设 'image_path' 是你的图像路径
image_path = 'rotated_image.jpg'
# 以彩色模式读取图像，以便我们可以用颜色来标记点
image = cv2.imread(image_path)

if image is None:
    print("无法加载图像，请检查路径")
else:
    # 如果图像是彩色的，转换为灰度图进行处理
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # first_row = gray[0, :]
    # pos = np.argmax(first_row)
    
    # 找到所有非零像素的位置
    non_zero_positions = cv2.findNonZero(gray)

    if non_zero_positions is not None and len(non_zero_positions) > 0:
        # 将结果转换为NumPy数组以便操作
        non_zero_positions = np.squeeze(non_zero_positions)
        
        # 获取最左边、最右边、最上边和最下边的非零像素位置
        leftmost = tuple(non_zero_positions[non_zero_positions[:, 0].argmin()])
        rightmost = tuple(non_zero_positions[non_zero_positions[:, 0].argmax()])
        topmost = tuple(non_zero_positions[non_zero_positions[:, 1].argmin()])
        bottommost = tuple(non_zero_positions[non_zero_positions[:, 1].argmax()])
        # topmost = (0, pos)

        # 在图像上绘制这些点
        cv2.circle(image, leftmost, 5, (255, 0, 0), -1)  # 蓝色圆点表示最左边
        cv2.circle(image, rightmost, 5, (0, 255, 0), -1) # 绿色圆点表示最右边
        cv2.circle(image, topmost, 5, (0, 0, 255), -1)   # 红色圆点表示最上边
        cv2.circle(image, bottommost, 5, (255, 255, 0), -1) # 青色圆点表示最下边

        # 显示结果图像
        cv2.imshow('Image with Points', image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # 如果需要保存带有标记点的图像
        cv2.imwrite('image_with_points.jpg', image)
    else:
        print("图像中没有非零像素。")