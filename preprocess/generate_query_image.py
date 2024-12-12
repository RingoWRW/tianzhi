import os
import glob
import random
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None 
save_query_path = "/media/guan/data/tianzhibei/test_feicui"
base_map_path = "feicuiwan/"
query_gt = os.path.join(save_query_path, 'query_pose.txt')
img_list = glob.glob(base_map_path+'*.tif')

with open(query_gt, 'w') as f:
    for index in tqdm(range(10)):
        img_path = random.choice(img_list)
        large_image = Image.open(img_path)
        image_width, image_height = large_image.size
        # print(image_width, image_height)
        # 随机生成四个点，满足矩形关系
        crop_width, crop_height = random.randint(300, 1000), random.randint(300, 1000)
        x1 = random.randint(0, image_width - crop_width)
        y1 = random.randint(0, image_height - crop_height)
        x2 = x1 + crop_width
        y2 = y1 + crop_height
        # 绕中心旋转 45 度
        angle = random.randint(0, 360)
        M = cv2.getRotationMatrix2D(((x1+x2)/2, (y1+y2)/2), angle, 1)
        ori_points = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        ones_ori = np.ones((ori_points.shape[0], 1))
        ori_points_homogeneous = np.hstack([ori_points, ones_ori])

        # 通过矩阵乘法计算新的点
        ori_transformed_points = ori_points_homogeneous.dot(M.T)
        oritransformed_points = ori_transformed_points[:, :2]
        # 判断每个点是否在大图内
        points_within_image = []
        for point in oritransformed_points:
            x, y = point
            if 0 <= x < image_width and 0 <= y < image_height:
                points_within_image.append(True)
            else:
                points_within_image.append(False)
        if not np.all(points_within_image):
            continue

        img_name = img_path.split('/')[-1].split('.')[0]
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
        save_img_path = os.path.join(save_query_path, str(index)+'.jpg')
        remapped_image_pil.save(save_img_path)
        
        # save name refname point
        img_name = img_path.split('/')[-1].split('.')[0]
        info = str(index) + ' ' + img_name + ' ' + ' '.join([f'{coord[0]:.2f} {coord[1]:.2f}' for coord in ori_transformed_points]) + '\n'
        f.write(info)

