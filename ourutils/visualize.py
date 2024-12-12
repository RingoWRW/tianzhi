import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from collections import Counter
from glob import glob
import os
import cv2

from ourutils.crop import four_point_crop

default_config = ['*.jpg', '*.png', '*.TIF']
# 1_UAV/SAT_005.TIF/png/jpg

def plot_histogram(input_path):

    # 定义计数器
    img_type_counter = Counter()
    pixel_level_counter = Counter()

    for ext in default_config:
        files = glob(input_path + ext)

        for file in files:
            img_type = file.split('/')[-1].split('.')[0].split('_')[1]
            pixel_level = file.split('/')[-1].split('.')[0].split('_')[2]
            if img_type == 'UAV':
                img_type_counter['UAV'] += 1
            elif img_type == 'SAT':
                img_type_counter['SAT'] += 1
            if pixel_level not in pixel_level_counter.keys():
                pixel_level_counter[pixel_level] = 1
            else:
                pixel_level_counter[pixel_level] += 1
    
    # 绘制直方图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 绘制 img_type 直方图
    ax1.bar(img_type_counter.keys(), img_type_counter.values(), color=['green', 'red'])
    ax1.set_title('Image Type Statistics')
    ax1.set_xlabel('Image Types')
    ax1.set_ylabel('Number of Files')

    # 绘制 pixel_level 直方图
    ax2.bar(pixel_level_counter.keys(), pixel_level_counter.values(), color='blue')
    ax2.set_title('Pixel Level Statistics')
    ax2.set_xlabel('Pixel Levels')
    ax2.set_ylabel('Number of Files')

      # 定义保存图片的路径和文件名
    save_path = 'output_histogram.png'  # 可以根据需要更改路径和文件名

    # 保存图表到文件
    plt.savefig(save_path, dpi=300, bbox_inches='tight')  # dpi参数提高图像质量，bbox_inches='tight'防止裁剪

    # 调整布局以防止重叠
    plt.tight_layout()

    # 显示图表
    plt.show()

    print("Pixel Level Statistics: ", sorted(pixel_level_counter.items(), key=lambda item: item[1], reverse=True))
    print("Image Type Statistics: ", sorted(img_type_counter.items(), key=lambda item: item[1], reverse=True))

def plot_matches(im1, im2, matches, inliers=None, Npts=None, lines=False,
                 unnormalize=True, radius=5, dpi=150, sav_fig=False,
                 colors=None):
    
    import matplotlib.pyplot as plt
    if isinstance(im1, np.ndarray):
        I1 = Image.fromarray(im1)
        I2 = Image.fromarray(im2)    
    elif isinstance(im1, str):
        I1 = Image.open(im1)
        I2 = Image.open(im2)
    else:
        I1 = im1
        I2 = im2
        
    w1, h1 = I1.size
    w2, h2 = I2.size 

    if h1 <= h2:
        scale1 = 1
        scale2 = h1/h2
        w2 = int(scale2 * w2)
        I2 = I2.resize((w2, h1))
    else:
        scale1 = h2/h1
        scale2 = 1
        w1 = int(scale1 * w1)
        I1 = I1.resize((w1, h2))
    catI = np.concatenate([np.array(I1), np.array(I2)], axis=1)

    # Load all matches
    match_num = matches.shape[0]
    if inliers is None:
        if Npts is not None:
            Npts = Npts if Npts < match_num else match_num
        else:
            Npts = matches.shape[0]
        inliers = range(Npts) # Everthing as an inlier
    else:
        if Npts is not None and Npts < len(inliers):
            inliers = inliers[:Npts]
    print('Plotting inliers: ', len(inliers))

    x1 = scale1*matches[inliers, 0]
    y1 = scale1*matches[inliers, 1]
    x2 = scale2*matches[inliers, 2] + w1
    y2 = scale2*matches[inliers, 3]
    c = np.random.rand(len(inliers), 3) 
    
    if colors is not None:
        c = colors
    
    # Plot images and matches
    fig = plt.figure(figsize=(30, 20))
    axis = plt.gca()#fig.add_subplot(1, 1, 1)
    axis.imshow(catI)
    axis.axis('off')
    
    #plt.imshow(catI)
    #ax = plt.gca()
    for i, inid in enumerate(inliers):
    # for i, inid in enumerate(inliers[::100]):  #减少点
        # Plot
        axis.add_artist(plt.Circle((x1[i], y1[i]), radius=radius, color=c[i,:]))
        axis.add_artist(plt.Circle((x2[i], y2[i]), radius=radius, color=c[i,:]))
        if lines:
            axis.plot([x1[i], x2[i]], [y1[i], y2[i]], c=c[i,:], linestyle='-', linewidth=radius)
    if sav_fig:        
        fig.savefig(sav_fig, dpi=dpi,  bbox_inches='tight')      
    # plt.show()    


def visualize_retrieval(pair, query_path, db_path, save_path, alltopk):

    for index, onepair in enumerate(pair):
        query_name = onepair[0]
        if "@@" in query_name:
            query_name = query_name.split("@@")[0]+ '.' +query_name.split(".")[1]
            crop_db_name = onepair[1]
            # temp_class = crop_db_name.split('_')[0] + '.TIF'
            suffix = crop_db_name.split('_')[-1][4:]
            temp_class = crop_db_name.split('_')[0] + '.' + suffix
            i, j = eval(crop_db_name.split('_')[1].split('+')[0][4:]), eval(crop_db_name.split('_')[1].split('+')[1])
            db_size = eval(crop_db_name.split('_')[2][4:])
            step = db_size // 4
            db_img_path = os.path.join(db_path, temp_class)
            img = Image.open(db_img_path)
            width, height = img.size
            left = i * step
            top = j * step
            right = left + db_size
            bottom = top + db_size
            if right > width:
                right = width
            if bottom > height:
                bottom = height
            crop_box = (left, top, right, bottom)
            cropped_img = img.crop(crop_box)
            query_img = Image.open(os.path.join(query_path, query_name))
            cropped_np = np.array(cropped_img)
            query_np = np.array(query_img)

            # 创建一个新的图形窗口
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))  # 一行两列布局

            # 显示裁剪后的图像
            axes[0].imshow(cropped_np)
            axes[0].set_title('Cropped Image')
            axes[0].axis('off')  # 关闭坐标轴

            # 显示查询图像
            axes[1].imshow(query_np)
            axes[1].set_title('Query Image')
            axes[1].axis('off')  # 关闭坐标轴

            temp_index = index % alltopk
            output_path = os.path.join(save_path, query_name.split("@@")[0]+temp_class+'_'+str(temp_index) +'.jpg')
            # 保存图像
            plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=300)
            # print(f"Saved combined image to {output_path}")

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


def visualize_pair(fine_result, all_warp_image, H_dict, db_path, save_path):

    for index, onepair in enumerate(fine_result.keys()):
        query_name = onepair
        rot = eval(query_name.split('@@')[1].split('.')[0])
        query_image_rgb = all_warp_image[query_name]
        ori_width, ori_height = H_dict[query_name][-2:]
        db_name = fine_result[onepair][0]
        pred_points = np.array(fine_result[onepair][1], dtype=np.float32).reshape(4,2)
        db_img_path = os.path.join(db_path, db_name)
        db_img = Image.open(db_img_path)
        crop_img_match = four_point_crop(db_img, pred_points, ori_width, ori_height)

        # 创建一个新的图形窗口
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))  # 一行两列布局
        # 显示裁剪后的图像
        rotated_np= rotate_image(query_image_rgb, -rot)
        # # 使用 np.where 找到所有非零像素的位置
        coords = np.where(np.any(rotated_np != [0, 0, 0], axis=-1))
        if len(coords[0]) == 0:
            print("No non-zero pixels found.")
            return
        
        y_min, y_max = coords[0].min(), coords[0].max()
        x_min, x_max = coords[1].min(), coords[1].max()

        # # 裁剪图像
        cropped_np = rotated_np[y_min:y_max+1, x_min:x_max+1]
        axes[0].imshow(cropped_np)
        axes[0].set_title('query_image_rgb')
        axes[0].axis('off')  # 关闭坐标轴

        # 显示查询图像
        axes[1].imshow(crop_img_match)
        axes[1].set_title('Our Result')
        axes[1].axis('off')  # 关闭坐标轴

        output_path = os.path.join(save_path, query_name.split("@@")[0]+'.jpg')
        # 保存图像
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=300)

