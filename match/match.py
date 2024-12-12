import os
from PIL import Image
import cv2
Image.MAX_IMAGE_PIXELS = None 

import argparse
import numpy as np
import time
from tqdm import tqdm

os.sys.path.append("../") 
from match.lofty import LoFTR
import torch
import yaml

from romatch import roma_outdoor

# 可视化
from ourutils.visualize import plot_matches
from ourutils.crop import four_point_crop
from ourutils.util import is_rectangle, clamp_points

abs_path = os.path.dirname(os.path.abspath(__file__))
ckpt_path_roma = abs_path + '/roma_outdoor.pth'
ckpt_path_dino = abs_path + '/dinov2_vitl14_pretrain.pth'
ckpt_path = abs_path + '/outdoor_ds.ckpt'
yml_path = abs_path + '/loftr.yml'

roma_model = roma_outdoor(device='cuda', weights=ckpt_path_roma, dinov2_weights=ckpt_path_dino)

with open(yml_path, 'r') as f:
    args = yaml.load(f, Loader=yaml.FullLoader)['default']
    args['ckpt'] = ckpt_path
model = LoFTR(args)
matcher = lambda im1, im2: model.match_pairs(im1, im2)

# 定义鼠标回调函数
def click_event(event, x, y, flags, param):
    
    if event == cv2.EVENT_LBUTTONDOWN:  # 左键点击事件
        # 获取点击的坐标并添加到列表
        points, count_var = param
        points.append((x, y))
        print(f"Clicked point: ({x}, {y})")
    

def get_rot(rot_degrees, oriwidth, oriheight):

    # 将角度转换为弧度
    center = (oriwidth//2, oriheight//2) # 
    rotation_matrix = cv2.getRotationMatrix2D(center, rot_degrees, 1.0)
    new_column = np.array([[0., 0., 1.]])
    rotation_matrix = np.vstack((rotation_matrix, new_column))

    return rotation_matrix

def match_image_coarse(pair, all_warp_image, db_path, topk, reranknum):

    group_result = {}
    match_result = {}
    for i in range(0, len(pair), topk):
        group = pair[i:i+topk]
        name = pair[i][0].split('@')[0]
        group_result[name] = group
    
    for name in tqdm(group_result.keys()):
        match_pair = group_result[name]
        # rerank
        match_list = []
        for onepair in match_pair:
            query_name = onepair[0]
            crop_db_name = onepair[1]
            query_image_rgb = all_warp_image[query_name]
            # generate mask
            mask = np.all(query_image_rgb == [0, 0, 0], axis=-1)
            # read and crop db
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
            # matching 
            query_image_Image =  Image.fromarray(query_image_rgb)
            matches, _, _, _ = matcher(query_image_Image, cropped_img)
            # save matching
            match_list.append((matches.shape[0], onepair))
            #

        sorted_match_list = sorted(match_list, key=lambda x: x[0], reverse=True)
        # query_name = sorted_match_list[0][1][0]
        # crop_db_name = sorted_match_list[0][1][1]
        # match_result[query_name] = crop_db_name
        # todo 目前选择的是所有的top10,后续可以优化
        top_10_matches = sorted_match_list[:reranknum]
        for match in top_10_matches:
            query_name = match[1][0]
            crop_db_name = match[1][1]
            if query_name not in match_result:
                match_result[query_name] = [crop_db_name, 0]
            else:
                match_result[query_name][1] += 1
                count = match_result[query_name][1]
                query_name = f"{query_name}##{count}"
                match_result[query_name] = [crop_db_name, count]
        match_list = []
    
    return match_result


def match_image_fine(match_result, all_warp_image, db_path,  query_path, H_dict, iter):

    result_point = {}

    keys = list(match_result.keys())

    batch_size = 10

    # 使用 tqdm 包装迭代器以显示进度条
    for i in tqdm(range(0, len(keys), batch_size), desc="Processing batches"):
        # 提取当前批次的键
        batch_keys = keys[i:i + batch_size]
        top1_result = {}
        for index, key in enumerate(batch_keys):
            
            if "##" in key:
                query_name = key.split("##")[0]
            else:
                query_name = key
            crop_db_name = match_result[key][0]
            query_image_rgb = all_warp_image[query_name]
            # generate mask
            # mask = np.all(query_image_rgb == [0, 0, 0], axis=-1)
            # mask_expanded = np.expand_dims(mask, axis=2)  # 形状变为 (height, width, 1)
            # mask_tiled = np.repeat(mask_expanded, 3, axis=2)  # 形状变为 (height, width, 3)
            # query_image_rgb_masked = query_image_rgb * mask_tiled
            # read and crop db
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
            
            # using roma to match
            query_image_rgb =  Image.fromarray(query_image_rgb)
            warp, certainty = roma_model.match(query_image_rgb, cropped_img, device='cuda')
            matches, certainty = roma_model.sample(warp, certainty)
            W_A, H_A = query_image_rgb.size
            W_B, H_B = cropped_img.size
            kptsA, kptsB = roma_model.to_pixel_coordinates(matches, H_A, W_A, H_B, W_B)
            H_query_db, _ = cv2.findHomography(kptsA.cpu().numpy(),kptsB.cpu().numpy(), cv2.RANSAC, 5.0)

            # plot match
            # parent_dir = os.path.dirname(db_path)
            # match_save_path = os.path.join(parent_dir, 'match_result')
            # if not os.path.exists(match_save_path):
            #     os.makedirs(match_save_path)
            # save_match_path = os.path.join(match_save_path, query_name+ '.png')
            # all_points = torch.cat((kptsA, kptsB), dim=1)
            # plot_matches(query_image_rgb, cropped_img, all_points, sav_fig=save_match_path)
            # import pdb;pdb.set_trace()
            # compute four points
            ori_width, ori_height = H_dict[query_name][-2:]
            query_rot_matrix = H_dict[query_name][-3]
            query_rot_matrix_extended = np.vstack((query_rot_matrix, [0, 0, 1])) # 检验是否旋转矩阵正确

            ori_points = np.array([[0, 0], [ori_width-1, 0], [ori_width-1, ori_height-1], [0, ori_height-1]])
            ori_points_homogeneous = np.hstack((ori_points, np.ones((ori_points.shape[0], 1))))
            rot_query_points_homogeneous = np.dot(query_rot_matrix_extended, ori_points_homogeneous.T) # 逆时针旋转
            # 单应
            rot_query_points_homogeneous = np.dot(H_query_db,rot_query_points_homogeneous)
            # # 去旋转黑边的单应变换
            rot_H =  H_dict[query_name][0]
            rot_query_points = np.dot(rot_H, rot_query_points_homogeneous)
            rot_query_points = rot_query_points_homogeneous[:2,:]/rot_query_points_homogeneous[2,:]

            rot_query_points = rot_query_points.T
            left_top_x = rot_query_points[0][0] + left
            left_top_y = rot_query_points[0][1] + top
            right_top_x = rot_query_points[1][0] + left
            right_top_y = rot_query_points[1][1] + top
            right_bottom_x = rot_query_points[2][0] + left
            right_bottom_y = rot_query_points[2][1] + top
            left_bottom_x = rot_query_points[3][0] + left
            left_bottom_y = rot_query_points[3][1] + top
            print(left_top_x, left_top_y, right_top_x, right_top_y, right_bottom_x, right_bottom_y, left_bottom_x, left_bottom_y)
            # 判断是否构成矩形
            points_for_crop = np.array([[left_top_x, left_top_y], [right_top_x, right_top_y], [right_bottom_x, right_bottom_y], [left_bottom_x, left_bottom_y]], dtype=np.float32)

            # 记录top 1
            if index == 0:
                top1_result[index] = [ query_name, temp_class, points_for_crop, width, height]
            
            # import pdb;pdb.set_trace()
            if is_rectangle(points_for_crop) and iter > 0:
            # 迭代
            # points_for_crop = np.array([[left_top_x, left_top_y], [right_top_x, right_top_y], [right_bottom_x, right_bottom_y], [left_bottom_x, left_bottom_y]], dtype=np.float32)
                crop_img_match = four_point_crop(img, points_for_crop, ori_width, ori_height)
                for iter_num in range(iter):
                    ori_query_name = query_name.split("@@")[0]  #保存原始名字,todo
                    query_image_path = os.path.join(query_path, ori_query_name+'.jpg')
                    ori_query_image = Image.open(query_image_path)
                    # query_image_rgb =  Image.fromarray(ori_query_image)
                    warp, certainty = roma_model.match(crop_img_match, ori_query_image, device='cuda')
                    matches, certainty = roma_model.sample(warp, certainty)
                    W_A, H_A = crop_img_match.size
                    W_B, H_B = ori_query_image.size
                    kptsA, kptsB = roma_model.to_pixel_coordinates(matches, H_A, W_A, H_B, W_B)
                    H_query_db, _ = cv2.findHomography(kptsA.cpu().numpy(),kptsB.cpu().numpy(), cv2.RANSAC, 5.0)
                    #plot
                    # save_match_path = os.path.join(match_save_path, ori_query_name+str(iter_num)+ '.png')
                    # all_points = torch.cat((kptsA, kptsB), dim=1)
                    # plot_matches(crop_img_match, ori_query_image, all_points, sav_fig=save_match_path)

                    points_for_crop_homogeneous = np.hstack((points_for_crop, np.ones((points_for_crop.shape[0], 1))))
                    new_four_points = np.dot(H_query_db, points_for_crop_homogeneous.T)
                    new_four_points = new_four_points[:2,:]/new_four_points[2,:]
                    new_four_points = np.float32(new_four_points.T)
                    crop_img_match = four_point_crop(img, new_four_points, ori_width, ori_height)
                    points_for_crop = new_four_points
                    print(points_for_crop)
            elif is_rectangle(points_for_crop):
                # 记录四个点
                if "##" in query_name:
                    query_name = query_name.split("##")[0]
                else:
                    query_name = query_name
                # 保证范围有效
                points_for_crop = clamp_points(points_for_crop, width, height)
                result_point[query_name] = [temp_class, points_for_crop]
                break
            elif index == 9:
                # top 1的结果返回
                points_for_crop = top1_result[0][2]
                query_name = top1_result[0][0]
                temp_class = top1_result[0][1]
                width = top1_result[0][3]
                height = top1_result[0][4]
                points_for_crop = clamp_points(points_for_crop, width, height)
                if "##" in query_name:
                    query_name = query_name.split("##")[0]
                else:
                    query_name = query_name
                result_point[query_name] = [temp_class, points_for_crop]
                

            # todo 10次都失败怎么办
            # result_point

    return result_point      


def match_image_hand(hand_pair, fine_result, all_warp_images, db_path,  H_dict):

    with open(hand_pair, 'r') as f:
        for line in f:
            mkpts1r = []
            mkpts0q = []
            query_name, crop_db_name = line.strip().split(' ')
            query_rgb = all_warp_images[query_name]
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

            cv2.namedWindow('Image Q')
            cv2.setMouseCallback('Image Q', click_event, param=[mkpts0q, 'q'])
            cv2.namedWindow('Image R')
            cv2.setMouseCallback('Image R', click_event, param=[mkpts1r, 'r'])

            imgq = cv2.cvtColor(query_rgb, cv2.COLOR_RGB2BGR)
            imgr = cv2.cvtColor(np.array(cropped_img), cv2.COLOR_RGB2BGR)

            # 显示图片
            while True:
                cv2.imshow('Image Q', imgq)
                cv2.imshow('Image R', imgr)
                
                # 按下 'q' 键退出
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

    #         # 关闭窗口
            cv2.destroyAllWindows()
            mkpts0q = np.array(mkpts0q)
            mkpts1r = np.array(mkpts1r)
            H_query_db, _ = cv2.findHomography(mkpts0q, mkpts1r, cv2.RANSAC, 5.0)
            ori_width, ori_height = H_dict[query_name][-2:]
            query_rot_matrix = H_dict[query_name][-3]
            query_rot_matrix_extended = np.vstack((query_rot_matrix, [0, 0, 1])) # 检验是否旋转矩阵正确

            ori_points = np.array([[0, 0], [ori_width-1, 0], [ori_width-1, ori_height-1], [0, ori_height-1]])
            ori_points_homogeneous = np.hstack((ori_points, np.ones((ori_points.shape[0], 1))))
            rot_query_points_homogeneous = np.dot(query_rot_matrix_extended, ori_points_homogeneous.T) # 逆时针旋转
            # 单应
            rot_query_points_homogeneous = np.dot(H_query_db,rot_query_points_homogeneous)
            # # 去旋转黑边的单应变换
            rot_H =  H_dict[query_name][0]
            rot_query_points = np.dot(rot_H, rot_query_points_homogeneous)
            rot_query_points = rot_query_points_homogeneous[:2,:]/rot_query_points_homogeneous[2,:]

            rot_query_points = rot_query_points.T
            left_top_x = rot_query_points[0][0] + left
            left_top_y = rot_query_points[0][1] + top
            right_top_x = rot_query_points[1][0] + left
            right_top_y = rot_query_points[1][1] + top
            right_bottom_x = rot_query_points[2][0] + left
            right_bottom_y = rot_query_points[2][1] + top
            left_bottom_x = rot_query_points[3][0] + left
            left_bottom_y = rot_query_points[3][1] + top

            points_for_crop = np.array([[left_top_x, left_top_y], [right_top_x, right_top_y], [right_bottom_x, right_bottom_y], [left_bottom_x, left_bottom_y]], dtype=np.float32)
            points_for_crop = clamp_points(points_for_crop, width, height)
            if "##" in query_name:
                query_name = query_name.split("##")[0]
            else:
                query_name = query_name
            import pdb;pdb.set_trace()
            fine_result[query_name] = [temp_class, points_for_crop]
    
    return fine_result
