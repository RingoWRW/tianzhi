

from shapely.geometry import Polygon
import numpy as np
import matplotlib.pyplot as plt  # 用于可视化，可选
import os
import rasterio

def pixel_to_lonlat(tif_path, pred_points_array):
    # 打开 TIF 文件
    latlon = []
    with rasterio.open(tif_path) as dataset:
        # 获取仿射变换对象
        transform = dataset.transform
        for point in pred_points_array:
        # 使用 .xy() 方法转换像素坐标 (x_pixel, y_pixel) 到地理坐标 (lon, lat)
            x_pixel, y_pixel = point
            lon, lat = rasterio.transform.xy(transform, y_pixel, x_pixel)
            latlon.append(lon)
            latlon.append(lat)

        return latlon


def calculate_iou(rect1_points, rect2_points):
    """
    计算两个旋转矩形的 IoU
    
    :param rect1_points: 第一个矩形的四个点，形状为 (4, 2) 的 NumPy 数组
    :param rect2_points: 第二个矩形的四个点，形状为 (4, 2) 的 NumPy 数组
    :return: 两个矩形的 IoU
    """
    # 创建多边形对象
    poly1 = Polygon(rect1_points).convex_hull
    poly2 = Polygon(rect2_points).convex_hull

    # 计算交集和并集区域
    intersection_area = poly1.intersection(poly2).area
    union_area = poly1.union(poly2).area

    # 计算 IoU
    iou = intersection_area / union_area if union_area > 0 else 0

    return iou

def eval(fine_result, gt_txt, save_txt):

    gt_points = {}
    all_iou = []
    with open(gt_txt, 'r') as f:
        for line in f:
            name = line.split()[0]
            db_name =  line.split()[1]
            points = np.array(line.split()[2:]).reshape(-1, 2).astype(np.float32)
            gt_points[name] = [db_name, points]
    
    with open(save_txt, 'w') as f:
        for key in fine_result.keys():
            query_name = key.split('@@')[0]
            db_type = fine_result[key][0].split('.')[0]
            if query_name in gt_points.keys():
                db_name = gt_points[query_name][0]
            else:
                continue    
            
            if db_type == db_name:
                pred_points = fine_result[key][1]
                pred_points_array = np.array(pred_points).reshape(-1, 2).astype(np.float32)
                gt_points_array = gt_points[query_name][1]
                iou = calculate_iou(pred_points_array, gt_points_array)
                info = query_name + ' ' + db_name + ' ' + ' '.join(f"{val:.2f}" for val in pred_points) + ' ' + str(iou) +  '\n'
                f.write(info)
                all_iou.append(iou)

        av_iou = sum(all_iou) / len(gt_points.keys())
        print('average iou:', av_iou)
        

def translonlat(fine_result, save_txt, db_path):
    with open(save_txt, 'w') as f:
        for key in fine_result.keys():
            query_name = key.split('@@')[0]
            query_back = key.split('.')[1]
            db_name = fine_result[key][0]
            pred_points = fine_result[key][1]
            pred_points_array = np.array(pred_points).reshape(-1, 2).astype(np.float32)
            db_img_path = os.path.join(db_path, db_name)
            lonlat=pixel_to_lonlat(db_img_path, pred_points_array)
            # info = query_name+'.'+query_back  +' '+ ' '.join(f"{val:.2f}" for val in lonlat) +   '\n'
            info = query_name+'.'+query_back  +' '+ ' '.join(f"{val}" for val in lonlat) +   '\n'
            f.write(info)
    print("----------------------------------------Write Finish------------------------------")