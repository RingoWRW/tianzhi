

from shapely.geometry import Polygon
import numpy as np
import matplotlib.pyplot as plt  # 用于可视化，可选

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
    
    with open(save_txt, 'r') as f:
        for key in fine_result.keys():
            query_name = key.split('@@')[0]
            db_type = fine_result[key][0].split('.')[0]
            db_name = gt_points[query_name][0]
            if db_type == db_name:
                pred_points = fine_result[key][1]
                gt_points = gt_points[query_name][1]
                iou = calculate_iou(pred_points, gt_points)
                info = query_name + ' ' + db_name + ' ' + ' '.join(f"{val:.2f}" for val in pred_points.flatten()) + ' ' + str(iou) +  '\n'
                f.write(info)
                all_iou.append(iou)

        av_iou = sum(all_iou) / len(gt_points.keys())
        print('average iou:', av_iou)

        import pdb; pdb.set_trace()
        
     
   