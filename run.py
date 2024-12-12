import os
import torch
import argparse
import h5py
import numpy as np
from glob import glob
from tqdm import tqdm

import sys
root_dir = os.path.dirname(os.path.abspath(__file__))

from retrieval import retrieval_db, retrieval_query, pair_from_feature
from match.match import match_image_coarse, match_image_fine, match_image_hand
from salad.eval import load_model
from ourutils import util, eval, visualize

#-------------------------setting---------------------------------------------------

if torch.cuda.is_available():
    device = torch.device('cuda')


confs_query = {
     'salad': {
        'output': 'global-feats-salad',
        'model': {'name': 'salad'},
        'preprocessing': {'resize_max': 420},
    },
     'anyloc': {
        'output': 'global-feats-anyloc',
        'model': {'name': 'anyloc'},
        'preprocessing': {'resize_max': 224},
    },
    'mixvpr': {
        'output': 'global-feats-mixvpr',
        'model': {'name': 'mixvpr'},
        'preprocessing': {'resize_max': 320},
    }
}

confs_db = {
     'salad': {
        'output': 'global-feats-salad',
        'model': {'name': 'salad'},
        'preprocessing': {'resize_max': 420, 'interpolation': 'cv2_area',  'grayscale': False,},
    },
     'anyloc': {
        'output': 'global-feats-anyloc',
        'model': {'name': 'anyloc'},
        'preprocessing': {'resize_max': 224, 'interpolation': 'cv2_area',  'grayscale': False,},
    },
    'mixvpr': {
        'output': 'global-feats-salad',
        'model': {'name': 'salad'},
        'preprocessing': {'resize_max': 320,'interpolation': 'cv2_area',  'grayscale': False},
    }
}

cropsize = [512, 1024]

#-------------------------setting---------------------------------------------------


def main(input_path, output_path):

    if not os.path.exists(output_path):
        os.makedirs(output_path)
    output_path_retrieval_txt = output_path + '/' + 'retrieval.txt'
    output_path_hand_txt = output_path + '/' + 'retrieval_hand.txt'
    output_path_final_txt = output_path + '/' + 'RESULT.txt'
    HandFLAG = False

    gt_txt = "test_feicui/query_pose.txt"
   
    query_path = input_path + '/test_feicui'
    db_path = input_path + '/feicuiwan'
    method = 'salad'
    
    retrieval_pth_path = os.path.join(root_dir, 'salad', 'dino_salad.ckpt')
    
    # salad
    model = load_model(retrieval_pth_path)

    default_config = ['*.jpg', '*.png', '*.TIF', '*.tif']
    all_dbimg_list = []
    for ext in default_config:
        if len(glob(os.path.join(db_path, ext))) > 0:
            all_dbimg_list.extend(glob(os.path.join(db_path, ext)))

    all_dbimg_list = sorted(all_dbimg_list, key=lambda x: int(os.path.basename(x).split('.')[0]))
    # all_dbimg_list = sorted(all_dbimg_list, key=lambda x: int(x.split('/')[-1].split('.')[0]))  #TIF


    # h5 文件的路径
    output_h5 = os.path.join(root_dir, 'h5')
    if not os.path.exists(output_h5):
        os.makedirs(output_h5)
    
    # retrieval image 路径
    output_retrieval_image = os.path.join(root_dir, 'retrieval_image')
    if not os.path.exists(output_retrieval_image):
        os.makedirs(output_retrieval_image)
    
    # crop 路径
    output_crop_image = os.path.join(root_dir, 'crop_match_image')
    if not os.path.exists(output_crop_image):
        os.makedirs(output_crop_image)
    
    pair = None

    # step 0 统计地面分辨率，打印出来，方便修改crop_size
    visualize.plot_histogram(query_path)

    # step 1 query global feature
    global_query_feature_name, global_query_feature, H_dict, all_warp_images = retrieval_query.main(confs=confs_query[method], model=model, image_dir=query_path)


    for img_path in tqdm(all_dbimg_list):
        img_name = img_path.split('/')[-1].split('.')[0]
        img_h5_path = os.path.join(output_h5, img_name+'.h5')
        if not os.path.exists(img_h5_path):
            global_db_feature_name, global_db_feature = retrieval_db.main(confs=confs_db[method], image_dir=img_path, model=model, cropsize=cropsize)
            with h5py.File(img_h5_path, "a", libver="latest") as fd:
                try:
                    for index,name in enumerate(global_db_feature_name.keys()):
                        if name not in fd:
                            grp = fd.create_group(name)
                            grp.create_dataset(str(index), data=global_db_feature[index])
                        else:
                            print(f"Group '{name}' already exists, skipping.")
                except:
                    continue
        # 如果存在就需要读取
        else:
            global_db_feature_name, global_db_feature = util.get_descriptors(img_h5_path, img_path, cropsize)
        
        # step 2 pair similarity
        pair = pair_from_feature.retrieval_result(global_db_feature, global_db_feature_name, global_query_feature, global_query_feature_name, 10, 20,  pair)
    
    # step 3.1 save pair to txt，可视化pair
    util.save_retrieval_results(output_path_retrieval_txt, pair)
    visualize.visualize_retrieval(pair, query_path, db_path, output_retrieval_image, 20)

    # step 3 using pair to matching  rerank top 1
    coarse_match = match_image_coarse(pair, all_warp_images, db_path,  20, 10)
    # step 4 top 1 and iter
    fine_result = match_image_fine(coarse_match, all_warp_images, db_path, query_path, H_dict, 0)
    # step 4.1 可视化crop图像和query图像
    visualize.visualize_pair(fine_result, all_warp_images, H_dict, db_path, output_crop_image)
    # import pdb;pdb.set_trace()
    # step 4.2 对于不好的结果，构造pair_byhand，生成打点，更新结果
    if HandFLAG:
        fine_result = match_image_hand(output_path_hand_txt, fine_result, all_warp_images, db_path, H_dict)
    # import pdb;pdb.set_trace()
    # step eval
    eval.eval(fine_result, gt_txt, output_path_final_txt)
    # step 5 转经纬度
    eval.translonlat(fine_result, output_path_final_txt, db_path)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('input_path', nargs='?', type=str, default='/media/guan/data/tianzhibei',
                        help='Directory containing images')
    parser.add_argument('output_path', nargs='?', type=str, default='/media/guan/data/tianzhibei/result',
                        help='Directory containing images')
    
    args = parser.parse_args()
    main(args.input_path, args.output_path)
