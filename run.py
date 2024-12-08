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
from match.match import match_image_coarse, match_image_fine
from salad.eval import load_model
from ourutils import util
from ourutils import eval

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

#-------------------------setting---------------------------------------------------


def main(input_path, output_path):

    if not os.path.exists(output_path):
        os.makedirs(output_path)
    output_path_retrieval_txt = output_path + '/' + 'retrieval.txt'
    output_path_final_txt = output_path + '/' + 'RESULT.txt'

    gt_txt = "test_image/query_pose.txt"
   
    query_path = input_path + '/test_image'
    db_path = input_path + '/test_base_map'
    method = 'salad'
    
    retrieval_pth_path = os.path.join(root_dir, 'salad', 'dino_salad.ckpt')
    
    # salad
    model = load_model(retrieval_pth_path)

    all_dbimg_list = sorted(glob(os.path.join(db_path + '/*.TIF')), key=lambda x: int(x.split('/')[-1].split('.')[0]))

    # h5 文件的路径
    output_h5 = os.path.join(root_dir, 'h5')
    if not os.path.exists(output_h5):
        os.makedirs(output_h5)
    
    pair = None

    # step 1 query global feature
    global_query_feature_name, global_query_feature, H_dict, all_warp_images = retrieval_query.main(confs=confs_query[method], model=model, image_dir=query_path)


    for img_path in tqdm(all_dbimg_list):
        img_name = img_path.split('/')[-1].split('.')[0]
        img_h5_path = os.path.join(output_h5, img_name+'.h5')
        if not os.path.exists(img_h5_path):
            global_db_feature_name, global_db_feature = retrieval_db.main(confs=confs_db[method], image_dir=img_path, model=model)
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
            global_db_feature_name, global_db_feature = util.get_descriptors(img_h5_path, img_path)
        
        # step 2 pair similarity
        pair = pair_from_feature.retrieval_result(global_db_feature, global_db_feature_name, global_query_feature, global_query_feature_name, 10, 20, output_path_retrieval_txt, pair)
        
    # step 3 using pair to matching  rerank top 1
    coarse_match = match_image_coarse(pair, all_warp_images, db_path,  20)
    # step 4 top 1 and iter
    fine_result = match_image_fine(coarse_match, all_warp_images, db_path, query_path, H_dict, 0)
    # step eval
    eval.eval(fine_result, gt_txt, output_path_final_txt)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('input_path', nargs='?', type=str, default='/media/guan/data/tianzhibei',
                        help='Directory containing images')
    parser.add_argument('output_path', nargs='?', type=str, default='/media/guan/data/tianzhibei/result/',
                        help='Directory containing images')
    
    args = parser.parse_args()
    main(args.input_path, args.output_path)
