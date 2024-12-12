import os
from PIL import Image
import numpy as np
import cv2
import PIL.Image
import torch
from tqdm import tqdm
from types import SimpleNamespace
from glob import glob
from pathlib import Path

if torch.cuda.is_available():
    device = 'cuda' 

def order_points(pts):
    # 按x坐标进行排序，以区分左侧和右侧的点
    x_sorted = pts[np.argsort(pts[:, 0]), :]

    # 从排序后的点中找出最左边的两个点和最右边的两个点
    left_most = x_sorted[:2, :]
    right_most = x_sorted[2:, :]

    # 对左侧的两个点根据y坐标排序，确定左上和左下
    left_most = left_most[np.argsort(left_most[:, 1]), :]
    tl, bl = left_most

    # 对右侧的两个点根据y坐标排序，确定右上和右下
    right_most = right_most[np.argsort(right_most[:, 1]), :]
    tr, br = right_most

    # 返回按顺序排列的点
    return np.array([tl, tr, br, bl], dtype="float32")

def get_rot(rot_degrees, oriwidth, oriheight):

    center = (oriwidth//2, oriheight//2) # [500,500]
    rotation_matrix = cv2.getRotationMatrix2D(center, rot_degrees, 1.0)

    abs_cos = abs(rotation_matrix[0, 0])
    abs_sin = abs(rotation_matrix[0, 1])
    
    bound_w = int(oriheight * abs_sin + oriwidth * abs_cos)
    bound_h = int(oriheight * abs_cos + oriwidth * abs_sin)
    
    # 调整旋转矩阵中的平移部分
    rotation_matrix[0, 2] += (bound_w / 2) - center[0]
    rotation_matrix[1, 2] += (bound_h / 2) - center[1]

    return rotation_matrix, bound_w, bound_h

def get_homo(img_path):
    
    image = cv2.imread(img_path)
    # import pdb;pdb.set_trace()
    height, width, _ = image.shape
    # 保证通道为3，全色图阈值范围
    if len(image.shape) == 2 or image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 阈值处理，以便分离非黑色区域
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_contour = max(contours, key=cv2.contourArea)
    epsilon = 0.02 * cv2.arcLength(max_contour, True)
    approx = cv2.approxPolyDP(max_contour, epsilon, True)
    # import pdb;pdb.set_trace()

    # 获取四个顶点的坐标
    if len(approx) == 4:
        approx = approx.reshape(4, 2)  # 重塑为(4, 2)的数组
        ordered_points = order_points(approx)
    else:
        print('无法找到四个顶点，可能是形状不规则')

    # 计算width和height
    # import pdb;pdb.set_trace()
    width = int(np.linalg.norm(ordered_points[0] - ordered_points[1]))
    height = int(np.linalg.norm(ordered_points[0] - ordered_points[3]))

    # 目标点，即变换后的四个角的位置
    dst_points = np.array([
        [0, 0],
        [width-1, 0],
        [width-1, height-1],
        [0, height-1]
    ], dtype="float32")

    # 计算单应性矩阵
    H, _ = cv2.findHomography(ordered_points, dst_points)

    # 应用单应性矩阵进行透视变换
    warped_image = cv2.warpPerspective(image, H, (width, height))

    return H, ordered_points, warped_image, width, height

def warp_image(img_dir):
    # four_point:从左上到左下，顺时针

    globs = ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.TIF',]
    all_query_path = []
    rot_warped_img = {}
    
    for g in globs:
        all_query_path += list(glob(img_dir+'/'+g))
    sorted_all_query_path = sorted(all_query_path, key=lambda x: int(str(x).split('/')[-1].split('.')[0]))

    H_dict = {}
    for temp_path in sorted_all_query_path:
        one_H, four_point, ori_img, ori_width, ori_height  = get_homo(temp_path)

        # PIL Image使用
        # ori_img_new = ori_img[:,:,::-1]
        # ori_img_new = ori_img_new.astype(np.uint8)

        rot_list  = [angle for angle in range(0, 360, 5)]
        # [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
        # name = str(temp_path).split('/')[-1]
        # H_dict[name] = [one_H, four_point]
        for rot in rot_list:
            # ori_pil = PIL.Image.fromarray(ori_img_new)
            rot_matrix,bound_w, bound_h = get_rot(rot, ori_width, ori_height)
            rot_img = cv2.warpAffine(ori_img, rot_matrix, (bound_w, bound_h))
            rot_img_new = rot_img[:,:,::-1]
            # import matplotlib.pyplot as plt
            # plt.imshow(rot_img_new)
            # plt.axis('off')  # 不显示坐标轴
            # plt.show()
            # import pdb;pdb.set_trace()
            # rot_img = ori_pil.rotate(rot)# get_rot(rot, ori_img)#ori_pil
            
            temp_class = str(temp_path).split('/')[-1].split('.')[0]
            temp_back = str(temp_path).split('/')[-1].split('.')[1]
            save_name = temp_class + '@@' + str(rot) + '.' + temp_back
            H_dict[save_name] = [one_H, four_point, rot_matrix, ori_width, ori_height]
            rot_warped_img[save_name] = rot_img_new
    
    return H_dict, rot_warped_img

def resize_image(image, size, interp):
    if interp.startswith('cv2_'):
        interp = getattr(cv2, 'INTER_'+interp[len('cv2_'):].upper())
        h, w = image.shape[:2]
        if interp == cv2.INTER_AREA and (w < size[0] or h < size[1]):
            interp = cv2.INTER_LINEAR
        resized = cv2.resize(image, size, interpolation=interp)
    elif interp.startswith('pil_'):
        interp = getattr(PIL.Image, interp[len('pil_'):].upper())
        resized = PIL.Image.fromarray(image.astype(np.uint8))
        resized = resized.resize(size, resample=interp)
        resized = np.asarray(resized, dtype=image.dtype)
    else:
        raise ValueError(
            f'Unknown interpolation {interp}.')
    return resized

def read_image(image, grayscale=False):
    # if grayscale:
    #     mode = cv2.IMREAD_GRAYSCALE
    # else:
    #     mode = cv2.IMREAD_COLOR
    # image = cv2.imread(str(path), mode)
    # if image is None:
    #     raise ValueError(f'Cannot read image {path}.')
    # if not grayscale and len(image.shape) == 3:
    #     image = image[:, :, ::-1]  # BGR to RGB
    return np.array(image)

class ImageDataset(torch.utils.data.Dataset):
    default_conf = {
        'globs': ['*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.TIF',],
        'grayscale': False,
        'resize_max': None,
        'resize_force': False,
        'interpolation': 'cv2_area',  # pil_linear is more accurate but slower
    }

    def __init__(self, root, conf, paths=None):
        self.conf = conf = SimpleNamespace(**{**self.default_conf, **conf})
        self.all_img_dict = root
        self.keys = list(root.keys())

        # paths = []
        # for g in conf.globs:
        #     paths += glob.glob((Path(root) / "**" / g).as_posix(), recursive=True)
        # if len(paths) == 0:
        #     raise ValueError(f"Could not find any image in root: {root}.")
        # paths = sorted(set(paths))
        # self.names = [Path(p).relative_to(root).as_posix() for p in paths]
       

    def __getitem__(self, idx):
        name = self.keys[idx]
        image = read_image(self.all_img_dict[name], self.conf.grayscale)
        image = image.astype(np.float32)
        size = image.shape[:2][::-1]

        scale_x, scale_y = self.conf.resize_max / size[0], self.conf.resize_max / size[1]
        size_new = (int(round(size[0]*scale_x)), int(round(size[1]*scale_y)))


        image = resize_image(image, size_new, self.conf.interpolation)

        if self.conf.grayscale:
            image = image[None]
        else:
            image = image.transpose((2, 0, 1))  # HxWxC to CxHxW
        image = image / 255.

       
           # 检查每个通道的每个像素是否为黑色或白色
        black_mask = np.all(image == 0, axis=0)  # 所有通道均为 0 即为黑色
        white_mask = np.all(image == 1, axis=0)  # 所有通道均为 1 即为白色

        # 将黑色和白色区域的掩膜合并
        mask = ~(black_mask | white_mask)  # 黑色和白色的区域被置为 False，其他区域为 True
        # check mask
        # import pdb;pdb.set_trace()
        # plt.imshow(mask)  # 'binary' will use black and white
        # plt.axis('off')
        # plt.show()

        # 将 mask 转换为 0 和 1
        mask = mask.astype(np.float32)

        # 将掩膜扩展为 CxHxW，确保每个通道都应用相同的掩膜
        mask = np.expand_dims(mask, axis=0)  # 变为 1xHxW
        mask = np.repeat(mask, image.shape[0], axis=0)  # 变为 CxHxW

        # 将掩膜应用到图像上，过滤掉黑色和白色区域
        image *= mask  # 图像和掩膜按位相乘，黑色和白色区域变为 0

        data = {
            'image': image,
            'original_size': np.array(size),
        }
        return data

    def __len__(self):
        return len(self.keys)



def extract_feature(confs, model, img_dir):

    global_feature_name = {}
    global_feature_list = []

    H_dict, all_warp_images = warp_image(img_dir)

    dataset = ImageDataset(all_warp_images, confs['preprocessing'])
    if len(dataset.keys) == 0:
        print('Skipping the reference global feature extraction.')
        return False
    
    loader = torch.utils.data.DataLoader(
        dataset, num_workers=0, shuffle=False, pin_memory=True)
    
    for idx, data in enumerate(tqdm(loader)):
        name =  dataset.keys[idx]
        # pred = model(data['image'].to('cuda', non_blocking=True))
        pred = model(data['image'].to('cuda', non_blocking=True))
        pred = pred.detach().cpu().numpy()
        # pred = pred.cpu().numpy()
        global_feature_list.append(pred)
        global_feature_name[name] = idx
    
    return global_feature_name, np.concatenate(global_feature_list, axis=0), H_dict, all_warp_images
        

def main(confs, model, image_dir):

    global_feature_name, global_feature, H_dict, all_warp_images = extract_feature(confs, model, image_dir)
    print('Finished exporting features.')

    return global_feature_name, global_feature, H_dict, all_warp_images