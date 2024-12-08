from tqdm import tqdm
from PIL import Image
from glob import glob
import os
import argparse
from types import SimpleNamespace
import cv2
import PIL.Image
import numpy as np
import torch
from pathlib import Path
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

if torch.cuda.is_available():
    device = 'cuda'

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
        raise ValueError(f'Unknown interpolation {interp}.')
    return resized

def transform_image(image, conf):
    image = np.array(image)
    image = image.astype(np.float32)
    size = image.shape[:2][::-1]

    scale_x, scale_y = conf["resize_max"] / size[0], conf["resize_max"] / size[1]
    size_new = (int(round(size[0]*scale_x)), int(round(size[1]*scale_y)))

    image = resize_image(image, size_new, conf["interpolation"])

    if conf["grayscale"]:
        image = image[None]
    else:
        image = image.transpose((2, 0, 1))  # HxWxC to CxHxW

    image = image / 255.

    data = {'image': image, 'original_size': np.array(size)}
    return data


def crop_single_image(crop_size, img_path, model, confs, idx, batch_size, step, rot):
    img = Image.open(img_path)
    width, height = img.size

    temp_class = img_path.split('/')[-1].split('.')[0]
    data_list = []

    num_crops_width = width // step + 1
    num_crops_height = height // step + 1

    global_feature_name = {}
    for i in range(num_crops_width):
        for j in range(num_crops_height):
            left = i * step
            top = j * step
            right = left + crop_size
            bottom = top + crop_size
            if right > width:
                right = width
            if bottom > height:
                bottom = height
            crop_box = (left, top, right, bottom)

            cropped_img = img.crop(crop_box)
            for rot_temp in rot:
                rotated_img = cropped_img.rotate(rot_temp)
                data = transform_image(rotated_img, confs['preprocessing'])
                data_list.append(data['image'])
                name = f'{temp_class}_crop{i}+{j}_size{crop_size}_rot{rot_temp}'
                global_feature_name[name] = idx
                idx += 1

                if idx % batch_size == 0 and idx != 0:
                    batch_images = [img for img in data_list]  
                    with torch.no_grad():
                        data_tensor = torch.tensor(np.stack(batch_images, axis=0))  # 将图像堆叠成批次
                        pred = model(data_tensor.to(device, non_blocking=True))
                        pred = pred.detach().cpu().numpy()
                        global_feature_list.append(pred)
                        del data_tensor, pred
                        data_list = []
                        batch_images.clear()

    return global_feature_name, np.concatenate(global_feature_list, axis=0), data_list


def crop_db(confs, img_path, model):
    crop_size = [512, 1024]
    rot = [0]
    global_feature_list = []
    global_feature_name = {}

    idx = 0
    batch_size = 150  # 

    temp_class = img_path.split('/')[-1].split('.')[0]
    step = crop_size[0] // 4  # assuming the step is a quarter of crop_size

    global_feature_name_all = {}
    global_feature_list_all = []

    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = []
        for crop in crop_size:
            futures.append(executor.submit(crop_single_image, crop, img_path, model, confs, idx, batch_size, step, rot))

        for future in as_completed(futures):
            feature_name, feature, remaining_data = future.result()
            global_feature_name_all.update(feature_name)
            global_feature_list_all.append(feature)

    return global_feature_name_all, np.concatenate(global_feature_list_all, axis=0)


def main(confs, image_dir, model):
    global_feature_name, global_feature = crop_db(confs, image_dir, model)
    print('Finished exporting features.')
    return global_feature_name, global_feature
