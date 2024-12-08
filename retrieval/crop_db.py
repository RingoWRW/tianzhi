import os
from PIL import Image
from rasterio.windows import from_bounds
import rasterio
import numpy as np
from rasterio.windows import Window

def crop_db(db_img_path, db_dsm_path, save_path):

    crop_size = [512]
    rot = [0]

    img = Image.open(db_img_path)
    width, height = img.size

    with rasterio.open(db_dsm_path) as dataset:
        print(dataset.transform)
        # import pdb;pdb.set_trace()
        for temp_crop in crop_size:
            step = temp_crop // 4
            num_crops_width = width // step + 1
            num_crops_height = height // step + 1

            for i in range(num_crops_width):
                for j in range(num_crops_height):
                    left = i * step
                    top = j * step
                    right = left + temp_crop
                    bottom = top + temp_crop
                    crop_box = (left, top, right, bottom)
                    # 裁剪图像
                    cropped_img = img.crop(crop_box)
                    # 裁剪dsm
                    window = Window(left, bottom, temp_crop, temp_crop)
                    cropped_data = dataset.read(1, window=window)
                     # 获取裁剪后数据的行数和列数
                    height, width = cropped_data.shape
                    cropped_transform = dataset.window_transform(window)
                    # 生成行列坐标网格
                    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')

                    # 将网格坐标转换为地理坐标
                    # 将网格坐标转换为地理坐标 (使用列表解析方式展开逐行处理)
                    xs, ys = rasterio.transform.xy(cropped_transform, rows, cols, offset='center')

                    # 打印输出查看 xs 和 ys 的形状
                    # print("xs shape:", np.array(xs).shape)
                    # print("ys shape:", np.array(ys).shape)

                    # 将 xs 和 ys 展平为一维数组
                    longitudes = np.array(xs).flatten()  # 经度
                    latitudes = np.array(ys).flatten()   # 纬度
                    elevations = cropped_data.flatten()  # 高程

                    # 将经度、纬度和高程数据堆叠在一起，形成 (longitude, latitude, elevation)
                    points_3D = np.stack([longitudes, latitudes, elevations], axis=-1)
                    points_3D_HW = points_3D.reshape(height, width, 3)
                    if height != temp_crop or width != temp_crop:
                        new_points_3D_HW = np.zeros((temp_crop, temp_crop, 3))
                        new_points_3D_HW[:height, :width, :] = points_3D_HW
                        points_3D_HW = new_points_3D_HW
                        # import pdb;pdb.set_trace()
                    name_points3D = f'crop{i}+{j}_size{temp_crop}.npy'
                    save_npy_path = os.path.join(save_path, 'npy', name_points3D)
                    
                    np.save(save_npy_path, points_3D_HW)
                    for rot_temp  in rot:
                        rotated_img = cropped_img.rotate(rot_temp)
                        name = f'crop{i}+{j}_size{temp_crop}_rot{rot_temp}.jpg'
                        # rotated_img.save(os.path.join(save_path, 'rgb',name))


dbimg_path = "/media/guan/data/sparse/ExtreLoc/WarpLoc/data/DOM.tif"
dbdsm_path = "/media/guan/data/sparse/ExtreLoc/WarpLoc/data/DSM.tif"
save_path = "/media/guan/data/sparse/ExtreLoc/WarpLoc/test"    
crop_db(dbimg_path, dbdsm_path, save_path)