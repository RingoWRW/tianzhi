
from glob import glob
from tqdm import tqdm
from PIL import Image
import random

input_path = "/media/guan/data/tianzhibei/rot_image/"
save_path = "/media/guan/data/tianzhibei/test_image1/"
img_list = glob(input_path + "*.jpg")

for img in tqdm(img_list):
    rgb_img = Image.open(img)
    rgb_img = rgb_img.rotate(random.randint(0, 360), expand=True)
    name = img.split('/')[-1]
    rgb_img.save(save_path + name)