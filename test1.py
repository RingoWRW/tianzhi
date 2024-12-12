from PIL import Image

def convert_to_grayscale(input_path, output_path):
    # 打开图像文件
    with Image.open(input_path) as img:
        # 将图像转换为灰度模式
        grayscale_img = img.convert('L')
        
        # 保存灰度图像
        grayscale_img.save(output_path)
        print(f"灰度图像已保存至: {output_path}")

# 示例用法
input_image_path = 'test_feicui/4.jpg'  # 替换为你的彩色图像路径
output_image_path = 'test_feicui/4_gray.jpg'  # 替换为你想要保存灰度图像的位置

convert_to_grayscale(input_image_path, output_image_path)