import os
import numpy as np
from PIL import Image

# 文件夹路径，包含所有图片文件
folder_path = './data/train'

# 初始化变量
total_pixels_per_channel = 0  # 每个通道的像素总数（H×W）
sum_normalized_pixel_values = np.zeros(3)  # RGB三通道像素值累加
sum_squared_diff = np.zeros(3)  # 差平方累加

skipped_images = []  # 记录跳过的图片

print("开始计算均值和方差...")

# 第一遍遍历：计算均值
for root, dirs, files in os.walk(folder_path):
    for filename in files:
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            image_path = os.path.join(root, filename)
            try:
                image = Image.open(image_path).convert('RGB')  # 强制转换为RGB格式
                image_array = np.array(image)

                if len(image_array.shape) != 3 or image_array.shape[2] != 3:
                    skipped_images.append(image_path)
                    continue

                normalized_image_array = image_array / 255.0
                h, w, _ = normalized_image_array.shape
                
                total_pixels_per_channel += h * w  # 累加每个通道的像素数（H×W）
                sum_normalized_pixel_values += np.sum(normalized_image_array, axis=(0, 1))
                
            except Exception as e:
                print(f"处理图片出错: {image_path}, 错误: {e}")
                skipped_images.append(image_path)

if total_pixels_per_channel == 0:
    print("错误：未找到任何有效图片！")
    exit()

mean = sum_normalized_pixel_values / total_pixels_per_channel

print(f"均值计算完成，共处理 {total_pixels_per_channel} 像素/通道")

# 第二遍遍历：计算方差
for root, dirs, files in os.walk(folder_path):
    for filename in files:
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            image_path = os.path.join(root, filename)
            
            if image_path in skipped_images:
                continue
                
            try:
                image = Image.open(image_path).convert('RGB')
                image_array = np.array(image)
                
                if len(image_array.shape) != 3 or image_array.shape[2] != 3:
                    continue
                    
                normalized_image_array = image_array / 255.0
                diff = (normalized_image_array - mean) ** 2
                sum_squared_diff += np.sum(diff, axis=(0, 1))
                
            except Exception as e:
                print(f"计算方差时出错: {image_path}, 错误: {e}")

variance = sum_squared_diff / total_pixels_per_channel
std_dev = np.sqrt(variance)  # 标准差

print("\n" + "="*50)
print("计算结果：")
print("="*50)
print(f"Mean (R, G, B): {mean}")
print(f"Variance (R, G, B): {variance}")
print(f"Std Dev (R, G, B): {std_dev}")
print("="*50)

if skipped_images:
    print(f"\n⚠️  跳过 {len(skipped_images)} 张图片:")
    for img in skipped_images[:5]:  # 只显示前5个
        print(f"   - {img}")
    if len(skipped_images) > 5:
        print(f"   ... 还有 {len(skipped_images)-5} 张")
else:
    print("\n✅ 所有图片均成功处理！")
