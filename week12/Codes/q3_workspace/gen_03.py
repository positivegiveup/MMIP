import cv2
import numpy as np
import json

# 读取全景图像
panorama = cv2.imread("Outputs/q3_workspace/panorama.jpg")

# 获取全景图像的尺寸
if panorama is None:
    print("Error: Unable to read panorama image.")
else:
    height, width = panorama.shape[:2]

    # 创建一个新的正方形图像，大小为全景图像的两倍
    new_image = np.zeros((height * 2, width * 2, 3), dtype=np.uint8)

    # 将全景图像复制到新图像的中心位置
    new_image[height:height*2, width:width*2] = panorama

    # 将新图像保存为Outputs/q3_workspace/little_planet.jpg
    cv2.imwrite("Outputs/q3_workspace/little_planet.jpg", new_image)

print(json.dumps({"output": "Outputs/q3_workspace/little_planet.jpg", "size": [width*2, height*2]}))
