import cv2
import numpy as np
import json

# 加载增强后的图片
img = cv2.imread("Outputs/q3_workspace/enhanced.jpg")

# 将图片转换为灰度图
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 应用高斯模糊
blurred = cv2.GaussianBlur(gray, (21, 21), 0)

# 应用双阈值
T = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
T = cv2.bitwise_not(T)

# 将结果保存为 Outputs/q3_workspace/matterhorn_sketch.jpg
cv2.imwrite("Outputs/q3_workspace/matterhorn_sketch.jpg", T)

# 获取图片大小
h, w = gray.shape[:2]

# 打印输出路径与尺寸
print(json.dumps({"output": "Outputs/q3_workspace/matterhorn_sketch.jpg", "size": [w, h]}))
