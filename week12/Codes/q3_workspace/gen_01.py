import cv2, numpy as np, json
img = cv2.imread("Outputs/q3_workspace/enhanced.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# 使用高斯模糊與邊緣檢測模擬素描效果
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blurred, 50, 150)
# 將邊緣轉為黑白素描風格
pencil_sketch = np.zeros_like(img)
pencil_sketch[:, :, 0] = edges
pencil_sketch[:, :, 1] = edges
pencil_sketch[:, :, 2] = edges
# 保存結果
cv2.imwrite("Outputs/q3_workspace/matterhorn_sketch.jpg", pencil_sketch)
print(json.dumps({"output": "Outputs/q3_workspace/matterhorn_sketch.jpg", "size": [1352, 2048]}))
