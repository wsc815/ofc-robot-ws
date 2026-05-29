import cv2
import numpy as np

rgb_path = "/home/ubuntu/lhdros2_ws/src/get_picture/data3/image_data/bag_1778660944990.png"
depth_path = "/home/ubuntu/lhdros2_ws/src/get_picture/data3/dense_depth/bag_1778660944990.png"

rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

max_depth = 5000
depth_clipped = np.clip(depth, 0, max_depth)
depth_8u = cv2.convertScaleAbs(depth_clipped, alpha=255.0 / max_depth)

depth_color = cv2.applyColorMap(depth_8u, cv2.COLORMAP_JET)
depth_color[depth == 0] = [0, 0, 0]

if depth_color.shape[:2] != rgb.shape[:2]:
    depth_color = cv2.resize(depth_color, (rgb.shape[1], rgb.shape[0]))

overlay = cv2.addWeighted(rgb, 0.6, depth_color, 0.4, 0)

cv2.imshow("RGB + Depth Overlay", overlay)
cv2.waitKey(0)
cv2.destroyAllWindows()