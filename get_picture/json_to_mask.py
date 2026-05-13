#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import cv2
import numpy as np
import argparse


def convert_one_json(json_path, image_dir, save_dir, traversable_labels):
    """
    将 X-AnyLabeling / LabelMe 格式 json 转成 ORFD 使用的 xxx_fillcolor.png
    可通行区域：白色 255,255,255
    其他区域：黑色 0,0,0
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 读取图像尺寸
    image_name = data.get("imagePath", None)

    if image_name is None:
        base_name = os.path.splitext(os.path.basename(json_path))[0]
        image_name = base_name + ".png"

    image_name = os.path.basename(image_name)
    image_path = os.path.join(image_dir, image_name)

    img = cv2.imread(image_path)

    if img is not None:
        h, w = img.shape[:2]
    else:
        # 如果找不到原图，则尝试从 json 中读取尺寸
        h = data.get("imageHeight", None)
        w = data.get("imageWidth", None)
        if h is None or w is None:
            print(f"[跳过] 找不到原图，也没有图像尺寸: {json_path}")
            return

    # 创建黑色 mask
    mask = np.zeros((h, w, 3), dtype=np.uint8)

    shapes = data.get("shapes", [])

    for shape in shapes:
        label = shape.get("label", "")
        points = shape.get("points", [])
        shape_type = shape.get("shape_type", "polygon")

        # 只处理可通行区域类别
        if label not in traversable_labels:
            continue

        if len(points) < 3:
            continue

        pts = np.array(points, dtype=np.int32)

        # 限制坐标不越界
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)

        # polygon 填充为白色
        if shape_type == "polygon":
            cv2.fillPoly(mask, [pts], (255, 255, 255))
        else:
            # 如果误用了其他形状，也尽量按多边形处理
            cv2.fillPoly(mask, [pts], (255, 255, 255))

    base_name = os.path.splitext(os.path.basename(json_path))[0]
    save_name = base_name + "_fillcolor.png"
    save_path = os.path.join(save_dir, save_name)

    cv2.imwrite(save_path, mask)
    print(f"[完成] {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_dir", required=True, help="X-AnyLabeling 导出的 json 文件夹")
    parser.add_argument("--image_dir", required=True, help="原始 RGB 图像文件夹 image_data")
    parser.add_argument("--save_dir", required=True, help="保存 ORFD 标签图的 gt_image 文件夹")
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["traversable", "freespace", "road"],
        help="表示可通行区域的类别名"
    )

    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    json_files = sorted([
        os.path.join(args.json_dir, f)
        for f in os.listdir(args.json_dir)
        if f.endswith(".json")
    ])

    print(f"找到 {len(json_files)} 个 json 文件")
    print(f"可通行类别名: {args.labels}")

    for json_path in json_files:
        convert_one_json(
            json_path=json_path,
            image_dir=args.image_dir,
            save_dir=args.save_dir,
            traversable_labels=args.labels
        )


if __name__ == "__main__":
    main()