#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Intel RealSense D435 连续拍照脚本
实时显示彩色图像和深度图像
按空格键同时保存彩色图、原始深度图、相机内参 calib 文件
按 ESC 退出

保存目录结构：
data/
├── image_data/      保存彩色图
├── dense_depth/     保存对齐到彩色图坐标系的原始深度图
└── calib/           保存同名相机内参 txt 文件
"""

import pyrealsense2 as rs
import cv2
import numpy as np
import time
import sys
import os


def save_calib_file(calib_path, intrinsics):
    """
    保存 ORFD 项目需要的相机内参文件。

    ORFD_dataset.py 中读取的是：
        cam_K: fx 0 cx 0 fy cy 0 0 1

    intrinsics 来自 RealSense color stream。
    """
    fx = intrinsics.fx
    fy = intrinsics.fy
    cx = intrinsics.ppx
    cy = intrinsics.ppy

    with open(calib_path, "w") as f:
        f.write(
            "cam_K: "
            f"{fx:.6f} 0.000000 {cx:.6f} "
            f"0.000000 {fy:.6f} {cy:.6f} "
            "0.000000 0.000000 1.000000\n"
        )


def continuous_capture(output_dir="."):
    """
    连续拍照模式：
    按空格键保存当前彩色帧、深度帧和 calib 文件
    按 ESC 退出
    """

    # ====================== 保存路径 ======================
    color_dir = os.path.join(output_dir, "image_data")
    depth_dir = os.path.join(output_dir, "dense_depth")
    calib_dir = os.path.join(output_dir, "calib")

    os.makedirs(color_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(calib_dir, exist_ok=True)

    print("彩色图保存目录:", os.path.abspath(color_dir))
    print("深度图保存目录:", os.path.abspath(depth_dir))
    print("标定文件保存目录:", os.path.abspath(calib_dir))

    # ====================== RealSense 初始化 ======================
    pipeline = rs.pipeline()
    config = rs.config()

    # 开启彩色流
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)

    # 开启深度流
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)

    # 将深度图对齐到彩色图坐标系
    align_to = rs.stream.color
    align = rs.align(align_to)

    try:
        # 启动相机
        profile = pipeline.start(config)

        # ====================== 获取彩色相机真实内参 ======================
        color_stream = profile.get_stream(rs.stream.color)
        color_video_profile = color_stream.as_video_stream_profile()
        color_intrinsics = color_video_profile.get_intrinsics()

        print("\n===== Color Camera Intrinsics =====")
        print("width:", color_intrinsics.width)
        print("height:", color_intrinsics.height)
        print("fx:", color_intrinsics.fx)
        print("fy:", color_intrinsics.fy)
        print("cx:", color_intrinsics.ppx)
        print("cy:", color_intrinsics.ppy)
        print("model:", color_intrinsics.model)
        print("coeffs:", color_intrinsics.coeffs)

        print("\nORFD calib 格式：")
        print(
            "cam_K: "
            f"{color_intrinsics.fx:.6f} 0.000000 {color_intrinsics.ppx:.6f} "
            f"0.000000 {color_intrinsics.fy:.6f} {color_intrinsics.ppy:.6f} "
            "0.000000 0.000000 1.000000"
        )

        print("\n相机已启动，实时显示中...")
        print("操作说明：")
        print("  【空格】- 同时保存彩色图、原始深度图和 calib 文件")
        print("  【ESC】 - 退出程序")

        frame_count = 0

        while True:
            # 等待新的一帧
            frames = pipeline.wait_for_frames()

            # 深度图对齐到彩色图
            aligned_frames = align.process(frames)

            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            # 彩色图，BGR 格式
            color_image = np.asanyarray(color_frame.get_data())

            # 原始深度图，uint16，单位通常是 depth_scale 对应的深度单位
            depth_image = np.asanyarray(depth_frame.get_data())

            # 伪彩色深度图，仅用于显示，不保存
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03),
                cv2.COLORMAP_JET
            )

            # 显示画面
            cv2.imshow(
                "Color Image - Press SPACE to capture, ESC to quit",
                color_image
            )
            cv2.imshow("Depth Image - Display Only", depth_colormap)

            key = cv2.waitKey(1) & 0xFF

            # ====================== 空格键保存 ======================
            if key == 32:
                frame_count += 1
                timestamp = time.strftime("%Y%m%d_%H%M%S")

                # 彩色图、深度图、calib 使用同一个文件名前缀
                base_name = f"{timestamp}_{frame_count}"

                color_filename = base_name + ".png"
                depth_filename = base_name + ".png"
                calib_filename = base_name + ".txt"

                color_path = os.path.join(color_dir, color_filename)
                depth_path = os.path.join(depth_dir, depth_filename)
                calib_path = os.path.join(calib_dir, calib_filename)

                # 保存彩色图
                cv2.imwrite(color_path, color_image)

                # 保存原始深度图，16 位 PNG
                cv2.imwrite(depth_path, depth_image)

                # 保存同名相机内参文件
                save_calib_file(calib_path, color_intrinsics)

                print(f"[{frame_count}] 彩色图已保存: {color_path}")
                print(f"[{frame_count}] 深度图已保存: {depth_path}")
                print(f"[{frame_count}] 标定文件已保存: {calib_path}")

            # ====================== ESC 退出 ======================
            elif key == 27:
                print("用户按下 ESC，退出程序")
                break

    except Exception as e:
        print(f"发生错误: {e}")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("相机已关闭")


if __name__ == "__main__":
    # 命令行参数作为 data 根目录
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "."

    continuous_capture(output_dir)