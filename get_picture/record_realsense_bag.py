#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pyrealsense2 as rs
import cv2
import numpy as np
import sys
import os
import time


def make_bag_path(save_path):
    """
    如果传入的是文件夹，则自动按时间生成 bag 文件名；
    如果传入的是 .bag 文件路径，则直接使用。
    """
    if save_path.endswith(".bag"):
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        return save_path

    os.makedirs(save_path, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    bag_name = f"realsense_{timestamp}.bag"
    return os.path.join(save_path, bag_name)


def record_bag(save_path):
    save_bag_path = make_bag_path(save_path)

    pipeline = rs.pipeline()
    config = rs.config()

    # 同时录制彩色流和深度流
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)

    # 录制为 RealSense bag 文件
    config.enable_record_to_file(save_bag_path)

    try:
        pipeline.start(config)

        print("开始录制 RealSense .bag 文件")
        print("保存路径:", save_bag_path)
        print("按 ESC 结束录制")
        print("当前仅显示彩色图，深度流仍会被录制到 bag 文件中")

        while True:
            frames = pipeline.wait_for_frames()

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())

            cv2.imshow("Color Recording - Press ESC to stop", color_image)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                print("停止录制")
                break

    except Exception as e:
        print(f"发生错误: {e}")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("录制完成")
        print("bag 文件保存位置:", save_bag_path)


if __name__ == "__main__":
    # 推荐传入文件夹，程序自动按时间命名
    save_path = sys.argv[1] if len(sys.argv) > 1 else "./data/video"
    record_bag(save_path)