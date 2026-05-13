#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pyrealsense2 as rs
import cv2
import numpy as np
import os
import sys
import time


def save_calib_file(calib_path, intrinsics):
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


def extract_bag_to_orfd(bag_path, output_dir, save_interval=10):
    color_dir = os.path.join(output_dir, "image_data")
    depth_dir = os.path.join(output_dir, "dense_depth")
    calib_dir = os.path.join(output_dir, "calib")

    os.makedirs(color_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(calib_dir, exist_ok=True)

    print("读取 bag 文件:", bag_path)
    print("RGB 保存目录:", color_dir)
    print("Depth 保存目录:", depth_dir)
    print("Calib 保存目录:", calib_dir)
    print(f"每 {save_interval} 帧保存一组数据")

    pipeline = rs.pipeline()
    config = rs.config()

    # 关键：从 bag 文件回放
    rs.config.enable_device_from_file(config, bag_path, repeat_playback=False)

    align = rs.align(rs.stream.color)

    try:
        profile = pipeline.start(config)

        # 让回放尽可能快，不按真实时间播放
        playback = profile.get_device().as_playback()
        playback.set_real_time(False)

        # 使用 color 内参，因为后面 depth 会 align 到 color
        color_stream = profile.get_stream(rs.stream.color)
        color_intrinsics = color_stream.as_video_stream_profile().get_intrinsics()

        print("\n===== Color Camera Intrinsics =====")
        print("width:", color_intrinsics.width)
        print("height:", color_intrinsics.height)
        print("fx:", color_intrinsics.fx)
        print("fy:", color_intrinsics.fy)
        print("cx:", color_intrinsics.ppx)
        print("cy:", color_intrinsics.ppy)

        frame_count = 0
        save_count = 0

        while True:
            try:
                frames = pipeline.wait_for_frames()
            except RuntimeError:
                print("bag 文件读取结束")
                break

            aligned_frames = align.process(frames)

            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            frame_count += 1

            if frame_count % save_interval != 0:
                continue

            save_count += 1

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())

            timestamp_ms = color_frame.get_timestamp()
            base_name = f"bag_{int(timestamp_ms):013d}"

            color_path = os.path.join(color_dir, base_name + ".png")
            depth_path = os.path.join(depth_dir, base_name + ".png")
            calib_path = os.path.join(calib_dir, base_name + ".txt")

            cv2.imwrite(color_path, color_image)
            cv2.imwrite(depth_path, depth_image)
            save_calib_file(calib_path, color_intrinsics)

            print(f"[frame {frame_count}] 保存: {base_name}")

        print(f"完成，共保存 {save_count} 组数据")

    finally:
        pipeline.stop()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法:")
        print("python3 bag_to_orfd_frames.py 输入.bag 输出目录 [抽帧间隔]")
        print("示例:")
        print("python3 bag_to_orfd_frames.py ./data/video/realsense_record.bag ./data 10")
        sys.exit(1)

    bag_path = sys.argv[1]
    output_dir = sys.argv[2]
    save_interval = int(sys.argv[3]) if len(sys.argv) > 3 else 10

    extract_bag_to_orfd(bag_path, output_dir, save_interval)