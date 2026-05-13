#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import rclpy
from rclpy.node import Node

import pyrealsense2 as rs
import numpy as np

from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge


class RealSenseBagPublisher(Node):
    def __init__(self, bag_path):
        super().__init__('realsense_bag_publisher')

        self.bag_path = bag_path
        self.bridge = CvBridge()

        # 发布彩色图
        self.color_pub = self.create_publisher(
            Image,
            '/camera/color/image_raw',
            10
        )

        # 发布深度图
        self.depth_pub = self.create_publisher(
            Image,
            '/camera/depth/image_rect_raw',
            10
        )

        # 发布彩色相机内参
        self.color_info_pub = self.create_publisher(
            CameraInfo,
            '/camera/color/camera_info',
            10
        )

        # 发布深度相机内参
        self.depth_info_pub = self.create_publisher(
            CameraInfo,
            '/camera/depth/camera_info',
            10
        )

        self.pipeline = rs.pipeline()
        self.config = rs.config()

        # 从 RealSense SDK bag 文件读取
        self.config.enable_device_from_file(self.bag_path, repeat_playback=True)

        self.profile = self.pipeline.start(self.config)

        # 关闭实时模式，防止处理慢时丢帧
        playback = self.profile.get_device().as_playback()
        playback.set_real_time(False)

        self.color_intrinsics = None
        self.depth_intrinsics = None

        self.init_camera_info()

        # 按 30Hz 发布
        self.timer = self.create_timer(1.0 / 30.0, self.timer_callback)

        self.get_logger().info(f'正在离线发布 RealSense bag: {self.bag_path}')

    def init_camera_info(self):
        try:
            color_stream = self.profile.get_stream(rs.stream.color)
            color_video_profile = color_stream.as_video_stream_profile()
            self.color_intrinsics = color_video_profile.get_intrinsics()

            depth_stream = self.profile.get_stream(rs.stream.depth)
            depth_video_profile = depth_stream.as_video_stream_profile()
            self.depth_intrinsics = depth_video_profile.get_intrinsics()

            self.get_logger().info('已读取 color/depth 相机内参')

        except Exception as e:
            self.get_logger().warn(f'读取相机内参失败: {e}')

    def make_camera_info(self, intrinsics, frame_id, stamp):
        msg = CameraInfo()

        msg.header.stamp = stamp
        msg.header.frame_id = frame_id

        msg.width = intrinsics.width
        msg.height = intrinsics.height

        msg.k = [
            intrinsics.fx, 0.0, intrinsics.ppx,
            0.0, intrinsics.fy, intrinsics.ppy,
            0.0, 0.0, 1.0
        ]

        msg.p = [
            intrinsics.fx, 0.0, intrinsics.ppx, 0.0,
            0.0, intrinsics.fy, intrinsics.ppy, 0.0,
            0.0, 0.0, 1.0, 0.0
        ]

        msg.d = list(intrinsics.coeffs)
        msg.distortion_model = 'plumb_bob'

        return msg

    def timer_callback(self):
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not color_frame or not depth_frame:
                self.get_logger().warn('当前帧缺少 color 或 depth')
                return

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())

            now = self.get_clock().now().to_msg()

            # RealSense 彩色图通常是 bgr8 或 rgb8
            # 如果显示颜色不对，再把 bgr8 改成 rgb8
            color_msg = self.bridge.cv2_to_imgmsg(color_image, encoding='bgr8')
            color_msg.header.stamp = now
            color_msg.header.frame_id = 'camera_color_optical_frame'

            # RealSense D435 深度图通常是 16UC1，单位一般是毫米尺度
            depth_msg = self.bridge.cv2_to_imgmsg(depth_image, encoding='16UC1')
            depth_msg.header.stamp = now
            depth_msg.header.frame_id = 'camera_depth_optical_frame'

            self.color_pub.publish(color_msg)
            self.depth_pub.publish(depth_msg)

            if self.color_intrinsics is not None:
                color_info_msg = self.make_camera_info(
                    self.color_intrinsics,
                    'camera_color_optical_frame',
                    now
                )
                self.color_info_pub.publish(color_info_msg)

            if self.depth_intrinsics is not None:
                depth_info_msg = self.make_camera_info(
                    self.depth_intrinsics,
                    'camera_depth_optical_frame',
                    now
                )
                self.depth_info_pub.publish(depth_info_msg)

        except Exception as e:
            self.get_logger().error(f'读取 bag 帧失败: {e}')


def main(args=None):
    rclpy.init(args=args)

    if len(sys.argv) < 2:
        print('用法:')
        print('ros2 run bag_publish realsense_bag_publisher /path/to/file.bag')
        rclpy.shutdown()
        return

    bag_path = sys.argv[1]

    node = RealSenseBagPublisher(bag_path)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pipeline.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()