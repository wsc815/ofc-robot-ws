#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

class AlignedDepthPublisher(Node):
    """
    最简单的RGB与深度对齐发布节点
    订阅原始RGB和深度话题，修改深度话题的frame_id使其与RGB一致，然后重新发布
    """
    def __init__(self):
        super().__init__('aligned_depth_publisher')

        # 定义话题名称（可根据实际修改）
        self.rgb_sub_topic = '/camera/camera/color/image_raw'
        self.depth_sub_topic = '/camera/camera/aligned_depth_to_color/image_raw'
        self.rgb_pub_topic = '/aligned_color'
        self.depth_pub_topic = '/aligned_depth'

        # 与RViz兼容的QoS配置（可靠传输，队列长度10）
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # 发布器：对齐后的RGB和深度图像
        self.rgb_pub = self.create_publisher(Image, self.rgb_pub_topic, qos_profile)
        self.depth_pub = self.create_publisher(Image, self.depth_pub_topic, qos_profile)

        # 订阅原始RGB图像（使用传感器数据的QoS，或也可以使用可靠QoS）
        self.rgb_sub = self.create_subscription(
            Image,
            self.rgb_sub_topic,
            self.rgb_callback,
            qos_profile  # 这里简单使用相同的可靠QoS
        )

        # 订阅原始深度图像
        self.depth_sub = self.create_subscription(
            Image,
            self.depth_sub_topic,
            self.depth_callback,
            qos_profile
        )

        self.get_logger().info(f'已订阅: {self.rgb_sub_topic} 和 {self.depth_sub_topic}')
        self.get_logger().info(f'将发布: {self.rgb_pub_topic} 和 {self.depth_pub_topic} (深度已对齐到RGB坐标系)')

    def rgb_callback(self, msg):
        """RGB图像回调：直接转发，确保frame_id正确"""
        # 如果原始RGB的frame_id不是期望的，可以在这里修改，通常已经是 'camera_color_optical_frame'
        # 这里简单转发，不修改
        self.rgb_pub.publish(msg)

    def depth_callback(self, msg):
        """深度图像回调：修改frame_id后发布，使其与RGB对齐"""
        # 创建新消息，避免修改原消息（虽然一般没问题，但为了安全）
        aligned_depth = Image()
        aligned_depth.header = msg.header
        aligned_depth.header.frame_id = "camera_color_optical_frame"  # 关键：改为RGB坐标系
        aligned_depth.height = msg.height
        aligned_depth.width = msg.width
        aligned_depth.encoding = msg.encoding
        aligned_depth.is_bigendian = msg.is_bigendian
        aligned_depth.step = msg.step
        aligned_depth.data = msg.data  # 直接引用数据，节省内存（注意：如果原消息后续被修改会有影响，但这里只是发布，无后续修改）

        self.depth_pub.publish(aligned_depth)

def main(args=None):
    rclpy.init(args=args)
    node = AlignedDepthPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()