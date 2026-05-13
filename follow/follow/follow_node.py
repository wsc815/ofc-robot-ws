#!/usr/bin/env python3
# just YOLO+LiteTrack without control
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, BoundingBox2D, ObjectHypothesisWithPose
from geometry_msgs.msg import Point  # 注意：这里需要导入Point
from cv_bridge import CvBridge
import cv2
import numpy as np

from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, HistoryPolicy

# 告诉 Python 去哪里找包,解决环境兼容问题

import os
import sys
sys.path.append('/home/ubuntu/miniconda3/envs/lw_torch271_py310/lib/python3.10/site-packages')

print(f"Python executable: {sys.executable}")
try:
    from ultralytics import YOLO
except ImportError:
    print("错误: 无法导入ultralytics")
    exit(1)

class SimpleYOLONode(Node):
    def __init__(self):
        super().__init__('simple_yolo_node')
        
        model_path = '/home/ubuntu/lhdros2_ws/src/follow/models/yolo11n.pt'
        self.model = YOLO(model_path)
        print("YOLO模型加载成功")
        
        self.bridge = CvBridge()
        
        # 存储深度图像
        self.depth_image = None
        
        # ========== 创建兼容RViz的QoS配置 ==========
        # RViz需要RELIABLE可靠性策略
        qos_profile_rviz = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # ========== 发布器初始化 ==========
        # 发布检测结果（标准消息类型）
        self.detection_pub = self.create_publisher(
            Detection2DArray,
            '/detections',
            10
        )
        
        # 发布调试图像（带检测框）- 使用兼容RViz的QoS
        self.debug_image_pub = self.create_publisher(
            Image,
            '/debug_image',
            qos_profile_rviz
        )
        
        print(f"创建发布器: /detections (Detection2DArray)")
        print(f"创建发布器: /debug_image (Image)")
        
        # ========== 订阅器初始化 ==========
        # 订阅彩色图像
        self.color_subscription = self.create_subscription(
            Image,
            '/camera/camera/color/image_raw',
            self.color_image_callback,
            qos_profile_sensor_data
        )
        
        # 订阅深度图像
        self.depth_subscription = self.create_subscription(
            Image,
            '/camera/camera/depth/image_rect_raw',
            self.depth_image_callback,
            qos_profile_sensor_data
        )
        
        print("已订阅话题:")
        print("  - 彩色图像: /camera/camera/color/image_raw")
        print("  - 深度图像: /camera/camera/depth/image_rect_raw")
        print("等待摄像头图像...")
        print("按 'q' 键退出窗口")
        
        self.frame_count = 0
        
        # 获取YOLO的类别名称
        self.class_names = self.model.names if hasattr(self.model, 'names') else {}
    
    def color_image_callback(self, msg):
        self.frame_count += 1
        try:
            print(f"[DEBUG] Received image encoding: {msg.encoding}")

            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            print(f"[DEBUG] After passthrough: type={type(cv_image)}, shape={cv_image.shape if hasattr(cv_image, 'shape') else 'None'}")

            if not isinstance(cv_image, np.ndarray):
                print(f"[ERROR] cv_image is not a numpy array: {type(cv_image)}")
                return

            print(f"[DEBUG] cv_image dtype: {cv_image.dtype}, shape: {cv_image.shape}, flags: C_CONTIGUOUS={cv_image.flags['C_CONTIGUOUS']}, OWNDATA={cv_image.flags.owndata}")

            # 强制转换为连续的 uint8 数组（确保可写）
            cv_image = np.array(cv_image, dtype=np.uint8, copy=True)
            if not cv_image.flags['C_CONTIGUOUS']:
                cv_image = np.ascontiguousarray(cv_image)

            # 打印转换后的标志以确认
            print(f"[DEBUG] After conversion: flags: C_CONTIGUOUS={cv_image.flags['C_CONTIGUOUS']}, OWNDATA={cv_image.flags.owndata}")

            # 根据实际编码转换为 BGR
            if msg.encoding == 'rgb8':
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)
                print("[DEBUG] RGB to BGR conversion succeeded")
            elif msg.encoding == 'bgr8':
                pass  # 已经是 BGR，无需转换
            elif msg.encoding == 'mono8':
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2BGR)
            else:
                print(f"[WARN] Unsupported encoding: {msg.encoding}, trying to use as is")

            # 转换后再次确保连续性（cvtColor 可能返回非连续视图？）
            if not cv_image.flags['C_CONTIGUOUS']:
                cv_image = np.ascontiguousarray(cv_image)

            # 偶数帧检测，奇数帧只显示
            if self.frame_count % 2 == 0:
                results = self.model(cv_image, verbose=False)
                result = results[0]
                annotated_frame = result.plot()
                if not isinstance(annotated_frame, np.ndarray):
                    print(f"[WARN] plot() returned non-array, using original image")
                    annotated_frame = cv_image
                # 发布检测结果和调试图像
                self.publish_detections(result, msg.header)
                self.publish_debug_image(annotated_frame, msg.header)
            else:
                annotated_frame = cv_image
                self.publish_debug_image(cv_image, msg.header)

            # 显示图像（确保图像连续）
            if not annotated_frame.flags['C_CONTIGUOUS']:
                annotated_frame = np.ascontiguousarray(annotated_frame)
            print("[DEBUG] About to show image")
            cv2.imshow('YOLO Detection', annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("收到退出信号")
                cv2.destroyAllWindows()
                rclpy.shutdown()

        except Exception as e:
            print(f"处理图像时出错: {e}")
            import traceback
            traceback.print_exc()
    
    def depth_image_callback(self, msg):
        """深度图像回调函数"""
        try:
            # 存储深度图像（16位无符号整数，单位：毫米）
            self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as e:
            print(f"处理深度图像时出错: {e}")
    
    def publish_detections(self, result, header):
        """
        发布检测结果到/detections话题
        
        参数:
            result: YOLO检测结果对象
            header: 图像消息的header（用于时间戳和坐标系）
        """
        try:
            # 创建Detection2DArray消息
            detections_msg = Detection2DArray()
            detections_msg.header = header
            detections_msg.header.frame_id = "camera_color_optical_frame"
            
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                # 如果没有检测到任何目标，发布空数组
                self.detection_pub.publish(detections_msg)
                return
            
            for box in boxes:
                # 提取检测信息
                xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
                conf = float(box.conf[0].cpu().numpy())  # 置信度
                cls = int(box.cls[0].cpu().numpy())  # 类别ID
                
                # 计算边界框参数
                center_x = (xyxy[0] + xyxy[2]) / 2.0
                center_y = (xyxy[1] + xyxy[3]) / 2.0
                width = xyxy[2] - xyxy[0]
                height = xyxy[3] - xyxy[1]
                
                # 创建单个Detection2D消息
                detection = Detection2D()
                detection.header = header
                detection.header.frame_id = "camera_color_optical_frame"
                
                # 设置边界框
                bbox = BoundingBox2D()
                
                # 关键修复：vision_msgs中的Pose2D使用position字段
                # position可能是一个Point对象，包含x, y, z
                # 我们需要设置position.x和position.y
                bbox.center.position.x = float(center_x)
                bbox.center.position.y = float(center_y)
                bbox.center.theta = 0.0  # 2D旋转角度
                
                # 设置边界框尺寸
                bbox.size_x = float(width)
                bbox.size_y = float(height)
                
                detection.bbox = bbox
                
                # 设置检测结果和置信度
                hypothesis = ObjectHypothesisWithPose()
                hypothesis.hypothesis.class_id = str(cls)
                hypothesis.hypothesis.score = float(conf)
                
                # 添加类别名称到日志
                class_name = self.class_names.get(cls, f"class_{cls}")
                print(f"检测到: {class_name} (置信度: {conf:.2f}), 位置: [{center_x:.1f}, {center_y:.1f}]")
                
                detection.results.append(hypothesis)
                
                # 添加到检测数组
                detections_msg.detections.append(detection)
            
            # 发布检测结果
            self.detection_pub.publish(detections_msg)
            print(f"发布 {len(detections_msg.detections)} 个检测结果到 /detections")
                
        except Exception as e:
            print(f"发布检测结果时出错: {e}")
            import traceback
            traceback.print_exc()
    
    def publish_debug_image(self, image, header):
        """
        发布调试图像到/debug_image话题
        """
        try:
            # 确保是 NumPy 数组且连续
            if not isinstance(image, np.ndarray):
                print(f"[ERROR] publish_debug_image: image is not numpy array: {type(image)}")
                return
            if not image.flags['C_CONTIGUOUS']:
                image = np.ascontiguousarray(image)

            # 在副本上绘制文本，避免修改原图可能导致的只读问题
            img_copy = image.copy()
            cv2.putText(img_copy, f"Frame: {self.frame_count}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 255, 0), 2)

            # 转换为 ROS2 图像消息
            debug_msg = self.bridge.cv2_to_imgmsg(img_copy, "bgr8")
            debug_msg.header = header
            debug_msg.header.frame_id = "camera_color_optical_frame"

            # 发布调试图像
            self.debug_image_pub.publish(debug_msg)

        except Exception as e:
            print(f"发布调试图像时出错: {e}")
            import traceback
            traceback.print_exc()
def main():
    rclpy.init()
    node = SimpleYOLONode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n检测到Ctrl+C")
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()