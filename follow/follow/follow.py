#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped, Twist
from vision_msgs.msg import Detection2DArray, Detection2D, BoundingBox2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge
import cv2
import numpy as np
import sys
import os
import math

# 添加 LiteTrack 根目录
LITETRACK_ROOT = '/home/ubuntu/lhdros2_ws/src/LiteTrack'
if LITETRACK_ROOT not in sys.path:
    sys.path.insert(0, LITETRACK_ROOT)

from lib.test.evaluation.tracker import Tracker
from ultralytics import YOLO

# 导入控制器
from control_utils import SimplePController


class YOLOLiteTrackNode(Node):
    def __init__(self):
        super().__init__('yolo_litetrack_node')

        # ========== 参数声明 ==========
        self.declare_parameter('model_path', '/home/ubuntu/lhdros2_ws/src/follow/models/yolo11n.pt')
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('conf_thres', 0.5)
        self.declare_parameter('viz', True)
        self.declare_parameter('debug', False)

        self.declare_parameter('target_distance', 1.8)
        self.declare_parameter('v_max_cmd', 0.5)
        self.declare_parameter('w_max_cmd', 0.6)
        self.declare_parameter('kp_dist', 0.8)
        self.declare_parameter('kp_angle', 1.2)
        self.declare_parameter('control_mode', 'P')   # 控制模式：'P' 或 'FF',change here

        # 前馈参数（仅在 mode='FF' 时使用）
        self.declare_parameter('ff_gain', 1.0)
        self.declare_parameter('ff_max', 3.0)
        self.declare_parameter('ff_gate_h', 0.1)

        self.declare_parameter('v_ego_alpha', 0.25) #自车速度的低通滤波系数,若速度抖动明显可减小到 0.1，若响应要求高可增大到 0.4

        # 获取参数
        model_path = self.get_parameter('model_path').value
        device = self.get_parameter('device').value
        self.conf_thres = self.get_parameter('conf_thres').value
        self.viz = self.get_parameter('viz').value
        self.debug = self.get_parameter('debug').value

        self.target_distance = self.get_parameter('target_distance').value
        self.v_max_cmd = self.get_parameter('v_max_cmd').value
        self.w_max_cmd = self.get_parameter('w_max_cmd').value
        kp_dist = self.get_parameter('kp_dist').value
        kp_angle = self.get_parameter('kp_angle').value
        control_mode = self.get_parameter('control_mode').value

        ff_gain = self.get_parameter('ff_gain').value
        ff_max = self.get_parameter('ff_max').value
        ff_gate_h = self.get_parameter('ff_gate_h').value

        self.v_ego_alpha = self.get_parameter('v_ego_alpha').value

        # 加载YOLO
        self.get_logger().info(f"加载YOLO模型: {model_path} 设备: {device}")
        self.yolo_model = YOLO(model_path)
        self.yolo_model.to(device)

        # 初始化LiteTrack
        self.get_logger().info("初始化LiteTrack...")
        self.litetrack = Tracker(
            name="litetrack",
            parameter_name="B4_cae_center_all_ep300",
            dataset_name="null",
            run_id=300
        )
        self.tracker = None
        self.initialized = False

        # 其他工具
        self.bridge = CvBridge()
        self.frame_count = 0
        self.depth_image = None
        self.camera_info_received = False
        self.fx = self.fy = self.cx = self.cy = None

        # 控制器
        self.controller = SimplePController(
            target_distance=self.target_distance,
            v_max_cmd=self.v_max_cmd,
            w_max_cmd=self.w_max_cmd,
            kp_dist=kp_dist,
            kp_angle=kp_angle,
            mode=control_mode,
            ff_gain=ff_gain,
            ff_max=ff_max,
            ff_gate_h=ff_gate_h
        )

        # 帧率计算
        self.fps = 0.0
        self.last_frame_time = None
        self.last_img_stamp = None

        # 添加速度相关成员
        self.v_ego_forward = 0.0
        self._have_ego_speed = False
        self._last_cmd_x = 0.0

        # ========== 发布器与订阅器 ==========
        self.color_sub = self.create_subscription(Image, '/camera/camera/color/image_raw', self.color_callback, 10)
        self.depth_sub = self.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw', self.depth_callback, 10)
        self.caminfo_sub = self.create_subscription(CameraInfo, '/camera/camera/color/camera_info', self.caminfo_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, '/follow_cmd_vel', 10)
        self.person_pose_pub = self.create_publisher(PointStamped, '/person_pose', 10)
        self.detection_pub = self.create_publisher(Detection2DArray, '/tracking_boxes', 10)
        self.debug_image_pub = self.create_publisher(Image, '/debug_image', 10)
        # 添加速度订阅
        self.ego_speed_sub = self.create_subscription(Twist,'/actual_velocity',self.ego_speed_callback,10)

        self.get_logger().info(f"节点已启动，控制模式: {control_mode}")

    # ================== 回调函数 ==================
    def ego_speed_callback(self, msg):
        v = msg.linear.x
        self.v_ego_forward = self._lp(self.v_ego_forward, v, self.v_ego_alpha)
        self._have_ego_speed = True

    @staticmethod
    def _lp(old, new, alpha):
        return alpha * new + (1.0 - alpha) * old

    def depth_callback(self, msg):
        try:
            self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f"深度图像转换失败: {e}")

    def caminfo_callback(self, msg):
        if not self.camera_info_received:
            self.fx = msg.k[0]
            self.fy = msg.k[4]
            self.cx = msg.k[2]
            self.cy = msg.k[5]
            self.camera_info_received = True
            self.get_logger().info(f"相机内参已接收: fx={self.fx}, fy={self.fy}, cx={self.cx}, cy={self.cy}")

    # ================== 辅助方法 ==================
    def publish_position(self, x, y, z, header):
        pos_msg = PointStamped()
        pos_msg.header = header
        pos_msg.header.frame_id = "camera_color_optical_frame"
        pos_msg.point.x = float(x)
        pos_msg.point.y = float(y)
        pos_msg.point.z = float(z)
        self.person_pose_pub.publish(pos_msg)

    def publish_tracking_result(self, bbox, header):
        det_array = Detection2DArray()
        det_array.header = header
        det_array.header.frame_id = "camera_color_optical_frame"
        detection = Detection2D()
        detection.header = header
        detection.header.frame_id = "camera_color_optical_frame"
        bbox_msg = BoundingBox2D()
        bbox_msg.center.position.x = float(bbox[0] + bbox[2]/2)
        bbox_msg.center.position.y = float(bbox[1] + bbox[3]/2)
        bbox_msg.center.theta = 0.0
        bbox_msg.size_x = float(bbox[2])
        bbox_msg.size_y = float(bbox[3])
        detection.bbox = bbox_msg
        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = "person"
        hyp.hypothesis.score = 1.0
        detection.results.append(hyp)
        det_array.detections.append(detection)
        self.detection_pub.publish(det_array)

    def publish_debug_image(self, image, header):
        if not image.flags['C_CONTIGUOUS']:
            image = np.ascontiguousarray(image)
        try:
            img_msg = self.bridge.cv2_to_imgmsg(image, encoding='bgr8')
            img_msg.header = header
            img_msg.header.frame_id = "camera_color_optical_frame"
            self.debug_image_pub.publish(img_msg)
        except Exception as e:
            self.get_logger().error(f"发布调试图像失败: {e}")

    def get_median_depth(self, bbox, depth_image, roi_ratio=0.4):
        x, y, w, h = bbox
        cx = int(x + w/2)
        cy = int(y + h/2)
        roi_w = max(int(w * roi_ratio), 1)
        roi_h = max(int(h * roi_ratio), 1)
        x1 = max(cx - roi_w//2, 0)
        y1 = max(cy - roi_h//2, 0)
        x2 = min(cx + roi_w//2, depth_image.shape[1])
        y2 = min(cy + roi_h//2, depth_image.shape[0])
        if x2 <= x1 or y2 <= y1:
            return None
        roi = depth_image[y1:y2, x1:x2]
        valid = roi[roi > 0]
        if len(valid) == 0:
            return None
        return float(np.median(valid))

    def reset_tracker(self):
        self.initialized = False
        self.tracker = None

    def emergency_stop(self):
        stop = Twist()
        stop.linear.x = 0.0
        stop.angular.z = 0.0
        self.cmd_pub.publish(stop)

    # ================== 主处理函数 ==================
    def color_callback(self, msg):
        current_time = self.get_clock().now()
        if self.last_frame_time is not None:
            dt_frame = (current_time - self.last_frame_time).nanoseconds / 1e9
            if dt_frame > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt_frame)
        self.last_frame_time = current_time

        if self.last_img_stamp is not None:
            dt = (current_time - self.last_img_stamp).nanoseconds / 1e9
            dt = max(0.001, min(0.5, dt))
        else:
            dt = 0.1
        self.last_img_stamp = current_time

        # 获取当前时间戳（秒），用于速度估计
        t_sec = current_time.nanoseconds / 1e9

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            if not cv_image.flags['C_CONTIGUOUS']:
                cv_image = np.ascontiguousarray(cv_image)
        except Exception as e:
            self.get_logger().error(f"图像转换失败: {e}")
            return

        annotated = cv_image.copy()

        # ---------- 未初始化：YOLO检测 ----------
        if not self.initialized:
            try:
                results = self.yolo_model(cv_image, conf=self.conf_thres, verbose=False)
            except Exception as e:
                self.get_logger().error(f"YOLO推理失败: {e}")
                return

            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None and len(result.boxes) > 0:
                    person_boxes = [box for box in result.boxes if int(box.cls[0].cpu().numpy()) == 0]
                    if person_boxes:
                        h, w = cv_image.shape[:2]
                        center_img = (w/2, h/2)
                        best_box = min(person_boxes,
                                    key=lambda b: ((b.xywh[0][0].cpu().numpy() - center_img[0])**2 +
                                                   (b.xywh[0][1].cpu().numpy() - center_img[1])**2))
                        xc, yc, bw, bh = best_box.xywh[0].cpu().numpy()
                        init_bbox = [int(xc - bw/2), int(yc - bh/2), int(bw), int(bh)]
                        try:
                            params = self.litetrack.get_parameters()
                            params.tracker_name = self.litetrack.name
                            params.param_name = self.litetrack.parameter_name
                            params.debug = getattr(params, "debug", 0)
                            self.litetrack.create_tracker(params)
                            self.litetrack.tracker.initialize(cv_image, {"init_bbox": init_bbox})
                            self.tracker = self.litetrack.tracker
                            self.initialized = True
                            self.get_logger().info(f"LiteTrack初始化成功，初始框: {init_bbox}")
                            cv2.rectangle(annotated, (init_bbox[0], init_bbox[1]),
                                        (init_bbox[0]+init_bbox[2], init_bbox[1]+init_bbox[3]),
                                        (0, 255, 0), 2)
                            cv2.putText(annotated, "Init Tracking", (20, 30),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        except Exception as e:
                            self.get_logger().error(f"LiteTrack初始化失败: {e}")
                    else:
                        cv2.putText(annotated, "No person detected", (20, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    cv2.putText(annotated, "No detection", (20, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                cv2.putText(annotated, "YOLO no result", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # ---------- 已初始化：LiteTrack跟踪 ----------
        else:
            try:
                out = self.tracker.track(cv_image)
            except Exception as e:
                self.get_logger().error(f"跟踪失败: {e}")
                self.reset_tracker()
                cv2.putText(annotated, "Tracking failed", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                self.publish_debug_image(annotated, msg.header)
                if self.viz:
                    cv2.imshow('YOLO+LiteTrack', annotated)
                    cv2.waitKey(1)
                return

            if "target_bbox" in out:
                bbox = out["target_bbox"]
                x, y, w, h = map(int, bbox)
                center_x = x + w // 2
                center_y = y + h // 2

                cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.circle(annotated, (center_x, center_y), 4, (0, 0, 255), -1)

                if self.depth_image is not None and self.camera_info_received:
                    depth_mm = self.get_median_depth([x, y, w, h], self.depth_image)
                    if depth_mm is not None:
                        depth_m = depth_mm / 1000.0
                        Xc = (center_x - self.cx) * depth_m / self.fx
                        Yc = (center_y - self.cy) * depth_m / self.fy
                        Zc = depth_m

                        x_veh = Xc
                        y_veh = Zc

                        cv2.putText(annotated, f"X:{x_veh:.2f} Y:{y_veh:.2f}", (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                        self.publish_position(Xc, Yc, Zc, msg.header)


                        v_ego = self.v_ego_forward if self._have_ego_speed else self._last_cmd_x

                        # 新增：目标太远或无效，直接停
                        if y_veh > 8.0 or y_veh < 0.3:
                            self.emergency_stop()
                            return

                        # 调用控制器
                        linear_cmd, angular_cmd = self.controller.compute_command(
                            target_x=x_veh,
                            target_y=y_veh,
                            dt=dt,
                            ego_speed=v_ego,
                            t=t_sec
                        )

                        twist = Twist()
                        twist.linear.x = linear_cmd
                        twist.angular.z = angular_cmd
                        self.cmd_pub.publish(twist)

                        if self.debug:
                            angle_err = math.atan2(x_veh, y_veh) if y_veh > 1e-6 else 0.0
                            self.get_logger().info(
                                f"[CTRL] mode={self.controller.mode} dt={dt:.3f} | "
                                f"dist_err={y_veh - self.target_distance:.2f} | "
                                f"angle_err={angle_err:.2f} | v_cmd={linear_cmd:.2f} | w_cmd={angular_cmd:.2f}"
                            )
                    else:
                        self.emergency_stop()
                        cv2.putText(annotated, "No valid depth", (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
                else:
                    self.emergency_stop()
                    cv2.putText(annotated, "Depth or camera info missing", (20,60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

                self.publish_tracking_result(bbox, msg.header)

            else:
                self.get_logger().warn("Tracking lost")
                cv2.putText(annotated, "Tracking lost", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                self.emergency_stop()
                self.reset_tracker()

        # 显示帧率
        fps_text = f"FPS: {self.fps:.1f}"
        text_size, _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        text_x = annotated.shape[1] - text_size[0] - 10
        text_y = 30
        cv2.putText(annotated, fps_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        self.publish_debug_image(annotated, msg.header)
        if self.viz:
            cv2.imshow('YOLO+LiteTrack', annotated)
            cv2.waitKey(1)

        self.frame_count += 1

    def destroy_node(self):
        self.emergency_stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = YOLOLiteTrackNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()