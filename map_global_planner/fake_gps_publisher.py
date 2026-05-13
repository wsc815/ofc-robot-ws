#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Float64
from geometry_msgs.msg import Twist
import math

class FakeGpsPublisher(Node):
    def __init__(self):
        super().__init__('fake_gps_publisher')
        self.publisher = self.create_publisher(NavSatFix, '/fix', 10)
        self.heading_pub = self.create_publisher(Float64, '/heading', 10)
        self.velocity_pub = self.create_publisher(Twist, '/actual_velocity', 10)

        # ========== 核心参数配置区 ==========
        self.waypoints = [
            (121.396154, 31.316638),   # 起点25
            (121.396192, 31.316347),   # 途径点1
            (121.396277, 31.315751),   # 途径点2
            (121.396281, 31.315653)    # 终点28
        ]
        
        # 速度波动参数 (0.9 ~ 1.0 m/s)
        self.speed_center = 0.95       # 速度中心值
        self.speed_amplitude = 0.00    # 波动幅度 (上下各0.05)
        self.speed_cycle = 10.0        # 波动周期 (秒)，数值越大波动越慢
        
        self.timer_period = 0.1          # 数据发布频率（秒），10Hz
        self.amplitude = 0.00000         # 横向摆动幅度（度）
        # ===================================

        # 预处理线段信息
        self.segments = []      
        self.cumulative_lengths = [0.0]
        total_len_deg = 0.0
        
        for i in range(len(self.waypoints) - 1):
            lon1, lat1 = self.waypoints[i]
            lon2, lat2 = self.waypoints[i+1]
            d_lon = lon2 - lon1
            d_lat = lat2 - lat1
            length = math.hypot(d_lon, d_lat)
            if length < 1e-9:
                u_lon, u_lat, v_lon, v_lat = 0.0, 0.0, 1.0, 0.0
            else:
                u_lon = d_lon / length
                u_lat = d_lat / length
                v_lon = -u_lat
                v_lat = u_lon
            seg = (lon1, lat1, d_lon, d_lat, length, u_lon, u_lat, v_lon, v_lat)
            self.segments.append(seg)
            total_len_deg += length
            self.cumulative_lengths.append(total_len_deg)

        self.total_length = total_len_deg
        
        # 内部占位，不影响最终速度输出，仅保证位置移动平滑
        self.estimated_total_duration = 120.0 
        self.delta_t = 1.0 / (self.estimated_total_duration / self.timer_period)

        self.t = 0.0                      
        self.completed = False

        # 用于存储上一次的状态
        self.last_lon = None
        self.last_lat = None
        self.last_heading_deg = 0.0
        self.last_time = None

        self.timer = self.create_timer(self.timer_period, self.publish_fix) 
        self.get_logger().info(f'假GPS节点已启动')
        self.get_logger().info(f'速度范围: 0.9 ~ 1.0 m/s (平滑正弦波动)')
        self.get_logger().info(f'波动周期: {self.speed_cycle} 秒')

    def publish_fix(self):
        current_time = self.get_clock().now()
        
        # 1. 计算当前位置 (原有逻辑不变)
        if not self.completed:
            arc_goal = self.t * self.total_length
            seg_idx = None
            for i in range(len(self.cumulative_lengths)-1):
                if self.cumulative_lengths[i] <= arc_goal <= self.cumulative_lengths[i+1]:
                    seg_idx = i
                    break
            if seg_idx is None:
                seg_idx = len(self.segments) - 1

            seg = self.segments[seg_idx]
            start_lon, start_lat, d_lon, d_lat, seg_len, u_lon, u_lat, v_lon, v_lat = seg
            seg_start_arc = self.cumulative_lengths[seg_idx]
            seg_end_arc = self.cumulative_lengths[seg_idx+1]
            s = (arc_goal - seg_start_arc) / (seg_end_arc - seg_start_arc) if seg_len > 0 else 0.0
            
            base_lon = start_lon + s * d_lon
            base_lat = start_lat + s * d_lat

            offset = self.amplitude * math.sin(2 * math.pi * self.t)
            lon = base_lon + offset * v_lon
            lat = base_lat + offset * v_lat

            # ========== 核心修改：计算真实瞬时航向 ==========
            # 不再使用线段方向 u_lon/u_lat
            # 而是根据上一时刻的位置计算运动方向
            if self.last_lon is not None and self.last_lat is not None:
                delta_lon = lon - self.last_lon
                delta_lat = lat - self.last_lat
                # 只有当移动了足够距离时才更新航向，防止抖动
                if math.hypot(delta_lon, delta_lat) > 1e-9:
                    heading_rad = math.atan2(delta_lon, delta_lat)
                    heading_deg = math.degrees(heading_rad)
                    heading_deg = heading_deg % 360.0
                else:
                    # 没动，保持上一次的航向
                    heading_deg = self.last_heading_deg
            else:
                # 第一次，用线段方向初始化
                heading_rad = math.atan2(u_lon, u_lat)
                heading_deg = math.degrees(heading_rad)
                heading_deg = heading_deg % 360.0
            # ===========================================

            self.t += self.delta_t
            if self.t >= 1.0:
                self.t = 1.0
                self.completed = True
                self.get_logger().info('✅ 已到达终点')
        else:
            lon, lat = self.waypoints[-1]
            # 终点保持最后一次航向
            heading_deg = self.last_heading_deg

        # 2. 发布 GPS 和 航向 (原有逻辑不变)
        msg = NavSatFix()
        msg.latitude = lat
        msg.longitude = lon
        msg.altitude = 0.0
        msg.status.status = 0
        msg.status.service = 1
        msg.position_covariance_type = 0
        self.publisher.publish(msg)

        heading_msg = Float64()
        heading_msg.data = heading_deg
        self.heading_pub.publish(heading_msg)

        # 3. 计算并发布速度 (原有逻辑不变)
        twist_msg = Twist()
        if self.last_time is not None and self.last_lon is not None:
            dt = (current_time - self.last_time).nanoseconds / 1e9
            if dt > 1e-6:
                avg_lat = (lat + self.last_lat) / 2.0
                delta_lat_m = (lat - self.last_lat) * 111320.0
                delta_lon_m = (lon - self.last_lon) * 111320.0 * math.cos(math.radians(avg_lat))
                
                distance = math.hypot(delta_lat_m, delta_lon_m)
                linear_x = distance / dt
                
                delta_heading_deg = heading_deg - self.last_heading_deg
                if delta_heading_deg > 180.0:
                    delta_heading_deg -= 360.0
                elif delta_heading_deg < -180.0:
                    delta_heading_deg += 360.0
                angular_z = math.radians(delta_heading_deg) / dt

                twist_msg.linear.x = linear_x
                twist_msg.angular.z = angular_z

        # 速度限幅 (0.9~1.0波动)
        if not self.completed:
            run_time = self.t * 60.0
            fluctuating_speed = 0.95 + 0.05 * math.sin(2 * math.pi * run_time / 10.0)
            final_speed = max(0.9, min(1.0, fluctuating_speed))
            final_speed = 1.0#----------
            twist_msg.linear.x = final_speed
        else:
            twist_msg.linear.x = 0.0
            twist_msg.angular.z = 0.0

        self.velocity_pub.publish(twist_msg)

        # 日志输出
        self.get_logger().info(
            f'进度: {self.t*100:.1f}% | '
            f'GPS: ({lon:.6f}, {lat:.6f}) | '
            f'航向: {heading_deg:.2f}° | '
            f'速度: {twist_msg.linear.x:.3f} m/s'
        )

        # 更新状态
        self.last_lon = lon
        self.last_lat = lat
        self.last_heading_deg = heading_deg
        self.last_time = current_time
        
def main(args=None):
    rclpy.init(args=args)
    node = FakeGpsPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()