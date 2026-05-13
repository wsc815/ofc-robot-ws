#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64, Int32 
from geographic_msgs.msg import GeoPath
import math
from local_planner.control_utils import PIDController, MPCController


class SimpleGPSController(Node):
    def __init__(self):
        super().__init__('simple_gps_controller')

        # 订阅
        self.sub_fix = self.create_subscription(NavSatFix, '/fix', self.fix_callback, 10)
        self.sub_path = self.create_subscription(GeoPath, '/planned_path', self.path_callback, 10)
        self.sub_heading = self.create_subscription(Float64, '/heading', self.heading_callback, 10)
        self.sub_ego_speed = self.create_subscription(Twist, '/actual_velocity', self.ego_speed_callback, 10)

        # 发布
        self.pub_cmd_vel = self.create_publisher(Twist, '/follow_cmd_vel', 10)
        self.pub_reached = self.create_publisher(Int32, '/reached_waypoint', 10)

        # 路径相关
        self.waypoints_xy = []          # 局部平面坐标点 [(x, y), ...]
        self.path_origin = None         # 参考原点 (lat, lon)
        self.target_idx = 0             # 当前目标点索引
        self.distance_threshold = 2.0   # 到达阈值（米）

        # 控制参数
        self.max_linear_speed = 1.0     # 固定线速度（m/s）
        # self.max_angular_speed = 0.4    # 最大角速度（rad/s）
        # self.K_heading = 1.0          # 航向偏差比例增益
        # self.K_lateral = 0.2         # 横向误差比例增益

        # 状态
        self.current_xy = None          # 当前局部坐标 (x, y)
        self.current_heading = 0.0      # 真北航向（度）

        self.finished = False          # 路径完成标志

        self.original_waypoints = []    # 原始航点（用于到达判断）
        self.smooth_waypoints = []      # 插值平滑点（仅用于控制器跟踪）

        # 声明控制模式参数，默认 'PID'
        self.declare_parameter('mode', 'PID')  # 可选 'PID', 'MPC'
        # self.declare_parameter('mode', 'MPC')  # 可选 'PID', 'MPC'
        self.mode = self.get_parameter('mode').value.upper()

                # 根据模式创建控制器
        if self.mode == 'PID':
            self.controller = PIDController(
                max_angular_speed=0.4,
                k_heading=1.0,
                k_lateral=0.2
            )
            self.get_logger().info("Using PID Controller")
        elif self.mode == 'MPC':
            self.controller = MPCController(
                dt=0.1,
                N=15,
                max_v=1.0,
                max_omega=0.4,       # 更小转向，不晃
                ref_v=0.6,

                Q_pos=15.0,          # 更低，不疯狂追线
                Q_theta=3.0,         # 更低，不疯狂纠航向
                Q_v=5.0,             # 更高：优先保证能跑到速度

                R_a=0.01,            # 允许加速
                R_omega=10.0,        # 大幅惩罚乱打方向（治摇摆）

                max_accel=0.5,
                max_decel=-0.3
            )
            self.get_logger().info("Using MPC Controller")
        else:
            self.get_logger().error(f"Unknown mode: {self.mode}, falling back to PID")
            self.controller = PIDController(max_angular_speed=0.4, k_heading=1.0, k_lateral=0.2)
            self.mode = 'PID'


        # 自车速度相关成员
        self.v_ego_forward = 0.0        # 滤波后的纵向速度 (m/s)
        self._have_ego_speed = False    # 是否已收到过速度消息
        self.v_ego_alpha = 0.25         # 低通滤波系数

        self.get_logger().info("Simple GPS Controller started.")

    def ego_speed_callback(self, msg):
        """订阅自车速度并进行低通滤波"""
        raw_speed = msg.linear.x
        # 低通滤波（与视觉跟踪节点一致）
        self.v_ego_forward = self._lowpass(self.v_ego_forward, raw_speed, self.v_ego_alpha)
        self._have_ego_speed = True

    @staticmethod
    def _lowpass(old, new, alpha):
        """一阶低通滤波器"""
        return alpha * new + (1.0 - alpha) * old

    def heading_callback(self, msg):
        self.current_heading = msg.data

    def path_callback(self, msg):
        """接收路径，转换为局部平面坐标"""
        if not msg.poses:
            return
        # 以第一个点为原点
        first = msg.poses[0].pose.position
        self.path_origin = (first.latitude, first.longitude)

        # 先转换为原始局部坐标列表
        raw_xy = []
        for pose in msg.poses:
            lat = pose.pose.position.latitude
            lon = pose.pose.position.longitude
            x, y = self._latlon_to_xy(lat, lon, self.path_origin[0], self.path_origin[1])
            raw_xy.append((x, y))

        # ★ 关键修改：对路径进行等距重采样（间距建议 0.2~0.5 米）
        self.original_waypoints = raw_xy              # 保存原始航点
        self.smooth_waypoints = self.resample_path(raw_xy, spacing=0.3)  # 插值只给跟踪用


        # 设置初始目标点索引：跳过第一个点，从第二个点开始跟踪
        if len(self.original_waypoints) == 1:
            self.target_idx = 0           # 只有一个点，直接指向它
        else:
            self.target_idx = 1           # 第一个目标点为第二个点（索引1）

        self.finished = False
        # self.get_logger().info(f"Received path with {len(self.waypoints_xy)} waypoints. Starting from waypoint {self.target_idx}.")

    def fix_callback(self, msg):
        """GPS回调：比例控制"""
        if self.finished:
            return

        if self.path_origin is None:
            return

        # 先判断
        if self.path_origin is None or not self.original_waypoints:
            self.stop_robot()
            return

        # 后计算当前坐标
        lat, lon = msg.latitude, msg.longitude
        self.current_xy = self._latlon_to_xy(lat, lon, self.path_origin[0], self.path_origin[1])

        if self.target_idx >= len(self.original_waypoints):
            self.stop_robot()
            return

        target_x, target_y = self.original_waypoints[self.target_idx]
        dx, dy = target_x - self.current_xy[0], target_y - self.current_xy[1]
        dist_to_target = math.hypot(dx, dy)

        if dist_to_target < self.distance_threshold:
            # 发布已到达航点索引（使用 Int32 消息）
            reached_msg = Int32()
            reached_msg.data = self.target_idx
            self.pub_reached.publish(reached_msg)
            # self.get_logger().info(f"Reached waypoint {self.target_idx}")


            self.target_idx += 1
            if self.target_idx > 0:
                sequence = "->".join(str(i) for i in range(self.target_idx))
                # self.get_logger().info(f"Sequence: {sequence}")

            if self.target_idx >= len(self.original_waypoints):
                self.get_logger().info("All waypoints reached. Stopping.")
                self.stop_robot()
                self.finished = True
            return

        if self.mode == 'MPC':
            current_v = self.v_ego_forward if self._have_ego_speed else 0.0
            # 航向转换：真北角度 -> 局部坐标系航向（X东Y北，θ=0指向东）
            theta_rad = math.radians(90.0 - self.current_heading)
            theta_rad = math.atan2(math.sin(theta_rad), math.cos(theta_rad))

            current_state = (self.current_xy[0], self.current_xy[1], theta_rad, current_v)

            # # ========== 新增：打印位置误差 ==========
            # if self.target_idx < len(self.waypoints_xy):
            #     x_ref, y_ref = self.waypoints_xy[self.target_idx]
            #     x_curr, y_curr = self.current_xy[0], self.current_xy[1]
            #     err_x = x_ref - x_curr
            #     err_y = y_ref - y_curr
            #     print(f"[位置对撞] 车: ({x_curr:.2f}, {y_curr:.2f}) | 目标: ({x_ref:.2f}, {y_ref:.2f}) | 误差: ({err_x:.2f}, {err_y:.2f})")
            # # =======================================

            v_cmd, omega_cmd = self.controller.compute_mpc(
                current_state,
                self.smooth_waypoints,
                self.target_idx
            )

            twist = Twist()
            twist.linear.x = v_cmd
            twist.angular.z = omega_cmd
            self.pub_cmd_vel.publish(twist)

            self.get_logger().info(
                f"[MPC] x={self.current_xy[0]:.2f}, y={self.current_xy[1]:.2f}, "
                f"θ={math.degrees(theta_rad):.1f}°, v={current_v:.2f} -> "
                f"v_cmd={v_cmd:.2f}, ω_cmd={omega_cmd:.2f}"
            )
        else:  # 默认 PID
            # 获取参考线段（当前目标点与上一个点，若无则视为点）
            if self.target_idx + 1 < len(self.smooth_waypoints):
                seg_start = self.smooth_waypoints[self.target_idx-1]
                seg_end = self.smooth_waypoints[self.target_idx]
                seg_dx = seg_end[0] - seg_start[0]
                seg_dy = seg_end[1] - seg_start[1]
                seg_len = math.hypot(seg_dx, seg_dy)
                cur_dx = self.current_xy[0] - seg_start[0]
                cur_dy = self.current_xy[1] - seg_start[1]
                lateral_error = (cur_dx * seg_dy - cur_dy * seg_dx) / seg_len if seg_len > 0 else 0.0  #cur × seg  +==right  -==left

                # 横向误差过大时，临时切换为指向目标点
                if abs(lateral_error) > 2.0:
                    desired_heading = math.atan2(dx, dy)
                else:
                    desired_heading = math.atan2(seg_dx, seg_dy)
            else:
                # 最后一个点，直接指向该点
                lateral_error = 0.0
                desired_heading = math.atan2(dx, dy)

            # 将期望航向归一化到 [0, 2π)
            desired_heading = math.fmod(desired_heading, 2 * math.pi)
            if desired_heading < 0:
                desired_heading += 2 * math.pi

            # 当前航向（弧度）
            heading_rad = math.radians(self.current_heading)

            # 航向偏差（归一化）
            heading_error = desired_heading - heading_rad
            heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))

            # 比例控制：角速度
            # angular = -self.K_heading * heading_error + self.K_lateral * lateral_error
            # angular = max(-self.max_angular_speed, min(self.max_angular_speed, angular))
            angular = self.controller.compute_angular(heading_error, lateral_error)

            twist = Twist()
            twist.linear.x = self.max_linear_speed
            twist.angular.z = angular
            self.pub_cmd_vel.publish(twist)
        
            # self.get_logger().info(f"desired={math.degrees(desired_heading):.1f}°, curr={self.current_heading:.1f}°, err={math.degrees(heading_error):.1f}°, lat_err={lateral_error:.3f}m, ang={angular:.3f}")

    def _latlon_to_xy(self, lat, lon, ref_lat, ref_lon):
        """将经纬度转换为相对于参考点的局部平面坐标（米）"""
        R = 6371000.0
        lat_rad = math.radians(lat)
        lon_rad = math.radians(lon)
        ref_lat_rad = math.radians(ref_lat)
        ref_lon_rad = math.radians(ref_lon)
        dx = (lon_rad - ref_lon_rad) * math.cos(ref_lat_rad) * R
        dy = (lat_rad - ref_lat_rad) * R
        return dx, dy
    
    def resample_path(self, points, spacing=0.5):
        """对点列表进行等距重采样，返回新点列表"""
        if len(points) < 2:
            return points

        resampled = [points[0]]
        accumulated_dist = 0.0
        for i in range(len(points) - 1):
            p1 = points[i]
            p2 = points[i+1]
            seg_vec = (p2[0]-p1[0], p2[1]-p1[1])
            seg_len = math.hypot(*seg_vec)
            if seg_len == 0:
                continue
            # 从上一个插入点开始，沿线段以 spacing 步进
            while accumulated_dist + seg_len >= spacing:
                t = (spacing - accumulated_dist) / seg_len
                new_x = p1[0] + t * seg_vec[0]
                new_y = p1[1] + t * seg_vec[1]
                resampled.append((new_x, new_y))
                # 更新 p1 为插入点，重新计算剩余线段
                p1 = (new_x, new_y)
                seg_vec = (p2[0]-p1[0], p2[1]-p1[1])
                seg_len = math.hypot(*seg_vec)
                accumulated_dist = 0.0
            accumulated_dist += seg_len
        # 添加最后一个点
        if resampled[-1] != points[-1]:
            resampled.append(points[-1])
        return resampled

    def stop_robot(self):
        self.pub_cmd_vel.publish(Twist())


def main(args=None):
    rclpy.init(args=args)
    node = SimpleGPSController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()