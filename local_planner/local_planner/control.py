#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64
import math
from local_planner.control_utils import PIDController, MPCController, PurePursuitController, StanleyController


class PureTrackingController(Node):
    """
    极简纯跟踪控制节点
    输入：局部路径 + 自车速度 + 航向
    输出：控制指令 /follow_cmd_vel
    """
    def __init__(self):
        super().__init__('pure_tracking_controller')

        # ================== 状态变量  ==================
        self.current_path_xy = []       # 当前路径点列表 [(x, y), ...]
        self.current_heading = 0.0      # 当前航向 (度)
        self.v_ego_forward = 0.0        # 自车速度
        self._have_ego_speed = False
        self._last_path_time = None

        # 控制参数
        self.max_linear_speed = 1.0
        self.v_ego_alpha = 0.25
        self.path_timeout = 1.0  # 路径超时时间(秒)

        # ================== 曲率速度规划参数 ==================
        self.curvature_gain = 0.6       # 曲率速度增益 (核心参数：0.5~1.5)  
                                         # 越大 -> 转弯越快；越小 -> 转弯越稳
        self.min_speed = 0.2             # 最小速度 (m/s)
        self.lookahead_base = 0.5        # 最小前视距离 (m)
        self.lookahead_ratio = 0.8       # 前视距离与速度的比例系数

        self.filtered_kappa = 0.0
        self.kappa_alpha = 0.2
                
        # ================== 加速度限制参数 ==================
        self.max_accel = 0.5              # 最大加速度 (m/s²)
        self.max_decel = 0.3              # 最大减速度 (m/s²)
        self.last_linear_cmd = 0.0        # 上一次的线速度指令

        # ================== 控制器初始化 ==================
        self.declare_parameter('mode', 'PID')
        #self.declare_parameter('mode', 'PURE')
        #self.declare_parameter('mode', 'STANLEY')
        #self.declare_parameter('mode', 'MPC')
        self.mode = self.get_parameter('mode').value.upper()
        self._init_controller()

        # ================== ROS 接口 ==================
        self.sub_path = self.create_subscription(Path, '/local_path', self.path_callback, 10)
        self.sub_heading = self.create_subscription(Float64, '/heading', self.heading_callback, 10)
        self.sub_ego_speed = self.create_subscription(Twist, '/actual_velocity', self.ego_speed_callback, 10)

        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel', 10)

        # 控制循环 (20Hz)
        self.timer = self.create_timer(0.05, self.control_loop)

    def _init_controller(self):
        if self.mode == 'PID':
            self.steering_pid = PIDController(
                max_angular_speed=0.5,  # 最大角速度
                k_heading=0.8,           # 航向增益

            )
            self.speed_pid = PIDController(
                max_linear_speed=self.max_linear_speed, # 最大线速度
                k_speed=1.0,                             # 速度比例增益
            )

        elif self.mode == 'PURE':
            self.pure_pursuit = PurePursuitController(
                max_angular_speed=0.4,
                min_lookahead_dist=0.6,
                omega_alpha=0.3
            )

        elif self.mode == 'STANLEY':
            self.stanley = StanleyController(
                max_angular_speed=0.25,
                k_heading=0.6,
                k_cross_track=0.25,
                softening_speed=0.5,
                virtual_wheelbase=0.8,
                max_steer_angle=0.45,
                omega_alpha=0.15
            )

        elif self.mode == 'MPC':
            self.controller = MPCController(
                dt=0.1, N=15, max_v=1.2, max_omega=0.4, ref_v=0.8,
                Q_pos=5.0, Q_theta=3.0, Q_v=50.0,
                R_a=0.01, R_omega=10.0,
                max_accel=0.5, max_decel=-0.3
            )
        else:
            self.steering_pid = PIDController(max_angular_speed=0.4, k_heading=1.2)
            self.speed_pid = PIDController(max_linear_speed=1.0, k_speed=1.0)
            self.mode = 'PID'

    # ================== 回调函数 ==================
    def path_callback(self, msg: Path):
        """接收路径并直接转换为 xy 列表"""
        if not msg.poses:
            self.current_path_xy = []
            self._last_path_time = self.get_clock().now()
            self.stop_robot()
            return
        
        self.current_path_xy = []
        for pose in msg.poses:
            self.current_path_xy.append((pose.pose.position.x, pose.pose.position.y))
        
        self._last_path_time = self.get_clock().now()

    def heading_callback(self, msg: Float64):
        self.current_heading = msg.data

    def ego_speed_callback(self, msg: Twist):
        raw_speed = msg.linear.x
        self.v_ego_forward = self._lowpass(self.v_ego_forward, raw_speed, self.v_ego_alpha)
        self._have_ego_speed = True

    @staticmethod
    def _lowpass(old, new, alpha):
        return alpha * new + (1.0 - alpha) * old
    
    def _limit_accel(self, target_speed):
        """
        对线速度指令做加速度/减速度限制，防止速度突变。

        target_speed: 曲率规划得到的目标速度
        return: 平滑后的线速度指令
        """
        dt = 0.05  # 控制周期，对应 self.create_timer(0.05, self.control_loop)

        # 目标速度和上一帧速度指令的差值
        delta = target_speed - self.last_linear_cmd

        # 每个控制周期允许增加/减少的最大速度
        max_speed_up = self.max_accel * dt
        max_speed_down = self.max_decel * dt

        # 加速限制
        if delta > max_speed_up:
            linear = self.last_linear_cmd + max_speed_up

        # 减速限制
        elif delta < -max_speed_down:
            linear = self.last_linear_cmd - max_speed_down

        # 如果变化量在允许范围内，直接使用目标速度
        else:
            linear = target_speed

        # 最终限幅，防止超过速度范围
        linear = max(0.0, min(linear, self.max_linear_speed))

        # 保存本次速度指令，供下一帧使用
        self.last_linear_cmd = linear

        return linear
    
    @staticmethod
    def _calculate_curvature(p0, p1, p2):
        """
        三点法计算路径曲率
        :param p0: 前一个点 (x, y)
        :param p1: 当前点 (x, y)
        :param p2: 后一个点 (x, y)
        :return: 曲率 kappa (1/m)
        """
        x1, y1 = p0
        x2, y2 = p1
        x3, y3 = p2

        # 计算三角形三边长度
        a = math.hypot(x2 - x1, y2 - y1)
        b = math.hypot(x3 - x2, y3 - y2)
        c = math.hypot(x3 - x1, y3 - y1)

        # 海伦公式计算三角形面积
        s = (a + b + c) / 2.0
        area_sq = s * (s - a) * (s - b) * (s - c)
        
        # 防止数值误差导致的负数
        if area_sq <= 1e-12:
            return 0.0
        
        area = math.sqrt(area_sq)

        # 曲率 = 4*面积 / (a*b*c)
        denominator = a * b * c
        if denominator < 1e-6:
            return 0.0
        
        return 4 * area / denominator
    
    def _find_lookahead_point(self, path_xy, lookahead_dist):
        """
        根据前视距离选择目标点，而不是固定取第6个点。
        路径是在车体坐标系下，所以车当前位置默认是(0,0)。
        """
        for i, (x, y) in enumerate(path_xy):
            dist = math.hypot(x, y)

            # 只选择车前方的点，避免选到车后方点导致角速度乱跳
            if x > 0.05 and dist >= lookahead_dist:
                return i, x, y

        # 如果没有找到满足前视距离的点，就取最后一个车前方点
        for i in range(len(path_xy) - 1, -1, -1):
            x, y = path_xy[i]
            if x > 0.05:
                return i, x, y

        # 如果全在车后方，返回最后一个点
        x, y = path_xy[-1]
        return len(path_xy) - 1, x, y

    # ================== 核心控制循环 ==================
    def control_loop(self):
        # 1. 安全检查
        if not self._is_safe():
            self.stop_robot()
            return

        # 2. 控制分支
        if self.mode == 'MPC':
            self._run_mpc()
        elif self.mode == 'PURE':
            self._run_pure_pursuit()
        elif self.mode == 'STANLEY':
          self._run_stanley()
        else:
            self._run_pid()

    def _is_safe(self):
        if len(self.current_path_xy) < 2:
            return False
        if self._last_path_time is None:
            return False
        if (self.get_clock().now() - self._last_path_time).nanoseconds / 1e9 > self.path_timeout:
            return False
        return True

    #================== PID 控制  ==================
    def _run_pid(self):
        # 车体坐标系：车永远在 (0,0)
        curr_x, curr_y = 0.0, 0.0

        # ================== 安全检查 ==================
        # 计算曲率需要前视点前后各有一个点，所以至少需要 5 个点
        # if len(self.current_path_xy) < 7:
        #     self.stop_robot()
        #     return

        n = len(self.current_path_xy)

        if n < 2:
            self.stop_robot()
            return

        # 路径点足够时，正常取第 6 个点
        # 路径点不够时，取最后一个点
        lookahead_idx = min(6, n - 1)
        tgt_x, tgt_y = self.current_path_xy[lookahead_idx]

        # ================== 基于曲率计算目标速度 ==================
        # 取前视点前后各一个点
        if n >= 9 and lookahead_idx >= 2 and lookahead_idx + 2 < n:
            p0 = self.current_path_xy[lookahead_idx - 2]
            p1 = self.current_path_xy[lookahead_idx]
            p2 = self.current_path_xy[lookahead_idx + 2]
   
            # 计算曲率
            raw_kappa = self._calculate_curvature(p0, p1, p2)

            kappa = self._lowpass(self.filtered_kappa, raw_kappa, self.kappa_alpha)
            self.filtered_kappa = kappa

            # self.get_logger().info(
            #     f"idx={lookahead_idx}, "
            #     f"p0=({p0[0]:.3f},{p0[1]:.3f}), "
            #     f"p1=({p1[0]:.3f},{p1[1]:.3f}), "
            #     f"p2=({p2[0]:.3f},{p2[1]:.3f}), "
            #     f"kappa={kappa:.3f}"
            #     )
            
            # 核心公式：v = k / sqrt(kappa)
            if kappa > 0.01:
                v_curvature = self.curvature_gain / math.sqrt(kappa)
            else:
                v_curvature = self.max_linear_speed  # 直道全速
            
            # 限制速度上下限
            target_speed = max(self.min_speed, min(v_curvature, self.max_linear_speed))

        else:
            # 终点附近短路径，不再强行算曲率，低速靠近
            target_speed = self.min_speed
            self.filtered_kappa = 0.0

        # ================== 航向控制 ==================
        desired_heading = math.atan2(tgt_y, tgt_x)
        heading_error = math.atan2(math.sin(desired_heading), math.cos(desired_heading))
        angular = self.steering_pid.compute_angular(heading_error)

        # ================== 纵向速度控制 ==================
        linear = self._limit_accel(target_speed)

        # ================== 发布控制指令 ==================
        self._publish_cmd(linear, angular)

    #     # ================== 调试日志 ==================
    #     # self.get_logger().info(
    #     #     f"[曲率规划] 曲率: {kappa:.3f}, 目标速度: {target_speed:.2f}, 当前速度: {self.v_ego_forward:.2f}"
    #     # )

    # ================== Pure Pursuit 控制 ==================
    def _run_pure_pursuit(self):
        """
        差速小车纯跟踪控制

        线速度：
            保留原来的路径曲率速度规划逻辑

        角速度：
            使用纯跟踪公式
            omega = v * 2y_L / Ld^2
        """

        n = len(self.current_path_xy)

        if n < 2:
            self.stop_robot()
            return

        lookahead_dist = self.lookahead_base + self.lookahead_ratio * abs(self.v_ego_forward)
        lookahead_dist = max(0.6, min(lookahead_dist, 1.2))

        lookahead_idx, tgt_x, tgt_y = self._find_lookahead_point(
            self.current_path_xy,
            lookahead_dist
        )

        if n >= 9 and lookahead_idx >= 2 and lookahead_idx + 2 < n:
            p0 = self.current_path_xy[lookahead_idx - 2]
            p1 = self.current_path_xy[lookahead_idx]
            p2 = self.current_path_xy[lookahead_idx + 2]

            raw_kappa = self._calculate_curvature(p0, p1, p2)

            kappa = self._lowpass(self.filtered_kappa, raw_kappa, self.kappa_alpha)
            self.filtered_kappa = kappa

            if kappa > 0.01:
                v_curvature = self.curvature_gain / math.sqrt(kappa)
            else:
                v_curvature = self.max_linear_speed

            target_speed = max(
                self.min_speed,
                min(v_curvature, self.max_linear_speed)
            )

        else:
            target_speed = self.min_speed
            self.filtered_kappa = 0.0

        linear = self._limit_accel(target_speed)

        # ================== 纯跟踪角速度控制 ==================
        angular = self.pure_pursuit.compute_angular(
            lookahead_point=(tgt_x, tgt_y),
            linear_speed=linear
        )

        self._publish_cmd(linear, angular)

        # ================== 调试日志，可选 ==================
        # Ld = math.hypot(tgt_x, tgt_y)
        # self.get_logger().info(
        #     f"[PURE] idx={lookahead_idx}, "
        #     f"target=({tgt_x:.2f},{tgt_y:.2f}), "
        #     f"Ld={Ld:.2f}, v={linear:.2f}, omega={angular:.2f}"
        # )


    # ================== Stanley 控制 ==================
    def _run_stanley(self):
        """
        差速小车 Stanley 控制

        线速度：
            保留原来的路径曲率速度规划逻辑

        角速度：
            Stanley 方法生成等效转角
            再转换成差速小车角速度
        """

        n = len(self.current_path_xy)

        if n < 2:
            self.stop_robot()
            return

        # 路径点足够时，正常取第 6 个点
        # 路径点不够时，取最后一个点
        target_idx = min(6, n - 1)

        # ================== 基于路径曲率计算目标速度 ==================
        # 这里保持你原来的线速度逻辑不变
        if n >= 9 and target_idx >= 2 and target_idx + 2 < n:
            p0 = self.current_path_xy[target_idx - 2]
            p1 = self.current_path_xy[target_idx]
            p2 = self.current_path_xy[target_idx + 2]

            # 计算路径三点曲率
            raw_kappa = self._calculate_curvature(p0, p1, p2)

            # 曲率低通滤波
            kappa = self._lowpass(self.filtered_kappa, raw_kappa, self.kappa_alpha)
            self.filtered_kappa = kappa

            # 原来的速度规划逻辑：曲率越大，速度越低
            if kappa > 0.01:
                v_curvature = self.curvature_gain / math.sqrt(kappa)
            else:
                v_curvature = self.max_linear_speed

            # 限制速度上下限
            target_speed = max(
                self.min_speed,
                min(v_curvature, self.max_linear_speed)
            )

        else:
            # 终点附近短路径，不再强行计算曲率，低速靠近
            target_speed = self.min_speed
            self.filtered_kappa = 0.0

        # ================== 纵向速度控制 ==================
        # 先得到最终要发布的线速度
        linear = self._limit_accel(target_speed)

        # ================== Stanley 角速度控制 ==================
        angular = self.stanley.compute_angular(
            reference_path=self.current_path_xy,
            target_idx=target_idx,
            linear_speed=linear
        )

        # ================== 发布控制指令 ==================
        self._publish_cmd(linear, angular)

        # ================== 调试日志，可选 ==================
        # tgt_x, tgt_y = self.current_path_xy[target_idx]
        # self.get_logger().info(
        #     f"[STANLEY] idx={target_idx}, "
        #     f"target=({tgt_x:.2f},{tgt_y:.2f}), "
        #     f"v={linear:.2f}, omega={angular:.2f}"
        # )

    # ================== MPC 控制 ==================
    def _run_mpc(self):
        current_v = self.v_ego_forward if self._have_ego_speed else 0.0

        # 车体坐标系下，航向直接 = 0
        theta_rad = 0.0

        current_state = (0.0, 0.0, theta_rad, current_v)

        v_cmd, omega_cmd = self.controller.compute_mpc(
            current_state,
            self.current_path_xy,
            3
        )

        self._publish_cmd(v_cmd, omega_cmd)

    def _publish_cmd(self, linear, angular):
        twist = Twist()
        twist.linear.x = float(linear)
        twist.angular.z = float(angular)
        self.pub_cmd_vel.publish(twist)

    def stop_robot(self):
        self.last_linear_cmd = 0.0
        self.filtered_kappa = 0.0
        if hasattr(self, "last_angular_cmd"):
            self.last_angular_cmd = 0.0
        if hasattr(self, "pure_pursuit"):
            self.pure_pursuit.reset()
        if hasattr(self, "stanley"):
            self.stanley.reset()    

        self._publish_cmd(0.0, 0.0)


def main(args=None):
    rclpy.init(args=args)
    node = PureTrackingController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()