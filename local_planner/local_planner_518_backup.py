#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float64, Int32
from geographic_msgs.msg import GeoPath
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import numpy as np
import math
import threading


class APFLocalPlanner(Node):
    """
    基于全局航点序列 + 代价地图的 APF 局部规划器
    输入：全局路径(/planned_path) + 当前GPS(/fix) + 航向(/heading) + 代价地图(/costmap)
    输出：局部路径(/local_path) + 到达信号(/reached_waypoint)
    """
    def __init__(self):
        super().__init__('apf_local_planner')

        # ================== 参数 ==================
        self.declare_parameter('distance_threshold', 1.0)  # 到达阈值 
        self.declare_parameter('attractive_gain', 15.0)     # 引力增益
        self.declare_parameter('repulsive_gain', 5.0)   # 斥力增益5
        self.declare_parameter('repulsive_radius', 3.0)    # 斥力作用半径
        self.declare_parameter('step_size', 0.1)           # 路径点步长
        self.declare_parameter('max_path_length', 2.0)     # 局部路径最大长度

        # ================== 状态变量 ==================
        self.original_waypoints = []
        self.path_origin = None
        self.target_idx = 0
        self.distance_threshold = 2.0
        
        self.current_xy = None
        self.current_heading = 0.0
        self.finished = False

        # 共享数据锁
        self.data_lock = threading.Lock()
        self.latest_costmap = None

        # ================== ROS 接口 ==================
        qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )

        self.sub_fix = self.create_subscription(NavSatFix, '/fix', self.fix_callback, 10)
        self.sub_path = self.create_subscription(GeoPath, '/planned_path', self.path_callback, 10)
        self.sub_heading = self.create_subscription(Float64, '/heading', self.heading_callback, 10)
        self.sub_costmap = self.create_subscription(OccupancyGrid, '/costmap', self.costmap_callback, qos)

        self.pub_path = self.create_publisher(Path, '/local_path', 10)
        self.pub_reached = self.create_publisher(Int32, '/reached_waypoint', 10)

        self.timer = self.create_timer(0.05, self.planning_loop)

        self.get_logger().info("APF Local Planner Started.")

    # ================== 回调函数 ==================
    def costmap_callback(self, msg):
        with self.data_lock:
            self.latest_costmap = msg

    def heading_callback(self, msg):
        self.current_heading = msg.data

    def path_callback(self, msg: GeoPath):
        if not msg.poses:
            return
        first = msg.poses[0].pose.position
        self.path_origin = (first.latitude, first.longitude)
        raw_xy = []
        for pose in msg.poses:
            lat = pose.pose.position.latitude
            lon = pose.pose.position.longitude
            x, y = self._latlon_to_xy(lat, lon, self.path_origin[0], self.path_origin[1])
            raw_xy.append((x, y))
        self.original_waypoints = raw_xy
        self.target_idx = 1 if len(raw_xy) > 1 else 0
        self.finished = False
        self.get_logger().info(f"Received global path: {len(self.original_waypoints)} points")

    def fix_callback(self, msg: NavSatFix):
        if self.path_origin is None:
            return
        lat, lon = msg.latitude, msg.longitude
        self.current_xy = self._latlon_to_xy(lat, lon, self.path_origin[0], self.path_origin[1])

    def _publish_empty_path(self, header):
        path_msg = Path()
        path_msg.header = header
        path_msg.header.frame_id = "base_link"
        self.pub_path.publish(path_msg)

    # ================== 核心规划循环 ==================
    def planning_loop(self):
        cm = None
        with self.data_lock:
            cm = self.latest_costmap

        if cm is None:
            return  # 没有代价地图直接返回

        # ==============================================
        # 关键逻辑：判断是否有目标点
        has_goal = (self.path_origin is not None and
                    self.current_xy is not None and
                    not self.finished and
                    self.target_idx < len(self.original_waypoints))

        if has_goal:
            # ---------------- 正常模式：有目标点 ----------------
            target_x_global, target_y_global = self.original_waypoints[self.target_idx]
            dx = target_x_global - self.current_xy[0]
            dy = target_y_global - self.current_xy[1]
            dist = math.hypot(dx, dy)

            is_final_goal = self.target_idx == len(self.original_waypoints) - 1

            if is_final_goal:
                threshold = 0.3
            else:
                threshold = self.get_parameter('distance_threshold').value

            if dist < threshold:
                reached = Int32()
                reached.data = self.target_idx
                self.pub_reached.publish(reached)
                self.target_idx += 1
                if self.target_idx >= len(self.original_waypoints):
                    self.finished = True
                    self._publish_empty_path(cm.header)
                return

            # 转换到车体坐标系
            goal_in_base = self._global_to_base_link(
                target_x_global, target_y_global,
                self.current_xy[0], self.current_xy[1],
                self.current_heading
            )
            path = self._compute_apf_path(cm, goal_in_base)
            
            # 发布路径
            if len(path) > 1:
                self._publish_path(path, cm.header)

        else:
             # ---------------- 调试模式：无目标点，只向前避障，不发布 ----------------
            if not hasattr(self, 'debug_last_print'):
                self.debug_last_print = self.get_clock().now()
            now = self.get_clock().now()
            if (now - self.debug_last_print).nanoseconds / 1e9 < 0.5:
                return
            self.debug_last_print = now

            goal_in_base = (5.0, 0.0)  # 正前方 5 米（车体坐标系）
            path = self._compute_apf_path(cm, goal_in_base)
            
            if len(path) >= 2:
                fx, fy = path[1]
                # 明确标注：车体系下 x=前 y=左
                cx, cy = 0.0, 0.0
                next_x, next_y = fx, fy


                dx = next_x - cx
                dy = next_y - cy
                total_force = math.hypot(dx, dy)
                force_angle = math.atan2(dy, dx)  # 合力方向（弧度）
                
                self.get_logger().warn(f"[DEBUG FORCE] 合力方向(rad): {force_angle:.3f}")

    # ================== 坐标转换 ==================
    def _global_to_base_link(self, tgt_x, tgt_y, curr_x, curr_y, heading_deg):
        dx = tgt_x - curr_x
        dy = tgt_y - curr_y
        theta = math.radians(90.0 - heading_deg)
        rot_x = dx * math.cos(theta) + dy * math.sin(theta)
        rot_y = -dx * math.sin(theta) + dy * math.cos(theta)
        return (rot_x, rot_y)

    @staticmethod
    def _latlon_to_xy(lat, lon, ref_lat, ref_lon):
        R = 6371000.0
        lat_rad = math.radians(lat)
        lon_rad = math.radians(lon)
        rlat = math.radians(ref_lat)
        rlon = math.radians(ref_lon)
        dx = (lon_rad - rlon) * math.cos(rlat) * R
        dy = (lat_rad - rlat) * R
        return dx, dy

    # ================== APF 核心 ==================
    def _compute_apf_path(self, cm: OccupancyGrid, goal_in_base):
        k_att = self.get_parameter('attractive_gain').value
        k_rep = self.get_parameter('repulsive_gain').value
        d0 = self.get_parameter('repulsive_radius').value
        step_size = self.get_parameter('step_size').value
        max_len = self.get_parameter('max_path_length').value

        res = cm.info.resolution
        ox = cm.info.origin.position.x
        oy = cm.info.origin.position.y
        w = cm.info.width
        h = cm.info.height
        data = np.array(cm.data).reshape((h, w))

        path = [(0.0, 0.0)]
        cx, cy = 0.0, 0.0
        gx, gy = goal_in_base

        for _ in range(int(max_len / step_size)):
            dx_g = gx - cx
            dy_g = gy - cy
            dist_g = math.hypot(dx_g, dy_g)
            if dist_g < 0.2:
                break

            # 引力
            fx = k_att * (dx_g / dist_g)
            fy = k_att * (dy_g / dist_g)

            # 斥力
            frx, fry = 0.0, 0.0
            gcx = int((cx - ox) / res)
            gcy = int((cy - oy) / res)
            wr = int(d0 / res)

            for i in range(max(0, gcy - wr), min(h, gcy + wr + 1)):
                for j in range(max(0, gcx - wr), min(w, gcx + wr + 1)):
                    cost = data[i, j]
                    if cost <= 0:
                        continue
                    obsx = ox + (j + 0.5) * res
                    obsy = oy + (i + 0.5) * res
                    dxo = cx - obsx
                    dyo = cy - obsy
                    disto = math.hypot(dxo, dyo)
                    if disto < 0.05:
                        disto = 0.05
                    if disto < d0:
                        rep = k_rep * (1.0 / disto - 1.0 / d0) / (disto**2)
                        frx += rep * (dxo / disto)
                        fry += rep * (dyo / disto)

            # 合力
            tx = fx + frx
            ty = fy + fry
            mag = math.hypot(tx, ty)
            if mag < 0.01:
                break
            cx += tx / mag * step_size
            cy += ty / mag * step_size
            path.append((cx, cy))

        return path

    def _publish_path(self, path_xy, header):
        path_msg = Path()
        path_msg.header = header
        path_msg.header.frame_id = "base_link"
        for x, y in path_xy:
            p = PoseStamped()
            p.header = path_msg.header
            p.pose.position.x = x
            p.pose.position.y = y
            p.pose.orientation.w = 1.0
            path_msg.poses.append(p)
        self.pub_path.publish(path_msg)


def main(args=None):
    rclpy.init(args=args)
    node = APFLocalPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()