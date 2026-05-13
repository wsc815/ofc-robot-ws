import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray
from sensor_msgs_py import point_cloud2
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import numpy as np
import open3d as o3d
from sklearn.cluster import HDBSCAN


from geometry_msgs.msg import Twist
import math

# ===================== APF 人工势场控制器 =====================
class APFController:
    def __init__(self):
        # APF 核心参数
        self.eta = 0.35               # 斥力场增益
        self.d0 = 1.5                # 斥力作用半径
        self.v_max = 0.5             # 最大线速度
        self.kw = 0.5                # 角速度增益
        self.sigma_gain = 1.8        # 归一化函数增益
        self.max_omega = 0.5         # 最大角速度限制

    def sigma(self, x):
        """归一化函数 σ(·)"""
        return 1 / (1 + math.exp(-self.sigma_gain * x))

    def compute_avoidance_vel(self, obstacle_points):
        """计算避障速度 (v_a, ω_a)"""
        F_parallel = 0.0
        F_perp = 0.0

        if len(obstacle_points) == 0:
            return self.v_max, 0.0

        for (x, y, z) in obstacle_points:
            obs_x = z
            obs_y = x
            d_obs = math.hypot(obs_x, obs_y)

            if d_obs < self.d0 and d_obs > 0.01:
                f_mag = self.eta * (1/d_obs - 1/self.d0) / (d_obs ** 2)
                F_parallel += f_mag * (obs_x / d_obs)
                F_perp += f_mag * (obs_y / d_obs)

        v_a = self.v_max * 2 *self.sigma(-F_parallel)
        w_a = self.kw * F_perp

        w_a = max(-self.max_omega, min(self.max_omega, w_a))
        return v_a, w_a

class ObstacleAvoidanceCostmap(Node):
    def __init__(self):
        super().__init__("obstacle_avoidance_node")

        # 基础参数
        self.distance_threshold = 6.0    # 只检测前方6米
        self.height_threshold = 2.0      # 垂直高度范围 ±2米
        self.voxel_size = 0.05            # 降采样精度
        self.low_altitude_max_y = 0.3     # 垂直Y轴 0.3米以下算地面
        self.ground_thresh = 0.03
        self.cluster_size = 8             # 聚类最小点数（适配小物体）
        self.costmap_resolution = 0.05
        self.map_size = 6.0

        # 障碍物阈值（专为垃圾桶/小物体优化）
        self.min_obstacle_height = 0.1    # 垂直高度>cm
        self.min_obstacle_volume = 0.01    # 体积>立方米

        self.qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )

        self.pc_sub = self.create_subscription(
            PointCloud2, "/camera/camera/depth/color/points", self.callback, self.qos
        )

        self.ground_pub = self.create_publisher(PointCloud2, "/ground_points", self.qos)
        self.obstacle_pub = self.create_publisher(PointCloud2, "/obstacle_points", self.qos)
        self.traversable_pub = self.create_publisher(PointCloud2, "/traversable_points", self.qos)
        self.cluster_pub = self.create_publisher(MarkerArray, "/obstacle_clusters", self.qos)
        self.costmap_pub = self.create_publisher(OccupancyGrid, "/costmap", self.qos)

        # 新增：APF控制器 + 速度发布
        self.apf = APFController()
        self.cmd_vel_pub = self.create_publisher(Twist, "/apf_cmd_vel", self.qos)


    def callback(self, msg):
        try:
            gen = point_cloud2.read_points(msg, skip_nans=True, field_names=("x", "y", "z"))
            xyz = np.array([[p[0], p[1], p[2]] for p in gen], dtype=np.float32)
            if len(xyz) < 10:
                return

            # 空间限幅：垂直高度用Y轴，距离用Z轴
            height_mask = (xyz[:, 1] > -self.height_threshold) & (xyz[:, 1] < self.height_threshold)
            dist_mask = xyz[:, 2] < self.distance_threshold
            xyz = xyz[dist_mask & height_mask]

            if len(xyz) == 0:
                return

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz)

            # 体素降采样
            pcd = pcd.voxel_down_sample(self.voxel_size)

            # 统计去噪
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=15, std_ratio=1.5)

            all_points = np.asarray(pcd.points)

            # 地面分割：筛选垂直Y轴的低空点
            low_altitude_points = all_points[all_points[:, 1] > -self.low_altitude_max_y]

            # RANSAC平面分割（地面）
            if len(low_altitude_points) >= 10:
                low_pcd = o3d.geometry.PointCloud()
                low_pcd.points = o3d.utility.Vector3dVector(low_altitude_points)
                plane_model, inliers = low_pcd.segment_plane(
                    distance_threshold=self.ground_thresh, ransac_n=3, num_iterations=1000
                )
                ground_pcd = low_pcd.select_by_index(inliers)
            else:
                plane_model, inliers = pcd.segment_plane(
                    distance_threshold=self.ground_thresh, ransac_n=3, num_iterations=1000
                )
                ground_pcd = pcd.select_by_index(inliers)

            full_points = np.asarray(pcd.points)
            ground_points_np = np.asarray(ground_pcd.points)

            # 剔除地面点，保留障碍物候选点
            ground_kdtree = o3d.geometry.KDTreeFlann(ground_pcd)
            non_ground_mask = np.ones(len(full_points), dtype=bool)
            for i, pt in enumerate(full_points):
                _, idx, _ = ground_kdtree.search_radius_vector_3d(pt, 0.05)
                if len(idx) > 0:
                    non_ground_mask[i] = False

            candidate_points = full_points[non_ground_mask]

            # HDBSCAN聚类
            cluster_labels = np.array([])
            if len(candidate_points) > self.cluster_size:
                clusterer = HDBSCAN(min_cluster_size=self.cluster_size)
                cluster_labels = clusterer.fit_predict(candidate_points)

            # 筛选有效障碍物
            real_obstacle_points = []
            obstacle_cluster_labels = []
            if len(cluster_labels) > 0:
                unique_labels = np.unique(cluster_labels)
                for lbl in unique_labels:
                    if lbl == -1:
                        continue
                    mask = cluster_labels == lbl
                    cluster_pts = candidate_points[mask]

                    # 正确计算垂直高度（相机Y轴）
                    y_min = cluster_pts[:, 1].min()
                    y_max = cluster_pts[:, 1].max()
                    real_height = abs(y_max - y_min)

                    # 正确计算体积
                    x_size = cluster_pts[:, 0].max() - cluster_pts[:, 0].min()
                    z_size = cluster_pts[:, 2].max() - cluster_pts[:, 2].min()
                    real_volume = x_size * z_size * real_height

                    # 障碍物判定
                    if real_height > self.min_obstacle_height and real_volume > self.min_obstacle_volume:
                        real_obstacle_points.extend(cluster_pts)
                        obstacle_cluster_labels.extend([lbl]*len(cluster_pts))

            real_obstacle_points = np.array(real_obstacle_points) if real_obstacle_points else np.array([])
            obstacle_cluster_labels = np.array(obstacle_cluster_labels) if obstacle_cluster_labels else np.array([])

            # 计算可通行区域
            traversable_mask = np.ones(len(ground_points_np), dtype=bool)
            if len(real_obstacle_points) > 0:
                obs_kdtree = o3d.geometry.KDTreeFlann(
                    o3d.geometry.PointCloud(o3d.utility.Vector3dVector(real_obstacle_points))
                )
                for i, pt in enumerate(ground_points_np):
                    _, idx, _ = obs_kdtree.search_radius_vector_3d(pt, 0.2)
                    if len(idx) > 0:
                        traversable_mask[i] = False

            traversable_pcd = o3d.geometry.PointCloud()
            traversable_pcd.points = o3d.utility.Vector3dVector(ground_points_np[traversable_mask])

            # 发布点云
            header = msg.header
            header.frame_id = "camera_color_optical_frame"

            obs_pcd = o3d.geometry.PointCloud()
            obs_pcd.points = o3d.utility.Vector3dVector(real_obstacle_points if len(real_obstacle_points) > 0 else [])

            self.publish_cloud(ground_pcd, header, self.ground_pub)
            self.publish_cloud(obs_pcd, header, self.obstacle_pub)
            self.publish_cloud(traversable_pcd, header, self.traversable_pub)
            
            # 发布障碍物包围盒
            self.publish_clusters(real_obstacle_points, obstacle_cluster_labels, header)

            # 代价地图
            traversable_points_np = np.asarray(traversable_pcd.points)
            costmap = self.generate_costmap(real_obstacle_points, traversable_points_np, msg.header)
            self.costmap_pub.publish(costmap)


            # 新增：APF避障速度计算 + 发布
            v_a, w_a = self.apf.compute_avoidance_vel(real_obstacle_points)
            self.publish_velocity(v_a, w_a)
            self.get_logger().info(f"APF避障速度 | 线速度: {v_a:.2f} | 角速度: {w_a:.2f}")

        except Exception as e:
            self.get_logger().warn(f"⚠️ 错误: {str(e)}")
            self.publish_zero_vel()

    def publish_velocity(self, v, w):
        twist = Twist()
        twist.linear.x = float(v)
        twist.angular.z = float(w)
        self.cmd_vel_pub.publish(twist)

    def publish_zero_vel(self):
        self.publish_velocity(0.0, 0.0)

    def publish_cloud(self, pcd, header, pub):
        pts = np.asarray(pcd.points).astype(np.float32)
        if len(pts) == 0:
            return
        msg = point_cloud2.create_cloud_xyz32(header, pts)
        msg.is_dense = True
        pub.publish(msg)

    def publish_clusters(self, pts, labels, header):
        """零闪烁障碍物3D包围盒"""
        marker_array = MarkerArray()
        if len(pts) == 0 or len(labels) == 0:
            delete_marker = Marker()
            delete_marker.header = header
            delete_marker.id = 0
            delete_marker.action = Marker.DELETEALL
            marker_array.markers.append(delete_marker)
            self.cluster_pub.publish(marker_array)
            return

        unique_labels = np.unique(labels)
        marker_id = 1
        for lbl in unique_labels:
            if lbl == -1:
                continue

            cluster_mask = labels == lbl
            cluster_pts = pts[cluster_mask]

            cx = np.mean(cluster_pts[:, 0])
            cy = np.mean(cluster_pts[:, 1])
            cz = np.mean(cluster_pts[:, 2])
            x_min, y_min, z_min = np.min(cluster_pts, axis=0)
            x_max, y_max, z_max = np.max(cluster_pts, axis=0)
            width = x_max - x_min
            height = abs(y_max - y_min)
            depth = z_max - z_min

            if width < 0.05 or height < 0.05 or depth < 0.05:
                continue

            marker = Marker()
            marker.header = header
            marker.id = marker_id
            marker_id += 1
            marker.type = Marker.CUBE
            marker.action = Marker.ADD

            marker.pose.position.x = cx
            marker.pose.position.y = cy
            marker.pose.position.z = cz
            marker.pose.orientation.w = 1.0

            marker.scale.x = width
            marker.scale.y = height
            marker.scale.z = depth

            # 红色半透明包围盒
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 0.7
            marker.lifetime.sec = 0
            marker.lifetime.nanosec = 0

            marker_array.markers.append(marker)

        self.cluster_pub.publish(marker_array)

    def generate_costmap(self, obstacles, traversable_points, header):
        """ROS标准代价地图：白=可通行、黑=障碍、灰=未知"""
        res = self.costmap_resolution
        map_size = 6.0
        grid_size = int(map_size / res)
        
        origin_x = -3.0
        origin_y = -3.0

        # 初始化为灰色未知区域
        grid = np.full((grid_size, grid_size), -1, dtype=np.int8)

        # 投影可通行区域（白色）
        if len(traversable_points) > 0:
            for (x, y, z) in traversable_points:
                map_x = z
                map_y = -x
                if -3 <= map_x <= 3 and -3 <= map_y <= 3:
                    gx = int((map_x - origin_x) / res)
                    gy = int((map_y - origin_y) / res)
                    gx = np.clip(gx, 0, grid_size - 1)
                    gy = np.clip(gy, 0, grid_size - 1)
                    grid[gy, gx] = 0

        # 投影障碍物（黑色）
        if len(obstacles) > 0:
            for (x, y, z) in obstacles:
                map_x = z
                map_y = -x
                if -3 <= map_x <= 3 and -3 <= map_y <= 3:
                    gx = int((map_x - origin_x) / res)
                    gy = int((map_y - origin_y) / res)
                    gx = np.clip(gx, 0, grid_size - 1)
                    gy = np.clip(gy, 0, grid_size - 1)
                    grid[gy, gx] = 100

        msg = OccupancyGrid()
        msg.header = header
        msg.header.frame_id = "camera_color_optical_frame"
        msg.info.resolution = res
        msg.info.width = grid_size
        msg.info.height = grid_size
        msg.info.origin.position.x = origin_x
        msg.info.origin.position.y = origin_y
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.flatten().tolist()
        
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleAvoidanceCostmap()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()