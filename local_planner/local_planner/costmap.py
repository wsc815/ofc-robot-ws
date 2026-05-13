#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import OccupancyGrid
from sensor_msgs_py import point_cloud2
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import numpy as np
import open3d as o3d
from sklearn.cluster import HDBSCAN
import time
from collections import deque

from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

import tf2_ros
from scipy.spatial.transform import Rotation as R


class ObstacleAvoidanceCostmap(Node):
    def __init__(self):
        super().__init__("avoid")

        # 基础参数
        self.distance_threshold = 8.0
        self.height_threshold = 2.0
        self.voxel_size = 0.05   #点云降采样粒度
        self.low_altitude_min_y = -0.8
        self.low_altitude_max_y = 1.0
        self.ground_thresh = 0.08
        self.cluster_size = 3
        self.costmap_resolution = 0.15
        self.map_size = 8.0

        # 障碍物阈值
        self.min_obstacle_height = 0.05    # 障碍物最小高度
        self.min_obstacle_volume = 0.001   # 障碍物最小体积

        # DBSCAN参数
        self.dbscan_eps = 0.22            # 聚类邻域半径
        self.dbscan_min_points = 2        # 聚类最小核心点数

        self.last_time = self.get_clock().now()
        self.frame_count = 0

        # 用来存 RANSAC 算出的地面平面 (a, b, c, d)
        self._plane_coeffs = None

        # 点云稳定化缓存
        self.ground_memory_frames = 6
        self.obstacle_memory_frames = 8
        self.ground_plane_history = deque(maxlen=self.ground_memory_frames)
        self.obstacle_cache = deque(maxlen=self.obstacle_memory_frames)


        self._cb_group = ReentrantCallbackGroup()


        # self.qos = QoSProfile(
        #     depth=10,
        #     reliability=ReliabilityPolicy.RELIABLE,
        #     history=HistoryPolicy.KEEP_LAST,
        # )

        # 相机订阅专用：无背压，保护相机帧率
        self.qos_camera = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,

        )

        # 本地发布话题专用：兼容RViz/所有规划节点，保证显示
        self.qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,

        )

        self.pc_sub = self.create_subscription(
            PointCloud2, "/camera/camera/depth/color/points", self.callback, self.qos_camera,callback_group=self._cb_group  # <--- 加上这一行
        )

        self.ground_pub = self.create_publisher(PointCloud2, "/ground_points", self.qos)
        self.obstacle_pub = self.create_publisher(PointCloud2, "/obstacle_points", self.qos)
        self.traversable_pub = self.create_publisher(PointCloud2, "/traversable_points", self.qos)
        self.costmap_pub = self.create_publisher(OccupancyGrid, "/costmap", self.qos)

        # ====================== TF 查询器 ======================
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)


    def callback(self, msg):
        try:
            # ===================== 计时开始 =====================
            start_total = time.perf_counter()
            t1 = time.perf_counter()
            # 1. 快速读点云
            pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
            if len(pts) < 10:
                return
            
            time_read = time.perf_counter() - t1

            t2 = time.perf_counter()
            # 2. 空间限幅
            height_mask = (pts[:, 1] > -self.height_threshold) & (pts[:, 1] < self.height_threshold)
            dist_mask = pts[:, 2] < self.distance_threshold
            xyz = pts[dist_mask & height_mask]

            if len(xyz) == 0:
                return
            
            time_crop = time.perf_counter() - t2

            t3 = time.perf_counter()
            # 3. 点云预处理  随机采样 + 体素降采样
            if len(xyz) > 8000:     #numpy 随机采样
                xyz = xyz[np.random.choice(len(xyz), 8000, replace=False)]  

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz)
            pcd = pcd.voxel_down_sample(self.voxel_size)    # 【体素降采样】
            # pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=15, std_ratio=1.5)#点云去噪函数，用来删除点云中的孤立噪点、飘点、离群点
            all_points = np.asarray(pcd.points)

            time_prep = time.perf_counter() - t3

            t4 = time.perf_counter()
            # ================== 4. 地面分割（多帧平滑版） ==================            
            ground_pcd = o3d.geometry.PointCloud()
            low_altitude_mask = (
                (all_points[:, 1] > self.low_altitude_min_y) &
                (all_points[:, 1] < self.low_altitude_max_y) &
                (all_points[:, 2] > 0.3) &
                (all_points[:, 2] < 5.0)
            )
            low_altitude_points = all_points[low_altitude_mask]

            # 单帧拟合地面
            if len(low_altitude_points) >= 10:
                low_pcd = o3d.geometry.PointCloud()
                low_pcd.points = o3d.utility.Vector3dVector(low_altitude_points)
                try:
                    plane_model, inliers = low_pcd.segment_plane(
                        distance_threshold=self.ground_thresh, ransac_n=3, num_iterations=200
                    )
                    a, b, c, d = plane_model
                    norm = np.linalg.norm([a, b, c])
                    if norm > 1e-6:
                        a_norm, b_norm, c_norm = a / norm, b / norm, c / norm
                        abs_dot_product = abs(-b_norm)
                        if abs_dot_product > 0.7:
                            self.ground_plane_history.append(plane_model)
                except Exception as e:
                    self.get_logger().warn(f"RANSAC拟合过程出错: {e}")

            # 多帧平面平均，稳定地面
            if len(self.ground_plane_history) > 0:
                plane_stack = np.array(self.ground_plane_history)
                self._plane_coeffs = np.mean(plane_stack, axis=0)
                norm = np.linalg.norm(self._plane_coeffs[:3])
                if norm > 1e-6:
                    self._plane_coeffs /= norm
            else:
                self._plane_coeffs = None

            # 提取稳定地面点,剔除地面点
            ground_points_np = np.array([])
            non_ground_mask = np.ones(len(all_points), dtype=bool)
            if self._plane_coeffs is not None:
                a, b, c, d = self._plane_coeffs
                dists = np.abs(a * all_points[:,0] + b * all_points[:,1] + c * all_points[:,2] + d)
                dists /= np.sqrt(a**2 + b**2 + c**2)
                # 统一阈值：地面 < 0.08
                ground_idx = dists < self.ground_thresh
                ground_points_np = all_points[ground_idx]
                ground_pcd.points = o3d.utility.Vector3dVector(ground_points_np)
                # 非地面 = 地面取反（零重叠，无额外过滤）
                non_ground_mask = ~ground_idx

            candidate_points = all_points[non_ground_mask]
            time_ground = time.perf_counter() - t4

            t5 = time.perf_counter()
            # 6. HDBSCAN聚类
            cluster_labels = np.array([])
            
            # 目标点数：600，确保计算量恒定
            target_points = 600
            
            if len(candidate_points) > target_points:
                # 强行精确抽取 600 个点，消除数据量波动
                indices = np.random.choice(len(candidate_points), target_points, replace=False)
                process_points = candidate_points[indices]
            elif len(candidate_points) > self.cluster_size:
                # 点数不够但够聚类，就用现有的
                process_points = candidate_points
            else:
                # 点太少，直接结束聚类，省时间
                time_cluster = time.perf_counter() - t5
                # 直接设置后续变量为空，保证代码能跑通
                t6 = time.perf_counter()
                real_obstacle_points = np.array([])
                time_filter = time.perf_counter() - t6
                # 跳过下面的聚类逻辑，直接去发布部分
            
            # 只有当我们确定有 process_points 时才跑聚类
            if 'process_points' in locals() and len(process_points) > self.cluster_size:
                clusterer = HDBSCAN(
                    min_cluster_size=self.cluster_size, 
                    min_samples=1,
                    algorithm='kd_tree',  # 最快的算法
                    leaf_size=30          # 平衡参数
                )
                cluster_labels = clusterer.fit_predict(process_points)
                
                # 【重要】把标签映射回原来的 candidate_points 索引
                # 因为我们采样了，所以这里要注意：
                # 如果我们只需要可视化/生成代价地图，其实直接用 process_points 即可
                # 为了不改你后面逻辑，这里我们做一个简化：
                # 如果采样了，candidate_points 就换成采样后的点
                if len(candidate_points) > target_points:
                    candidate_points = process_points


            time_cluster = time.perf_counter() - t5
            t6 = time.perf_counter()
            # 7. 筛选有效障碍物（调松过滤）
            real_obstacle_points = []
            if len(cluster_labels) > 0:
                unique_labels = np.unique(cluster_labels)
                for lbl in unique_labels:
                    if lbl == -1:
                        continue
                    mask = cluster_labels == lbl
                    cluster_pts = candidate_points[mask]

                    y_min = cluster_pts[:, 1].min()
                    y_max = cluster_pts[:, 1].max()
                    real_height = abs(y_max - y_min)

                    x_size = cluster_pts[:, 0].max() - cluster_pts[:, 0].min()
                    z_size = cluster_pts[:, 2].max() - cluster_pts[:, 2].min()
                    real_volume = x_size * z_size * real_height

                    if real_height > self.min_obstacle_height and real_volume > self.min_obstacle_volume:
                        real_obstacle_points.extend(cluster_pts)

            real_obstacle_points = np.array(real_obstacle_points) if real_obstacle_points else np.array([])

            # 多帧障碍物合并，消除闪烁
            if len(real_obstacle_points) > 0:
                self.obstacle_cache.append(real_obstacle_points)
            if len(self.obstacle_cache) > 0:
                merged_obs = np.vstack(self.obstacle_cache)
                m_pcd = o3d.geometry.PointCloud()
                m_pcd.points = o3d.utility.Vector3dVector(merged_obs)
                m_pcd = m_pcd.voxel_down_sample(0.12)
                real_obstacle_points = np.asarray(m_pcd.points)

            time_filter = time.perf_counter() - t6

            t7 = time.perf_counter()
            # 8. 可通行区域
            traversable_pcd = o3d.geometry.PointCloud()
            traversable_pcd.points = o3d.utility.Vector3dVector(ground_points_np)

            # 9. 发布点云
            header = msg.header
            header.frame_id = "camera_color_optical_frame"

            obs_pcd = o3d.geometry.PointCloud()
            obs_pcd.points = o3d.utility.Vector3dVector(real_obstacle_points if len(real_obstacle_points) > 0 else [])

            self.publish_cloud(ground_pcd, header, self.ground_pub)
            self.publish_cloud(obs_pcd, header, self.obstacle_pub)
            self.publish_cloud(traversable_pcd, header, self.traversable_pub)
            
            # 10. 生成代价地图
            traversable_points_np = np.asarray(traversable_pcd.points)
            costmap = self.generate_costmap_fixed(real_obstacle_points, traversable_points_np, msg.header)
            self.costmap_pub.publish(costmap)

            time_pub_cost = time.perf_counter() - t7

            # ===================== 耗时统计输出 =====================
            total_time = time.perf_counter() - start_total
            self.frame_count += 1
            now = self.get_clock().now()
            duration = (now - self.last_time).nanoseconds / 1e9
            if duration >= 1.0:
                freq = self.frame_count / duration
                # self.get_logger().info(
                #     f"✅ 处理频率: {freq:.1f} Hz | 候选点:{len(candidate_points)} | 有效障碍:{len(real_obstacle_points)}"
                # )
                # self.get_logger().info(
                #     f"⏱ 耗时(ms) | 读:{time_read*1000:.1f} | 裁剪:{time_crop*1000:.1f} | 预处理:{time_prep*1000:.1f} | "
                #     f"地面:{time_ground*1000:.1f} |"
                #     f"聚类:{time_cluster*1000:.1f} | 筛选:{time_filter*1000:.1f} | 发布/代价:{time_pub_cost*1000:.1f} | "
                #     f"总:{total_time*1000:.1f} | 实时频率:{1.0/max(total_time,0.001):.1f}Hz"
                # )
                self.last_time = now
                self.frame_count = 0

        except Exception as e:
            self.get_logger().warn(f"⚠️ 处理错误: {str(e)}")

    def camera_to_base(self, points_cam):
        """
        使用 TF 将 camera_color_optical_frame 下的点转换到 base_link 下。

        这样相机高度、俯仰角、前后偏移都由 launch/URDF 中的 TF 决定，
        这里不再手写 pitch、height、offset。
        """

        if points_cam is None or len(points_cam) == 0:
            return np.empty((0, 3))

        points_cam = np.asarray(points_cam)

        try:
            trans = self.tf_buffer.lookup_transform(
                'base_link',
                'camera_color_optical_frame',
                rclpy.time.Time()
            )
        except Exception as e:
            self.get_logger().warn(
                f"无法查询 TF: base_link <- camera_color_optical_frame, {e}"
            )
            return np.empty((0, 3))

        # 平移
        t = trans.transform.translation
        translation = np.array([t.x, t.y, t.z])

        # 四元数
        q = trans.transform.rotation
        quat = [q.x, q.y, q.z, q.w]

        # 旋转矩阵
        rot = R.from_quat(quat).as_matrix()

        # 点云坐标变换: p_base = R * p_cam + t
        points_base = points_cam @ rot.T + translation

        return points_base


    def publish_cloud(self, pcd, header, pub):
        pts = np.asarray(pcd.points).astype(np.float32)
        if len(pts) == 0:
            return
        msg = point_cloud2.create_cloud_xyz32(header, pts)
        msg.is_dense = True
        pub.publish(msg)

    def generate_costmap_fixed(self, obstacles, traversable_points, header):
        """修复后的代价地图，确保障碍物正确显示"""
        res = self.costmap_resolution
        map_size = 6.0
        grid_size = int(map_size / res)
        
        origin_x = -3.0
        origin_y = -3.0

        # 初始化全为未知(-1)
        grid = np.full((grid_size, grid_size), -1, dtype=np.int8)

        # =========================
        # 先把点从相机坐标系转换到 base_link
        # =========================
        traversable_base = self.camera_to_base(traversable_points)
        obstacles_base = self.camera_to_base(obstacles)


        # 先投影可通行区域(0)
        if len(traversable_points) > 0:
            # mx = traversable_points[:, 2]
            # my = -traversable_points[:, 0]
            mx = traversable_base[:, 0]   # base_link x: 前方
            my = traversable_base[:, 1]   # base_link y: 左方
            valid = (mx > -3) & (mx < 3) & (my > -3) & (my < 3)
            gx = ((mx[valid] - origin_x) / res).astype(int)
            gy = ((my[valid] - origin_y) / res).astype(int)
            gx = np.clip(gx, 0, grid_size - 1)
            gy = np.clip(gy, 0, grid_size - 1)
            grid[gy, gx] = 0

        # 再投影障碍物(100)，覆盖可通行区域
        if len(obstacles) > 0:
            # mx = obstacles[:, 2]
            # my = -obstacles[:, 0]
            mx = obstacles_base[:, 0]
            my = obstacles_base[:, 1]
            valid = (mx > -3) & (mx < 3) & (my > -3) & (my < 3)
            gx = ((mx[valid] - origin_x) / res).astype(int)
            gy = ((my[valid] - origin_y) / res).astype(int)
            gx = np.clip(gx, 0, grid_size - 1)
            gy = np.clip(gy, 0, grid_size - 1)
            grid[gy, gx] = 100

            # 障碍物膨胀1格（让避障更安全，也更容易看到）
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    gx_exp = np.clip(gx + dx, 0, grid_size-1)
                    gy_exp = np.clip(gy + dy, 0, grid_size-1)
                    grid[gy_exp, gx_exp] = 80

        msg = OccupancyGrid()
        # msg.header = header
        # msg.header.frame_id = "camera_color_optical_frame"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        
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
    # rclpy.init(args=args)
    # node = ObstacleAvoidanceCostmap()
    # try:
    #     rclpy.spin(node)
    # except KeyboardInterrupt:
    #     pass
    # finally:
    #     node.destroy_node()
    #     rclpy.shutdown()

    rclpy.init(args=args)
    node = ObstacleAvoidanceCostmap()
    
    # 使用多线程执行器

    executor = MultiThreadedExecutor(num_threads=2) # 只用2个线程足够
    executor.add_node(node)

    try:
        executor.spin() # 用 executor.spin() 代替 rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()