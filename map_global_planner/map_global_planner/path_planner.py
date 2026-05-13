# -*- coding: utf-8 -*-
"""
A*路径规划器
"""

import pygame
import sys
import math
import json
import os
import heapq
import subprocess
import signal

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix
import threading
from geographic_msgs.msg import GeoPath, GeoPoseStamped, GeoPose, GeoPoint
from std_msgs.msg import Float64, Int32 , Int8

# 颜色定义
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 120, 255)
YELLOW = (255, 255, 0)
PURPLE = (180, 0, 255)
ORANGE = (255, 165, 0)
CYAN = (0, 255, 255)
GRAY = (200, 200, 200)
DARK_GRAY = (100, 100, 100)
BACKGROUND = (240, 240, 245)

# 窗口设置
WINDOW_WIDTH = 1300
WINDOW_HEIGHT = 800

# 地球半径（单位：公里）
EARTH_RADIUS_KM = 6371.0

# 初始缩放级别
INITIAL_ZOOM = 100.0

FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

def haversine_distance(lat1, lon1, lat2, lon2):
    """计算两点间的球面距离"""
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    a = math.sin(dlat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    
    return EARTH_RADIUS_KM * c


class Point:
    """表示一个经纬度点"""
    def __init__(self, id, lat, lon):
        self.id = id
        self.lat = lat
        self.lon = lon
        self.neighbors = []  # [(邻居点, 代价), ...]
        self.g = float('inf')
        self.h = 0
        self.f = float('inf')
        self.parent = None
        self.in_open_list = False
        self.in_closed_list = False
    
    def reset(self):
        """重置节点状态"""
        self.g = float('inf')
        self.h = 0
        self.f = float('inf')
        self.parent = None
        self.in_open_list = False
        self.in_closed_list = False
    
    def __lt__(self, other):
        return self.f < other.f
    
    def add_neighbor(self, neighbor, cost):
        """添加邻居节点"""
        if neighbor not in [n for n, _ in self.neighbors]:
            self.neighbors.append((neighbor, cost))


class AStar:
    """A*算法实现"""
    def __init__(self, points):
        self.points = points
        self.open_list = []
        self.start_point = None
        self.end_point = None
        self.path = []
        self.visited_points = []
        self.search_complete = False
        self.path_found = False
        self.step_count = 0
    
    def heuristic(self, point1, point2):
        """启发式函数"""
        return haversine_distance(point1.lat, point1.lon, point2.lat, point2.lon)
    
    def reset(self):
        """重置算法状态"""
        for point in self.points.values():
            point.reset()
        
        self.open_list = []
        self.path = []
        self.visited_points = []
        self.search_complete = False
        self.path_found = False
        self.step_count = 0
        
        if self.start_point and self.end_point:
            self.start_point.g = 0
            self.start_point.h = self.heuristic(self.start_point, self.end_point)
            self.start_point.f = self.start_point.g + self.start_point.h
            heapq.heappush(self.open_list, self.start_point)
            self.start_point.in_open_list = True
    
    def step(self):
        """执行单步搜索"""
        if self.search_complete or not self.open_list:
            self.search_complete = True
            return True
        
        current = heapq.heappop(self.open_list)
        current.in_open_list = False
        current.in_closed_list = True
        self.visited_points.append(current)
        self.step_count += 1
        
        if current == self.end_point:
            self.search_complete = True
            self.path_found = True
            self.reconstruct_path()
            return True
        
        for neighbor, cost in current.neighbors:
            if neighbor.in_closed_list:
                continue
            
            tentative_g = current.g + cost
            
            if tentative_g < neighbor.g:
                neighbor.parent = current
                neighbor.g = tentative_g
                neighbor.h = self.heuristic(neighbor, self.end_point)
                neighbor.f = neighbor.g + neighbor.h
                
                if not neighbor.in_open_list:
                    heapq.heappush(self.open_list, neighbor)
                    neighbor.in_open_list = True
        
        return False
    
    def run(self):
        """运行完整算法"""
        self.reset()
        while not self.step():
            pass
        return self.path_found
    
    def reconstruct_path(self):
        """重建路径"""
        self.path = []
        current = self.end_point
        while current is not None:
            self.path.append(current)
            current = current.parent
        self.path.reverse()


class PathPlanner(Node):
    """路径规划器主类"""
    def __init__(self):
        super().__init__('path_planner')   # 节点名称
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("A*路径规划器")
        
        try:
            self.font = pygame.font.Font(FONT_REGULAR, 20)
            self.title_font = pygame.font.Font(FONT_BOLD, 28)
            # 测试渲染
            test_surf = self.font.render("测试", True, (0,0,0))
            print("✅ 字体加载成功")
        except Exception as e:
            print(f"❌ 字体加载失败: {e}，使用默认字体（中文将无法显示）")
            self.font = pygame.font.SysFont(None, 20)
            self.title_font = pygame.font.SysFont(None, 28, bold=True)
        
        self.points = {}
        self.start_point = None
        self.end_point = None
        self.selected_point = None
        self.message = ""
        self.message_timer = 0
        self.astar = AStar(self.points)
        
        # 缩放和平移参数
        self.zoom_level = INITIAL_ZOOM
        self.pan_offset_x = 0.0
        self.pan_offset_y = 0.0
        self.is_panning = False
        self.last_mouse_pos = (0, 0)

        self.temp_point = None          # 当前临时起点（位于边上的点）

        self.running = True
        self.editor_process = None   # 保存地图编辑器子进程

        self.reached_sub = self.create_subscription(Int32, '/reached_waypoint', self.reached_callback, 10)
        self.reached_indices = []          # 已到达的航点索引列表
        self.reached_lock = threading.Lock()  # 线程安全锁
        # GPS 订阅
        self.latest_gps_fix = None
        self.gps_lock = threading.Lock()
        self.fix_subscription = self.create_subscription(
            NavSatFix,
            '/fix',
            self.gps_callback,
            10
        )
        self.get_logger().info("已订阅 /fix 话题")

        self.latest_heading = None
        self.heading_lock = threading.Lock()   # 用于线程安全
        self.heading_subscription = self.create_subscription(
            Float64,
            '/heading',
            self.heading_callback,
            10
        )

        # 精度（质量值）订阅
        self.latest_accuracy = None          # 存储最新精度值
        self.accuracy_lock = threading.Lock()
        self.accuracy_subscription = self.create_subscription(
            Int8,
            '/gps_accuracy',
            self.accuracy_callback,
            10
        )

        self.path_pub = self.create_publisher(GeoPath, 'planned_path', 10)
        # 加载地图文件  
        self.load_map_from_file()    

    def accuracy_callback(self, msg):
        """保存最新精度（质量值）"""
        with self.accuracy_lock:
            self.latest_accuracy = msg.data
        # self.get_logger().debug(f"收到精度: {msg.data}")

    def reached_callback(self, msg):
        """记录已到达的航点索引"""
        with self.reached_lock:
            idx = msg.data
            if idx not in self.reached_indices:
                self.reached_indices.append(idx)
                # self.get_logger().info(f"Recorded reached waypoint index: {idx}")    

    def heading_callback(self, msg):
        """保存最新航向值"""
        with self.heading_lock:
            self.latest_heading = msg.data

    def publish_path(self):
        if not self.astar.path:
            return
        # 新路径发布，清空旧到达标记
        with self.reached_lock:
            self.reached_indices = []
        geo_path = GeoPath()

        geo_path.header.stamp = self.get_clock().now().to_msg()
        geo_path.header.frame_id = 'map'
        for point in self.astar.path:
            # 创建 GeoPoseStamped
            pose_stamped = GeoPoseStamped()
            # 可以复用路径的 header，或单独设置
            pose_stamped.header = geo_path.header  # 或者用独立的 header
            # 创建 GeoPose
            geo_pose = GeoPose()
            geo_pose.position = GeoPoint()
            geo_pose.position.latitude = point.lat
            geo_pose.position.longitude = point.lon
            geo_pose.position.altitude = 0.0
            geo_pose.orientation.x = 0.0
            geo_pose.orientation.y = 0.0
            geo_pose.orientation.z = 0.0
            geo_pose.orientation.w = 1.0
            # 将 GeoPose 赋值给 pose_stamped.pose
            pose_stamped.pose = geo_pose
            geo_path.poses.append(pose_stamped)
        self.path_pub.publish(geo_path)
        self.get_logger().info(f"已发布路径，包含 {len(self.astar.path)} 个点")

    def gps_callback(self, msg):
        """保存最新 GPS 坐标"""
        with self.gps_lock:
            self.latest_gps_fix = msg
        self.get_logger().debug(f"收到 GPS: ({msg.longitude:.6f}, {msg.latitude:.6f})")    

    def load_map_from_file(self):
        """从文件加载地图"""
        self._remove_temp_point()   # 确保临时点被清除
        try:
            # filename = "map_data.json"
            filename = os.path.expanduser("~/lhdros2_ws/map_data.json")#读取地图的位置
            if not os.path.exists(filename):
                self.show_message(f"地图文件 {filename} 不存在，创建新地图")
                return
            
            with open(filename, 'r', encoding='utf-8') as f:
                map_data = json.load(f)
            
            self.points.clear()
            self.start_point = None
            self.end_point = None
            self.selected_point = None
            
            # 创建点
            points_dict = {}
            for point_data in map_data["points"]:
                point = Point(point_data["id"], point_data["lat"], point_data["lon"])
                points_dict[point.id] = point
            
            # 添加邻居关系
            for point_data in map_data["points"]:
                point = points_dict[point_data["id"]]
                for neighbor_data in point_data["neighbors"]:
                    neighbor = points_dict[neighbor_data["id"]]
                    point.add_neighbor(neighbor, neighbor_data["cost"])
            
            self.points = points_dict
            self.astar.points = self.points
            
            # 重置视图
            self.reset_view()
            
            self.show_message(f"已加载地图 {filename}，包含 {len(self.points)} 个点")
        except Exception as e:
            self.show_message(f"加载地图失败: {e}")
    
    def show_message(self, message):
        """显示消息"""
        self.message = message
        self.message_timer = 120
        print(message)
    
    def logic_to_screen(self, lat, lon):
        """将经纬度坐标转换为屏幕坐标"""
        if not self.points:
            return 50, 50
        
        # 找到所有点的最小最大经纬度
        lats = [p.lat for p in self.points.values()]
        lons = [p.lon for p in self.points.values()]
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)
        
        # 添加边距
        margin_lat = max(0.1, (max_lat - min_lat) * 0.1)
        margin_lon = max(0.1, (max_lon - min_lon) * 0.1)
        
        min_lat -= margin_lat
        max_lat += margin_lat
        min_lon -= margin_lon
        max_lon += margin_lon
        
        # 应用平移偏移
        min_lat += self.pan_offset_y
        max_lat += self.pan_offset_y
        min_lon += self.pan_offset_x
        max_lon += self.pan_offset_x
        
        # 计算缩放比例
        lat_range = max_lat - min_lat
        lon_range = max_lon - min_lon
        
        if lat_range == 0:
            lat_range = 1
        if lon_range == 0:
            lon_range = 1
        
        # 应用缩放
        center_lat = (min_lat + max_lat) / 2
        center_lon = (min_lon + max_lon) / 2
        
        # 计算缩放后的范围
        lat_range_scaled = lat_range / self.zoom_level
        lon_range_scaled = lon_range / self.zoom_level
        
        # 计算缩放后的边界
        min_lat_scaled = center_lat - lat_range_scaled / 2
        max_lat_scaled = center_lat + lat_range_scaled / 2
        min_lon_scaled = center_lon - lon_range_scaled / 2
        max_lon_scaled = center_lon + lon_range_scaled / 2
        
        # 转换为屏幕坐标
        screen_x = 50 + (lon - min_lon_scaled) / (max_lon_scaled - min_lon_scaled) * (WINDOW_WIDTH - 450)
        screen_y = 50 + (max_lat_scaled - lat) / (max_lat_scaled - min_lat_scaled) * (WINDOW_HEIGHT - 200)
        
        return screen_x, screen_y
    
    def screen_to_logic(self, screen_x, screen_y):
        """将屏幕坐标转换为经纬度坐标"""
        if not self.points:
            return 0, 0
        
        # 找到所有点的最小最大经纬度
        lats = [p.lat for p in self.points.values()]
        lons = [p.lon for p in self.points.values()]
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)
        
        # 添加边距
        margin_lat = max(0.1, (max_lat - min_lat) * 0.1)
        margin_lon = max(0.1, (max_lon - min_lon) * 0.1)
        
        min_lat -= margin_lat
        max_lat += margin_lat
        min_lon -= margin_lon
        max_lon += margin_lon
        
        # 应用平移偏移
        min_lat += self.pan_offset_y
        max_lat += self.pan_offset_y
        min_lon += self.pan_offset_x
        max_lon += self.pan_offset_x
        
        # 计算缩放比例
        lat_range = max_lat - min_lat
        lon_range = max_lon - min_lon
        
        if lat_range == 0:
            lat_range = 1
        if lon_range == 0:
            lon_range = 1
        
        # 应用缩放
        center_lat = (min_lat + max_lat) / 2
        center_lon = (min_lon + max_lon) / 2
        
        # 计算缩放后的范围
        lat_range_scaled = lat_range / self.zoom_level
        lon_range_scaled = lon_range / self.zoom_level
        
        # 计算缩放后的边界
        min_lat_scaled = center_lat - lat_range_scaled / 2
        max_lat_scaled = center_lat + lat_range_scaled / 2
        min_lon_scaled = center_lon - lon_range_scaled / 2
        max_lon_scaled = center_lon + lon_range_scaled / 2
        
        # 转换为经纬度
        lon = min_lon_scaled + (screen_x - 50) / (WINDOW_WIDTH - 450) * (max_lon_scaled - min_lon_scaled)
        lat = max_lat_scaled - (screen_y - 50) / (WINDOW_HEIGHT - 200) * (max_lat_scaled - min_lat_scaled)
        
        return lat, lon
    
    def get_point_at_screen(self, screen_x, screen_y):
        """获取屏幕位置的点（使用屏幕像素距离）"""
        if not self.points:
            return None
        
        min_distance = float('inf')
        closest_point = None
        
        for point in self.points.values():
            point_x, point_y = self.logic_to_screen(point.lat, point.lon)
            distance = math.sqrt((point_x - screen_x)**2 + (point_y - screen_y)**2)
            
            # 使用动态选择阈值，根据缩放级别调整
            threshold = 30 / max(1.0, self.zoom_level / 50.0)  # 缩放越大，阈值越小
            threshold = max(15, min(40, threshold))  # 限制在15-40像素之间
            
            if distance < threshold and distance < min_distance:
                min_distance = distance
                closest_point = point
        
        return closest_point
    
    def reset_view(self):
        """重置视图（缩放和平移）"""
        self.zoom_level = INITIAL_ZOOM
        self.pan_offset_x = 0.0
        self.pan_offset_y = 0.0
        self.show_message("视图已重置")
        
    def _remove_temp_point(self):
        """移除当前的临时点（如果有），并清理邻居关系"""
        if self.temp_point is not None:
            # 从所有邻居的 neighbor 列表中删除对该临时点的引用
            for neighbor, _ in self.temp_point.neighbors:
                neighbor.neighbors = [(n, c) for n, c in neighbor.neighbors if n != self.temp_point]
            # 从 points 字典中删除
            if self.temp_point.id in self.points:
                del self.points[self.temp_point.id]
            self.temp_point = None
            # 如果起点是临时点，清除起点引用
            if self.start_point and self.start_point.id == -1:
                self.start_point = None
                self.astar.start_point = None
            # 重置算法状态
            self.astar.reset()

    def find_nearest_edge(self, lat, lon):
        """
        在现有地图中查找离给定经纬度最近的边（线段）
        返回: (边端点元组, 投影参数t, 投影点坐标(lat, lon), 距离)
        """
        min_dist = float('inf')
        best_edge = None
        best_t = 0.0
        best_proj = (0.0, 0.0)

        for point in self.points.values():
            for neighbor, _ in point.neighbors:
                # 每条边只计算一次（按 id 大小约定）
                if point.id > neighbor.id:
                    continue

                # 将经纬度近似为平面坐标（小范围可行）
                x0, y0 = lon, lat
                x1, y1 = point.lon, point.lat
                x2, y2 = neighbor.lon, neighbor.lat

                # 向量法计算点到线段的最短距离
                A = (x0 - x1, y0 - y1)
                B = (x2 - x1, y2 - y1)
                B_len2 = B[0]*B[0] + B[1]*B[1]
                if B_len2 == 0:
                    continue
                t = (A[0]*B[0] + A[1]*B[1]) / B_len2
                t = max(0.0, min(1.0, t))
                proj_x = x1 + t * B[0]
                proj_y = y1 + t * B[1]

                dist = math.hypot(x0 - proj_x, y0 - proj_y)
                if dist < min_dist:
                    min_dist = dist
                    best_edge = (point, neighbor)
                    best_t = t
                    best_proj = (proj_y, proj_x)   # (lat, lon)

        return best_edge, best_t, best_proj, min_dist

    def set_start_point_from_input(self, input_str=None, lat=None, lon=None):
        """从输入字符串或直接经纬度创建临时起点"""
        # 1. 获取经纬度
        if input_str is not None:
            try:
                # 解析输入格式: "经度 纬度" 或 "经度,纬度"
                input_str = input_str.replace(",", " ").strip()
                parts = input_str.split()
                if len(parts) != 2:
                    self.show_message("输入格式错误，请使用：经度 纬度")
                    return
                lon = float(parts[0])
                lat = float(parts[1])
            except Exception as e:
                self.show_message(f"输入错误: {e}")
                return
        elif lat is not None and lon is not None:
            # 直接使用传入的经纬度
            pass
        else:
            self.show_message("必须提供输入字符串或经纬度")
            return

        # 2. 验证经纬度范围
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            self.show_message(f"经纬度超出范围: lat={lat}, lon={lon}")
            return

        # 3. 查找最近的边
        edge, t, proj, dist = self.find_nearest_edge(lat, lon)
        if edge is None:
            self.show_message("未找到附近的边")
            return

        # 4. 给出距离警告
        if dist > 0.1:   # 约 11 km
            self.show_message(f"警告：输入点距离最近边较远 ({dist*111:.2f}km)，将使用投影点")

        point1, point2 = edge
        proj_lat, proj_lon = proj

        # 5. 移除旧的临时点
        if self.temp_point is not None:
            self._remove_temp_point()

        # 6. 创建临时点（固定 id = -1）
        temp_point = Point(-1, proj_lat, proj_lon)

        # 7. 计算到两个端点的实际距离
        cost1 = haversine_distance(proj_lat, proj_lon, point1.lat, point1.lon)
        cost2 = haversine_distance(proj_lat, proj_lon, point2.lat, point2.lon)

        # 8. 添加双向邻居关系
        temp_point.add_neighbor(point1, cost1)
        temp_point.add_neighbor(point2, cost2)
        point1.add_neighbor(temp_point, cost1)
        point2.add_neighbor(temp_point, cost2)

        # 9. 存储临时点
        self.points[-1] = temp_point
        self.temp_point = temp_point

        # 10. 设置为起点
        self.start_point = temp_point
        self.astar.start_point = self.start_point
        self.astar.reset()

        self.show_message(f"已设置临时起点在 ({proj_lat:.6f}, {proj_lon:.6f})，位于边 {point1.id}-{point2.id}")    
    
    def draw(self):
        """绘制界面"""
        self.screen.fill(BACKGROUND)
        
        # 绘制标题
        title = self.title_font.render("A*路径规划器", True, BLACK)
        self.screen.blit(title, (WINDOW_WIDTH // 2 - title.get_width() // 2, 10))
        
        # 绘制地图区域边框
        pygame.draw.rect(self.screen, BLACK, (45, 45, WINDOW_WIDTH - 450, WINDOW_HEIGHT - 200), 2)
        
        if not self.points:
            # 绘制空地图提示
            empty_text = self.title_font.render("没有加载地图，请确保map_data.json存在", True, RED)
            self.screen.blit(empty_text, (WINDOW_WIDTH // 2 - empty_text.get_width() // 2, WINDOW_HEIGHT // 2))
            self.draw_control_panel()
            return
        
        # 绘制连接线
        for point in self.points.values():
            x1, y1 = self.logic_to_screen(point.lat, point.lon)
            for neighbor, cost in point.neighbors:
                if point.id < neighbor.id:  # 只绘制一次
                    x2, y2 = self.logic_to_screen(neighbor.lat, neighbor.lon)
                    
                    # 只绘制在屏幕内的连接线
                    if (0 <= x1 <= WINDOW_WIDTH and 0 <= y1 <= WINDOW_HEIGHT and
                        0 <= x2 <= WINDOW_WIDTH and 0 <= y2 <= WINDOW_HEIGHT):
                        
                        pygame.draw.line(self.screen, GRAY, (x1, y1), (x2, y2), 2)
                        
                        # 根据缩放级别决定是否显示距离
                        if self.zoom_level > 30:
                            mid_x = (x1 + x2) / 2
                            mid_y = (y1 + y2) / 2
                            cost_text = self.font.render(f"{cost*1000:.1f}m", True, DARK_GRAY)
                            self.screen.blit(cost_text, (mid_x - 15, mid_y - 10))
        
        # 绘制路径
        if self.astar.path:
            for i in range(len(self.astar.path) - 1):
                x1, y1 = self.logic_to_screen(self.astar.path[i].lat, self.astar.path[i].lon)
                x2, y2 = self.logic_to_screen(self.astar.path[i+1].lat, self.astar.path[i+1].lon)
                pygame.draw.line(self.screen, YELLOW, (x1, y1), (x2, y2), 4)
        
        # 绘制点
        for point in self.points.values():
            x, y = self.logic_to_screen(point.lat, point.lon)  # 获取屏幕坐标
            if not (0 <= x <= WINDOW_WIDTH and 0 <= y <= WINDOW_HEIGHT):
                continue  # 屏幕外不绘制

            # 获取该点在路径中的索引
            idx_in_path = None
            if self.astar.path:
                try:
                    idx_in_path = self.astar.path.index(point)
                except ValueError:
                    pass

            # 检查是否为已到达的航点
            is_reached = False
            if idx_in_path is not None:
                with self.reached_lock:
                    if idx_in_path in self.reached_indices:
                        is_reached = True

            # 确定颜色和半径
            if is_reached:
                color = GREEN
                radius = 16
            elif point == self.start_point:
                color = GREEN
                radius = 18
            elif point == self.end_point:
                color = RED
                radius = 18
            elif point.in_closed_list:
                color = PURPLE
                radius = 15
            elif point.in_open_list:
                color = CYAN
                radius = 15
            elif point == self.selected_point:
                color = ORANGE
                radius = 16
            else:
                color = BLUE
                radius = 14
                
            # 根据缩放级别调整点的大小
            zoom_factor = self.zoom_level / INITIAL_ZOOM
            radius = radius / max(1.0, zoom_factor)
            radius = max(10, min(20, radius))
            
            pygame.draw.circle(self.screen, color, (int(x), int(y)), int(radius))
            pygame.draw.circle(self.screen, BLACK, (int(x), int(y)), int(radius), 2)
            
            # 根据缩放级别决定是否显示ID和坐标
            if self.zoom_level > 20:
                # 绘制点ID
                id_text = self.font.render(str(point.id), True, WHITE)
                self.screen.blit(id_text, (int(x) - id_text.get_width() // 2, int(y) - id_text.get_height() // 2))
                
                # 绘制坐标
                if self.zoom_level > 50:
                    coord_text = self.font.render(f"({point.lon:.6f},{point.lat:.6f})", True, BLACK)
                    self.screen.blit(coord_text, (int(x) - coord_text.get_width() // 2, int(y) + 20))

        # ==================== 新增：绘制当前位置 ====================
        if self.latest_gps_fix is not None:
            with self.gps_lock:
                lat = self.latest_gps_fix.latitude
                lon = self.latest_gps_fix.longitude
            try:
                x, y = self.logic_to_screen(lat, lon)
                # 只绘制在屏幕附近（避免闪烁）
                if -50 <= x <= WINDOW_WIDTH + 50 and -50 <= y <= WINDOW_HEIGHT + 50:
                    # 固定箭头尺寸（不随缩放变化）
                    arrow_len = 25.0      # 箭头长度（像素）
                    arrow_width = 12.0    # 箭头底部宽度（像素）

                    # 获取当前航向
                    heading_deg = None
                    with self.heading_lock:
                        if self.latest_heading is not None:
                            heading_deg = self.latest_heading

                    if heading_deg is not None:
                        # 计算方向向量（屏幕坐标系）
                        heading_rad = math.radians(heading_deg)
                        ux = math.sin(heading_rad)      # 东向分量
                        uy = -math.cos(heading_rad)     # 北向分量（屏幕向上为负）
                        # 垂直方向向量
                        vx = -uy
                        vy = ux

                        # 箭头三个顶点：尖端、左翼、右翼
                        tip_x = x + ux * arrow_len
                        tip_y = y + uy * arrow_len
                        left_x = x + vx * (arrow_width / 2)
                        left_y = y + vy * (arrow_width / 2)
                        right_x = x - vx * (arrow_width / 2)
                        right_y = y - vy * (arrow_width / 2)

                        points = [(tip_x, tip_y), (left_x, left_y), (right_x, right_y)]
                        int_points = [(int(p[0]), int(p[1])) for p in points]

                        # 绘制实心红色箭头 
                        pygame.draw.polygon(self.screen, RED, int_points)

                        # 缩放足够大时显示“当前”标签
                        if self.zoom_level > 30:
                            label = self.font.render("当前", True, BLACK)
                            label_x = int(x - label.get_width() // 2)
                            label_y = int(y - arrow_len - 5)
                            self.screen.blit(label, (label_x, label_y))
                    else:
                        # 没有航向信息时，回退到红点（大小随缩放）
                        zoom_factor = self.zoom_level / INITIAL_ZOOM
                        radius = 20 / max(1.0, zoom_factor)
                        radius = max(10, min(20, radius))
                        pygame.draw.circle(self.screen, RED, (int(x), int(y)), int(radius))
                        pygame.draw.circle(self.screen, WHITE, (int(x), int(y)), int(radius), 3)
                        if self.zoom_level > 30:
                            label = self.font.render("当前", True, BLACK)
                            self.screen.blit(label, (int(x) - label.get_width()//2, int(y) - radius - 20))
            except Exception as e:
                # 转换失败时静默忽略（如地图无点时）
                pass
        # ==================== 新增结束 ====================
        
        # 绘制控制面板
        self.draw_control_panel()
        
        # 绘制消息
        if self.message_timer > 0:
            message_rect = pygame.Rect(50, WINDOW_HEIGHT - 140, WINDOW_WIDTH - 450, 30)
            pygame.draw.rect(self.screen, WHITE, message_rect)
            pygame.draw.rect(self.screen, BLACK, message_rect, 1)
            message_text = self.font.render(self.message, True, RED)
            self.screen.blit(message_text, (55, WINDOW_HEIGHT - 135))
    
    def draw_control_panel(self):
        # 按钮尺寸
        BTN_WIDTH = 140
        BTN_HEIGHT = 40
        EDITOR_BTN_WIDTH = 150
        EDITOR_BTN_HEIGHT = 40
        """绘制控制面板"""
        panel_rect = pygame.Rect(WINDOW_WIDTH - 390, 50, 340, WINDOW_HEIGHT - 180)
        pygame.draw.rect(self.screen, WHITE, panel_rect)
        pygame.draw.rect(self.screen, BLACK, panel_rect, 2)
        
        # 控制面板标题
        panel_title = self.title_font.render("控制面板", True, BLACK)
        self.screen.blit(panel_title, (WINDOW_WIDTH - 390 + (340 - panel_title.get_width()) // 2, 60))
        
        # 操作说明
        instructions = [
            "1. 点操作",
            "   左键: 选中点",
            "2. A*算法",
            "   空格: 单步执行",
            "   R键: 完整执行",
            "   X键: 重置算法",
            "3. 地图控制",
            "   Z键: 重置视图",
            f"   总点数: {len(self.points)}",
            f"   缩放: {self.zoom_level:.1f}x",
        ]
        
        for i, text in enumerate(instructions):
            y_pos = 90 + i * 25
            if y_pos < WINDOW_HEIGHT - 120:
                label = self.font.render(text, True, BLACK)
                self.screen.blit(label, (WINDOW_WIDTH - 380, y_pos))
                
        # 在控制面板底部添加两个按钮
        button_width = BTN_WIDTH
        button_height = BTN_HEIGHT
        button_y = WINDOW_HEIGHT - 350  # 状态文本上方，避免重叠
        start_button_rect = pygame.Rect(WINDOW_WIDTH - 380, button_y, button_width, button_height)
        end_button_rect = pygame.Rect(WINDOW_WIDTH - 380 + button_width + 10, button_y, button_width, button_height)
        
        # 绘制起点按钮
        btn_color_start = (100, 200, 100) if self.selected_point else GRAY  # 有点选中时亮绿色，否则灰色
        pygame.draw.rect(self.screen, btn_color_start, start_button_rect)
        pygame.draw.rect(self.screen, BLACK, start_button_rect, 2)
        start_text = self.font.render("设为起点", True, BLACK)
        self.screen.blit(start_text, (start_button_rect.x + (button_width - start_text.get_width())//2, start_button_rect.y + 2))
        self.start_button_rect = start_button_rect
        
        # 绘制终点按钮
        btn_color_end = (200, 100, 100) if self.selected_point else GRAY  # 有点选中时红色，否则灰色
        pygame.draw.rect(self.screen, btn_color_end, end_button_rect)
        pygame.draw.rect(self.screen, BLACK, end_button_rect, 2)
        end_text = self.font.render("设为终点", True, BLACK)
        self.screen.blit(end_text, (end_button_rect.x + (button_width - end_text.get_width())//2, end_button_rect.y + 2))       
        self.end_button_rect = end_button_rect 
        
        # 在合适的位置添加“打开地图编辑器”按钮
        editor_btn_rect = pygame.Rect(WINDOW_WIDTH - 380, WINDOW_HEIGHT - 450, EDITOR_BTN_WIDTH, EDITOR_BTN_HEIGHT)
        pygame.draw.rect(self.screen, (100, 100, 200), editor_btn_rect)  # 紫色按钮
        pygame.draw.rect(self.screen, BLACK, editor_btn_rect, 2)
        editor_text = self.font.render("打开地图编辑器", True, BLACK)
        self.screen.blit(editor_text, (editor_btn_rect.x + 5, editor_btn_rect.y + 2))
        self.editor_btn_rect = editor_btn_rect   # 保存矩形区域供事件检测

        # 算法状态
        if self.start_point and self.end_point:
            if self.astar.search_complete:
                if self.astar.path_found:
                    path_length = 0
                    for i in range(len(self.astar.path) - 1):
                        point1 = self.astar.path[i]
                        point2 = self.astar.path[i + 1]
                        for neighbor, cost in point1.neighbors:
                            if neighbor == point2:
                                path_length += cost
                                break
                    status_text = f"路径长度: {path_length*1000:.1f}米"
                else:
                    status_text = "未找到路径!"
            else:
                status_text = f"搜索中... 步数: {self.astar.step_count}"
            
        # 若起点或终点未设置，可以不显示状态，或显示提示
        else:
            status_text = "请设置起点和终点"
            status_label = self.font.render(status_text, True, RED)
            self.screen.blit(status_label, (WINDOW_WIDTH - 380, WINDOW_HEIGHT - 300))
        

        # 绘制 GPS 状态（放在控制面板底部）
        gps_y = WINDOW_HEIGHT - 260   # 可根据布局调整位置
        if self.latest_gps_fix is not None:
            with self.gps_lock:
                lat = self.latest_gps_fix.latitude
                lon = self.latest_gps_fix.longitude
            gps_text = self.font.render(f"最新 GPS: ({lon:.6f}, {lat:.6f})", True, BLACK)
        else:
            gps_text = self.font.render("最新 GPS: 无数据", True, GRAY)
        self.screen.blit(gps_text, (WINDOW_WIDTH - 380, gps_y))

        # 新增：绘制航向状态
        heading_y = gps_y + 25   # 根据字体高度调整偏移量
        if self.latest_heading is not None:
            with self.heading_lock:
                heading_val = self.latest_heading
            heading_text = self.font.render(f"当前航向: {heading_val:.2f}°", True, BLACK)
        else:
            heading_text = self.font.render("当前航向: 无数据", True, GRAY)
        self.screen.blit(heading_text, (WINDOW_WIDTH - 380, heading_y))

        # 新增：绘制精度状态
        accuracy_y = heading_y + 25   # 在航向下方偏移25像素
        if self.latest_accuracy is not None:
            with self.accuracy_lock:
                accuracy_val = self.latest_accuracy
            # 可选的：将质量值转换为文字说明
            if accuracy_val == 0:
                accuracy_str = "无效"
            elif accuracy_val == 1:
                accuracy_str = "单点定位"
            elif accuracy_val == 2:
                accuracy_str = "差分定位"
            elif accuracy_val == 3:
                accuracy_str = "精确(PPS)"
            elif accuracy_val == 4:
                accuracy_str = "RTK固定解"
            elif accuracy_val == 5:
                accuracy_str = "RTK浮点解"
            else:
                accuracy_str = f"其他({accuracy_val})"
            accuracy_text = self.font.render(f"GPS精度: {accuracy_str}", True, BLACK)
        else:
            accuracy_text = self.font.render("GPS精度: 无数据", True, GRAY)
        self.screen.blit(accuracy_text, (WINDOW_WIDTH - 380, accuracy_y))


    def handle_events(self):
        """处理事件"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return 
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                x, y = event.pos
                
                # 检查是否点击了控制面板区域（右侧面板）
                if x >= WINDOW_WIDTH - 390 and x <= WINDOW_WIDTH - 50 and y >= 50 and y <= WINDOW_HEIGHT - 100:
                    if event.button == 1:
                        if self.editor_btn_rect and self.editor_btn_rect.collidepoint(event.pos):
                            self.launch_map_editor()
                            return True
                        elif self.start_button_rect and self.start_button_rect.collidepoint(event.pos):
                            if self.selected_point:
                                if self.temp_point is not None and self.selected_point.id != -1:
                                    self._remove_temp_point()
                                self.start_point = self.selected_point
                                self.astar.start_point = self.start_point
                                self.astar.reset()
                                with self.reached_lock:
                                    self.reached_indices = []
                                self.show_message(f"设置点 {self.selected_point.id} 为起点")
                            else:
                                self.show_message("请先选择一个点")
                            return True
                        elif self.end_button_rect and self.end_button_rect.collidepoint(event.pos):
                            if self.selected_point:
                                self.end_point = self.selected_point
                                self.astar.end_point = self.end_point
                                self.astar.reset()
                                with self.reached_lock:
                                    self.reached_indices = []
                                self.show_message(f"设置点 {self.selected_point.id} 为终点")
                            else:
                                self.show_message("请先选择一个点")
                            return True
                    return True
                
                # 如果不在控制面板区域，则执行原来的点选逻辑（仅可视化区域）
                elif 50 <= x <= WINDOW_WIDTH - 400 and 50 <= y <= WINDOW_HEIGHT - 150:
                    # 鼠标中键按下，开始平移
                    if event.button == 2:
                        self.is_panning = True
                        self.last_mouse_pos = (x, y)
                    # 左键点击，选择点
                    elif event.button == 1:
                        self.selected_point = self.get_point_at_screen(x, y)
                        if self.selected_point:
                            self.show_message(f"选中点 {self.selected_point.id}")
                        return True
                
            elif event.type == pygame.MOUSEWHEEL:
                if not self.points:
                    return True
                
                mouse_x, mouse_y = pygame.mouse.get_pos()
                
                # 获取鼠标位置对应的逻辑坐标
                screen_lat, screen_lon = self.screen_to_logic(mouse_x, mouse_y)
                
                # 计算缩放因子
                zoom_factor = 1.1
                if event.y > 0:
                    # 滚轮向上，放大
                    self.zoom_level *= zoom_factor
                else:
                    # 滚轮向下，缩小
                    self.zoom_level /= zoom_factor
                
                # 限制缩放范围
                self.zoom_level = max(0.1, min(1000.0, self.zoom_level))
                
                # 获取缩放后鼠标位置的逻辑坐标
                new_screen_lat, new_screen_lon = self.screen_to_logic(mouse_x, mouse_y)
                
                # 调整平移偏移量，使鼠标位置对应的点保持不动
                self.pan_offset_x += (screen_lon - new_screen_lon) * 0.5
                self.pan_offset_y += (screen_lat - new_screen_lat) * 0.5
                
                self.message = f"缩放级别: {self.zoom_level:.2f}"
                self.message_timer = 120
                return True
            
            elif event.type == pygame.MOUSEMOTION:
                if self.is_panning:
                    x, y = event.pos
                    dx = x - self.last_mouse_pos[0]
                    dy = y - self.last_mouse_pos[1]
                    
                    # 计算平移偏移量
                    if self.points:
                        lats = [p.lat for p in self.points.values()]
                        lons = [p.lon for p in self.points.values()]
                        lat_range = max(lats) - min(lats)
                        lon_range = max(lons) - min(lons)
                        
                        if lat_range > 0 and lon_range > 0:
                            speed_factor = 5.0 
                            # 将屏幕像素移动转换为经纬度偏移
                            self.pan_offset_x -= dx / (WINDOW_WIDTH - 450) * lon_range * 0.5 * speed_factor
                            self.pan_offset_y += dy / (WINDOW_HEIGHT - 200) * lat_range * 0.5 * speed_factor
                    
                    self.last_mouse_pos = (x, y)
                    return True
            
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 2:  # 中键释放
                    self.is_panning = False
                    return True
            
            elif event.type == pygame.KEYDOWN:             
                
                # 空格: 单步执行
                if event.key == pygame.K_SPACE:
                        # 必须已设置终点
                    if self.end_point is None:
                        self.show_message("请先设置终点")
                        return True

                    # 如果没有起点，尝试使用 GPS 创建临时起点
                    if self.start_point is None:
                        with self.gps_lock:
                            if self.latest_gps_fix is None:
                                self.show_message("没有可用的 GPS 数据，无法自动创建起点")
                                return True
                            lat = self.latest_gps_fix.latitude
                            lon = self.latest_gps_fix.longitude
                        # 使用 GPS 坐标创建临时起点
                        self.set_start_point_from_input(lat=lat, lon=lon)
                        # 创建成功后 start_point 已被赋值

                    # 现在应有起点和终点
                    self.astar.start_point = self.start_point
                    self.astar.end_point = self.end_point

                    if not self.astar.search_complete:
                        self.astar.step()
                        self.show_message(f"第 {self.astar.step_count} 步")
                        # 如果单步后搜索完成，发布路径
                        if self.astar.search_complete:
                            self.publish_path()
                    else:
                        self.show_message("算法已完成，按X重置")

                # R键: 完整执行
                elif event.key == pygame.K_r:
                     # 必须已设置终点
                    if self.end_point is None:
                        self.show_message("请先设置终点")
                        return True

                    # 如果没有起点，尝试使用 GPS 创建临时起点
                    if self.start_point is None:
                        with self.gps_lock:
                            if self.latest_gps_fix is None:
                                self.show_message("没有可用的 GPS 数据，无法自动创建起点")
                                return True
                            lat = self.latest_gps_fix.latitude
                            lon = self.latest_gps_fix.longitude
                        self.set_start_point_from_input(lat=lat, lon=lon)

                    # 现在应有起点和终点
                    self.astar.start_point = self.start_point
                    self.astar.end_point = self.end_point

                    self.show_message("开始A*搜索...")
                    success = self.astar.run()
                    if success:
                        path_length = 0
                        for i in range(len(self.astar.path) - 1):
                            point1 = self.astar.path[i]
                            point2 = self.astar.path[i + 1]
                            for neighbor, cost in point1.neighbors:
                                if neighbor == point2:
                                    path_length += cost
                                    break
                        self.show_message(f"找到路径! 长度: {path_length*1000:.1f}米")
                        self.publish_path()
                    else:
                        self.show_message("未找到路径")

                # X键: 重置算法
                elif event.key == pygame.K_x:
                    self._remove_temp_point()  # 新增：移除临时点
                    self.astar.reset()
                    with self.reached_lock:
                        self.reached_indices = []   # 重置标记
                    self.show_message("算法已重置")
                
                # Z键: 重置视图
                elif event.key == pygame.K_z:
                    self.reset_view()
                
                # 重新加载地图
                elif event.key == pygame.K_m:
                    self.load_map_from_file()
        
        return True
    
    def launch_map_editor(self):
        """启动地图编辑器节点"""
        if self.editor_process is not None and self.editor_process.poll() is None:
            self.show_message("地图编辑器已在运行")
            return

        try:
            # 根据你的包名和节点名调整命令
            cmd = ["ros2", "run", "map_global_planner", "map_editor"]
            self.editor_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid   # 使得子进程独立于父进程的进程组，便于后续终止
            )
            self.show_message("地图编辑器已启动")
        except Exception as e:
            self.show_message(f"启动地图编辑器失败: {e}")

    def shutdown(self):
        """在节点退出时终止地图编辑器进程"""
        if self.editor_process is not None:
            # 终止整个进程组
            try:
                os.killpg(os.getpgid(self.editor_process.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            self.editor_process = None        
    
def main(args=None):
    rclpy.init(args=args)
    planner = PathPlanner()        # 创建节点
    clock = pygame.time.Clock()
    try:
        while planner.running:
            rclpy.spin_once(planner, timeout_sec=0.01)
            planner.handle_events()      # 处理 Pygame 事件
            if planner.message_timer > 0:
                planner.message_timer -= 1
            planner.draw()
            pygame.display.flip()
            clock.tick(60)
    finally:
        planner.shutdown()   # 退出前清理子进程
        pygame.quit()
        planner.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()