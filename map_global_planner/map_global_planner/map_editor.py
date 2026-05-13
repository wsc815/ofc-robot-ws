# -*- coding: utf-8 -*-
"""
地图编辑器模块
用于创建和保存地图（经纬度点和连接关系）
"""

import pygame
import sys
import math
import json
import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix
import threading  # 需要导入 threading 模块
from std_msgs.msg import Int8, Float64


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
MAGENTA = (255, 0, 255)
GRAY = (200, 200, 200)
DARK_GRAY = (100, 100, 100)
BACKGROUND = (240, 240, 245)

# 窗口设置
WINDOW_WIDTH = 1300  # 增加窗口宽度
WINDOW_HEIGHT = 800

# 地球半径（单位：公里）
EARTH_RADIUS_KM = 6371.0

INITIAL_ZOOM = 100.0
# 注意：字体变量将在main函数中初始化，不要在模块级别初始化字体

FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    使用Haversine公式计算两点间的球面距离
    参数：lat1, lon1 - 点1的纬度和经度（单位：度）
          lat2, lon2 - 点2的纬度和经度（单位：度）
    返回：两点间的距离（单位：公里）
    """
    # 将角度转换为弧度
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    
    # 纬度差和经度差
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    # Haversine公式
    a = math.sin(dlat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    
    # 计算距离（单位：公里）
    distance = EARTH_RADIUS_KM * c
    return distance


class Point:
    """表示一个经纬度坐标点"""
    def __init__(self, id, lat, lon):
        self.id = id  # 点ID
        self.lat = lat    # 纬度
        self.lon = lon    # 经度
        self.neighbors = []  # 邻居节点列表 [(neighbor, cost), ...]
        self.is_temporary = False  # 是否为临时点
    
    def add_neighbor(self, neighbor, cost=1.0):
        """添加邻居节点"""
        if neighbor not in [n for n, _ in self.neighbors]:
            self.neighbors.append((neighbor, cost))
    
    def remove_neighbor(self, neighbor_id):
        """移除指定ID的邻居节点"""
        self.neighbors = [(n, c) for n, c in self.neighbors if n.id != neighbor_id]
    
    def to_dict(self):
        """将点转换为字典，用于保存"""
        neighbors_data = []
        for neighbor, cost in self.neighbors:
            neighbors_data.append({
                'id': neighbor.id,
                'cost': cost
            })
        
        return {
            'id': self.id,
            'lat': self.lat,
            'lon': self.lon,
            'neighbors': neighbors_data
        }
    
    @staticmethod
    def from_dict(data, all_points):
        """从字典创建点"""
        point = Point(data['id'], data['lat'], data['lon'])
        # 邻居关系将在所有点都创建后建立
        return point


class GraphEditor(Node):
    """图编辑器，用于添加点、连接点、保存和加载地图"""
    def __init__(self):
        super().__init__('map_editor')  # 节点名称

        # 添加 NavSatFix 订阅器
        self.fix_subscription = self.create_subscription(
            NavSatFix,
            '/fix',           # 话题名称，可根据需要修改
            self.coordinate_callback,
            10                # 队列大小
        )
        self.get_logger().info("已订阅 /fix 话题")

        # 精度（质量值）订阅
        self.latest_accuracy = None
        self.accuracy_lock = threading.Lock()
        self.accuracy_subscription = self.create_subscription(
            Int8,
            '/gps_accuracy',
            self.accuracy_callback,
            10
        )

        # 航向订阅
        self.latest_heading = None
        self.heading_lock = threading.Lock()
        self.heading_subscription = self.create_subscription(
            Float64,
            '/heading',
            self.heading_callback,
            10
        )

        self.get_logger().info("已订阅 /gps_accuracy 和 /heading 话题")

        # 最新 GPS 坐标存储（线程安全）
        self.latest_gps_fix = None
        self.gps_lock = threading.Lock()

        self.points = {}  # 存储所有点 {id: Point}
        self.next_id = 1  # 下一个点的ID
        self.selected_point = None  # 当前选中的点
        self.selected_connection = None  # 当前选中的连接线 (point1_id, point2_id)
        self.mode = "add_point"  # 当前模式: "add_point", "connect", "delete"
        self.input_mode = False  # 是否处于坐标输入模式
        self.input_text = ""  # 输入的坐标文本
        self.input_type = "point"  # 输入类型: "point" 或 "connection"
        self.message = ""  # 状态消息
        self.message_timer = 0  # 消息显示计时器
        self.zoom_level = INITIAL_ZOOM  # 缩放级别
        self.pan_offset_x = 0.0  # 平移偏移量X
        self.pan_offset_y = 0.0  # 平移偏移量Y
        self.is_panning = False  # 是否正在平移
        self.last_mouse_pos = (0, 0)  # 上次鼠标位置
        self.button_add_rect = None  #按钮
        self.button_connect_rect = None
        self.button_save_rect = None      # 保存地图按钮
        self.button_load_rect = None      # 加载地图按钮
        self.map_file = os.path.expanduser("~/lhdros2_ws/map_data.json") #地图的位置


    
    def coordinate_callback(self, msg):
        """
        订阅回调：收到 NavSatFix 消息后，仅保存最新坐标，不自动添加点。
        """
        with self.gps_lock:
            self.latest_gps_fix = msg
        # 可选：在控制台输出调试信息
        self.get_logger().debug(f"收到 GPS: ({msg.longitude:.6f}, {msg.latitude:.6f})")

    def accuracy_callback(self, msg):
        """保存最新精度（质量值）"""
        with self.accuracy_lock:
            self.latest_accuracy = msg.data
        # self.get_logger().debug(f"收到精度: {msg.data}")

    def heading_callback(self, msg):
        """保存最新航向值"""
        with self.heading_lock:
            self.latest_heading = msg.data

    def add_point_from_gps(self):
        """将最新 GPS 坐标添加为地图点"""
        with self.gps_lock:
            if self.latest_gps_fix is None:
                self.show_message("没有可用的 GPS 数据")
                return False
            lat = self.latest_gps_fix.latitude
            lon = self.latest_gps_fix.longitude
            # 验证数据有效性
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                self.show_message(f"GPS 数据无效: lat={lat}, lon={lon}")
                return False
            # 添加点（永久点）
            self.add_point(lat, lon, is_temporary=False)
            # 可以选择不清除 latest_gps_fix，以便再次按下空格时重复添加相同点
            # 如果需要防止重复添加过近的点，可在此处添加去重逻辑
            return True

    def add_point(self, lat, lon, is_temporary=False):
        """添加一个新点"""
        point_id = self.next_id
        point = Point(point_id, lat, lon)
        point.is_temporary = is_temporary
        self.points[point_id] = point
        self.next_id += 1
        
        # 显示添加点的消息
        self.show_message(f"添加点 {point_id}: (经度: {lon:.6f}, 纬度: {lat:.6f})")
        return point
    
    def add_point_from_input(self, input_str):
        """从输入字符串添加点"""
        try:
            # 解析输入格式: "经度,纬度" 或 "lon,lat" 或 "经度 纬度"
            input_str = input_str.replace(" ", ",").replace(",,", ",")
            if "," in input_str:
                parts = input_str.split(",")
                lon = float(parts[0].strip())  # 第一个值是经度
                lat = float(parts[1].strip())  # 第二个值是纬度
            else:
                parts = input_str.split()
                lon = float(parts[0].strip())
                lat = float(parts[1].strip())
            
            # 验证经纬度范围
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                self.show_message("错误: 纬度应在-90到90之间，经度应在-180到180之间")
                return False
            
            # 添加点
            self.add_point(lat, lon)
            return True
        except Exception as e:
            self.show_message(f"输入格式错误: {e}")
            return False
    
    def add_connection_from_input(self, input_str):
        """从输入字符串添加连接"""
        try:
            # 解析输入格式: "id1-id2" 或 "id1,id2" 或 "id1 id2"
            input_str = input_str.replace(" ", "-").replace(",", "-").replace("--", "-")
            if "-" in input_str:
                parts = input_str.split("-")
                id1 = int(parts[0].strip())
                id2 = int(parts[1].strip())
            else:
                parts = input_str.split()
                id1 = int(parts[0].strip())
                id2 = int(parts[1].strip())
            
            # 检查点是否存在
            if id1 not in self.points or id2 not in self.points:
                self.show_message(f"错误: 点 {id1} 或 {id2} 不存在")
                return False
            
            # 计算两点间的球面距离作为代价
            point1 = self.points[id1]
            point2 = self.points[id2]
            cost = haversine_distance(point1.lat, point1.lon, point2.lat, point2.lon)
            
            # 添加双向连接
            point1.add_neighbor(point2, cost)
            point2.add_neighbor(point1, cost)
            cost_meters = cost * 1000  # 将公里转换为米
            self.show_message(f"添加连接: {id1} <-> {id2}, 距离: {cost_meters:.3f} 米")
            return True
        except Exception as e:
            self.show_message(f"输入格式错误: {e}")
            return False
    
    def get_connection_at(self, screen_x, screen_y):
        """查找指定屏幕位置的连接线"""

        
        # 检查所有连接线
        for point in self.points.values():
            for neighbor, _ in point.neighbors:
                # 确保每条连接线只检查一次
                if point.id < neighbor.id:
                    # 获取两个点的屏幕坐标
                    x1, y1 = self.logic_to_screen(point.lat, point.lon)
                    x2, y2 = self.logic_to_screen(neighbor.lat, neighbor.lon)
                    
                    # 计算点到直线的距离
                    distance = self.point_to_line_distance(screen_x, screen_y, x1, y1, x2, y2)
                    
                    # 如果距离小于阈值，则选中该连接线
                    if distance < 10:  # 连接线选择阈值
                        return (point.id, neighbor.id)
        
        return None
    
    def point_to_line_distance(self, px, py, x1, y1, x2, y2):
        """计算点到线段的距离"""
        # 计算线段长度
        line_length = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        
        # 如果线段长度为0，则返回点到点的距离
        if line_length == 0:
            return math.sqrt((px - x1)**2 + (py - y1)**2)
        
        # 计算投影比例
        t = ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / (line_length**2)
        
        # 限制t在[0,1]范围内，确保投影点在线段上
        t = max(0, min(1, t))
        
        # 计算投影点坐标
        proj_x = x1 + t * (x2 - x1)
        proj_y = y1 + t * (y2 - y1)
        
        # 返回点到投影点的距离
        return math.sqrt((px - proj_x)**2 + (py - proj_y)**2)
    
    def remove_connection(self, point1_id, point2_id):
        """删除连接线"""
        if point1_id in self.points and point2_id in self.points:
            point1 = self.points[point1_id]
            point2 = self.points[point2_id]
            
            # 从两个点的邻居列表中移除对方
            point1.remove_neighbor(point2_id)
            point2.remove_neighbor(point1_id)
            
            self.show_message(f"删除连接: {point1_id} <-> {point2_id}")
            return True
        return False
    
    def connection_exists(self, point1_id, point2_id):
        """检查连接线是否存在"""
        if point1_id in self.points and point2_id in self.points:
            point1 = self.points[point1_id]
            for neighbor, _ in point1.neighbors:
                if neighbor.id == point2_id:
                    return True
        return False
    
    def show_message(self, message):
        """显示状态消息"""
        self.message = message
        self.message_timer = 120  # 显示120帧（约2秒）
        print(message)
    
    def handle_event(self, event):
        """处理事件"""
        if self.input_mode and event.type == pygame.KEYDOWN:
            # 处理文本输入
            if event.key == pygame.K_RETURN:
                # 提交输入
                if self.input_type == "point":
                    success = self.add_point_from_input(self.input_text)
                else:  # connection
                    success = self.add_connection_from_input(self.input_text)
                
                if success:
                    self.input_text = ""
                return success
            elif event.key == pygame.K_BACKSPACE:
                # 删除最后一个字符
                self.input_text = self.input_text[:-1]
            elif event.key == pygame.K_ESCAPE:
                # 取消输入
                self.input_mode = False
                self.input_text = ""
            else:
                # 添加字符
                if event.unicode.isprintable():
                    self.input_text += event.unicode
            return False
        
        # 处理滚轮缩放事件
        if event.type == pygame.MOUSEWHEEL:
            if not self.input_mode:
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
                
                self.show_message(f"缩放级别: {self.zoom_level:.2f}")
                self.message_timer = 120
                return True
        
        # 处理鼠标按键事件
        if event.type == pygame.MOUSEBUTTONDOWN:
            x, y = event.pos
            
            # 如果点击在可视化区域内（注意：右侧面板宽度现在是350）
            if 50 <= x <= WINDOW_WIDTH - 400 and 50 <= y <= WINDOW_HEIGHT - 150:
                # 如果是鼠标中键（滚轮按下），开始平移
                if event.button == 2:  # 只保留中键平移
                    self.is_panning = True
                    self.last_mouse_pos = (x, y)
                    return True
                
                # 查找点击的连接线
                clicked_connection = self.get_connection_at(x, y)
                if clicked_connection:
                    self.selected_connection = clicked_connection
                    self.selected_point = None
                    self.show_message(f"选中连接: {clicked_connection[0]} <-> {clicked_connection[1]}")
                    return True
                
                # 转换屏幕坐标到逻辑坐标
                logic_lat, logic_lon = self.screen_to_logic(x, y)
                
                # 查找点击的点
                clicked_point = self.get_point_at(x, y)
                
                if clicked_point:
                    # 如果是连接模式
                    if self.mode == "connect" and event.button == 1:
                        if self.selected_point is None:
                            # 选择第一个点
                            self.selected_point = clicked_point
                            self.show_message(f"选择点 {clicked_point.id} 作为连接起点")
                            self.selected_connection = None
                        else:
                            # 选择第二个点，创建连接
                            if self.selected_point != clicked_point:
                                # 检查是否已存在连接
                                if not self.connection_exists(self.selected_point.id, clicked_point.id):
                                    # 计算两点间的球面距离作为代价
                                    cost = haversine_distance(
                                        self.selected_point.lat, self.selected_point.lon,
                                        clicked_point.lat, clicked_point.lon
                                    )
                                    
                                    # 添加双向连接
                                    self.selected_point.add_neighbor(clicked_point, cost)
                                    clicked_point.add_neighbor(self.selected_point, cost)
                                    cost_meters = cost * 1000  # 将公里转换为米
                                    self.show_message(f"添加连接: {self.selected_point.id} <-> {clicked_point.id}, 距离: {cost_meters:.3f} 米")
                                else:
                                    self.show_message(f"连接 {self.selected_point.id} <-> {clicked_point.id} 已存在")
                            
                            self.selected_point = None
                    # 其他模式，左键点击选中点
                    elif event.button == 1:
                        self.selected_point = clicked_point
                        self.selected_connection = None
                        self.show_message(f"选中点 {clicked_point.id}")
        
        # 处理鼠标移动事件（用于平移）
        elif event.type == pygame.MOUSEMOTION:
            if self.is_panning:
                x, y = event.pos
                dx = x - self.last_mouse_pos[0]
                dy = y - self.last_mouse_pos[1]
                
                # 计算平移偏移量 - 修改这里：将减号改为加号，使移动方向相同
                lat_range, lon_range = self.get_lat_lon_range()
                if lat_range > 0 and lon_range > 0:
                    speed_factor = 1.0 / self.zoom_level
                    # 将屏幕像素移动转换为经纬度偏移
                    self.pan_offset_x -= dx / (WINDOW_WIDTH - 450) * lon_range * 0.5 * speed_factor
                    # 这里原来是减号，改为加号，使鼠标移动方向与地图移动方向相同
                    self.pan_offset_y += dy / (WINDOW_HEIGHT - 200) * lat_range * 0.5 * speed_factor
                
                self.last_mouse_pos = (x, y)
                return True
        
        # 处理鼠标按键释放事件
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 2:  # 中键释放
                self.is_panning = False
                return True
                       
        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            if not self.input_mode:  # 确保不在输入模式
                if self.add_point_from_gps():
                    self.show_message("从 GPS 添加点")
                return True
            
        return False
    
    def delete_selected_point(self):
        """删除选中的点"""
        if self.selected_point:
            point_id = self.selected_point.id
            self.delete_point(point_id)
            self.selected_point = None
            self.selected_connection = None
            self.show_message(f"删除点 {point_id}")
            return True
        else:
            self.show_message("没有选中的点")
            return False
    
    def delete_selected_connection(self):
        """删除选中的连接线"""
        if self.selected_connection:
            point1_id, point2_id = self.selected_connection
            success = self.remove_connection(point1_id, point2_id)
            if success:
                self.selected_connection = None
            return success
        else:
            self.show_message("没有选中的连接线")
            return False
    
    def get_point_at(self, screen_x, screen_y):
        """查找指定屏幕位置的点（使用屏幕像素距离）"""
        # 遍历所有点，找到距离点击位置最近的点
        min_distance = float('inf')
        closest_point = None
        
        for point in self.points.values():
            # 将点的经纬度转换为屏幕坐标
            point_x, point_y = self.logic_to_screen(point.lat, point.lon)
            
            # 计算点击位置与点之间的屏幕像素距离
            distance = math.sqrt((point_x - screen_x)**2 + (point_y - screen_y)**2)
            
            # 使用动态选择阈值
            # 基础阈值15像素，根据缩放级别调整（缩放级别越高，阈值越小）
            threshold = 25  # 25像素的选择半径
            
            # 如果距离小于阈值，且是当前最近的点，则更新
            if distance < threshold and distance < min_distance:
                min_distance = distance
                closest_point = point
    
        return closest_point
    
    def get_lat_lon_range(self):
        """获取经纬度范围"""
        if not self.points:
            return 180.0, 360.0  # 默认范围
        
        lats = [p.lat for p in self.points.values()]
        lons = [p.lon for p in self.points.values()]
        
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)
        
        lat_range = max_lat - min_lat
        lon_range = max_lon - min_lon
        
        # 如果范围太小，使用默认值
        if lat_range < 0.1:
            lat_range = 0.1
        if lon_range < 0.1:
            lon_range = 0.1
        
        return lat_range, lon_range
    
    def delete_point(self, point_id):
        """删除点及其所有连接"""
        if point_id in self.points:
            # 从所有邻居中移除该点
            point_to_delete = self.points[point_id]
            for neighbor, _ in point_to_delete.neighbors:
                # 从邻居的邻居列表中移除该点
                neighbor.neighbors = [(n, c) for n, c in neighbor.neighbors if n != point_to_delete]
            
            # 删除该点
            del self.points[point_id]
    
    def logic_to_screen(self, lat, lon):
        """将经纬度坐标转换为屏幕坐标"""
        # 找到所有点的最小和最大经纬度
        if not self.points:
            min_lat, max_lat = -90, 90
            min_lon, max_lon = -180, 180
        else:
            lats = [p.lat for p in self.points.values()]
            lons = [p.lon for p in self.points.values()]
            min_lat, max_lat = min(lats), max(lats)
            min_lon, max_lon = min(lons), max(lons)
        
        # 添加一些边距
        margin_lat = max(0.1, (max_lat - min_lat) * 0.1) if max_lat != min_lat else 1.0
        margin_lon = max(0.1, (max_lon - min_lon) * 0.1) if max_lon != min_lon else 1.0
        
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
        # 注意：纬度越高，在屏幕上y坐标越小（北在上方）
        screen_x = 50 + (lon - min_lon_scaled) / (max_lon_scaled - min_lon_scaled) * (WINDOW_WIDTH - 450)
        screen_y = 50 + (max_lat_scaled - lat) / (max_lat_scaled - min_lat_scaled) * (WINDOW_HEIGHT - 200)
        
        return screen_x, screen_y
    
    def screen_to_logic(self, screen_x, screen_y):
        """将屏幕坐标转换为经纬度坐标"""
        # 找到所有点的最小和最大经纬度
        if not self.points:
            min_lat, max_lat = -90, 90
            min_lon, max_lon = -180, 180
        else:
            lats = [p.lat for p in self.points.values()]
            lons = [p.lon for p in self.points.values()]
            min_lat, max_lat = min(lats), max(lats)
            min_lon, max_lon = min(lons), max(lons)
        
        # 添加一些边距
        margin_lat = max(0.1, (max_lat - min_lat) * 0.1) if max_lat != min_lat else 1.0
        margin_lon = max(0.1, (max_lon - min_lon) * 0.1) if max_lon != min_lon else 1.0
        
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
        # 注意：纬度越高，在屏幕上y坐标越小（北在上方）
        lon = min_lon_scaled + (screen_x - 50) / (WINDOW_WIDTH - 450) * (max_lon_scaled - min_lon_scaled)
        lat = max_lat_scaled - (screen_y - 50) / (WINDOW_HEIGHT - 200) * (max_lat_scaled - min_lat_scaled)
        
        return lat, lon
    
    def reset_view(self):
        """重置视图（缩放和平移）"""
        self.zoom_level = INITIAL_ZOOM
        self.pan_offset_x = 0.0
        self.pan_offset_y = 0.0
        self.show_message("视图已重置")
    
    def clear_all(self):
        """清除所有点和连接"""
        self.points.clear()
        self.next_id = 1
        self.selected_point = None
        self.selected_connection = None
        self.reset_view()  # 同时重置视图
        self.show_message("已清除所有点和连接")
    
    def save_map(self, filename):
        """保存地图到文件"""
        try:
            # 准备数据
            map_data = {
                'points': [],
                'next_id': self.next_id
            }
            
            # 收集点数据
            for point in self.points.values():
                point_data = point.to_dict()
                map_data['points'].append(point_data)
            
            # 保存到文件
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(map_data, f, ensure_ascii=False, indent=2)
            
            self.show_message(f"地图已保存到 {filename}")
            return True
        except Exception as e:
            self.show_message(f"保存地图失败: {e}")
            return False
    
    def load_map(self, filename):
        """从文件加载地图"""
        try:
            if not os.path.exists(filename):
                self.show_message(f"文件不存在: {filename}")
                return False
            
            with open(filename, 'r', encoding='utf-8') as f:
                map_data = json.load(f)
            
            # 清空当前地图
            self.points.clear()
            self.selected_point = None
            self.selected_connection = None
            
            # 创建点
            points_dict = {}
            for point_data in map_data['points']:
                point = Point.from_dict(point_data, points_dict)
                points_dict[point.id] = point
            
            # 建立邻居关系
            for point_data in map_data['points']:
                point = points_dict[point_data['id']]
                for neighbor_data in point_data['neighbors']:
                    neighbor = points_dict[neighbor_data['id']]
                    point.add_neighbor(neighbor, neighbor_data['cost'])
            
            # 更新点集合和下一个ID
            self.points = points_dict
            self.next_id = map_data.get('next_id', max(points_dict.keys(), default=0) + 1)
            
            self.reset_view()  # 加载地图后重置视图
            self.show_message(f"已加载地图 {filename}，包含 {len(self.points)} 个点")
            return True
        except Exception as e:
            self.show_message(f"加载地图失败: {e}")
            return False
    
    def update(self):
        """更新状态"""
        if self.message_timer > 0:
            self.message_timer -= 1


def get_mode_text(mode):
    """获取模式文本"""
    mode_dict = {
        "add_point": "添加点",
        "connect": "连接点",
        "delete": "删除点",
        None: "选择模式"
    }
    return mode_dict.get(mode, "未知模式")


def main():
    """主函数"""
    # 1. 初始化 ROS2
    rclpy.init()
    
    # 2. 创建节点
    graph_editor = GraphEditor()
    # 初始化Pygame
    pygame.init()
    
    # 创建窗口
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("地图编辑器 - 创建和保存地图")
    
    # 初始化字体（必须在pygame.init()之后）
    try:
        font = pygame.font.Font(FONT_REGULAR, 20)
        title_font = pygame.font.Font(FONT_BOLD, 28)
        # 可选：测试渲染一下，如果失败会抛出异常
        test_surf = font.render("测试", True, (0,0,0))
        print("✅ 字体加载成功")
    except Exception as e:
        print(f"❌ 字体加载失败: {e}，使用默认字体（中文将无法显示）")
        font = pygame.font.SysFont(None, 20)
        title_font = pygame.font.SysFont(None, 28, bold=True)
    
    def draw_graph(screen, graph_editor):
        """绘制图"""
        screen.fill(BACKGROUND)
        
        # 绘制标题
        title = title_font.render("地图编辑器 - 创建和保存地图", True, BLACK)
        screen.blit(title, (WINDOW_WIDTH // 2 - title.get_width() // 2, 10))
        
        # 绘制可视化区域边框
        pygame.draw.rect(screen, BLACK, (45, 45, WINDOW_WIDTH - 450, WINDOW_HEIGHT - 200), 2)
        
        # 绘制所有连接
        for point in graph_editor.points.values():
            for neighbor, cost in point.neighbors:
                # 确保每条连接线只绘制一次
                if point.id < neighbor.id:
                    # 转换坐标
                    x1, y1 = graph_editor.logic_to_screen(point.lat, point.lon)
                    x2, y2 = graph_editor.logic_to_screen(neighbor.lat, neighbor.lon)
                    
                    # 只绘制屏幕内的连接
                    if (0 <= x1 <= WINDOW_WIDTH and 0 <= y1 <= WINDOW_HEIGHT and
                        0 <= x2 <= WINDOW_WIDTH and 0 <= y2 <= WINDOW_HEIGHT):
                        
                        # 检查是否是选中的连接线
                        is_selected = False
                        if graph_editor.selected_connection:
                            if (point.id == graph_editor.selected_connection[0] and neighbor.id == graph_editor.selected_connection[1]) or \
                               (point.id == graph_editor.selected_connection[1] and neighbor.id == graph_editor.selected_connection[0]):
                                is_selected = True
                        
                        # 绘制连接线 - 增宽连接线
                        line_color = RED if is_selected else MAGENTA if point.is_temporary or neighbor.is_temporary else GRAY
                        line_width = 6 if is_selected else 4  # 增宽连接线，选中时更宽
                        pygame.draw.line(screen, line_color, (x1, y1), (x2, y2), line_width)
                        
                        # 绘制代价（距离）
                        mid_x = (x1 + x2) / 2
                        mid_y = (y1 + y2) / 2
                        cost_meters = cost * 1000  # 将公里转换为米
                        cost_text = font.render(f"{cost_meters:.3f}m", True, DARK_GRAY)
                        screen.blit(cost_text, (mid_x - 20, mid_y - 10))
        
        # 绘制所有点
        for point in graph_editor.points.values():
            # 转换坐标
            x, y = graph_editor.logic_to_screen(point.lat, point.lon)
            
            # 只绘制屏幕内的点
            if 0 <= x <= WINDOW_WIDTH and 0 <= y <= WINDOW_HEIGHT:
                # 确定点的颜色和半径
                if point.is_temporary:
                    color = MAGENTA
                    radius = 15
                elif point == graph_editor.selected_point:
                    color = ORANGE
                    radius = 18
                else:
                    color = BLUE
                    radius = 15
                
                # 根据缩放级别调整点的大小
                zoom_factor = graph_editor.zoom_level / INITIAL_ZOOM
                radius = radius / max(1.0, zoom_factor)
                radius = max(15, min(20, radius))
                
                # 绘制点
                pygame.draw.circle(screen, color, (int(x), int(y)), int(radius))
                pygame.draw.circle(screen, BLACK, (int(x), int(y)), int(radius), 2)
                
                # 根据缩放级别决定是否显示ID和坐标
                if graph_editor.zoom_level > 0.5:
                    # 绘制点ID
                    id_text = font.render(str(point.id), True, WHITE)
                    screen.blit(id_text, (int(x) - id_text.get_width() // 2, int(y) - id_text.get_height() // 2))
                    
                    # 绘制坐标（经度，纬度）显示为六位小数
                    coord_text = font.render(f"({point.lon:.6f},{point.lat:.6f})", True, BLACK)
                    screen.blit(coord_text, (int(x) - coord_text.get_width() // 2, int(y) + 20))

        # 绘制当前位置（GPS + 航向） 
        if graph_editor.latest_gps_fix is not None:
            with graph_editor.gps_lock:
                lat = graph_editor.latest_gps_fix.latitude
                lon = graph_editor.latest_gps_fix.longitude
            try:
                x, y = graph_editor.logic_to_screen(lat, lon)
                # 只绘制在屏幕附近（避免闪烁）
                if -50 <= x <= WINDOW_WIDTH + 50 and -50 <= y <= WINDOW_HEIGHT + 50:
                    arrow_len = 25.0      # 箭头长度（像素）
                    arrow_width = 12.0    # 箭头底部宽度（像素）

                    heading_deg = None
                    with graph_editor.heading_lock:
                        if graph_editor.latest_heading is not None:
                            heading_deg = graph_editor.latest_heading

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
                        pygame.draw.polygon(screen, RED, int_points)

                        # 缩放足够大时显示“当前”标签
                        if graph_editor.zoom_level > 30:
                            label = font.render("当前", True, BLACK)
                            label_x = int(x - label.get_width() // 2)
                            label_y = int(y - arrow_len - 5)
                            screen.blit(label, (label_x, label_y))
                    else:
                        # 没有航向信息时，回退到红点（大小随缩放）
                        zoom_factor = graph_editor.zoom_level / INITIAL_ZOOM
                        radius = 20 / max(1.0, zoom_factor)
                        radius = max(10, min(20, radius))
                        pygame.draw.circle(screen, RED, (int(x), int(y)), int(radius))
                        pygame.draw.circle(screen, WHITE, (int(x), int(y)), int(radius), 3)
                        if graph_editor.zoom_level > 30:
                            label = font.render("当前", True, BLACK)
                            screen.blit(label, (int(x) - label.get_width()//2, int(y) - radius - 20))
            except Exception as e:
                # 转换失败时静默忽略（如地图无点时）
                pass
        
        # 绘制控制面板
        panel_rect = pygame.Rect(WINDOW_WIDTH - 390, 50, 340, WINDOW_HEIGHT - 180)
        pygame.draw.rect(screen, WHITE, panel_rect)
        pygame.draw.rect(screen, BLACK, panel_rect, 2)
        
        # 绘制控制面板标题
        panel_title = title_font.render("控制面板", True, BLACK)
        screen.blit(panel_title, (WINDOW_WIDTH - 390 + (340 - panel_title.get_width()) // 2, 60))
        
        # 绘制模式说明
        mode_text = font.render(f"当前模式: {get_mode_text(graph_editor.mode)}", True, BLACK)
        screen.blit(mode_text, (WINDOW_WIDTH - 380, 100))
        
        # 绘制操作说明
        instructions = [
            "1. 模式切换",
            "   添加点模式 ",
            "   连接点模式 ",
            "   格式: 经度,纬度",
            "   示例: 120.123456,30.654321",
            "",
            "2. 选择与删除",
            "   左键: 选中点或连接线",
            "   Backspace: 删除选中的点或连接",
            "   Z键: 重置视图",
            "   空格键: 从 GPS 添加点",
            "",
        ]
        
        for i, text in enumerate(instructions):
            y_pos = 130 + i * 25
            if y_pos < WINDOW_HEIGHT - 120:
                label = font.render(text, True, BLACK)
                screen.blit(label, (WINDOW_WIDTH - 380, y_pos))
        
        # ========== 在这里插入按钮绘制代码 ==========
        button_width, button_height = 140, 40
        button_y = WINDOW_HEIGHT - 240  # 控制面板底部上方，与说明文本不重叠

        # 添加点按钮
        add_btn_rect = pygame.Rect(WINDOW_WIDTH - 380, button_y, button_width, button_height)
        pygame.draw.rect(screen, BLUE if graph_editor.mode == "add_point" else GRAY, add_btn_rect)
        pygame.draw.rect(screen, BLACK, add_btn_rect, 2)
        add_text = font.render("添加点", True, BLACK)
        screen.blit(add_text, (add_btn_rect.centerx - add_text.get_width()//2, add_btn_rect.centery - add_text.get_height()//2))

        # 连接点按钮
        connect_btn_rect = pygame.Rect(WINDOW_WIDTH - 380 + button_width + 20, button_y, button_width, button_height)
        pygame.draw.rect(screen, GREEN if graph_editor.mode == "connect" else GRAY, connect_btn_rect)
        pygame.draw.rect(screen, BLACK, connect_btn_rect, 2)
        conn_text = font.render("连接点", True, BLACK)
        screen.blit(conn_text, (connect_btn_rect.centerx - conn_text.get_width()//2, connect_btn_rect.centery - conn_text.get_height()//2))

        # 保存按钮区域供事件处理使用
        graph_editor.button_add_rect = add_btn_rect
        graph_editor.button_connect_rect = connect_btn_rect
        # ========== 插入结束 ==========
        
        # 保存地图按钮
        button_save_rect = pygame.Rect(WINDOW_WIDTH - 380, button_y + button_height + 10, button_width, button_height)
        pygame.draw.rect(screen, GREEN, button_save_rect)          # 保存按钮用绿色
        pygame.draw.rect(screen, BLACK, button_save_rect, 2)
        save_text = font.render("保存地图", True, BLACK)
        screen.blit(save_text, (button_save_rect.centerx - save_text.get_width()//2, button_save_rect.centery - save_text.get_height()//2))

        # 加载地图按钮
        button_load_rect = pygame.Rect(WINDOW_WIDTH - 380 + button_width + 20, button_y + button_height + 10, button_width, button_height)
        pygame.draw.rect(screen, ORANGE, button_load_rect)         # 加载按钮用橙色
        pygame.draw.rect(screen, BLACK, button_load_rect, 2)
        load_text = font.render("加载地图", True, BLACK)
        screen.blit(load_text, (button_load_rect.centerx - load_text.get_width()//2, button_load_rect.centery - load_text.get_height()//2))

        # 保存矩形供事件检测
        graph_editor.button_save_rect = button_save_rect
        graph_editor.button_load_rect = button_load_rect
        
        # 绘制输入框（位于地图正下方）
        if graph_editor.input_mode:
            input_rect = pygame.Rect(50, WINDOW_HEIGHT - 140, WINDOW_WIDTH - 450, 30)
            pygame.draw.rect(screen, WHITE, input_rect)
            pygame.draw.rect(screen, BLUE, input_rect, 2)
            
            prompt = "输入坐标 (经度,纬度，六位小数): " if graph_editor.input_type == "point" else "输入连接 (id1-id2): "
            prompt_text = font.render(prompt + graph_editor.input_text, True, BLACK)
            screen.blit(prompt_text, (55, WINDOW_HEIGHT - 135))
        else:
            # 绘制状态消息
            if graph_editor.message_timer > 0:
                message_rect = pygame.Rect(50, WINDOW_HEIGHT - 140, WINDOW_WIDTH - 450, 30)
                pygame.draw.rect(screen, WHITE, message_rect)
                pygame.draw.rect(screen, BLACK, message_rect, 1)
                
                message_text = font.render(graph_editor.message, True, RED)
                screen.blit(message_text, (55, WINDOW_HEIGHT - 135))

        # 添加 GPS 状态显示
        heading_y = WINDOW_HEIGHT - 95
        if graph_editor.latest_gps_fix is not None:
            with graph_editor.gps_lock:
                lat = graph_editor.latest_gps_fix.latitude
                lon = graph_editor.latest_gps_fix.longitude
            gps_text = font.render(f"最新 GPS: ({lon:.6f}, {lat:.6f})", True, BLACK)
        else:
            gps_text = font.render("最新 GPS: 无数据", True, GRAY)
        screen.blit(gps_text, (WINDOW_WIDTH - 380, WINDOW_HEIGHT - 120))

        # 精度显示
        accuracy_y = heading_y + 25
        if graph_editor.latest_accuracy is not None:
            with graph_editor.accuracy_lock:
                accuracy_val = graph_editor.latest_accuracy
            # 将质量值转换为文字说明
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
            accuracy_text = font.render(f"GPS精度: {accuracy_str}", True, BLACK)
        else:
            accuracy_text = font.render("GPS精度: 无数据", True, GRAY)
        screen.blit(accuracy_text, (WINDOW_WIDTH - 380, accuracy_y))

    
    # 主循环
    clock = pygame.time.Clock()
    running = True
       
    while running:
        # 处理ROS2回调（非阻塞）
        rclpy.spin_once(graph_editor, timeout_sec=0.01)  # 每次循环最多等待10ms
        # 处理事件
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            elif event.type == pygame.KEYDOWN:
                # 如果处于输入模式，让handle_event处理
                if graph_editor.input_mode:
                    graph_editor.handle_event(event)
                    continue
 
                 # ESC键: 退出当前模式
                elif event.key == pygame.K_ESCAPE:
                    if graph_editor.mode != "add_point" and graph_editor.mode != "connect":
                        # 如果不在添加点或连接模式，则取消输入模式
                        if graph_editor.input_mode:
                            graph_editor.input_mode = False
                            graph_editor.input_text = ""
                            graph_editor.show_message("取消输入")
                        else:
                            # 如果没有选中任何对象，则退出所有模式
                            if not graph_editor.selected_point and not graph_editor.selected_connection:
                                graph_editor.mode = None
                                graph_editor.show_message("退出当前模式")
                    else:
                        # 如果在添加点或连接模式，则退出该模式
                        graph_editor.mode = None
                        graph_editor.input_mode = False
                        graph_editor.input_text = ""
                        graph_editor.selected_point = None
                        graph_editor.selected_connection = None
                        graph_editor.show_message("退出当前模式")
                
                                          
                # Backspace键: 删除选中的点或连接线
                elif event.key == pygame.K_BACKSPACE:
                    # 先尝试删除连接线，如果失败则删除点
                    if not graph_editor.delete_selected_connection():
                        graph_editor.delete_selected_point()
                
                
                # Z键: 重置视图
                elif event.key == pygame.K_z:
                    graph_editor.reset_view()
                
            
             # ===== 在这里添加按钮点击检测 =====
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:  # 左键点击
                # 检查是否点击了添加点按钮
                if hasattr(graph_editor, 'button_add_rect') and graph_editor.button_add_rect and graph_editor.button_add_rect.collidepoint(event.pos):
                    graph_editor.mode = "add_point"
                    graph_editor.selected_point = None
                    graph_editor.selected_connection = None
                    graph_editor.input_mode = True
                    graph_editor.input_type = "point"
                    graph_editor.input_text = ""
                    graph_editor.show_message("进入添加点模式")
                    continue  # 跳过后续的 handle_event
                # 检查是否点击了连接点按钮
                if hasattr(graph_editor, 'button_connect_rect') and graph_editor.button_connect_rect and graph_editor.button_connect_rect.collidepoint(event.pos):
                    graph_editor.mode = "connect"
                    graph_editor.selected_point = None
                    graph_editor.selected_connection = None
                    graph_editor.input_mode = False
                    graph_editor.show_message("进入连接模式")
                    continue
                # 检查是否点击了保存地图按钮
                if hasattr(graph_editor, 'button_save_rect') and graph_editor.button_save_rect and graph_editor.button_save_rect.collidepoint(event.pos):
                    filename = graph_editor.map_file
                    graph_editor.save_map(filename)
                    continue

                # 检查是否点击了加载地图按钮
                if hasattr(graph_editor, 'button_load_rect') and graph_editor.button_load_rect and graph_editor.button_load_rect.collidepoint(event.pos):
                    filename = graph_editor.map_file
                    graph_editor.load_map(filename)
                    continue
            # ===== 按钮检测结束 =====     
            
            # 处理鼠标事件（包括滚轮）
            graph_editor.handle_event(event)
        
        # 更新图编辑器状态
        graph_editor.update()
        
        # 绘制所有元素
        draw_graph(screen, graph_editor)
        
        # 更新显示
        pygame.display.flip()
        
        # 控制帧率
        clock.tick(60)
    
    # 退出程序
    pygame.quit()
    graph_editor.destroy_node()
    rclpy.shutdown()
    sys.exit()


if __name__ == "__main__":
    main()