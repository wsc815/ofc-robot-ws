#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix, NavSatStatus
import serial
import threading
import time
import math
import re  # 【新增】导入正则表达式库用于数据清洗
from std_msgs.msg import Float64
from std_msgs.msg import Int8

def clean_numeric_string(s):
    """【新增】核心清洗函数：只保留数字、小数点和负号"""
    return re.sub(r'[^0-9.\-]', '', s)

class RtkGpsNode(Node):
    def __init__(self):
        super().__init__('rtk_gps_node')

        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 921600)
        self.declare_parameter('frame_id', 'gps')
        self.declare_parameter('timeout', 1.0)

        port = self.get_parameter('port').value
        baudrate = self.get_parameter('baudrate').value
        self.frame_id = self.get_parameter('frame_id').value
        self.timeout = self.get_parameter('timeout').value

        self.last_custom_data = None
        self.last_data_time = None

        self.publisher = self.create_publisher(NavSatFix, '/fix', 10)
        self.heading_pub = self.create_publisher(Float64, '/heading', 10)
        self.accuracy_pub = self.create_publisher(Int8, '/gps_accuracy', 10)

        try:
            self.ser = serial.Serial(port, baudrate, timeout=1.0)
            self.get_logger().info(f"串口 {port} 已打开，波特率 {baudrate}")
        except Exception as e:
            self.get_logger().error(f"无法打开串口 {port}: {e}")
            raise e

        self.running = True
        self.thread = threading.Thread(target=self.read_serial_loop)
        self.thread.daemon = True
        self.thread.start()

        self.timer = self.create_timer(0.2, self.check_timeout)
        self.get_logger().info("RTK GPS 节点已启动 (增强抗干扰版)")

    def read_serial_loop(self):
        """【修改】循环读取串口数据，使用缓冲区处理粘包"""
        self.serial_buffer = ''  # 初始化缓冲区
        while self.running and rclpy.ok():
            try:
                # 只要有数据就读取，减少延迟
                if self.ser.in_waiting > 0:
                    # 读取所有可用字节
                    data = self.ser.read(self.ser.in_waiting).decode('ascii', errors='ignore')
                    self.serial_buffer += data
                    
                    # 只要缓冲区里有换行符，就切分出来处理
                    while '\n' in self.serial_buffer:
                        line, self.serial_buffer = self.serial_buffer.split('\n', 1)
                        line = line.strip()
                        if line:
                            self.parse_line(line)
                            
            except serial.SerialException as e:
                self.get_logger().error(f"串口错误: {e}")
                break
            except Exception as e:
                self.get_logger().error(f"读取循环异常: {e}")
            time.sleep(0.005) # 稍微缩短休眠时间

    def parse_line(self, line):
        """修正后的解析入口"""
        # 优先尝试解析 NMEA
        dollar_idx = line.find('$')
        if dollar_idx != -1:
            nmea_line = line[dollar_idx:]
            if nmea_line.startswith('$GNGGA') or nmea_line.startswith('$GPGGA'):
                self.parse_gga(nmea_line)
            elif nmea_line.startswith('$GPVTG') or nmea_line.startswith('$GNVTGH') or nmea_line.startswith('$GAVTG'):
                self.parse_vtg(nmea_line)
        else:
            # 【修改】如果不是NMEA，尝试用自定义协议解析，
            # 但需要先处理可能的粘包（例如一行里既有 data01 又有 data03）
            # 简单处理：如果包含 'data01:' 且包含 'data03;'，尝试强行分割
            if 'data01:' in line and 'data03;' in line:
                 # 这种情况通常是 data03 粘在了上一行末尾
                 # 尝试从中间切开
                 pass # 这里的逻辑可以根据实际串口日志进一步定制
            
            self.parse_custom(line)

    def parse_custom(self, line):
        """
        解析自定义格式行 (增强鲁棒性版)
        """
        # 1. 处理 data01 (定位数据)
        if 'data01:' in line:
            # 找到 data01: 的起始位置
            idx = line.find('data01:')
            # 截取从 data01: 开始的子串
            content = line[idx+7:]
            # 尝试找到下一个可能的分隔符（如果粘包了，通常后面会有 data03 或其他）
            # 这里简单处理：只取到第一个非预期字符前，或者直接 split
            # 先按逗号 split
            parts = content.split(',')
            if len(parts) < 5:
                # 尝试清理整个 content 重新来
                pass
            
            try:
                # 【修改】即使 parts 长度够，也要小心取出
                # 假设前5个元素是我们要的，不管后面有没有粘连
                lat_str_raw = parts[0]
                lat_dir     = parts[1] if len(parts) > 1 else 'N'
                lon_str_raw = parts[2] if len(parts) > 2 else '0'
                lon_dir     = parts[3] if len(parts) > 3 else 'E'
                qual_str    = parts[4] if len(parts) > 4 else '0'

                # 【核心修改】清洗数据
                lat_str = clean_numeric_string(lat_str_raw)
                lon_str = clean_numeric_string(lon_str_raw)
                qual_str = clean_numeric_string(qual_str)

                lat = float(lat_str)
                lon = float(lon_str)
                quality = int(float(qual_str)) # 防止 qual_str 变成 "1.0" 这种
                
                if lat_dir.upper() == 'S':
                    lat = -lat
                if lon_dir.upper() == 'W':
                    lon = -lon
                
                self.last_custom_data = (lat, lon, quality, self.get_clock().now())
                # 降低日志级别，避免刷屏
                self.get_logger().debug(f"存储自定义定位: ({lat:.6f}, {lon:.6f}), 质量 {quality}")
            except ValueError as e:
                # 只有在调试时才打印具体错误，防止乱码时刷屏
                self.get_logger().debug(f"解析 data01 数值失败 (已忽略): {e}, 原始片段: {line[:50]}...")

        # 2. 处理 data03 (航向数据)
        elif 'data03;' in line:
            if self.last_custom_data is None:
                return
            
            try:
                # 找到 data03; 的位置
                idx = line.find('data03;')
                # 截取后面的内容
                heading_str_raw = line[idx+7:]
                # 【核心修改】清洗：只取数字部分
                heading_str = clean_numeric_string(heading_str_raw)
                
                if not heading_str:
                    return

                heading = float(heading_str)
                heading = (heading + 90) % 360.0
                lat, lon, quality, stamp = self.last_custom_data
                
                if quality == 0:
                    return
                
                # 发布 NavSatFix
                msg = NavSatFix()
                msg.header.stamp = stamp.to_msg()
                msg.header.frame_id = self.frame_id
                msg.latitude = lat
                msg.longitude = lon
                msg.altitude = 0.0
                msg.status.status = NavSatStatus.STATUS_FIX if quality != 0 else NavSatStatus.STATUS_NO_FIX
                msg.status.service = NavSatStatus.SERVICE_GPS
                msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_UNKNOWN
                self.publisher.publish(msg)

                # 发布航向
                heading_msg = Float64()
                heading_msg.data = heading
                self.heading_pub.publish(heading_msg)

                # 发布精度
                accuracy_msg = Int8()
                accuracy_msg.data = quality
                self.accuracy_pub.publish(accuracy_msg)

                self.last_data_time = self.get_clock().now()

            except ValueError as e:
                self.get_logger().debug(f"解析 data03 航向失败 (已忽略): {e}, 行: {line[:30]}...")

    def parse_gga(self, nmea_line):
        """解析 GGA (保持原样，略作简化)"""
        parts = nmea_line.split(',')
        if len(parts) < 15: return
        try:
            lat_str = parts[2]
            lat_dir = parts[3]
            lon_str = parts[4]
            lon_dir = parts[5]
            quality = parts[6]
            alt_str = parts[9]
            if quality == '0' or not lat_str or not lon_str: return
            lat = self._nmea_to_decimal(lat_str, lat_dir)
            lon = self._nmea_to_decimal(lon_str, lon_dir)
            altitude = float(alt_str) if alt_str else 0.0
            status = self._quality_to_status(quality)
            msg = NavSatFix()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.frame_id
            msg.latitude = lat
            msg.longitude = lon
            msg.altitude = altitude
            msg.status.status = status
            msg.status.service = NavSatStatus.SERVICE_GPS
            msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_UNKNOWN
            self.publisher.publish(msg)
            self.last_data_time = self.get_clock().now()
        except Exception as e:
            pass

    def parse_vtg(self, nmea_line):
        pass # 保持原样或略

    def check_timeout(self):
        """保持原样"""
        now = self.get_clock().now()
        if self.last_data_time is None: return
        elapsed_ns = (now - self.last_data_time).nanoseconds
        elapsed_sec = elapsed_ns / 1e9
        if elapsed_sec > self.timeout:
            self.publish_timeout_status(now)

    def publish_timeout_status(self, now):
        """保持原样"""
        msg = NavSatFix()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = self.frame_id
        msg.latitude = 0.0
        msg.longitude = 0.0
        msg.altitude = 0.0
        msg.status.status = NavSatStatus.STATUS_NO_FIX
        msg.status.service = NavSatStatus.SERVICE_GPS
        msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_UNKNOWN
        self.publisher.publish(msg)
        heading_msg = Float64()
        heading_msg.data = 0.0
        self.heading_pub.publish(heading_msg)
        accuracy_msg = Int8()
        accuracy_msg.data = 0
        self.accuracy_pub.publish(accuracy_msg)

    def _nmea_to_decimal(self, nmea_str, direction):
        if not nmea_str: return 0.0
        dot_index = nmea_str.find('.')
        if dot_index == -1: return 0.0
        int_part = nmea_str[:dot_index]
        if len(int_part) == 4:
            degrees = float(int_part[:2])
            minutes = float(int_part[2:] + nmea_str[dot_index:])
        elif len(int_part) == 5:
            degrees = float(int_part[:3])
            minutes = float(int_part[3:] + nmea_str[dot_index:])
        else:
            degrees = 0.0
            minutes = float(nmea_str)
        decimal = degrees + minutes / 60.0
        if direction.upper() in ('S', 'W'): decimal = -decimal
        return decimal

    def _quality_to_status(self, quality):
        if not quality: return NavSatStatus.STATUS_NO_FIX
        q = int(quality)
        if q == 0: return NavSatStatus.STATUS_NO_FIX
        else: return NavSatStatus.STATUS_FIX

    def destroy_node(self):
        self.running = False
        if hasattr(self, 'ser') and self.ser.is_open:
            self.ser.close()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = RtkGpsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()