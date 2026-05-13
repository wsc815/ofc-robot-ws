#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix, NavSatStatus
import serial
import threading
import time
import math
from std_msgs.msg import Float64  # 用于发布航向
from std_msgs.msg import Int8   # 用于发布精度

class RtkGpsNode(Node):
    def __init__(self):
        super().__init__('rtk_gps_node')

        # 声明参数
        self.declare_parameter('port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 921600)
        self.declare_parameter('frame_id', 'gps')
        self.declare_parameter('timeout', 1.0)  # 【新增】超时阈值，单位：秒

        port = self.get_parameter('port').value
        baudrate = self.get_parameter('baudrate').value
        self.frame_id = self.get_parameter('frame_id').value
        self.timeout = self.get_parameter('timeout').value  # 【新增】获取超时参数

        self.last_custom_data = None  # 格式: (lat, lon, quality, stamp)
        self.last_data_time = None     # 【新增】记录最后一次收到有效数据的时间

        # 创建发布者
        self.publisher = self.create_publisher(NavSatFix, '/fix', 10)
        self.heading_pub = self.create_publisher(Float64, '/heading', 10)
        self.accuracy_pub = self.create_publisher(Int8, '/gps_accuracy', 10)

        # 打开串口
        try:
            self.ser = serial.Serial(port, baudrate, timeout=1.0)
            self.get_logger().info(f"串口 {port} 已打开，波特率 {baudrate}")
        except Exception as e:
            self.get_logger().error(f"无法打开串口 {port}: {e}")
            raise e

        # 启动读取线程
        self.running = True
        self.thread = threading.Thread(target=self.read_serial_loop)
        self.thread.daemon = True
        self.thread.start()

        # 【新增】启动超时检测定时器 (每0.2秒检查一次)
        self.timer = self.create_timer(0.2, self.check_timeout)

        self.get_logger().info("RTK GPS 节点已启动 (解析 NMEA GGA 格式)")

    def read_serial_loop(self):
        """循环读取串口数据并解析"""
        while self.running and rclpy.ok():
            try:
                line = self.ser.readline().decode('ascii', errors='ignore').strip()
                if line:
                    self.parse_line(line)
            except serial.SerialException as e:
                self.get_logger().error(f"串口错误: {e}")
                break
            except UnicodeDecodeError:
                pass
            time.sleep(0.01)

    def parse_line(self, line):
        """修正后的解析入口"""
        dollar_idx = line.find('$')
        if dollar_idx != -1:
            nmea_line = line[dollar_idx:]
            if nmea_line.startswith('$GNGGA') or nmea_line.startswith('$GPGGA'):
                self.parse_gga(nmea_line)
            elif nmea_line.startswith('$GPVTG') or nmea_line.startswith('$GNVTGH') or nmea_line.startswith('$GAVTG'):
                self.parse_vtg(nmea_line)
        else:
            self.parse_custom(line)

    def parse_custom(self, line):
        """
        解析自定义格式行，支持：
        - data01:31.3178076015,N,121.3952189282,E,1
        - data03;86.030
        """
        if line.startswith('data01:'):
            content = line[7:]
            parts = content.split(',')
            if len(parts) < 5:
                self.get_logger().warn(f"data01 格式错误: {line}")
                return
            try:
                lat_str, lat_dir, lon_str, lon_dir, qual_str = parts[:5]
                lat = float(lat_str)
                lon = float(lon_str)
                quality = int(qual_str)
                if lat_dir.upper() == 'S':
                    lat = -lat
                if lon_dir.upper() == 'W':
                    lon = -lon
                self.last_custom_data = (lat, lon, quality, self.get_clock().now())
                self.get_logger().debug(f"存储自定义定位: ({lat:.6f}, {lon:.6f}), 质量 {quality}")
            except ValueError as e:
                self.get_logger().warn(f"解析 data01 数值失败: {e}, 行: {line}")

        elif line.startswith('data03;'):
            if self.last_custom_data is None:
                return
            try:
                heading_str = line[7:]
                heading = float(heading_str)
                heading = (heading + 90) % 360.0
                lat, lon, quality, stamp = self.last_custom_data
                
                if quality == 0:
                    self.get_logger().debug("GPS 无效，跳过发布")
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

                # 发布精度（质量）
                accuracy_msg = Int8()
                accuracy_msg.data = quality
                self.accuracy_pub.publish(accuracy_msg)

                # 【新增】更新最后收到数据的时间
                self.last_data_time = self.get_clock().now()

            except ValueError as e:
                self.get_logger().warn(f"解析 data03 航向失败: {e}, 行: {line}")
        else:
            pass

    def parse_gga(self, nmea_line):
        """解析 GGA 语句并发布定位信息"""
        parts = nmea_line.split(',')
        if len(parts) < 15:
            self.get_logger().warn(f"GGA 字段不足: {nmea_line}")
            return

        try:
            lat_str = parts[2]
            lat_dir = parts[3]
            lon_str = parts[4]
            lon_dir = parts[5]
            quality = parts[6]
            alt_str = parts[9]

            if quality == '0' or not lat_str or not lon_str:
                self.get_logger().warn("无信号：GPS 无效 (质量0或数据为空)")
                return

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
            
            # 【新增】更新最后收到数据的时间
            self.last_data_time = self.get_clock().now()

            self.get_logger().debug(f"发布 GPS: ({lon:.6f}, {lat:.6f}), 海拔 {altitude:.1f}m, 质量 {quality}")

        except (ValueError, IndexError) as e:
            self.get_logger().warn(f"解析 GGA 失败: {e}, 行内容: {nmea_line}")

    def parse_vtg(self, nmea_line):
        parts = nmea_line.split(',')
        if len(parts) < 9:
            self.get_logger().warn(f"VTG 字段不足: {nmea_line}")
            return

        try:
            cogt_str = parts[1]
            mode_field = parts[9] if len(parts) > 9 else ''
            mode = mode_field.split('*')[0] if '*' in mode_field else mode_field

            if mode not in ('A', 'D') or not cogt_str:
                self.get_logger().info(f"VTG 数据无效: mode={mode}, cogt_str={cogt_str}")
                return

            heading = float(cogt_str)
            heading_msg = Float64()
            heading_msg.data = heading
            self.heading_pub.publish(heading_msg)

        except (ValueError, IndexError) as e:
            self.get_logger().warn(f"解析 VTG 失败: {e}, 行内容: {nmea_line}")
        except Exception as e:
            self.get_logger().error(f"VTG 解析异常: {e}")

    # ================= 【新增】超时检测核心逻辑 =================
    def check_timeout(self):
        """定时器回调：检查是否收不到数据"""
        now = self.get_clock().now()

        # 1. 如果还从未收到过数据 (节点刚启动)
        if self.last_data_time is None:
            # 可选：如果你希望节点启动后 N 秒没数据也报0，可在这里加逻辑
            # 这里默认只在“曾经有过数据但现在断开”的情况下报0
            return

        # 2. 计算时间差
        elapsed_ns = (now - self.last_data_time).nanoseconds
        elapsed_sec = elapsed_ns / 1e9

        # 3. 如果超时，发布质量为0的数据
        if elapsed_sec > self.timeout:
            self.publish_timeout_status(now)

    def publish_timeout_status(self, now):
        """发布超时状态：Status_No_Fix 和 Accuracy=0"""
        # 1. 发布 NavSatFix (位置无效)
        msg = NavSatFix()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = self.frame_id
        msg.latitude = 0.0
        msg.longitude = 0.0
        msg.altitude = 0.0
        msg.status.status = NavSatStatus.STATUS_NO_FIX  # 关键：设为无定位
        msg.status.service = NavSatStatus.SERVICE_GPS
        msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_UNKNOWN
        self.publisher.publish(msg)

        # 2. 发布航向 (设为0.0，或保持上一次有效值，视需求而定)
        heading_msg = Float64()
        heading_msg.data = 0.0
        self.heading_pub.publish(heading_msg)

        # 3. 发布精度/质量 (设为0)
        accuracy_msg = Int8()
        accuracy_msg.data = 0
        self.accuracy_pub.publish(accuracy_msg)

        # 防止日志刷屏，使用 debug 或 throttle
        self.get_logger().debug(f"[超时] 未收到GPS数据已 {self.timeout}s，发布质量0状态", throttle_duration_sec=1.0)
    # ==========================================================

    def _nmea_to_decimal(self, nmea_str, direction):
        if not nmea_str:
            return 0.0
        dot_index = nmea_str.find('.')
        if dot_index == -1:
            return 0.0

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
        if direction.upper() in ('S', 'W'):
            decimal = -decimal
        return decimal

    def _quality_to_status(self, quality):
        if not quality:
            return NavSatStatus.STATUS_NO_FIX
        q = int(quality)
        if q == 0:
            return NavSatStatus.STATUS_NO_FIX
        elif q in (1, 2, 3):
            return NavSatStatus.STATUS_FIX
        elif q in (4, 5):
            return NavSatStatus.STATUS_FIX
        elif q == 6:
            return NavSatStatus.STATUS_GBAS_FIX
        else:
            return NavSatStatus.STATUS_FIX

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