#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import serial
import time

class BridgeNode(Node):
    def __init__(self):
        super().__init__('bridge_node')
        
        # 参数
        self.declare_parameter('port', '/dev/ttyUSB1')
        self.declare_parameter('baudrate', 9600)  # 波特率为9600
        self.declare_parameter('can_id', 0x0111)  # CAN ID为0x0111
        self.declare_parameter('scale_factor', 1000)# 缩放因子，应该为1000
        self.declare_parameter('debug_hex', False)
        self.declare_parameter('max_linear_speed', 3000)  # 线速度最大值
        self.declare_parameter('max_angular_speed', 2523)  # 角速度最大值

        # ========== 新增反馈相关参数 ==========
        self.declare_parameter('feedback_enabled', True)                 # 是否启用反馈
        self.declare_parameter('feedback_topic', '/actual_velocity')     # 发布反馈的话题
        self.declare_parameter('feedback_frame_id', 'base_link')         # 反馈的坐标系
        self.declare_parameter('feedback_publish_rate', 20.0)            # 反馈发布频率（Hz）
        self.declare_parameter('feedback_header', [0xAA, 0x00, 0x00, 0x08])  # 反馈帧头（需根据实际协议修改）
        
        port = self.get_parameter('port').get_parameter_value().string_value
        baudrate = self.get_parameter('baudrate').get_parameter_value().integer_value
        self.can_id = self.get_parameter('can_id').get_parameter_value().integer_value
        self.scale_factor = self.get_parameter('scale_factor').get_parameter_value().integer_value
        self.debug_hex = self.get_parameter('debug_hex').get_parameter_value().bool_value
        self.max_linear_speed = self.get_parameter('max_linear_speed').get_parameter_value().integer_value
        self.max_angular_speed = self.get_parameter('max_angular_speed').get_parameter_value().integer_value

        # 新增反馈参数
        self.feedback_enabled = self.get_parameter('feedback_enabled').value
        self.feedback_topic = self.get_parameter('feedback_topic').value
        self.feedback_frame_id = self.get_parameter('feedback_frame_id').value
        self.feedback_publish_rate = self.get_parameter('feedback_publish_rate').value
        self.feedback_header = bytes(self.get_parameter('feedback_header').value)  # 转换为bytes
        
        # 初始化属性
        self.last_cmd_time = time.time()
        self.cmd_count = 0
        self.ser = None

        # 在 __init__ 中添加
        self.cmd_print_counter = 0          # 用于控制 cmd_vel 打印
        self.feedback_print_counter = 0     # 用于控制反馈打印
        
        # 打开串口
        try:
            self.ser = serial.Serial(
                port=port,
                baudrate=baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.01
            )
            self.get_logger().info(f"串口已打开: {port}")
            
            # 发送启动指令
            self.send_startup_command()
            
        except Exception as e:
            self.get_logger().error(f"串口打开失败: {e}")
            print(f"[错误] 串口打开失败: {e}")
        
        # 订阅键盘控制
        self.subscription = self.create_subscription(
            Twist,
            '/cmd_vel',
            self.cmd_vel_callback,
            10
        )

         # ========== 发布反馈速度 ==========
        if self.feedback_enabled:
            self.feedback_pub = self.create_publisher(Twist, self.feedback_topic, 10)
            # 也可以发布Odometry，以下给出两种选择
            # self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
            
            # 定时器读取串口反馈
            self.feedback_timer = self.create_timer(1.0 / self.feedback_publish_rate, self.read_feedback)
            self.get_logger().info(f"反馈已启用，发布到 {self.feedback_topic}，频率 {self.feedback_publish_rate} Hz")
        
        # 缓存接收到的数据
        self.rx_buffer = bytearray()
        
    # ========== 读取并解析反馈 ==========
    def read_feedback(self):
        """定时从串口读取数据，解析速度反馈并发布"""
        if not self.ser or not self.ser.is_open:
            return
        
        # 读取所有可用数据
        try:
            if self.ser.in_waiting > 0:
                data = self.ser.read(self.ser.in_waiting)
                self.rx_buffer.extend(data)
        except Exception as e:
            self.get_logger().error(f"串口读取错误: {e}")
            return
        
        # 在缓冲区中查找帧头（假设反馈帧也是16字节，以特定帧头开始）
        # 注意：这里需要根据实际协议调整帧头长度和帧长
        frame_len = 16  # 假设反馈帧也是16字节
        
        while len(self.rx_buffer) >= frame_len:
            # 查找帧头位置
            header_index = self.rx_buffer.find(self.feedback_header)
            if header_index == -1:
                # 没有完整帧头，清空缓冲区（防止无限增长）
                self.rx_buffer.clear()
                break
            
            # 如果帧头不在缓冲区开头，丢弃前面的无用数据
            if header_index > 0:
                self.rx_buffer = self.rx_buffer[header_index:]
                continue
            
            # 此时缓冲区以帧头开头，检查是否有完整一帧
            if len(self.rx_buffer) >= frame_len:
                frame = self.rx_buffer[:frame_len]
                self.rx_buffer = self.rx_buffer[frame_len:]  # 移除已处理帧
                
                # 解析帧
                self.parse_feedback_frame(frame)
            else:
                break  # 等待更多数据
    
    def parse_feedback_frame(self, frame):
        """
        解析反馈帧，提取实际线速度和角速度。
        只有 CAN ID 为 0x221d 的帧才会被处理。
        帧格式：帧头(4B) + CAN ID(4B) + 线速度(2B) + 角速度(2B) + 补零(4B)
        """
        try:
            # 提取 CAN ID（字节 4-7，大端，无符号）
            can_id_bytes = frame[4:8]
            can_id = int.from_bytes(can_id_bytes, byteorder='big', signed=False)

            # 仅处理速度反馈帧（
            if can_id != 0x0221:
                if self.debug_hex:
                    self.get_logger().debug(f"忽略非速度反馈帧，CAN ID: 0x{can_id:04X}")
                return

            # 提取线速度字节 (字节 8-9)
            linear_bytes = frame[8:10]
            linear_raw = int.from_bytes(linear_bytes, byteorder='big', signed=True)

            # 提取角速度字节 (字节 10-11)
            angular_bytes = frame[10:12]
            angular_raw = int.from_bytes(angular_bytes, byteorder='big', signed=True)

            # 转换为实际速度（使用相同的缩放因子）
            actual_linear = linear_raw / self.scale_factor
            actual_angular = angular_raw / self.scale_factor

            if self.debug_hex:
                self.get_logger().info(f"反馈原始: 线={linear_raw}, 角={angular_raw} -> 实际: {actual_linear:.3f} m/s, {actual_angular:.3f} rad/s")

            # 发布 Twist 消息
            twist_msg = Twist()
            twist_msg.linear.x = actual_linear
            twist_msg.angular.z = actual_angular
            self.feedback_pub.publish(twist_msg)

        except Exception as e:
            self.get_logger().error(f"解析反馈帧失败: {e}")

    def destroy_node(self):
        """清理资源（注意停止定时器）"""
        if hasattr(self, 'feedback_timer'):
            self.feedback_timer.cancel()
        super().destroy_node()
        
    def send_startup_command(self):
        """发送启动指令"""
        if self.ser and self.ser.is_open:
            startup_cmd = bytes([
                0xAA, 0x00, 0x00, 0x01,
                0x00, 0x00, 0x04, 0x21,
                0x01, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00
            ])
            
            try:
                self.ser.write(startup_cmd)
                self.get_logger().info("已发送启动指令")
                
                # 打印启动指令的十六进制
                if self.debug_hex:
                    hex_str = ' '.join([f'{b:02X}' for b in startup_cmd])
                    print(f"[启动指令] 十六进制: {hex_str}")
                    print(f"[启动指令] 长度: {len(startup_cmd)} 字节")
                    print(f"[启动指令] 帧头: AA 00 00 01")
                    print(f"[启动指令] CAN ID: 00 00 04 21")
                    print(f"[启动指令] 数据: 01 00 00 00 00 00 00 00")
                
                time.sleep(0.1)
            except Exception as e:
                self.get_logger().error(f"发送启动指令失败: {e}")
                print(f"[错误] 发送启动指令失败: {e}")
    
    def bytes_to_hex_string(self, data_bytes):
        """将字节数据转换为十六进制字符串"""
        return ' '.join([f'{b:02X}' for b in data_bytes])
    
    def clamp_to_int16(self, value, max_limit):
        """将值限制在16位有符号整数范围内 (-max_limit 到 max_limit)"""
        return max(-max_limit, min(max_limit, int(value)))
    
    def analyze_can_frame(self, frame):
        """解析CAN帧的各个部分"""
        if len(frame) < 16:
            return f"帧长度错误: 期望16字节, 实际{len(frame)}字节"
        
        try:
            # 解析帧头
            header = frame[0:4]
            header_hex = self.bytes_to_hex_string(header)
            
            # 解析CAN ID（大端）
            can_id_bytes = frame[4:8]
            can_id = int.from_bytes(can_id_bytes, byteorder='big', signed=False)
            
            # 解析线速度（2字节，大端，有符号）- 字节8-9
            linear_bytes = frame[8:10]
            linear_value = int.from_bytes(linear_bytes, byteorder='big', signed=True)
            
            # 解析角速度（2字节，大端，有符号）- 字节10-11
            angular_bytes = frame[10:12]
            angular_value = int.from_bytes(angular_bytes, byteorder='big', signed=True)
            
            # 解析补零部分（4字节）- 字节12-15
            padding_bytes = frame[12:16]
            padding_value = int.from_bytes(padding_bytes, byteorder='big', signed=False)
            
            return {
                'header': header_hex,
                'can_id': f"0x{can_id:04X}",
                'linear': linear_value,
                'angular': angular_value,
                'linear_hex': self.bytes_to_hex_string(linear_bytes),
                'angular_hex': self.bytes_to_hex_string(angular_bytes),
                'padding_hex': self.bytes_to_hex_string(padding_bytes),
                'padding_value': padding_value,
                'total_length': len(frame)
            }
        except Exception as e:
            return f"解析失败: {e}"
    
    def build_serial_frame(self, linear_fixed, angular_fixed):
        """
        构建速度控制串口帧
        
        帧结构:
        帧头: AA 00 00 08 (08表示后面有8字节有效数据)
        CAN ID: 4字节，大端 (0x0111)
        数据: 8字节，其中：
          字节0-1: 线速度（2字节，大端，有符号）
          字节2-3: 角速度（2字节，大端，有符号）
          字节4-7: 补零（4字节）
        """
        # 帧头: AA 00 00 08 (08表示8字节有效数据)
        header = bytes([0xAA, 0x00, 0x00, 0x08])
        
        # CAN ID (4字节，大端) - 0x0111
        can_id_bytes = self.can_id.to_bytes(4, byteorder='big')
        
        # 线速度定点数 (2字节，大端，有符号)并使用线速度最大值限幅
        linear_fixed = self.clamp_to_int16(linear_fixed, self.max_linear_speed)
        linear_bytes = linear_fixed.to_bytes(2, byteorder='big', signed=True)
        
        # 角速度定点数 (2字节，大端，有符号)并使用角速度最大值限幅
        angular_fixed = self.clamp_to_int16(angular_fixed, self.max_angular_speed)
        angular_bytes = angular_fixed.to_bytes(2, byteorder='big', signed=True)
        
        # 补零部分 (4字节)
        padding_bytes = bytes([0x00, 0x00, 0x00, 0x00])
        
        # 组合完整帧
        return header + can_id_bytes + linear_bytes + angular_bytes + padding_bytes
    
    def cmd_vel_callback(self, msg):
        """处理速度指令"""
        self.last_cmd_time = time.time()
        self.cmd_count += 1
        
        if self.cmd_print_counter % 20 == 0:
            print(f"  [{self.cmd_count}] 线速度 (linear.x): {msg.linear.x:.4f} m/s", flush=True)
            print(f"  [{self.cmd_count}] 角速度 (angular.z): {msg.angular.z:.4f} rad/s", flush=True)
        self.cmd_print_counter += 1
        
        # 转换浮点到定点数，并限制范围
        linear_fixed = int(msg.linear.x * self.scale_factor)
        angular_fixed = int(msg.angular.z * self.scale_factor)
        
        #print(f"  转换后定点数: 线速度={linear_fixed}, 角速度={angular_fixed}")
        linear_clamped = self.clamp_to_int16(linear_fixed, self.max_linear_speed)
        angular_clamped = self.clamp_to_int16(angular_fixed, self.max_angular_speed)
        # print(f" 线速度={linear_clamped}, 角速度={angular_clamped}")
        
        # 构建并发送串口帧
        if self.ser and self.ser.is_open:
            serial_frame = self.build_serial_frame(linear_fixed, angular_fixed)
            
            # ========== 串口调试信息 ==========
            if self.debug_hex:
                # 打印完整的十六进制帧
                hex_str = self.bytes_to_hex_string(serial_frame)
                print(f"  [串口帧] 十六进制: {hex_str}")
                print(f"  [串口帧] 长度: {len(serial_frame)} 字节")
                
                # 解析并打印帧的各个部分
                frame_info = self.analyze_can_frame(serial_frame)
                if isinstance(frame_info, dict):
                    print(f"  [帧解析]")
                    print(f"      字节0-3: 帧头 ({serial_frame[0]:02X} {serial_frame[1]:02X} {serial_frame[2]:02X} {serial_frame[3]:02X})")
                    print(f"      字节4-7: CAN ID ({self.bytes_to_hex_string(serial_frame[4:8])})")
                    print(f"      字节8-9: 线速度 ({self.bytes_to_hex_string(serial_frame[8:10])})")
                    print(f"      字节10-11: 角速度 ({self.bytes_to_hex_string(serial_frame[10:12])})")
                    print(f"      字节12-15: 补零 ({self.bytes_to_hex_string(serial_frame[12:16])})")
                else:
                    print(f"  [帧解析] {frame_info}")
            # ====================================
            
            try:
                self.ser.write(serial_frame)
                # print(f"  串口发送成功")
                
                
            except Exception as e:
                print(f"  串口发送失败: {e}")
        else:
            print(f"  警告: 串口未打开，无法发送指令")
    
    def destroy_node(self):
        """清理资源"""
        print(f"\n[节点关闭] 共处理 {self.cmd_count} 条指令")
        
        if self.ser and self.ser.is_open:
            # 发送停止指令
            try:
                stop_frame = self.build_serial_frame(0, 0)
                self.ser.write(stop_frame)
                print("  已发送停止指令")
                
                # 打印停止指令的十六进制
                if self.debug_hex:
                    hex_str = self.bytes_to_hex_string(stop_frame)
                    print(f"  [停止指令] 十六进制: {hex_str}")
                
            except Exception as e:
                print(f"  发送停止指令失败: {e}")
            
            # 关闭串口
            self.ser.close()
            print("  串口已关闭")
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    
    print(f"\n{'='*70}")
    print("串口CAN桥接节点启动 (CAN ID: 0x0111)")
    print("帧结构: [AA 00 00 08] [CAN_ID(4字节)] [线速度(2字节)] [角速度(2字节)] [补零(4字节)]")
    print(f"{'='*70}")
    
    try:
        node = BridgeNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        print(f"\n[用户中断] 收到Ctrl+C信号")
    except Exception as e:
        print(f"\n[节点异常] {e}")
        import traceback
        traceback.print_exc()
    finally:
        if 'node' in locals():
            node.destroy_node()
        rclpy.shutdown()
        print("节点已关闭")

if __name__ == '__main__':
    main()