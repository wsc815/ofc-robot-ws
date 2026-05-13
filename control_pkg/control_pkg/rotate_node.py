#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import time

class RotateNode(Node):
    def __init__(self):
        super().__init__('rotate_node')
        
        # 参数配置
        self.declare_parameter('angular_speed', 1.0)  # 旋转角速度 (rad/s)
        self.declare_parameter('linear_speed', 0.0)   # 线速度 (m/s)，原地旋转为0
        self.declare_parameter('duration', 10.0)      # 旋转持续时间 (秒)，0表示持续旋转
        self.declare_parameter('publish_rate', 10.0)  # 发布频率 (Hz)
        
        self.angular_speed = self.get_parameter('angular_speed').get_parameter_value().double_value
        self.linear_speed = self.get_parameter('linear_speed').get_parameter_value().double_value
        self.duration = self.get_parameter('duration').get_parameter_value().double_value
        self.publish_rate = self.get_parameter('publish_rate').get_parameter_value().double_value
        
        # 创建速度发布器
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        
        # 创建定时器，按照指定频率发布速度指令
        self.timer_period = 1.0 / self.publish_rate
        self.timer = self.create_timer(self.timer_period, self.timer_callback)
        
        # 记录开始时间，用于控制旋转持续时间
        self.start_time = self.get_clock().now()
        
        self.get_logger().info(f'旋转节点启动！')
        self.get_logger().info(f'角速度: {self.angular_speed} rad/s')
        self.get_logger().info(f'线速度: {self.linear_speed} m/s')
        self.get_logger().info(f'持续时间: {self.duration} 秒')
        
        # 如果持续时间为0，则一直旋转
        if self.duration <= 0:
            self.get_logger().info('节点将持续旋转，直到手动停止')
        else:
            self.get_logger().info(f'节点将在 {self.duration} 秒后自动停止')
    
    def timer_callback(self):
        """定时发布速度指令"""
        # 检查是否超过持续时间
        if self.duration > 0:
            elapsed_time = (self.get_clock().now() - self.start_time).nanoseconds * 1e-9
            if elapsed_time >= self.duration:
                self.get_logger().info('旋转时间到达，停止旋转')
                self.stop_rotation()
                rclpy.shutdown()
                return
        
        # 创建速度消息
        msg = Twist()
        
        # 设置线速度和角速度
        # 原地旋转：线速度为0，只有角速度
        msg.linear.x = float(self.linear_speed)
        msg.linear.y = 0.0
        msg.linear.z = 0.0
        
        msg.angular.x = 0.0
        msg.angular.y = 0.0
        msg.angular.z = float(self.angular_speed)  # 旋转方向：正值为逆时针，负值为顺时针
        
        # 发布消息
        self.publisher.publish(msg)
        
        # 打印调试信息（可选）
        # self.get_logger().debug(f'发布速度指令: 角速度={msg.angular.z:.2f} rad/s')
    
    def stop_rotation(self):
        """停止旋转，发送零速度指令"""
        msg = Twist()
        msg.linear.x = 0.0
        msg.linear.y = 0.0
        msg.linear.z = 0.0
        msg.angular.x = 0.0
        msg.angular.y = 0.0
        msg.angular.z = 0.0
        
        # 发送3次停止指令，确保小车停止
        for i in range(3):
            self.publisher.publish(msg)
            time.sleep(0.1)
        
        self.get_logger().info('已发送停止指令')
    
    def destroy_node(self):
        """节点销毁时停止旋转"""
        self.get_logger().info('节点关闭，停止旋转')
        self.stop_rotation()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = RotateNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('\n用户中断，停止旋转')
    except Exception as e:
        print(f'\n节点异常: {e}')
        import traceback
        traceback.print_exc()
    finally:
        if 'node' in locals():
            node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()