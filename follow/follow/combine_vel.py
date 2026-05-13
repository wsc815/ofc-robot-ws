#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# in:/follow_cmd_vel（跟随速度）/apf_cmd_vel（避障速度）
# out:/cmd_vel

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import numpy as np
import math


class VelocityFusionNode(Node):
    def __init__(self):
        super().__init__("combine_vel")

        # ======================== 融合参数 ========================
        self.d_soft = 1.2       # 软阈值：开始融合避障
        self.d_hard = 0.2       # 硬阈值：强制避障
        self.beta = 10.0        # 融合斜率
        self.v_max = 0.5        # 最大线速度
        self.max_angular_vel = 0.5 

        

        # 订阅两个速度
        self.follow_vel = Twist()
        self.apf_vel = Twist()

        # 发布最终速度
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        # 订阅跟随速度
        self.create_subscription(
            Twist, "/follow_cmd_vel", self.follow_callback, 10
        )

        # 订阅APF避障速度
        self.create_subscription(
            Twist, "/apf_cmd_vel", self.apf_callback, 10
        )

        # 定时器：固定频率发布融合速度
        self.create_timer(0.05, self.fusion_timer)  # 20Hz

        self.get_logger().info("✅ 速度融合节点已启动")

    # ===================== 订阅回调 =====================
    def follow_callback(self, msg):
        self.follow_vel = msg

    def apf_callback(self, msg):
        self.apf_vel = msg

    # ===================== 权重函数 α(d_obs) 你的公式 =====================
    def compute_alpha(self, d_obs):
        """
        α = 1 / ( 1 + exp( -β * (d_soft - d_obs) / (d_soft - d_hard) ) )
        """
        if d_obs <= self.d_hard:
            return 1.0  # 硬安全：完全使用避障

        if d_obs >= self.d_soft:
            return 0.0  # 无障碍物：完全使用跟随

        numer = self.d_soft - d_obs
        denom = self.d_soft - self.d_hard
        x = -self.beta * (numer / denom)
        alpha = 1.0 / (1.0 + math.exp(x))
        return alpha

    # ===================== 速度融合主逻辑 =====================
    def fusion_timer(self):
        v_f = self.follow_vel.linear.x
        w_f = self.follow_vel.angular.z

        v_a = self.apf_vel.linear.x
        w_a = self.apf_vel.angular.z

        # ====================== 安全规则 ======================
        # 1. 如果跟随速度几乎为0，直接全车停
        if abs(v_f) < 0.05 :
            out = Twist()
            out.linear.x = 0.0
            out.angular.z = 0.0
            self.cmd_pub.publish(out)
            return

        # 2. 正常融合逻辑
        d_obs = self.d_soft * (v_a / self.v_max)
        d_obs = np.clip(d_obs, self.d_hard - 0.1, self.d_soft + 0.5)
        alpha = self.compute_alpha(d_obs)

        if d_obs <= self.d_hard:
            v = 0.0
            w = w_a
            # self.get_logger().warn(f"⚠️ 距离过近，强制避障 d={d_obs:.2f}")
        else:
            v = (1 - alpha) * v_f + alpha * v_a
            w = (1 - alpha) * w_f + alpha * w_a

        # 限幅
        v = np.clip(v, 0, self.v_max)
        w = np.clip(w, -self.max_angular_vel, self.max_angular_vel)

        out = Twist()
        out.linear.x = v
        out.angular.z = w
        self.cmd_pub.publish(out)

        # self.get_logger().info(
        #     f"融合 α={alpha:.2f} | d_obs={d_obs:.2f} | V={v:.2f} W={w:.2f}"
        # )


def main(args=None):
    rclpy.init(args=args)
    node = VelocityFusionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()