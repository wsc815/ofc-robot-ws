#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import numpy as np
from collections import deque

# 输入参数：target_x(横向偏移m，右正左负), target_y(纵向距离m，前正), dt(控制周期s,即相邻两帧 ROS 时间戳的差值。), 
# ego_speed(自车速度m/s), t(时间戳s，用于速度估计)

class SimplePController:
    """
    模块化控制器，支持模式：
    - 'P' : 纯比例控制（基准）
    - 'FF': 纵向前馈 + 纯比例
    纵向控制基于欧氏距离 sqrt(x^2 + y^2)
    """
    def __init__(self, target_distance=1.8, v_max_cmd=0.5, w_max_cmd=0.6,
                 kp_dist=0.8, kp_angle=1.2, mode='P',
                 # 纵向前馈参数
                 ff_gain=1.0, ff_max=3.0, ff_gate_h=0.1):
        self.target_distance = target_distance
        self.v_max_cmd = v_max_cmd
        self.w_max_cmd = w_max_cmd
        self.kp_dist = kp_dist
        self.kp_angle = kp_angle
        self.mode = mode

        self.ff_gain = ff_gain
        self.ff_max = ff_max
        self.ff_gate_h = max(ff_gate_h, 1e-3)
        self.pos_buffer = deque(maxlen=3)

        self._mode_handlers = {
            'P': self._control_P,
            'FF': self._control_FF,
        }

    # ========== 公共基础模块 ==========
    def _estimate_target_velocity(self, x, y, t):
        """速度估计：计算目标相对于机器人的运动速度,返回 (vx, vy)"""
        self.pos_buffer.append((x, y, t))
        if len(self.pos_buffer) < 2:
            return 0.0, 0.0
        x1, y1, t1 = self.pos_buffer[-2]
        x2, y2, t2 = self.pos_buffer[-1]
        dt = max(0.001, t2 - t1)
        vx = (x2 - x1) / dt
        vy = (y2 - y1) / dt
        return vx, vy

    def _longitudinal_P(self, x, y):
        """纯比例纵向：线速度 = kp * (欧氏距离 - target_distance)"""
        dist = math.hypot(x, y)
        error = dist - self.target_distance
        return self.kp_dist * error

    def _add_feedforward(self, base_linear, x, y, v_leader):
        """叠加纵向前馈：门控基于欧氏距离误差，v_leader为目标绝对速度"""
        dist = math.hypot(x, y)
        error = dist - self.target_distance
        v_ff = np.clip(v_leader, 0.0, self.ff_max)
        gate = np.clip(error / self.ff_gate_h, 0.0, 1.0)
        v_ref = gate * (self.ff_gain * v_ff)
        return base_linear + v_ref

    def _lateral_P(self, x, y):
        """纯比例横向：角速度 = -kp_angle * atan2(x, y)"""
        if y > 1e-6:
            angle_error = math.atan2(x, y)
        else:
            angle_error = math.copysign(math.pi / 2, x) if abs(x) > 1e-6 else 0.0
        return -self.kp_angle * angle_error

    # ========== 各模式独立控制函数 ==========
    def _control_P(self, x, y, dt, t, ego_speed):
        """纯比例控制"""
        linear_cmd = self._longitudinal_P(x, y)
        linear_cmd = np.clip(linear_cmd, 0.0, self.v_max_cmd)
        angular_cmd = self._lateral_P(x, y)
        angular_cmd = np.clip(angular_cmd, -self.w_max_cmd, self.w_max_cmd)
        return linear_cmd, angular_cmd

    def _control_FF(self, x, y, dt, t, ego_speed):
        """纵向前馈 + 纯比例（使用自车速度）"""
        vy_target = self._estimate_target_velocity(x, y, t)[1]
        v_leader = vy_target + ego_speed   # 目标绝对速度 = 相对速度 + 自车速度
        base_linear = self._longitudinal_P(x, y)
        linear_cmd = self._add_feedforward(base_linear, x, y, v_leader)
        linear_cmd = np.clip(linear_cmd, 0.0, self.v_max_cmd)
        angular_cmd = self._lateral_P(x, y)
        angular_cmd = np.clip(angular_cmd, -self.w_max_cmd, self.w_max_cmd)

        return linear_cmd, angular_cmd

    # ========== 主接口 ==========
    def compute_command(self, target_x, target_y, dt, ego_speed=0.0, t=None):
        if t is None:
            if not hasattr(self, '_sim_time'):
                self._sim_time = 0.0
            self._sim_time += dt
            t = self._sim_time

        handler = self._mode_handlers.get(self.mode)
        if handler is None:
            raise ValueError(f"Unknown mode: {self.mode}")
        return handler(target_x, target_y, dt, t, ego_speed)