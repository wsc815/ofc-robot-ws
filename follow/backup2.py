# control_utils.py
import numpy as np
import math

class PIDController:
    """PID控制器，与原ROS1版本接口一致"""
    def __init__(self, kp=1.0, ki=0.0, kd=0.0, integral_limit=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self._integral = 0.0
        self._prev_error = 0.0

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0

    def pid_controller(self, error, target=0.0, dt=0.01):
        """
        计算PID输出
        :param error: 当前误差（测量值 - 目标值）
        :param target: 目标值（仅用于日志，不参与计算）
        :param dt: 时间间隔
        :return: 控制量
        """
        if dt <= 0:
            return 0.0
        self._integral += error * dt
        if self.integral_limit is not None:
            self._integral = np.clip(self._integral, -self.integral_limit, self.integral_limit)
        derivative = (error - self._prev_error) / dt
        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        self._prev_error = error
        return output


class PurePursuitController_Diff:
    """差速车纯追踪控制器，与原ROS1版本接口一致"""
    @staticmethod
    def control_trajectory_by_pursuit(x, y, linear_vel, lookahead_distance=1.0, k_angular=1.5):
        """
        纯追踪算法，返回角速度
        :param x: 目标点横向坐标（车辆坐标系，右为正）
        :param y: 目标点纵向坐标（车辆坐标系，前为正）
        :param linear_vel: 当前线速度（m/s）
        :param lookahead_distance: 前视距离（m）
        :param k_angular: 角速度比例系数
        :return: 角速度指令（rad/s）
        """
        if linear_vel < 0.01:
            return 0.0
        # 目标点相对于车辆前方的角度
        angle = math.atan2(x, y)
        # 使用曲率公式：角速度 = 2 * sin(angle) * linear_vel / lookahead_distance
        # 或简单比例控制
        angular = k_angular * angle
        return angular


class KalmanTracker:
    """2D位置+速度卡尔曼滤波器"""
    def __init__(self, dt=0.1, process_var=1.5, measure_var=0.1):
        self.dt = dt
        self.process_var = process_var
        self.measure_var = measure_var

        # 状态向量 [x, y, vx, vy]
        self.x = np.zeros((4, 1))
        # 状态转移矩阵
        self.F = np.array([[1, 0, dt, 0],
                           [0, 1, 0, dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])
        # 观测矩阵
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]])
        # 过程噪声协方差
        self.Q = np.eye(4) * process_var
        # 测量噪声协方差
        self.R = np.eye(2) * measure_var
        # 状态协方差
        self.P = np.eye(4) * 1.0

    def set_dt(self, dt):
        self.dt = dt
        self.F[0, 2] = dt
        self.F[1, 3] = dt

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    def step(self, x_meas, y_meas, dt, latency_comp=0.0):
        """
        一步滤波+延迟补偿
        :return: (x_est, y_est, vx_est, vy_est, x_pred, y_pred, vx_pred, vy_pred)
        """
        self.set_dt(dt)
        self.predict()
        z = np.array([[x_meas], [y_meas]])
        self.update(z)

        x_est = self.x[0, 0]
        y_est = self.x[1, 0]
        vx_est = self.x[2, 0]
        vy_est = self.x[3, 0]

        # 延迟补偿：用当前速度向前预测
        x_pred = x_est + vx_est * latency_comp
        y_pred = y_est + vy_est * latency_comp
        vx_pred = vx_est
        vy_pred = vy_est

        return x_est, y_est, vx_est, vy_est, x_pred, y_pred, vx_pred, vy_pred