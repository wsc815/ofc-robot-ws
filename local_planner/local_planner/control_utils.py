#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import osqp
from scipy import sparse
import math

class PIDController:
    def __init__(self, max_angular_speed: float = 0.4, k_heading: float = 1.0, 
                 max_linear_speed: float = 1.0, k_speed: float = 1.0):
        # --- 角速度控制参数 (原有) ---
        self.max_angular_speed = max_angular_speed
        self.k_heading = k_heading
        
        # --- 线速度控制参数 (新增) ---
        self.max_linear_speed = max_linear_speed
        self.k_speed = k_speed

    def compute_angular(self, heading_error: float) -> float:
        angular = self.k_heading * heading_error 
        return max(-self.max_angular_speed, min(self.max_angular_speed, angular))
    
    def compute_linear(self, error):
        output = self.k_speed * error
        # 限幅 (最低速度设为0，防止倒车)
        output = max(min(output, self.max_linear_speed), 0.0) 
        return output
    
class PurePursuitController:
    """
    差速小车纯跟踪控制器

    输入：
        lookahead_point: 车体坐标系下的预瞄点 (x_L, y_L)
        linear_speed: 当前准备发布的线速度 v

    输出：
        angular_z: 差速小车角速度 omega

    核心公式：
        kappa_pp = 2 * y_L / Ld^2
        omega = v * kappa_pp
    """

    def __init__(
        self,
        max_angular_speed: float = 0.5,
        min_lookahead_dist: float = 0.25,
        omega_alpha: float = 0.3
    ):
        self.max_angular_speed = max_angular_speed
        self.min_lookahead_dist = min_lookahead_dist
        self.omega_alpha = omega_alpha
        self.last_omega = 0.0

    def reset(self):
        """停车或路径失效时重置角速度滤波状态"""
        self.last_omega = 0.0

    @staticmethod
    def _clip(value, min_value, max_value):
        return max(min_value, min(value, max_value))

    def compute_angular(self, lookahead_point, linear_speed: float) -> float:
        """
        计算差速小车纯跟踪角速度

        lookahead_point: (x_L, y_L)，车体坐标系下的预瞄点
        linear_speed: 已经经过速度规划和加速度限制后的线速度
        """
        x_L, y_L = lookahead_point

        # 预瞄距离
        Ld = math.hypot(x_L, y_L)

        # 预瞄点太近时，避免除以很小的数导致角速度突变
        if Ld < self.min_lookahead_dist:
            return 0.0

        # 纯跟踪曲率，带符号
        kappa_pp = 2.0 * y_L / (Ld * Ld)

        # 差速小车运动学：omega = v * kappa
        omega_raw = linear_speed * kappa_pp

        # 角速度低通滤波，减小抖动
        omega_filtered = (
            self.omega_alpha * omega_raw
            + (1.0 - self.omega_alpha) * self.last_omega
        )

        # 角速度限幅
        omega_cmd = self._clip(
            omega_filtered,
            -self.max_angular_speed,
            self.max_angular_speed
        )

        self.last_omega = omega_cmd

        return omega_cmd
    
class StanleyController:
    """
    差速小车 Stanley 控制器

    原始 Stanley:
        delta = heading_error + atan(k * cross_track_error / (v + eps))

    差速小车转换:
        kappa = tan(delta) / virtual_wheelbase
        omega = v * kappa

    输入:
        reference_path: 车体坐标系下的路径点 [(x, y), ...]
        target_idx: 当前跟踪目标点索引
        linear_speed: 已经规划并经过加速度限制后的线速度

    输出:
        angular_z: 差速小车角速度
    """

    def __init__(
        self,
        max_angular_speed: float = 0.5,
        k_heading: float = 1.0,
        k_cross_track: float = 0.8,
        softening_speed: float = 0.2,
        virtual_wheelbase: float = 0.6,
        max_steer_angle: float = 0.8,
        omega_alpha: float = 0.3
    ):
        self.max_angular_speed = max_angular_speed
        self.k_heading = k_heading
        self.k_cross_track = k_cross_track
        self.softening_speed = softening_speed
        self.virtual_wheelbase = virtual_wheelbase
        self.max_steer_angle = max_steer_angle
        self.omega_alpha = omega_alpha

        self.last_omega = 0.0

    def reset(self):
        """停车或路径失效时重置角速度滤波状态"""
        self.last_omega = 0.0

    @staticmethod
    def _clip(value, min_value, max_value):
        return max(min_value, min(value, max_value))

    @staticmethod
    def _normalize_angle(angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    def compute_angular(self, reference_path, target_idx: int, linear_speed: float) -> float:
        """
        计算 Stanley 角速度

        reference_path:
            车体坐标系下的局部路径点

        target_idx:
            目标路径点索引

        linear_speed:
            最终准备发布的线速度
        """

        n = len(reference_path)

        if n < 2:
            return 0.0

        # 防止索引越界
        target_idx = max(0, min(target_idx, n - 1))

        # ================== 1. 计算目标点 ==================
        target_x, target_y = reference_path[target_idx]

        # ================== 2. 计算路径切线方向 ==================
        # 优先用 target_idx -> target_idx + 1 的方向
        if target_idx < n - 1:
            next_x, next_y = reference_path[target_idx + 1]
            dx = next_x - target_x
            dy = next_y - target_y
        else:
            prev_x, prev_y = reference_path[target_idx - 1]
            dx = target_x - prev_x
            dy = target_y - prev_y

        # 如果路径点太近，无法计算方向，则不转向
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return 0.0

        path_heading = math.atan2(dy, dx)

        # 车体坐标系下，小车当前航向就是 0
        heading_error = self._normalize_angle(path_heading)

        # ================== 3. 计算横向误差 ==================
        # 在车体坐标系下，车辆位于 (0, 0)
        # 路径点 y > 0 表示路径在车左侧，需要左转
        cross_track_error = target_y

        # ================== 4. Stanley 横向误差修正项 ==================
        cross_track_term = math.atan2(
            self.k_cross_track * cross_track_error,
            abs(linear_speed) + self.softening_speed
        )

        # ================== 5. Stanley 等效转角 ==================
        steer_cmd = (
            self.k_heading * heading_error
            + cross_track_term
        )

        # 限制等效转角，防止 tan(delta) 爆炸
        steer_cmd = self._clip(
            steer_cmd,
            -self.max_steer_angle,
            self.max_steer_angle
        )

        # ================== 6. 转换为差速小车角速度 ==================
        # kappa = tan(delta) / L_virtual
        # omega = v * kappa
        kappa_cmd = math.tan(steer_cmd) / self.virtual_wheelbase
        omega_raw = linear_speed * kappa_cmd

        # ================== 7. 角速度低通滤波 ==================
        omega_filtered = (
            self.omega_alpha * omega_raw
            + (1.0 - self.omega_alpha) * self.last_omega
        )

        # ================== 8. 角速度限幅 ==================
        omega_cmd = self._clip(
            omega_filtered,
            -self.max_angular_speed,
            self.max_angular_speed
        )

        self.last_omega = omega_cmd

        return omega_cmd
    
class MPCController:
    #此处参数不生效
    def __init__(self, dt=0.1, N=15, max_v=1.0, max_omega=0.4, ref_v=0.6,
                 Q_pos=15.0, Q_theta=3.0, Q_v=5.0, R_a=0.01, R_omega=10.0,
                 max_accel=0.5, max_decel=-0.3, max_domega=2.0):
        self.dt = dt
        self.N = N
        self.ref_v = ref_v
        self.max_v = max_v
        self.max_omega = max_omega
        self.max_accel = max_accel
        self.max_decel = max_decel
        self.max_domega = max_domega

        self.nx = 4
        self.nu = 2

        self.Q = np.diag([Q_pos, Q_pos, Q_theta, Q_v])
        self.R = np.diag([R_a, R_omega])
        self.n_var = (self.N + 1) * self.nx + self.N * self.nu
        self.last_omega = 0.0

    def compute_mpc(self, current_state, reference_path, target_idx):
        # print(f"\n==================== MPC DEBUG ====================")
        # print(f"[1] 当前状态: {current_state}")
        # print(f"[2] 路径点数: {len(reference_path)}")
        # print(f"[3] 目标索引: {target_idx}")

        if len(reference_path) == 0 or target_idx >= len(reference_path):
            print(f"[MPC] 路径无效，输出安全速度")
            return 0.8, 0.0

        x0, y0, theta0, v0 = current_state
        N = self.N
        nx, nu = self.nx, self.nu

        # 1. 线性化模型
        A_d = np.eye(nx)
        # x 的偏导
        A_d[0, 2] = -v0 * np.sin(theta0) * self.dt  # dx/dtheta
        A_d[0, 3] = np.cos(theta0) * self.dt         # dx/dv 
        
        # y 的偏导
        A_d[1, 2] = v0 * np.cos(theta0) * self.dt   # dy/dtheta
        A_d[1, 3] = np.sin(theta0) * self.dt         # dy/dv 
        B_d = np.zeros((nx, nu))
        B_d[2,1] = self.dt
        B_d[3,0] = self.dt

        # 2. 参考轨迹
        ref_traj = []
        path_len = len(reference_path)
        for k in range(N+1):
            idx = min(target_idx + k, path_len - 1)
            x_ref, y_ref = reference_path[idx]
            if idx < path_len-1:
                dx = reference_path[idx+1][0] - x_ref
                dy = reference_path[idx+1][1] - y_ref
                theta_ref = math.atan2(dy, dx)
            else:
                theta_ref = theta0
            ref_traj.append([x_ref, y_ref, theta_ref, self.ref_v])

        # 3. 代价函数
        P_diag = np.zeros(self.n_var)
        for k in range(1, N+1):
            P_diag[k*nx : (k+1)*nx] = np.diag(self.Q)
        for k in range(N):
            idx = (N+1)*nx + k*nu
            P_diag[idx:idx+nu] = np.diag(self.R)
        P = sparse.diags(P_diag, format='csc')

        q = np.zeros(self.n_var)
        for k in range(1, N+1):
            q[k*nx : (k+1)*nx] = -self.Q @ np.array(ref_traj[k])

        # 4. 约束：先加动力学等式约束！
        A_data, row_A, col_A = [], [], []
        l_A, u_A = [], []
        row = 0

        # ✅ 加回你删掉的：动力学等式约束 x(k+1) = A x(k) + B u(k)
        for k in range(N):
            xk = k*nx
            uk = (N+1)*nx + k*nu
            xk1 = (k+1)*nx
            for i in range(nx):
                for j in range(nx):
                    val = -A_d[i,j]
                    if abs(val) > 1e-9:
                        A_data.append(val)
                        row_A.append(row)
                        col_A.append(xk+j)
                for j in range(nu):
                    val = -B_d[i,j]
                    if abs(val) > 1e-9:
                        A_data.append(val)
                        row_A.append(row)
                        col_A.append(uk+j)
                A_data.append(1.0)
                row_A.append(row)
                col_A.append(xk1+i)
                l_A.append(0.0)
                u_A.append(0.0)
                row +=1

        # 5. 然后加不等式约束
        for k in range(N+1):
            v_idx = k*nx +3
            A_data.append(1.0)
            row_A.append(row)
            col_A.append(v_idx)
            l_A.append(0.0)
            u_A.append(self.max_v)
            row +=1

        for k in range(N):
            a_idx = (N+1)*nx + k*nu
            w_idx = a_idx +1
            A_data.append(1.0)
            row_A.append(row)
            col_A.append(a_idx)
            l_A.append(self.max_decel)
            u_A.append(self.max_accel)
            row +=1
            A_data.append(1.0)
            row_A.append(row)
            col_A.append(w_idx)
            l_A.append(-self.max_omega)
            u_A.append(self.max_omega)
            row +=1

        # 6. 初始状态约束
        for i in range(nx):
            A_data.append(1.0)
            row_A.append(row)
            col_A.append(i)
            l_A.append(current_state[i])
            u_A.append(current_state[i])
            row +=1

        A = sparse.csc_matrix((A_data, (row_A, col_A)), shape=(row, self.n_var))
        l_A = np.array(l_A)
        u_A = np.array(u_A)

        try:
            solver = osqp.OSQP()
            solver.setup(P=P, q=q, A=A, l=l_A, u=u_A, verbose=False, eps_abs=1e-3, eps_rel=1e-3)
            res = solver.solve()

            u0 = (N+1)*nx
            a_cmd = res.x[u0]
            omega_cmd = res.x[u0+1]

            v_cmd = np.clip(v0 + a_cmd*self.dt, 0.0, self.max_v)
            omega_cmd = np.clip(omega_cmd, -self.max_omega, self.max_omega)
            print(f"[MPC] 输出: v={v_cmd:.2f}, w={omega_cmd:.2f}")
            return v_cmd, omega_cmd

        except Exception as e:
            print(f"[MPC] 异常，输出安全速度: {e}")
            return 0.8, 0.0