#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os
import heapq
from matplotlib.font_manager import FontProperties


# ============================================================
# 常用可调参数区
# ============================================================
CONFIG = {
    # ---------- 地图 / 路径参数 ----------
    # 理想全局路径插值分辨率，单位 m
    # 建议与局部规划器 global_interp_resolution 保持一致
    "planning_resolution": 0.5,

    # 是否根据起点/终点附近轨迹自动扩展地图路径
    "use_path_extension": True,

    # 起终点扩展时参考的轨迹点数量
    "path_extension_check_points": 20,

    # ---------- APF 前视与理想小车参数 ----------
    # APF 前视距离，单位 m
    # 建议与局部规划器 apf_lookahead_dist 保持一致
    "apf_lookahead_dist": 4.0,

    # 理想小车每次前进一步的距离，单位 m
    # 越小路径越平滑，但点数越多
    "ideal_vehicle_step_size": 0.1,

    # 判断连续理想路径到达终点的距离阈值，单位 m
    "ideal_goal_tolerance": 0.0,

    # ---------- 离群点参数 ----------
    # 轨迹跳变点检测阈值，单位 m
    "outlier_max_jump_meters": 2.0,

    # ---------- 显示参数 ----------
    # 是否显示连续理想规划路径
    "show_ideal_path": True,

    # 是否显示连续理想路径上的采样点
    "show_ideal_path_points": False,
}


# ========== 中文字体配置 ==========
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if os.path.exists(FONT_PATH):
    chinese_font = FontProperties(fname=FONT_PATH)
else:
    chinese_font = None
    print("警告：未找到中文字体文件，将使用默认字体，中文可能无法显示")


def latlon_to_meters(lat, lon, ref_lat, ref_lon):
    """将经纬度转换为相对于参考点的东向和北向位移，单位 m"""
    meters_per_deg_lat = 111132
    cos_ref_lat = math.cos(math.radians(ref_lat))
    meters_per_deg_lon = meters_per_deg_lat * cos_ref_lat
    north = (lat - ref_lat) * meters_per_deg_lat
    east = (lon - ref_lon) * meters_per_deg_lon
    return east, north


def load_map(json_path):
    """加载地图 JSON 文件，返回点列表和邻接关系"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    points = {}
    for p in data['points']:
        points[p['id']] = {
            'lat': p['lat'],
            'lon': p['lon'],
            'neighbors': [(n['id'], n['cost']) for n in p['neighbors']]
        }

    return points


def remove_outliers(traj_east, traj_north, max_jump_meters=5.0):
    """
    离群点检测：
    1. 删除明显解析错误点
    2. 删除相邻点之间跳变超过 max_jump_meters 的中间点
    3. 专门判断终点是否相对前面连续轨迹发生大跳变
    """
    n = len(traj_east)
    if n <= 3:
        return list(range(n)), []

    outlier_indices = set()

    for i in range(n):
        if abs(traj_east[i]) > 10000 or abs(traj_north[i]) > 10000:
            outlier_indices.add(i)
            print(f"标记解析错误点 {i}: 东向={traj_east[i]:.2f}m, 北向={traj_north[i]:.2f}m")

    i = 1
    while i < n - 1:
        if i - 1 in outlier_indices:
            i += 1
            continue

        dist = math.hypot(
            traj_east[i] - traj_east[i - 1],
            traj_north[i] - traj_north[i - 1]
        )

        if dist > max_jump_meters:
            dist_to_next_next = float('inf')

            if i + 1 < n and i + 1 not in outlier_indices:
                dist_to_next_next = math.hypot(
                    traj_east[i + 1] - traj_east[i],
                    traj_north[i + 1] - traj_north[i]
                )

            if dist_to_next_next > max_jump_meters * 0.5:
                outlier_indices.add(i)
                print(f"标记跳变点 {i}: 与前点距离 {dist:.2f}m")
            else:
                outlier_indices.add(i - 1)
                print(f"标记跳变点 {i - 1}: 与后点距离 {dist:.2f}m")

        i += 1

    end_idx = n - 1

    if end_idx not in outlier_indices:
        valid_before = [
            idx for idx in range(0, end_idx)
            if idx not in outlier_indices
        ]

        if len(valid_before) >= 3:
            last_valid = valid_before[-1]
            prev_valid = valid_before[-2]
            prev_prev_valid = valid_before[-3]

            dist_end_to_last = math.hypot(
                traj_east[end_idx] - traj_east[last_valid],
                traj_north[end_idx] - traj_north[last_valid]
            )

            dist_last_to_prev = math.hypot(
                traj_east[last_valid] - traj_east[prev_valid],
                traj_north[last_valid] - traj_north[prev_valid]
            )

            dist_prev_to_prev_prev = math.hypot(
                traj_east[prev_valid] - traj_east[prev_prev_valid],
                traj_north[prev_valid] - traj_north[prev_prev_valid]
            )

            typical_step = max(
                0.1,
                (dist_last_to_prev + dist_prev_to_prev_prev) / 2.0
            )

            if (
                dist_end_to_last > max_jump_meters and
                dist_end_to_last > typical_step * 5.0
            ):
                outlier_indices.add(end_idx)
                print(
                    f"标记终点离群点 {end_idx}: "
                    f"与最后有效点 {last_valid} 距离 {dist_end_to_last:.2f}m，"
                    f"前方典型点间距 {typical_step:.2f}m"
                )

    outlier_indices.discard(0)

    outlier_indices = sorted(list(outlier_indices))
    keep_indices = [i for i in range(n) if i not in outlier_indices]

    return keep_indices, outlier_indices


def get_projection_t(px, py, x1, y1, x2, y2):
    """计算点 P 在有向线段 A->B 上的投影比例 t"""
    dx = x2 - x1
    dy = y2 - y1

    if dx == 0 and dy == 0:
        return None

    return ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)


def find_nearest_map_node(x, y, map_coords):
    """找到距离某个坐标最近的地图节点"""
    nearest_id = None
    nearest_dist = float('inf')

    for pid, (mx, my) in map_coords.items():
        dist = math.hypot(x - mx, y - my)
        if dist < nearest_dist:
            nearest_dist = dist
            nearest_id = pid

    return nearest_id


def find_path_between_nodes(map_points, start_id, goal_id):
    """
    在地图图结构中搜索从 start_id 到 goal_id 的路径。
    使用 Dijkstra，返回节点 id 列表。
    """
    dist = {pid: float('inf') for pid in map_points.keys()}
    prev = {pid: None for pid in map_points.keys()}

    dist[start_id] = 0.0
    heap = [(0.0, start_id)]

    while heap:
        cur_dist, cur_id = heapq.heappop(heap)

        if cur_id == goal_id:
            break

        if cur_dist > dist[cur_id]:
            continue

        for next_id, cost in map_points[cur_id]['neighbors']:
            new_dist = cur_dist + cost

            if new_dist < dist[next_id]:
                dist[next_id] = new_dist
                prev[next_id] = cur_id
                heapq.heappush(heap, (new_dist, next_id))

    if dist[goal_id] == float('inf'):
        print(f"警告：无法从地图节点 {start_id} 找到终点节点 {goal_id}")
        return []

    path = []
    cur = goal_id
    while cur is not None:
        path.append(cur)
        cur = prev[cur]

    path.reverse()
    return path


def point_to_segment_signed_distance(px, py, x1, y1, x2, y2, clamp=True):
    """
    计算点 P(px, py) 到有向线段 A->B 的有符号横向误差。
    约定：沿 A -> B 方向看，左侧为正，右侧为负。
    """
    dx = x2 - x1
    dy = y2 - y1

    if dx == 0 and dy == 0:
        return math.hypot(px - x1, py - y1)

    t = get_projection_t(px, py, x1, y1, x2, y2)

    if clamp:
        t = max(0.0, min(1.0, t))

    proj_x = x1 + t * dx
    proj_y = y1 + t * dy

    dist = math.hypot(px - proj_x, py - proj_y)

    cross = dx * (py - y1) - dy * (px - x1)

    if cross >= 0:
        return dist
    else:
        return -dist


def calc_segment_score_for_points(segment, sample_points):
    """
    计算一组点相对于某条线段的评分。
    返回：
        平均距离 score
        投影在线段内部的点数量 valid_count
    """
    x1, y1, x2, y2 = segment

    if not sample_points:
        return float('inf'), 0

    total_dist = 0.0
    valid_count = 0

    for px, py in sample_points:
        t = get_projection_t(px, py, x1, y1, x2, y2)

        if t is not None and 0.0 <= t <= 1.0:
            valid_count += 1
            signed_error = point_to_segment_signed_distance(
                px, py,
                x1, y1,
                x2, y2,
                clamp=False
            )
        else:
            signed_error = point_to_segment_signed_distance(
                px, py,
                x1, y1,
                x2, y2,
                clamp=True
            )

        total_dist += abs(signed_error)

    score = total_dist / len(sample_points)
    return score, valid_count


def extend_path_at_start_if_needed(
    path_node_ids,
    map_points,
    map_coords,
    traj_east,
    traj_north,
    check_points=20
):
    """检查起点附近是否应该使用 start_node 之前的一段路径"""
    if len(path_node_ids) < 2:
        return path_node_ids

    start_id = path_node_ids[0]
    next_id = path_node_ids[1]

    sample_count = min(check_points, len(traj_east))
    sample_points = list(zip(traj_east[:sample_count], traj_north[:sample_count]))

    if not sample_points:
        return path_node_ids

    x1, y1 = map_coords[start_id]
    x2, y2 = map_coords[next_id]

    current_score, current_valid_count = calc_segment_score_for_points(
        (x1, y1, x2, y2),
        sample_points
    )

    best_prev_id = None
    best_score = current_score
    best_valid_count = current_valid_count

    for neighbor_id, cost in map_points[start_id]['neighbors']:
        if neighbor_id == next_id:
            continue

        px1, py1 = map_coords[neighbor_id]
        px2, py2 = map_coords[start_id]

        score, valid_count = calc_segment_score_for_points(
            (px1, py1, px2, py2),
            sample_points
        )

        if valid_count > best_valid_count or (
            valid_count == best_valid_count and score < best_score
        ):
            best_valid_count = valid_count
            best_score = score
            best_prev_id = neighbor_id

    if best_prev_id is not None:
        print(f"起点路径自动向前扩展：{best_prev_id} -> {start_id}")
        return [best_prev_id] + path_node_ids

    return path_node_ids


def extend_path_at_end_if_needed(
    path_node_ids,
    map_points,
    map_coords,
    traj_east,
    traj_north,
    check_points=20
):
    """检查终点附近是否应该使用 goal_node 后面的一段路径"""
    if len(path_node_ids) < 2:
        return path_node_ids

    prev_id = path_node_ids[-2]
    goal_id = path_node_ids[-1]

    sample_count = min(check_points, len(traj_east))
    sample_points = list(zip(traj_east[-sample_count:], traj_north[-sample_count:]))

    if not sample_points:
        return path_node_ids

    x1, y1 = map_coords[prev_id]
    x2, y2 = map_coords[goal_id]

    current_score, current_valid_count = calc_segment_score_for_points(
        (x1, y1, x2, y2),
        sample_points
    )

    best_next_id = None
    best_score = current_score
    best_valid_count = current_valid_count

    for neighbor_id, cost in map_points[goal_id]['neighbors']:
        if neighbor_id == prev_id:
            continue

        nx1, ny1 = map_coords[goal_id]
        nx2, ny2 = map_coords[neighbor_id]

        score, valid_count = calc_segment_score_for_points(
            (nx1, ny1, nx2, ny2),
            sample_points
        )

        if valid_count > best_valid_count or (
            valid_count == best_valid_count and score < best_score
        ):
            best_valid_count = valid_count
            best_score = score
            best_next_id = neighbor_id

    if best_next_id is not None:
        print(f"终点路径自动向后扩展：{goal_id} -> {best_next_id}")
        return path_node_ids + [best_next_id]

    return path_node_ids


# ============================================================
# 理想连续 APF 规划路径相关函数
# ============================================================

def interpolate_xy_path(raw_xy, resolution=0.5):
    """
    对 xy 路径进行线性插值加密。
    与局部规划器中的 _interpolate_xy_path() 逻辑保持一致。
    """
    if not raw_xy:
        return []

    if len(raw_xy) == 1:
        return raw_xy

    interp_path = [raw_xy[0]]

    for i in range(len(raw_xy) - 1):
        x1, y1 = raw_xy[i]
        x2, y2 = raw_xy[i + 1]

        dx = x2 - x1
        dy = y2 - y1
        seg_len = math.hypot(dx, dy)

        if seg_len < 1e-6:
            continue

        num_steps = int(seg_len / resolution)

        for k in range(1, num_steps + 1):
            ratio = (k * resolution) / seg_len

            if ratio >= 1.0:
                break

            x = x1 + ratio * dx
            y = y1 + ratio * dy
            interp_path.append((x, y))

        interp_path.append((x2, y2))

    return interp_path


def build_ideal_global_interp_path(
    traj_east,
    traj_north,
    map_points,
    map_coords,
    interp_resolution=0.5,
    use_path_extension=True,
    extension_check_points=20
):
    """
    根据实际轨迹起点和终点，在地图中生成理想全局插值路径。

    注意：
    这里只用实际轨迹起终点去匹配地图节点。
    最终理想路径的起点是地图节点路径的第一个点，
    不是实际 GPS 起点。
    """
    if len(traj_east) == 0 or len(traj_north) == 0:
        print("警告：轨迹为空，无法生成理想全局插值路径")
        return [], [], []

    start_node = find_nearest_map_node(
        traj_east[0],
        traj_north[0],
        map_coords
    )

    goal_node = find_nearest_map_node(
        traj_east[-1],
        traj_north[-1],
        map_coords
    )

    print(f"实际起点匹配到的地图起点节点：{start_node}")
    print(f"实际终点匹配到的地图终点节点：{goal_node}")

    path_node_ids = find_path_between_nodes(
        map_points,
        start_node,
        goal_node
    )

    if len(path_node_ids) < 2:
        print("警告：地图节点路径不足，无法生成理想全局插值路径")
        return [], [], path_node_ids

    print(f"初始理想路径节点序列：{path_node_ids}")

    if use_path_extension:
        path_node_ids = extend_path_at_start_if_needed(
            path_node_ids,
            map_points,
            map_coords,
            traj_east,
            traj_north,
            check_points=extension_check_points
        )

        path_node_ids = extend_path_at_end_if_needed(
            path_node_ids,
            map_points,
            map_coords,
            traj_east,
            traj_north,
            check_points=extension_check_points
        )

    print(f"最终理想路径节点序列：{path_node_ids}")

    raw_path_xy = [map_coords[node_id] for node_id in path_node_ids]

    ideal_interp_path_xy = interpolate_xy_path(
        raw_path_xy,
        interp_resolution
    )

    print(
        f"理想全局插值路径生成完成："
        f"原始地图节点数={len(raw_path_xy)}, "
        f"插值后点数={len(ideal_interp_path_xy)}, "
        f"插值分辨率={interp_resolution:.2f} m"
    )

    return ideal_interp_path_xy, raw_path_xy, path_node_ids


def get_apf_lookahead_target_on_path(
    current_xy,
    interp_path_xy,
    lookahead_dist=4.0
):
    """
    根据当前位置，在插值后的理想全局路径上选择 APF 前视目标点。
    """
    if current_xy is None or not interp_path_xy:
        return None, None, None

    cx, cy = current_xy

    nearest_idx = 0
    nearest_dist = float('inf')

    for i, (wx, wy) in enumerate(interp_path_xy):
        dist = math.hypot(wx - cx, wy - cy)

        if dist < nearest_dist:
            nearest_dist = dist
            nearest_idx = i

    target_idx = nearest_idx

    for i in range(nearest_idx, len(interp_path_xy)):
        wx, wy = interp_path_xy[i]
        dist = math.hypot(wx - cx, wy - cy)

        if dist >= lookahead_dist:
            target_idx = i
            break
        else:
            target_idx = i

    target_xy = interp_path_xy[target_idx]

    return target_xy, target_idx, nearest_idx


def build_continuous_ideal_apf_path(
    start_xy,
    ideal_interp_path_xy,
    lookahead_dist=4.0,
    step_size=0.1,
    goal_tolerance=0.3,
    max_iter=20000,
    max_total_length=None
):
    """
    用一个理想小车位置不断向前滚动，生成连续理想 APF 规划路径。

    重要：
    start_xy 应该传入地图路径起点，而不是实际 GPS 起点。
    """
    if start_xy is None or not ideal_interp_path_xy:
        return []

    if step_size <= 0:
        step_size = 0.1

    cx, cy = start_xy
    continuous_path = [(cx, cy)]

    goal_x, goal_y = ideal_interp_path_xy[-1]

    traveled = 0.0
    last_nearest_idx = -1
    stuck_count = 0

    for _ in range(max_iter):
        dist_to_goal = math.hypot(goal_x - cx, goal_y - cy)

        if dist_to_goal < goal_tolerance:
            print(f"连续理想路径到达终点附近，距离终点 {dist_to_goal:.3f} m")
            break

        if max_total_length is not None and traveled >= max_total_length:
            print(f"连续理想路径达到最大长度限制 {max_total_length:.2f} m，停止")
            break

        target_xy, target_idx, nearest_idx = get_apf_lookahead_target_on_path(
            (cx, cy),
            ideal_interp_path_xy,
            lookahead_dist=lookahead_dist
        )

        if target_xy is None:
            print("无法找到 APF 前视目标点，停止")
            break

        tx, ty = target_xy

        dx = tx - cx
        dy = ty - cy
        dist_to_target = math.hypot(dx, dy)

        if dist_to_target < 1e-6:
            print("当前位置与前视目标点重合，停止")
            break

        move_dist = min(step_size, dist_to_target)

        new_cx = cx + dx / dist_to_target * move_dist
        new_cy = cy + dy / dist_to_target * move_dist

        if nearest_idx == last_nearest_idx:
            stuck_count += 1
        else:
            stuck_count = 0
            last_nearest_idx = nearest_idx

        if stuck_count > 500:
            print("连续理想路径疑似停滞，停止")
            break

        cx, cy = new_cx, new_cy
        continuous_path.append((cx, cy))
        traveled += move_dist

    else:
        print(f"警告：连续理想路径达到最大迭代次数 {max_iter}，可能未到达终点")

    print(
        f"连续理想 APF 规划路径生成完成："
        f"点数={len(continuous_path)}, "
        f"前视距离={lookahead_dist:.2f} m, "
        f"步长={step_size:.2f} m, "
        f"累计长度={traveled:.2f} m"
    )

    return continuous_path


def plot_continuous_ideal_path(
    continuous_path,
    show_path_points=False
):
    """绘制连续理想规划路径"""
    if not continuous_path:
        print("没有连续理想规划路径，跳过绘制")
        return

    xs = [p[0] for p in continuous_path]
    ys = [p[1] for p in continuous_path]

    plt.plot(
        xs,
        ys,
        color='orange',
        linewidth=2.4,
        alpha=0.9,
        label='理想规划路径'
    )

    if show_path_points:
        plt.scatter(
            xs,
            ys,
            c='orange',
            s=8,
            alpha=0.5,
            zorder=7,
            label='理想路径采样点'
        )


# ============================================================
# 实际轨迹相对于理想路径的误差计算
# ============================================================

def compute_lateral_errors_to_ideal_path(
    traj_east,
    traj_north,
    ideal_path_xy
):
    """
    计算实际轨迹点相对于连续理想规划路径的有符号横向误差。

    误差定义：
        对每个实际轨迹点，找到连续理想路径中最近的线段；
        沿该理想路径线段方向看，左侧为正，右侧为负。

    参数：
        traj_east, traj_north: 实际轨迹点
        ideal_path_xy: 连续理想规划路径 [(x, y), ...]

    返回：
        lateral_errors: 每个实际轨迹点对应的有符号横向误差
    """
    if len(traj_east) == 0 or len(traj_north) == 0:
        return []

    if not ideal_path_xy or len(ideal_path_xy) < 2:
        print("警告：理想规划路径不足，无法计算相对理想路径误差")
        return []

    # 构造理想路径线段
    ideal_segments = []
    for i in range(len(ideal_path_xy) - 1):
        x1, y1 = ideal_path_xy[i]
        x2, y2 = ideal_path_xy[i + 1]

        if math.hypot(x2 - x1, y2 - y1) < 1e-6:
            continue

        ideal_segments.append((x1, y1, x2, y2))

    if not ideal_segments:
        print("警告：理想规划路径线段为空，无法计算误差")
        return []

    lateral_errors = []

    for px, py in zip(traj_east, traj_north):
        valid_projection_candidates = []
        fallback_candidates = []

        for x1, y1, x2, y2 in ideal_segments:
            t = get_projection_t(px, py, x1, y1, x2, y2)

            if t is not None and 0.0 <= t <= 1.0:
                signed_error = point_to_segment_signed_distance(
                    px, py,
                    x1, y1,
                    x2, y2,
                    clamp=False
                )

                valid_projection_candidates.append(
                    (abs(signed_error), signed_error)
                )
            else:
                signed_error = point_to_segment_signed_distance(
                    px, py,
                    x1, y1,
                    x2, y2,
                    clamp=True
                )

                fallback_candidates.append(
                    (abs(signed_error), signed_error)
                )

        if valid_projection_candidates:
            _, nearest_signed_error = min(
                valid_projection_candidates,
                key=lambda item: item[0]
            )
        else:
            _, nearest_signed_error = min(
                fallback_candidates,
                key=lambda item: item[0]
            )

        lateral_errors.append(nearest_signed_error)

    return lateral_errors


def plot_lateral_error(lateral_errors, csv_file, output_image=None):
    """
    绘制实际轨迹相对于理想规划路径的有符号横向误差图。
    横轴：帧数
    纵轴：有符号横向误差，单位 m
    """
    if not lateral_errors:
        print("没有横向误差数据，跳过横向误差图绘制")
        return

    frames = list(range(len(lateral_errors)))

    plt.figure(figsize=(12, 5))
    plt.plot(frames, lateral_errors, linewidth=1.5)
    plt.scatter(frames, lateral_errors, s=8, alpha=0.6)

    plt.axhline(0, linestyle='--', linewidth=1.0)

    if chinese_font:
        plt.xlabel('帧数', fontproperties=chinese_font)
        plt.ylabel('相对理想路径的有符号横向误差 (米)', fontproperties=chinese_font)
        plt.title('实际轨迹相对理想规划路径的横向误差', fontproperties=chinese_font)
    else:
        plt.xlabel('Frame')
        plt.ylabel('Signed Lateral Error to Ideal Path (m)')
        plt.title('Lateral Error to Ideal Planning Path')

    plt.grid(True, alpha=0.3)

    mean_abs_error = sum(abs(e) for e in lateral_errors) / len(lateral_errors)
    max_left_error = max(lateral_errors)
    max_right_error = min(lateral_errors)
    max_abs_error = max(abs(e) for e in lateral_errors)

    text = (
        f'平均绝对误差: {mean_abs_error:.3f} m\n'
        f'最大左偏: {max_left_error:.3f} m\n'
        f'最大右偏: {max_right_error:.3f} m\n'
        f'最大绝对误差: {max_abs_error:.3f} m'
    )

    plt.text(
        0.02,
        0.95,
        text,
        transform=plt.gca().transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.8),
        fontproperties=chinese_font if chinese_font else None
    )

    if output_image:
        lateral_output = os.path.splitext(output_image)[0] + '_lateral_error.png'
    else:
        lateral_output = os.path.splitext(csv_file)[0] + '_lateral_error.png'

    plt.savefig(lateral_output, dpi=150, bbox_inches='tight')
    print(f"横向误差图已保存至：{lateral_output}")


# ============================================================
# 主绘图函数
# ============================================================

def plot_trajectory_and_map(
    csv_file,
    map_json_path,
    output_image=None
):
    # 1. 读取 GPS 轨迹
    df = pd.read_csv(csv_file)

    if '/fix_latitude' not in df.columns or '/fix_longitude' not in df.columns:
        print("错误：CSV 文件中缺少 /fix_latitude 或 /fix_longitude 列")
        return

    lat = df['/fix_latitude'].values
    lon = df['/fix_longitude'].values

    if len(lat) == 0:
        print("没有轨迹数据点")
        return

    # 以轨迹第一个点为参考原点
    ref_lat, ref_lon = lat[0], lon[0]

    # 转换轨迹坐标
    traj_east, traj_north = [], []
    for i in range(len(lat)):
        e, n = latlon_to_meters(lat[i], lon[i], ref_lat, ref_lon)
        traj_east.append(e)
        traj_north.append(n)

    # ========== 离群点检测与删除 ==========
    keep_indices, outlier_indices = remove_outliers(
        traj_east,
        traj_north,
        max_jump_meters=CONFIG["outlier_max_jump_meters"]
    )

    if outlier_indices:
        print(f"检测到 {len(outlier_indices)} 个离群点，已删除：")
        print(f"{'索引':<6} {'纬度':<12} {'经度':<12} {'东向(m)':<10} {'北向(m)':<10}")
        print("-" * 60)

        for idx in outlier_indices:
            print(
                f"{idx:<6} "
                f"{lat[idx]:<12.8f} "
                f"{lon[idx]:<12.8f} "
                f"{traj_east[idx]:<10.2f} "
                f"{traj_north[idx]:<10.2f}"
            )
    else:
        print("未检测到明显离群点。")

    lat = lat[keep_indices]
    lon = lon[keep_indices]
    traj_east = [traj_east[i] for i in keep_indices]
    traj_north = [traj_north[i] for i in keep_indices]

    if len(traj_east) == 0:
        print("离群点过滤后轨迹为空，无法绘图")
        return

    # 2. 读取地图并转换坐标
    map_points = load_map(map_json_path)

    map_coords = {}
    for pid, p in map_points.items():
        e, n = latlon_to_meters(p['lat'], p['lon'], ref_lat, ref_lon)
        map_coords[pid] = (e, n)

    # ========== 生成理想全局插值路径 ==========
    ideal_interp_path_xy, ideal_raw_path_xy, ideal_path_node_ids = build_ideal_global_interp_path(
        traj_east,
        traj_north,
        map_points,
        map_coords,
        interp_resolution=CONFIG["planning_resolution"],
        use_path_extension=CONFIG["use_path_extension"],
        extension_check_points=CONFIG["path_extension_check_points"]
    )

    # ========== 用理想小车滚动生成连续理想 APF 路径 ==========
    if ideal_raw_path_xy:
        # 理想规划路径起点使用地图路径的第一个点，
        # 而不是实际小车 GPS 起点。
        ideal_start_xy = ideal_raw_path_xy[0]
    else:
        print("警告：理想地图路径为空，退化使用实际起点作为理想路径起点")
        ideal_start_xy = (traj_east[0], traj_north[0])

    continuous_ideal_path = build_continuous_ideal_apf_path(
        start_xy=ideal_start_xy,
        ideal_interp_path_xy=ideal_interp_path_xy,
        lookahead_dist=CONFIG["apf_lookahead_dist"],
        step_size=CONFIG["ideal_vehicle_step_size"],
        goal_tolerance=CONFIG["ideal_goal_tolerance"]
    )

    # ========== 计算实际轨迹相对于理想规划路径的误差 ==========
    lateral_errors = compute_lateral_errors_to_ideal_path(
        traj_east,
        traj_north,
        continuous_ideal_path
    )

    if lateral_errors:
        mean_abs_error = sum(abs(e) for e in lateral_errors) / len(lateral_errors)
        print("实际轨迹相对理想规划路径的有符号横向误差统计：")
        print(f"平均绝对误差：{mean_abs_error:.3f} m")
        print(f"最大左偏误差：{max(lateral_errors):.3f} m")
        print(f"最大右偏误差：{min(lateral_errors):.3f} m")
        print(f"最大绝对误差：{max(abs(e) for e in lateral_errors):.3f} m")

        plot_lateral_error(lateral_errors, csv_file, output_image)

    # 3. 创建轨迹地图图形
    plt.figure(figsize=(12, 10))

    # 3.1 绘制地图连接线
    for pid, p in map_points.items():
        x1, y1 = map_coords[pid]

        for nid, cost in p['neighbors']:
            if pid < nid:
                x2, y2 = map_coords[nid]

                plt.plot(
                    [x1, x2],
                    [y1, y2],
                    'black',
                    linewidth=1.5,
                    alpha=0.8
                )

                mx = (x1 + x2) / 2
                my = (y1 + y2) / 2
                dist_m = cost * 1000

                plt.text(
                    mx,
                    my,
                    f'{dist_m:.0f}m',
                    fontsize=7,
                    ha='center',
                    va='center',
                    bbox=dict(
                        boxstyle='round,pad=0.2',
                        facecolor='white',
                        alpha=0.6
                    )
                )

    # 3.2 根据开关绘制连续理想规划路径
    if CONFIG["show_ideal_path"]:
        plot_continuous_ideal_path(
            continuous_ideal_path,
            show_path_points=CONFIG["show_ideal_path_points"]
        )

    # 3.3 绘制地图节点
    first_node = True
    for pid, (x, y) in map_coords.items():
        plt.scatter(
            x,
            y,
            s=80,
            c='blue',
            edgecolors='black',
            zorder=5,
            label='地图点' if first_node else ""
        )
        first_node = False

        plt.annotate(
            str(pid),
            (x, y),
            textcoords="offset points",
            xytext=(0, 5),
            ha='center',
            fontsize=8,
            color='white',
            fontweight='bold',
            bbox=dict(
                boxstyle='circle,pad=0.2',
                facecolor='blue',
                alpha=0.8
            )
        )

    # 3.4 绘制实际轨迹
    plt.scatter(
        traj_east,
        traj_north,
        c='red',
        s=10,
        alpha=0.7,
        label='实际轨迹点'
    )

    # 3.5 标记实际起点和实际终点
    plt.scatter(
        traj_east[0],
        traj_north[0],
        c='green',
        s=120,
        marker='o',
        label='实际起点',
        edgecolors='black',
        zorder=6
    )

    plt.scatter(
        traj_east[-1],
        traj_north[-1],
        c='red',
        s=120,
        marker='s',
        label='实际终点',
        edgecolors='black',
        zorder=6
    )

    # 4. 图形装饰
    if chinese_font:
        plt.xlabel('东向位移 (米)', fontproperties=chinese_font)
        plt.ylabel('北向位移 (米)', fontproperties=chinese_font)
        plt.title('GPS 轨迹、地图与连续理想规划路径叠加', fontproperties=chinese_font)
        plt.legend(prop=chinese_font, loc='best')
    else:
        plt.xlabel('East displacement (m)')
        plt.ylabel('North displacement (m)')
        plt.title('GPS Trajectory, Map and Continuous Ideal Planning Path')
        plt.legend(loc='best')

    plt.grid(True, alpha=0.3)
    plt.axis('equal')

    # 5. 自动调整显示范围
    all_x = list(traj_east)
    all_y = list(traj_north)

    if continuous_ideal_path:
        all_x += [p[0] for p in continuous_ideal_path]
        all_y += [p[1] for p in continuous_ideal_path]

    if all_x and all_y:
        margin_x = max(5, (max(all_x) - min(all_x)) * 0.05)
        margin_y = max(5, (max(all_y) - min(all_y)) * 0.05)

        plt.xlim(min(all_x) - margin_x, max(all_x) + margin_x)
        plt.ylim(min(all_y) - margin_y, max(all_y) + margin_y)

    # 6. 保存轨迹地图图
    if output_image:
        plt.savefig(output_image, dpi=150, bbox_inches='tight')
        print(f"图已保存至：{output_image}")
    else:
        default_output = os.path.splitext(csv_file)[0] + '_with_map.png'
        plt.savefig(default_output, dpi=150, bbox_inches='tight')
        print(f"图已保存至：{default_output}")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description='绘制 GPS 轨迹、地图与连续理想规划路径叠加图')

    parser.add_argument(
        'csv_file',
        help='输入的 CSV 文件路径'
    )

    parser.add_argument(
        '-m',
        '--map',
        default='~/lhdros2_ws/map_data.json',
        help='地图 JSON 文件路径，默认 ~/lhdros2_ws/map_data.json'
    )

    parser.add_argument(
        '-o',
        '--output',
        help='输出图片文件路径，可选',
        default=None
    )

    args = parser.parse_args()

    csv_file = os.path.expanduser(args.csv_file)
    map_file = os.path.expanduser(args.map)

    if not os.path.exists(csv_file):
        print(f"错误：文件 {csv_file} 不存在")
        return

    if not os.path.exists(map_file):
        print(f"警告：地图文件 {map_file} 不存在，将只显示轨迹")
        print("请确保地图文件存在。")
        return

    plot_trajectory_and_map(
        csv_file,
        map_file,
        args.output
    )


if __name__ == '__main__':
    main()