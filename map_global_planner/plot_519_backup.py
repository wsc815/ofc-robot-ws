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

# ========== 中文字体配置 ==========
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if os.path.exists(FONT_PATH):
    chinese_font = FontProperties(fname=FONT_PATH)
else:
    chinese_font = None
    print("警告：未找到中文字体文件，将使用默认字体，中文可能无法显示")


def latlon_to_meters(lat, lon, ref_lat, ref_lon):
    """将经纬度转换为相对于参考点的东向和北向位移（米）"""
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
    极简版离群点检测：
    1. 删除明显解析错误点
    2. 删除相邻点之间跳变超过 max_jump_meters 的中间点
    3. 专门判断终点是否相对前面连续轨迹发生大跳变
    """
    n = len(traj_east)
    if n <= 3:
        return list(range(n)), []

    outlier_indices = set()

    # 第一轮：先标记明显的解析错误
    for i in range(n):
        if abs(traj_east[i]) > 10000 or abs(traj_north[i]) > 10000:
            outlier_indices.add(i)
            print(f"标记解析错误点 {i}: 东向={traj_east[i]:.2f}m, 北向={traj_north[i]:.2f}m")

    # 第二轮：检测相邻点跳变
    # 注意：这里不直接处理最后一个点，最后单独判断终点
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

            # 如果当前点和前后都不连续，认为当前点是跳变点
            if dist_to_next_next > max_jump_meters * 0.5:
                outlier_indices.add(i)
                print(f"标记跳变点 {i}: 与前点距离 {dist:.2f}m")
            else:
                outlier_indices.add(i - 1)
                print(f"标记跳变点 {i - 1}: 与后点距离 {dist:.2f}m")

        i += 1

    # 第三轮：专门判断终点是否是离群点
    # 思路：
    # 找到终点前面最近的若干个有效点，
    # 如果终点距离最后一个有效点很远，
    # 且终点也偏离前面连续轨迹的整体趋势，就认为终点是离群点。
    end_idx = n - 1

    if end_idx not in outlier_indices:
        # 找终点前面的有效点
        valid_before = [
            idx for idx in range(0, end_idx)
            if idx not in outlier_indices
        ]

        if len(valid_before) >= 3:
            last_valid = valid_before[-1]
            prev_valid = valid_before[-2]
            prev_prev_valid = valid_before[-3]

            # 终点与最后一个有效点的距离
            dist_end_to_last = math.hypot(
                traj_east[end_idx] - traj_east[last_valid],
                traj_north[end_idx] - traj_north[last_valid]
            )

            # 前面连续轨迹的最近两段距离
            dist_last_to_prev = math.hypot(
                traj_east[last_valid] - traj_east[prev_valid],
                traj_north[last_valid] - traj_north[prev_valid]
            )

            dist_prev_to_prev_prev = math.hypot(
                traj_east[prev_valid] - traj_east[prev_prev_valid],
                traj_north[prev_valid] - traj_north[prev_prev_valid]
            )

            # 前面轨迹的典型点间距
            typical_step = max(
                0.1,
                (dist_last_to_prev + dist_prev_to_prev_prev) / 2.0
            )

            # 终点跳变判据
            # 条件1：终点距离最后一个有效点超过 max_jump_meters
            # 条件2：终点跳变距离明显大于前面正常点间距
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

    # 强制保留起点，但不再强制保留终点
    outlier_indices.discard(0)

    outlier_indices = sorted(list(outlier_indices))
    keep_indices = [i for i in range(n) if i not in outlier_indices]

    return keep_indices, outlier_indices

def point_to_segment_distance(px, py, x1, y1, x2, y2):
    """
    计算点 P(px, py) 到线段 AB(x1,y1)-(x2,y2) 的最短距离，单位：米
    保留这个函数，不影响原来的无符号距离计算逻辑。
    """
    dx = x2 - x1
    dy = y2 - y1

    if dx == 0 and dy == 0:
        return math.hypot(px - x1, py - y1)

    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))

    proj_x = x1 + t * dx
    proj_y = y1 + t * dy

    return math.hypot(px - proj_x, py - proj_y)


# ========== 有符号横向误差相关函数 ==========

def get_projection_t(px, py, x1, y1, x2, y2):
    """
    计算点 P 在有向线段 A->B 上的投影比例 t。

    t 在 [0, 1] 内：投影点落在线段内部
    t < 0：投影点落在 A 点之前
    t > 1：投影点落在 B 点之后
    """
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
    使用 Dijkstra，返回节点 id 列表，例如 [27, 28, 29, 30, 31, 32]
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

    约定：
    沿 A -> B 方向看，
    左侧为正，
    右侧为负。

    clamp=True：
        投影点会被限制在线段内，作为兜底距离。
    clamp=False：
        不限制投影点，通常只在 t 位于 [0, 1] 时使用。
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

    # 叉乘判断左右
    # cross > 0：点在 A->B 左侧
    # cross < 0：点在 A->B 右侧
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
    """
    检查起点附近是否应该使用 start_node 之前的一段路径。

    例如当前路径是：
        [27, 28, 29, 30, 31, 32]

    如果起点附近轨迹点更适合投影到 26->27，
    则扩展为：
        [26, 27, 28, 29, 30, 31, 32]
    """
    if len(path_node_ids) < 2:
        return path_node_ids

    start_id = path_node_ids[0]
    next_id = path_node_ids[1]

    sample_count = min(check_points, len(traj_east))
    sample_points = list(zip(traj_east[:sample_count], traj_north[:sample_count]))

    if not sample_points:
        return path_node_ids

    # 当前第一段 start -> next
    x1, y1 = map_coords[start_id]
    x2, y2 = map_coords[next_id]

    current_score, current_valid_count = calc_segment_score_for_points(
        (x1, y1, x2, y2),
        sample_points
    )

    best_prev_id = None
    best_score = current_score
    best_valid_count = current_valid_count

    # 检查 start_id 的其他邻居，看看是否存在更合理的上一段 prev -> start
    for neighbor_id, cost in map_points[start_id]['neighbors']:
        if neighbor_id == next_id:
            continue

        px1, py1 = map_coords[neighbor_id]
        px2, py2 = map_coords[start_id]

        score, valid_count = calc_segment_score_for_points(
            (px1, py1, px2, py2),
            sample_points
        )

        # 优先选择投影在线段内部的点更多的线段；
        # 如果有效投影数量相同，再选择平均距离更小的线段。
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
    """
    检查终点附近是否应该使用 goal_node 后面的一段路径。

    例如当前路径是：
        [27, 28, 29, 30, 31, 32]

    如果终点附近轨迹点更适合投影到 32->33，
    则扩展为：
        [27, 28, 29, 30, 31, 32, 33]
    """
    if len(path_node_ids) < 2:
        return path_node_ids

    prev_id = path_node_ids[-2]
    goal_id = path_node_ids[-1]

    sample_count = min(check_points, len(traj_east))
    sample_points = list(zip(traj_east[-sample_count:], traj_north[-sample_count:]))

    if not sample_points:
        return path_node_ids

    # 当前最后一段 prev -> goal
    x1, y1 = map_coords[prev_id]
    x2, y2 = map_coords[goal_id]

    current_score, current_valid_count = calc_segment_score_for_points(
        (x1, y1, x2, y2),
        sample_points
    )

    best_next_id = None
    best_score = current_score
    best_valid_count = current_valid_count

    # 检查 goal_id 的其他邻居，看看是否存在更合理的后一段 goal -> next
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


def compute_lateral_errors_signed_by_start_to_end(
    traj_east,
    traj_north,
    map_points,
    map_coords
):
    """
    按照 起点 -> 终点 的路径方向计算有符号横向误差。

    横向误差定义：
    从起点向终点方向看，
    路径左侧为正，
    路径右侧为负。

    改进点：
    1. 起点附近如果更适合投影到起点节点之前的线段，例如 26->27，
       会自动把路径从 [27, 28, ...] 扩展成 [26, 27, 28, ...]。
    2. 终点附近如果更适合投影到终点节点之后的线段，也会自动扩展。
    3. 每个轨迹点优先投影到“垂足落在线段内部”的最近线段；
       只有当所有线段都无法提供有效垂足时，才退化为端点距离。
    """
    if len(traj_east) == 0:
        return []

    # 1. 找到轨迹起点和终点最近的地图节点
    start_node = find_nearest_map_node(traj_east[0], traj_north[0], map_coords)
    goal_node = find_nearest_map_node(traj_east[-1], traj_north[-1], map_coords)

    print(f"轨迹起点最近地图节点：{start_node}")
    print(f"轨迹终点最近地图节点：{goal_node}")

    # 2. 在地图中搜索 start_node -> goal_node 的路径
    path_node_ids = find_path_between_nodes(map_points, start_node, goal_node)

    if len(path_node_ids) < 2:
        print("警告：起点到终点的地图路径不足，无法计算有符号横向误差")
        return []

    print(f"初始用于计算横向误差的有向路径：{path_node_ids}")

    # 3. 根据起点附近轨迹点，判断是否需要向前扩展一段
    path_node_ids = extend_path_at_start_if_needed(
        path_node_ids,
        map_points,
        map_coords,
        traj_east,
        traj_north,
        check_points=20
    )

    # 4. 根据终点附近轨迹点，判断是否需要向后扩展一段
    path_node_ids = extend_path_at_end_if_needed(
        path_node_ids,
        map_points,
        map_coords,
        traj_east,
        traj_north,
        check_points=20
    )

    print(f"最终用于计算横向误差的有向路径：{path_node_ids}")

    # 5. 把节点路径转换为有向线段
    directed_segments = []

    for i in range(len(path_node_ids) - 1):
        id1 = path_node_ids[i]
        id2 = path_node_ids[i + 1]

        x1, y1 = map_coords[id1]
        x2, y2 = map_coords[id2]

        directed_segments.append((x1, y1, x2, y2, id1, id2))

    # 6. 对每个轨迹点计算横向误差
    lateral_errors = []

    for px, py in zip(traj_east, traj_north):

        valid_projection_candidates = []
        fallback_candidates = []

        for x1, y1, x2, y2, id1, id2 in directed_segments:
            t = get_projection_t(px, py, x1, y1, x2, y2)

            # 情况 A：投影点落在线段内部，优先使用真正垂直距离
            if t is not None and 0.0 <= t <= 1.0:
                signed_error = point_to_segment_signed_distance(
                    px, py,
                    x1, y1,
                    x2, y2,
                    clamp=False
                )

                valid_projection_candidates.append(
                    (abs(signed_error), signed_error, id1, id2)
                )

            # 情况 B：投影点不在线段内部，只作为兜底候选
            else:
                signed_error = point_to_segment_signed_distance(
                    px, py,
                    x1, y1,
                    x2, y2,
                    clamp=True
                )

                fallback_candidates.append(
                    (abs(signed_error), signed_error, id1, id2)
                )

        # 优先选择垂足在线段内部的线段
        if valid_projection_candidates:
            _, nearest_signed_error, nearest_id1, nearest_id2 = min(
                valid_projection_candidates,
                key=lambda item: item[0]
            )
        else:
            # 只有所有线段都没有有效垂足时，才使用端点距离兜底
            _, nearest_signed_error, nearest_id1, nearest_id2 = min(
                fallback_candidates,
                key=lambda item: item[0]
            )

        lateral_errors.append(nearest_signed_error)

    return lateral_errors


def plot_lateral_error(lateral_errors, csv_file, output_image=None):
    """
    绘制有符号横向误差图。
    横轴：帧数
    纵轴：有符号横向误差，单位米

    正值：从起点到终点方向看，轨迹点在路径左侧
    负值：从起点到终点方向看，轨迹点在路径右侧
    """
    if not lateral_errors:
        print("没有横向误差数据，跳过横向误差图绘制")
        return

    frames = list(range(len(lateral_errors)))

    plt.figure(figsize=(12, 5))
    plt.plot(frames, lateral_errors, linewidth=1.5)
    plt.scatter(frames, lateral_errors, s=8, alpha=0.6)

    # 0误差参考线
    plt.axhline(0, linestyle='--', linewidth=1.0)

    if chinese_font:
        plt.xlabel('帧数', fontproperties=chinese_font)
        plt.ylabel('有符号横向误差 (米)', fontproperties=chinese_font)
        plt.title('有符号横向误差随帧数变化', fontproperties=chinese_font)
    else:
        plt.xlabel('Frame')
        plt.ylabel('Signed Lateral Error (m)')
        plt.title('Signed Lateral Error over Frames')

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

    # 注意：这里不要 plt.show()
    # 否则会阻塞后面的轨迹地图图绘制
    # 统一在 plot_trajectory_and_map() 最后 plt.show()


# ========== 主绘图函数：保留原来的地图与轨迹显示功能 ==========

def plot_trajectory_and_map(csv_file, map_json_path, output_image=None):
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
    keep_indices, outlier_indices = remove_outliers(traj_east, traj_north)

    # 打印被删除的点信息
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

    # 过滤数据
    lat = lat[keep_indices]
    lon = lon[keep_indices]
    traj_east = [traj_east[i] for i in keep_indices]
    traj_north = [traj_north[i] for i in keep_indices]
    # ============================================

    # 2. 读取地图并转换坐标（使用相同的参考点）
    map_points = load_map(map_json_path)

    map_coords = {}
    for pid, p in map_points.items():
        e, n = latlon_to_meters(p['lat'], p['lon'], ref_lat, ref_lon)
        map_coords[pid] = (e, n)

    # ========== 计算并绘制有符号横向误差 ==========
    lateral_errors = compute_lateral_errors_signed_by_start_to_end(
        traj_east,
        traj_north,
        map_points,
        map_coords
    )

    if lateral_errors:
        mean_abs_error = sum(abs(e) for e in lateral_errors) / len(lateral_errors)
        print("有符号横向误差统计：")
        print(f"平均绝对误差：{mean_abs_error:.3f} m")
        print(f"最大左偏误差：{max(lateral_errors):.3f} m")
        print(f"最大右偏误差：{min(lateral_errors):.3f} m")
        print(f"最大绝对误差：{max(abs(e) for e in lateral_errors):.3f} m")

        plot_lateral_error(lateral_errors, csv_file, output_image)
    # ============================================

    # 3. 创建原来的轨迹地图图形
    plt.figure(figsize=(12, 10))

    # 3.1 绘制地图连接线（黑色）
    for pid, p in map_points.items():
        x1, y1 = map_coords[pid]

        for nid, cost in p['neighbors']:
            if pid < nid:  # 避免重复绘制
                x2, y2 = map_coords[nid]

                plt.plot(
                    [x1, x2],
                    [y1, y2],
                    'black',
                    linewidth=1.5,
                    alpha=0.8
                )

                # 在连线中点显示距离（米）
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

    # 3.2 绘制地图节点（蓝色圆点，带白色 ID）
    for pid, (x, y) in map_coords.items():
        plt.scatter(
            x,
            y,
            s=80,
            c='blue',
            edgecolors='black',
            zorder=5,
            label='地图点' if pid == list(map_coords.keys())[0] else ""
        )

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

    # 3.3 绘制轨迹（仅红色散点，不要连线）
    plt.scatter(
        traj_east,
        traj_north,
        c='red',
        s=10,
        alpha=0.7,
        label='轨迹点'
    )

    # 3.4 标记起点和终点
    plt.scatter(
        traj_east[0],
        traj_north[0],
        c='green',
        s=120,
        marker='o',
        label='起点',
        edgecolors='black',
        zorder=6
    )

    plt.scatter(
        traj_east[-1],
        traj_north[-1],
        c='red',
        s=120,
        marker='s',
        label='终点',
        edgecolors='black',
        zorder=6
    )

    # 4. 图形装饰
    if chinese_font:
        plt.xlabel('东向位移 (米)', fontproperties=chinese_font)
        plt.ylabel('北向位移 (米)', fontproperties=chinese_font)
        plt.title('GPS 轨迹与地图叠加', fontproperties=chinese_font)
        plt.legend(prop=chinese_font, loc='best')
    else:
        plt.xlabel('East displacement (m)')
        plt.ylabel('North displacement (m)')
        plt.title('GPS Trajectory with Map')
        plt.legend(loc='best')

    plt.grid(True, alpha=0.3)
    plt.axis('equal')

    # 使所有轨迹点可见
    all_x = traj_east
    all_y = traj_north

    margin = max(5, (max(all_x) - min(all_x)) * 0.05) if all_x else 10

    plt.xlim(min(all_x) - margin, max(all_x) + margin)
    plt.ylim(min(all_y) - margin, max(all_y) + margin)

    # 保存原来的轨迹地图图
    if output_image:
        plt.savefig(output_image, dpi=150, bbox_inches='tight')
        print(f"图已保存至：{output_image}")
    else:
        default_output = os.path.splitext(csv_file)[0] + '_with_map.png'
        plt.savefig(default_output, dpi=150, bbox_inches='tight')
        print(f"图已保存至：{default_output}")

    # 最后统一显示所有图片
    # 这样横向误差图和轨迹地图图会同时显示
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='绘制 GPS 轨迹与地图叠加图')

    parser.add_argument(
        'csv_file',
        help='输入的 CSV 文件路径'
    )

    parser.add_argument(
        '-m',
        '--map',
        default='~/lhdros2_ws/map_data.json',
        help='地图 JSON 文件路径（默认 ~/lhdros2_ws/map_data.json）'
    )

    parser.add_argument(
        '-o',
        '--output',
        help='输出图片文件路径（可选）',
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

    plot_trajectory_and_map(csv_file, map_file, args.output)


if __name__ == '__main__':
    main()