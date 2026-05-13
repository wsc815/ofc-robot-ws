#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import csv
import argparse
from rclpy.serialization import deserialize_message
import rosbag2_py
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Float64, Int8

# 消息类型映射
MSG_TYPES = {
    'sensor_msgs/msg/NavSatFix': (NavSatFix, ['latitude', 'longitude', 'altitude']),
    'std_msgs/msg/Float64': (Float64, ['data']),
    'std_msgs/msg/Int8': (Int8, ['data']),
}

def bag_to_csv(bag_path, csv_file, topics_str, storage_id='sqlite3'):
    """
    将 bag 中指定话题的消息导出为 CSV
    :param bag_path: bag 文件夹路径
    :param csv_file: 输出 CSV 文件名
    :param topics_str: 话题字符串（空格分隔），例如 "/fix /heading /gps_accuracy"
    :param storage_id: 存储格式，'sqlite3' 或 'mcap'
    """
    topics = topics_str.split()
    # 打开 bag
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id=storage_id)
    converter_options = rosbag2_py.ConverterOptions('', '')
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    # 获取所有话题类型
    topic_types = reader.get_all_topics_and_types()
    type_map = {t.name: t.type for t in topic_types}

    # 检查每个话题是否存在
    for topic in topics:
        if topic not in type_map:
            print(f'警告：话题 {topic} 不存在于 bag 中', file=sys.stderr)

    # 准备 CSV 文件
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)

        # 构建表头：时间戳 + 每个话题的字段
        header = ['timestamp_ns']
        for topic in topics:
            msg_type = type_map.get(topic)
            if msg_type in MSG_TYPES:
                _, fields = MSG_TYPES[msg_type]
                for field in fields:
                    header.append(f'{topic}_{field}')
            else:
                # 未知类型，记录原始数据
                header.append(f'{topic}_raw')
        writer.writerow(header)

        # 遍历所有消息
        while reader.has_next():
            topic, data, timestamp = reader.read_next()
            if topic not in topics:
                continue

            # 确定当前话题在 topics 列表中的位置
            idx = topics.index(topic)
            row = [None] * len(header)
            row[0] = timestamp

            msg_type = type_map.get(topic)
            if msg_type in MSG_TYPES:
                msg_class, fields = MSG_TYPES[msg_type]
                msg = deserialize_message(data, msg_class)
                # 计算该话题字段在 CSV 中的起始列（跳过时间戳和之前的话题字段）
                col_start = 1
                for prev_topic in topics[:idx]:
                    prev_type = type_map.get(prev_topic)
                    if prev_type in MSG_TYPES:
                        col_start += len(MSG_TYPES[prev_type][1])
                    else:
                        col_start += 1
                for i, field in enumerate(fields):
                    row[col_start + i] = getattr(msg, field)
            else:
                # 未知类型，直接保存原始数据（十六进制）
                col_start = 1
                for prev_topic in topics[:idx]:
                    prev_type = type_map.get(prev_topic)
                    if prev_type in MSG_TYPES:
                        col_start += len(MSG_TYPES[prev_type][1])
                    else:
                        col_start += 1
                row[col_start] = data.hex()

            writer.writerow(row)

    print(f'CSV 导出完成：{csv_file}')

def main():
    parser = argparse.ArgumentParser(description='将 ROS2 bag 转换为 CSV')
    parser.add_argument('bag_path', help='bag 文件夹路径')
    parser.add_argument('csv_file', help='输出 CSV 文件路径')
    parser.add_argument('-t', '--topics', required=True, help='要导出的话题，空格分隔，用引号括起')
    parser.add_argument('--storage', default='sqlite3', choices=['sqlite3', 'mcap'],
                        help='bag 存储格式（默认 sqlite3）')
    args = parser.parse_args()

    bag_to_csv(args.bag_path, args.csv_file, args.topics, args.storage)

if __name__ == '__main__':
    main()