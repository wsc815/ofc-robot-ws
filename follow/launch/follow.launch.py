#!/usr/bin/env python3

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import TimerAction
from ament_index_python.packages import get_package_share_directory
import os
from launch.actions import TimerAction, ExecuteProcess

def generate_launch_description():
    # 获取包的share目录路径
    follow_pkg_path = get_package_share_directory('follow')
    rviz_config_path = os.path.join(follow_pkg_path, 'config', 'follow.rviz')
    
    # 1. RealSense相机节点
    realsense_node = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        name='camera',          # 节点名
        output='screen',
        emulate_tty=True,
        parameters=[{
            'enable_color': True,
            'enable_depth': True,
            'align_depth.enable': True,
            'enable_sync': True,
            'enable_infra1': False,   # 关闭红外流1
            'enable_infra2': False,   # 关闭红外流2
            # 设置彩色流配置：640x480 @ 60fps
            'rgb_camera.color_profile': '640x480x60',
            # 设置深度流配置：640x480 @ 60fps
            'depth_module.depth_profile': '640x480x60',
        }]
    )

    bridge_node = Node(
        package='control_pkg',
        executable='bridge_node',
        name='bridge_node',
        output='screen',
        parameters=[{
            'port': '/dev/ttyCAN',
        }]
    )
    

        # 2. YOLO检测节点 - 使用ExecuteProcess直接调用python脚本
    #follow_script_path = '/home/ubuntu/lhdros2_ws/src/follow/follow/follow_node.py'
    follow_script_path = '/home/ubuntu/lhdros2_ws/src/follow/follow/follow.py'
    follow_node = TimerAction(
        period=3.0,
        actions=[
            ExecuteProcess(
                cmd=['python', follow_script_path],
                output='screen',
                    additional_env={
                    'PYTHONUNBUFFERED': '1',
                    'PATH': '/home/ubuntu/miniconda3/envs/lw_torch271_py310/bin:' + os.environ.get('PATH', ''),
                    'LD_LIBRARY_PATH': '/home/ubuntu/miniconda3/envs/lw_torch271_py310/lib:' + os.environ.get('LD_LIBRARY_PATH', ''),
                },
                shell=True,
            )
        ]
    )
    
    # # 3. RViz2节点 - 使用包内的配置文件
    # rviz_node = TimerAction(
    #     period=5.0,
    #     actions=[
    #         Node(
    #             package='rviz2',
    #             executable='rviz2',
    #             name='rviz2',
    #             output='screen',
    #             arguments=['-d', rviz_config_path],
    #             emulate_tty=True,
    #         )
    #     ]
    # )
    
    return LaunchDescription([
        realsense_node,
        bridge_node,
        follow_node,
        # rviz_node
    ])