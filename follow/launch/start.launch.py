#!/usr/bin/env python3
import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import (
    IncludeLaunchDescription,
    DeclareLaunchArgument,
    TimerAction,
    ExecuteProcess
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # ====================== 包路径 ======================
    follow_pkg_path = get_package_share_directory('follow')
    rviz_config_path = os.path.join(follow_pkg_path, 'config', 'avoid.rviz')

    # ====================== 启动参数 ======================
    rviz_config_arg = DeclareLaunchArgument(
        'rviz_config',
        default_value=rviz_config_path,
        description='RViz config file'
    )

    # ====================== 1. RealSense 相机 ======================
    realsense_node = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        name='camera',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'enable_color': True,
            'enable_depth': True,
            'align_depth.enable': True,
            'enable_sync': True,
            'enable_infra1': False,
            'enable_infra2': False,
            'rgb_camera.color_profile': '640x480x30',
            'depth_module.depth_profile': '640x480x30',
            'pointcloud.enable': True
        }]
    )

    # ====================== 跟随节点 YOLO+LiteTrack ======================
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

    # ====================== APF 避障节点 ======================
    obstacle_avoid_node = Node(
        package='follow',
        executable='obstacle_avoid',
        name='obstacle_avoidance_node',
        output='screen',
    )

    # ====================== 速度融合节点 combine_vel ======================
    combine_vel_node = Node(
        package='follow',
        executable='combine_vel',
        name='combine_vel',
        output='screen',
    )

    # ====================== 底盘桥接节点 ======================
    bridge_node = Node(
        package='control_pkg',
        executable='bridge_node',
        name='bridge_node',
        output='screen',
        parameters=[{
            'port': '/dev/ttyCAN',
        }]
    )







    # ====================== 6. RViz ======================
    # rviz_node = TimerAction(
    #     period=5.0,
    #     actions=[
    #         Node(
    #             package='rviz2',
    #             executable='rviz2',
    #             name='rviz2',
    #             output='screen',
    #             arguments=['-d', LaunchConfiguration('rviz_config')],
    #         )
    #     ]
    # )

    # ====================== 全部启动 ======================
    return LaunchDescription([
        rviz_config_arg,
        realsense_node,
        bridge_node,
        obstacle_avoid_node,
        combine_vel_node,  
        follow_node,
        # rviz_node
    ])