import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    # 1. 找到RealSense包的路径
    realsense_pkg_share = FindPackageShare('realsense2_camera')
    realsense_launch_path = PathJoinSubstitution(
        [realsense_pkg_share, 'launch', 'rs_launch.py']
    )

    # 2. 找到你的follow包和RViz配置
    follow_pkg_share = FindPackageShare('follow')
    default_rviz_config = PathJoinSubstitution(
        [follow_pkg_share, 'config', 'avoid.rviz']
    )

    # 3. 声明Launch参数
    rviz_config_arg = DeclareLaunchArgument(
        'rviz_config',
        default_value=default_rviz_config,
        description='RViz配置文件路径'
    )

    # 4. 启动RealSense相机驱动（核心！自动开启点云和对齐）
    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(realsense_launch_path),
        launch_arguments={
            'pointcloud.enable': 'true',       # 开启点云
            'align_depth.enable': 'true',      # 开启深度-彩色对齐
            'depth_module.profile': '640x480x30',  # 分辨率和帧率（可选）
            'rgb_camera.profile': '640x480x30',
        }.items()
    )

    # 5. 启动你的避障节点
    obstacle_avoid_node = Node(
        package='follow',
        executable='obstacle_avoid',
        name='obstacle_avoidance_node',
        output='screen',
        parameters=[{
            # 可以在这里直接覆盖节点参数
            'voxel_size': 0.05,
            'ransac_dist_thresh': 0.05,
        }]
    )

    # 6. 启动RViz2
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', LaunchConfiguration('rviz_config')]
    )

    # 7. 组合所有动作
    return LaunchDescription([
        rviz_config_arg,
        realsense_launch,
        obstacle_avoid_node,
        rviz_node
    ])