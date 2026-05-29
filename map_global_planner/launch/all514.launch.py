import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # ====================== RealSense 包路径 ======================
    realsense_pkg_share = FindPackageShare('realsense2_camera')
    realsense_launch_path = PathJoinSubstitution(
        [realsense_pkg_share, 'launch', 'rs_launch.py']
    )

    # ====================== 包路径 ======================
    local_planner_pkg_path = get_package_share_directory('local_planner')
    rviz_config_path = os.path.join(local_planner_pkg_path, 'config', 'orfd.rviz')

    # ====================== 启动参数 ======================
    rviz_config_arg = DeclareLaunchArgument(
        'rviz_config',
        default_value=rviz_config_path,
        description='RViz config file'
    )

    # ====================== RealSense ROS2 驱动 ======================
    # ROS订阅版 realsense_costmap.py 需要订阅 RealSense 发布的图像话题，
    # 所以这里必须启动 realsense2_camera。
    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(realsense_launch_path),
        launch_arguments={
            'pointcloud.enable': 'false',
            'align_depth.enable': 'true',
            'depth_module.profile': '640x480x30',
            'rgb_camera.profile': '640x480x30',

            # 'spatial_filter.enable': 'true',
            # 'temporal_filter.enable': 'true',
            # 'hole_filling_filter.enable': 'true',

            # 'rgb_camera.enable_auto_exposure': 'false',
            # 'rgb_camera.exposure': '300',
            # 'rgb_camera.enable_auto_white_balance': 'false',
            # 'rgb_camera.white_balance': '4600',
            # 'depth_module.visual_preset': '3',
        }.items()
    )
    # ====================== 静态TF: base_link -> camera_link ======================
    base_to_camera_tf_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='base_to_camera_link_tf',
        arguments=[
            '0.30', '0', '0.675',
            '0', '0.1974', '0',
            'base_link',
            'camera_link'
        ],
        output='screen'
    )

    # ====================== GPS 驱动节点 ======================
    # 按你的要求：gps_publish 保持注释，不动。
    # gps_publish_node = Node(
    #     package='map_global_planner',
    #     executable='gps_publish',
    #     name='gps_publish',
    #     output='screen',
    #     parameters=[{'port': '/dev/ttyGPS'}]
    # )

    # ====================== 全局规划节点 ======================
    path_planner_node = Node(
        package='map_global_planner',
        executable='path_planner',
        name='path_planner',
        output='screen'
    )

    # ====================== ORFD ROS订阅版代价地图节点 ======================
    # 它订阅 RealSense ROS 图像话题，并发布：
    #   /orfd/overlay_image
    #   /orfd/prob_map
    #   /costmap
    orfd_costmap_node = ExecuteProcess(
        cmd=[
            'bash',
            '-lc',
            (
                'cd /home/ubuntu/lhdros2_ws/src/Off-Road-Freespace-Detection-main && '
                '/home/ubuntu/miniconda3/envs/orfd_py310_run/bin/python '
                'realsense_costmap.py'
            )
        ],
        output='screen',
        emulate_tty=True,
        additional_env={
            'PYTHONUNBUFFERED': '1'
        }
    )

    # ====================== 规划层 local_planner ======================
    local_planner_node = Node(
        package='local_planner',
        executable='local_planner',
        name='local_planner',
        output='screen',
    )

    # ====================== 控制层 control ======================
    control_node = Node(
        package='local_planner',
        executable='control',
        name='control',
        output='screen'
    )

    # ====================== 底盘桥接节点 ======================
    bridge_node = Node(
        package='control_pkg',
        executable='bridge_node',
        name='bridge_node',
        output='screen',
        parameters=[{'port': '/dev/ttyCAN'}]
    )

    # ====================== 启动 RViz2 ======================
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', LaunchConfiguration('rviz_config')]
    )

    return LaunchDescription([
        rviz_config_arg,

        # 启动 RealSense ROS2 驱动
        realsense_launch,

        # TF
        base_to_camera_tf_node,

        # GPS + 全局规划
        # gps_publish_node,
        path_planner_node,

        orfd_costmap_node,

        # 局部规划 + 控制
        local_planner_node,
        control_node,

        # 硬件接口
        bridge_node,

        # 可视化
        rviz_node
    ])