import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # 1. 找到 RealSense 包的路径
    realsense_pkg_share = FindPackageShare('realsense2_camera')
    realsense_launch_path = PathJoinSubstitution(
        [realsense_pkg_share, 'launch', 'rs_launch.py']
    )

    # ====================== 包路径 ======================
    local_planner_pkg_path = get_package_share_directory('local_planner')
    rviz_config_path = os.path.join(local_planner_pkg_path, 'config', 'avoid.rviz')

    # ====================== 启动参数 ======================
    rviz_config_arg = DeclareLaunchArgument(
        'rviz_config',
        default_value=rviz_config_path,
        description='RViz config file'
    )

    # ====================== RealSense 相机 ======================
    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(realsense_launch_path),
        launch_arguments={
            'pointcloud.enable': 'true',
            'align_depth.enable': 'true',
            'depth_module.profile': '640x480x30',
            'rgb_camera.profile': '640x480x30',

            # 关闭所有无用流（可按需打开）
            # 'enable_infra1': 'false',
            # 'enable_infra2': 'false',
            # 'enable_infra': 'false',

            # 'decimation_filter.enable': 'false',
            # 'spatial_filter.enable': 'false',
            # 'temporal_filter.enable': 'false',
            # 'hole_filling_filter.enable': 'false',
            # 'disparity_filter.enable': 'false',
            # 'colorizer.enable': 'false',

            # 'accelerate_gpu_with_glsl': 'true',
        }.items()
    )

    # ====================== 静态TF: base_link -> camera_link ======================
    # base_link:
    #   x 前方, y 左方, z 上方
    #
    # camera_link:
    #   相机本体坐标系
    #
    # 已知:
    #   相机高度 = 0.675 m
    #   相机向下倾角 = arctan(0.2) ≈ 0.1974 rad
    #
    # 注意:
    #   如果 RViz 中点云方向不对，把 0.1974 改成 -0.1974。
    base_to_camera_tf_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='base_to_camera_link_tf',
        arguments=[
            '0.30', '0', '0.675',      # x y z
            '0', '0.1974', '0',     # roll pitch yaw
            'base_link',
            'camera_link'
        ],
        output='screen'
    )

    # ====================== GPS 驱动节点 ======================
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

    # ====================== 节点 1/3: 感知层 costmap ======================
    costmap_node = Node(
        package='local_planner',
        executable='costmap',
        name='costmap',
        output='screen',
    )

    # ====================== 节点 2/3: 规划层 local_planner ======================
    local_planner_node = Node(
        package='local_planner',
        executable='local_planner',
        name='local_planner',
        output='screen',
    )

    # ====================== 节点 3/3: 控制层 control ======================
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

    # ---------------- 组合所有动作 ----------------
    return LaunchDescription([
        realsense_launch,

        # 静态 TF：补充 base_link -> camera_link
        base_to_camera_tf_node,

        # gps_publish_node,
        rviz_config_arg,
        path_planner_node,

        # 三层架构
        costmap_node,
        local_planner_node,
        control_node,

        # 硬件接口
        bridge_node,

        # 可视化
        rviz_node
    ])