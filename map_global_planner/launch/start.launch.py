from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():


    return LaunchDescription([

        Node(
        package='map_global_planner',
        executable='gps_publish',   # 可执行文件名称必须与 setup.py 中的入口点一致
        name='gps_publish',
        output='screen',
        parameters=[{
                'port': '/dev/ttyGPS',   # 使用 udev 创建的别名
            }]
        ),

        Node(
        package='map_global_planner',
        executable='path_planner',   # 可执行文件名称必须与 setup.py 中的入口点一致
        name='path_planner',
        output='screen',
        ),

        # 控制节点
        Node(
            package='local_planner',
            executable='control',        
            name='control',
            output='screen',
        ),

        # 桥接节点
        Node(
            package='control_pkg',
            executable='bridge_node',   
            name='bridge_node',
            output='screen',
            parameters=[{
                'port': '/dev/ttyCAN',   
            }]
        ),
    ])