from setuptools import setup
import os
from glob import glob

package_name = 'follow'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
                # 安装launch文件
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
                # 安装config文件
        (os.path.join('share', package_name, 'config'), glob('config/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'follow_node = follow.follow_node:main',
            'follow = follow.follow:main',
            'obstacle_avoid= follow.obstacle_avoid:main',
            'combine_vel= follow.combine_vel:main',

        ],
    },
)