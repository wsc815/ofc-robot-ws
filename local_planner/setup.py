from setuptools import find_packages, setup
import os
from glob import glob
package_name = 'local_planner'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
                        # 安装config文件
        (os.path.join('share', package_name, 'config'), glob('config/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nvidia',
    maintainer_email='nvidia@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            
            'control = local_planner.control:main',
            'local_planner = local_planner.local_planner:main',
            'costmap = local_planner.costmap:main',
            # 'avoid = local_planner.avoid:main',
            # 'combine_vel = local_planner.combine_vel:main',
        ],
    },
)
