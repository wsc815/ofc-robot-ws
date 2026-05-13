from setuptools import setup

package_name = 'control_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='your_name',
    maintainer_email='your_email@example.com',
    description='Control bridge for serial to CAN',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'bridge_node = control_pkg.bridge_node:main',
            'bridge2_node = control_pkg.bridge2_node:main',
            'rotate_node = control_pkg.rotate_node:main',
        ],
    },
)