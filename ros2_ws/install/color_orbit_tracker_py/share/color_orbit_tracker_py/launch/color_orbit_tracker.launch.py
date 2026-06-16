from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration
from launch.actions import DeclareLaunchArgument
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_share = get_package_share_directory('color_orbit_tracker_py')
    params_file = os.path.join(pkg_share, 'config', 'params.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=params_file),
        Node(
            package='color_orbit_tracker_py',
            executable='color_orbit_tracker_node',
            name='color_orbit_tracker_py',
            output='screen',
            parameters=[LaunchConfiguration('params_file')],
        ),
    ])
