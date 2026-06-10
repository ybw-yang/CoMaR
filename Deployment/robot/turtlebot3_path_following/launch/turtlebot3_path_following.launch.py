import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_config = os.path.join(
        get_package_share_directory('turtlebot3_path_following'),
        'config',
        'turtlebot3.yaml',
    )

    config_arg = DeclareLaunchArgument(
        'config',
        default_value=default_config,
        description='Path to TurtleBot3 path following parameter yaml',
    )

    return LaunchDescription([
        config_arg,
        Node(
            package='turtlebot3_path_following',
            executable='path_following_node',
            name='turtlebot3_path_following',
            output='screen',
            parameters=[LaunchConfiguration('config')],
        ),
    ])
