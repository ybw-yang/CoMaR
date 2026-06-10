import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _launch_setup(context, *args, **kwargs):
    pkg_share = get_package_share_directory('comar_rviz')
    robot = LaunchConfiguration('robot').perform(context)

    if robot == 'unitree_go2':
        rviz_config = os.path.join(pkg_share, 'rviz', 'unitree_go2_comar.rviz')
    else:
        rviz_config = os.path.join(pkg_share, 'rviz', 'turtlebot3_comar.rviz')

    nodes = [
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config],
        ),
    ]

    use_rsp = LaunchConfiguration('use_robot_state_publisher').perform(context)
    if use_rsp.lower() == 'true' and robot == 'turtlebot3':
        model = LaunchConfiguration('model').perform(context)
        nodes.append(
            Node(
                package='robot_state_publisher',
                executable='robot_state_publisher',
                name='robot_state_publisher',
                output='screen',
                parameters=[{
                    'robot_description': ParameterValue(
                        Command([
                            'xacro ',
                            PathJoinSubstitution([
                                FindPackageShare('turtlebot3_description'),
                                'urdf',
                                f'turtlebot3_{model}.urdf.xacro',
                            ]),
                        ]),
                        value_type=str,
                    ),
                    'use_sim_time': False,
                }],
            )
        )

    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot',
            default_value='turtlebot3',
            description='Robot preset: turtlebot3 or unitree_go2',
        ),
        DeclareLaunchArgument(
            'use_robot_state_publisher',
            default_value='false',
            description='Publish TurtleBot3 URDF (true when not using Gazebo bringup)',
        ),
        DeclareLaunchArgument(
            'model',
            default_value='burger',
            description='TurtleBot3 model: burger, waffle, or waffle_pi',
        ),
        OpaqueFunction(function=_launch_setup),
    ])
