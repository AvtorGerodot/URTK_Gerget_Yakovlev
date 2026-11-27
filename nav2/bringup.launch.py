from pathlib import Path

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    directory = Path(__file__).resolve().parent
    params = str(directory / 'nav2.yaml')
    servers = (
        ('nav2_controller', 'controller_server'),
        ('nav2_planner', 'planner_server'),
        ('nav2_behaviors', 'behavior_server'),
        ('nav2_bt_navigator', 'bt_navigator'),
    )
    return LaunchDescription([
        *[
            Node(
                package=package,
                executable=name,
                name=name,
                output='screen',
                parameters=[params],
                remappings=[('cmd_vel', '/youbot/nav2_cmd_vel')],
            )
            for package, name in servers
        ],
        Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_navigation',
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'autostart': True,
                'node_names': [name for _, name in servers],
            }],
        ),
    ])
