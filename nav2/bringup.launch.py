import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    directory = Path(__file__).resolve().parent
    params = str(directory / 'nav2.yaml')
    # RViz uses system GTK libraries even when launched from a Snap IDE.
    gtk_paths = os.environ.get('GTK_PATH', '').split(os.pathsep)
    rviz_prefix = 'env -u GTK_PATH' if any(path.startswith('/snap/') for path in gtk_paths) else None
    servers = (
        ('nav2_controller', 'controller_server'),
        ('nav2_planner', 'planner_server'),
        ('nav2_behaviors', 'behavior_server'),
        ('nav2_bt_navigator', 'bt_navigator'),
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            'use_rviz',
            default_value='true',
            description='Open RViz with the youBot map and routes',
        ),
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
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            prefix=rviz_prefix,
            arguments=['-d', str(directory / 'youbot.rviz')],
            parameters=[{'use_sim_time': True}],
            condition=IfCondition(LaunchConfiguration('use_rviz')),
        ),
    ])
