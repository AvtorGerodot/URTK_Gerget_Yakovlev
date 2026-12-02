"""Связь навигационного навыка Webots с ROS 2 Humble и Nav2."""

import math
from pathlib import Path
import time

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Quaternion, TransformStamped, Twist
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from navigation_lidar import V_MAX, W_MAX, YoubotNavigator, wrap_angle
from navigation_map import LidarMap


# Положение лидара в bodySlot мира Webots.
LIDAR_X, LIDAR_Z = -0.228, 0.14
SCAN_PERIOD = 0.064
MAP_PERIOD = 0.192
STARTUP_TIMEOUT = 30.0
NAVIGATION_TIMEOUT = 150.0  # секунд моделирования на одну цель
CMD_TIMEOUT = 0.30         # секунд моделирования без команды скорости
BT_PATH = Path(__file__).resolve().parents[2] / 'nav2' / 'navigate_to_pose.xml'


def yaw_quaternion(yaw):
    return Quaternion(z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def sim_stamp(sim_time):
    seconds, nanoseconds = divmod(round(sim_time * 1e9), 10**9)
    return Time(sec=seconds, nanosec=nanoseconds)


def transform(parent, child, stamp, x=0.0, y=0.0, z=0.0, yaw=0.0):
    message = TransformStamped()
    message.header.frame_id = parent
    message.header.stamp = stamp
    message.child_frame_id = child
    message.transform.translation.x = x
    message.transform.translation.y = y
    message.transform.translation.z = z
    message.transform.rotation = yaw_quaternion(yaw)
    return message


class Nav2Navigator(YoubotNavigator):
    def __init__(self, robot, dt):
        super().__init__(robot, dt)
        self.map = LidarMap()
        self.context = Context()
        rclpy.init(args=[], context=self.context)
        self.node = rclpy.create_node('youbot_webots', context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.clock_pub = self.node.create_publisher(Clock, '/clock', 10)
        self.odom_pub = self.node.create_publisher(Odometry, '/odom', 10)
        self.scan_pub = self.node.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
        self.map_pub = self.node.create_publisher(
            OccupancyGrid, '/map',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.tf = TransformBroadcaster(self.node)
        self.static_tf = StaticTransformBroadcaster(self.node)
        self.action = ActionClient(self.node, NavigateToPose, '/navigate_to_pose')
        self.lifecycle = self.node.create_client(GetState, '/bt_navigator/get_state')
        self.node.create_subscription(Twist, '/youbot/nav2_cmd_vel', self._on_velocity, 1)
        self.node.create_subscription(
            OccupancyGrid, '/global_costmap/costmap', self._on_costmap, 1,
        )
        self.goal_active = False
        self.last_command = None
        self.previous_pose = None
        self.next_scan = 0.0
        self.next_map = 0.0
        self.scan_enabled = False
        self.costmap_bounds = None
        self.ready = False
        # Карта строится в абсолютной ENU одометрии GPS и компаса.
        self.static_tf.sendTransform([
            transform('map', 'odom', Time()),
            transform('base_link', 'lidar_link', Time(), x=LIDAR_X, z=LIDAR_Z),
        ])

    def close(self):
        self.action.destroy()
        self.executor.shutdown()
        self.node.destroy_node()
        self.context.try_shutdown()

    def delivery_pose(self, x, y):
        return x, self.map.delivery_parking_y(x, y), 0.0

    def step(self):
        super().step()
        now = self.robot.getTime()
        stamp = sim_stamp(now)
        self.clock_pub.publish(Clock(clock=stamp))
        x, y, yaw = self.get_pose()
        if all(math.isfinite(value) for value in (x, y, yaw)):
            self._publish_odometry(now, stamp, x, y, yaw)
            if self.scan_enabled and now >= self.next_scan:
                scan = self._publish_scan(stamp)
                self.next_scan = now + SCAN_PERIOD
                if now >= self.next_map:
                    updated = self.map.observe(scan, (x, y, yaw), LIDAR_X)
                    if not self.map.evidence.size:
                        updated = self.map.cover((x, y), (x, y))
                    if updated:
                        self.map_pub.publish(self.map.message(stamp))
                    self.next_map = now + MAP_PERIOD
        self.executor.spin_once(timeout_sec=0)
        if self.goal_active and (self.last_command is None or now - self.last_command > CMD_TIMEOUT):
            self.stop()

    def _publish_odometry(self, now, stamp, x, y, yaw):
        self.tf.sendTransform(transform('odom', 'base_link', stamp, x=x, y=y, yaw=yaw))
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.orientation = yaw_quaternion(yaw)
        if self.previous_pose is not None:
            previous_time, previous_x, previous_y, previous_yaw = self.previous_pose
            elapsed = now - previous_time
            dx, dy = x - previous_x, y - previous_y
            cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
            odom.twist.twist.linear.x = (dx * cos_yaw + dy * sin_yaw) / elapsed
            odom.twist.twist.linear.y = (-dx * sin_yaw + dy * cos_yaw) / elapsed
            odom.twist.twist.angular.z = wrap_angle(yaw - previous_yaw) / elapsed
        self.previous_pose = now, x, y, yaw
        self.odom_pub.publish(odom)

    def _publish_scan(self, stamp):
        # Webots выдаёт лучи слева направо, LaserScan использует возрастающий угол.
        ranges = self.lidar.getRangeImage()[::-1]
        scan = LaserScan()
        scan.header.stamp = stamp
        scan.header.frame_id = 'lidar_link'
        scan.angle_increment = self.lidar.getFov() / len(ranges)
        scan.angle_min = -(len(ranges) - 1) * scan.angle_increment / 2
        scan.angle_max = -scan.angle_min
        scan.range_min = self.lidar.getMinRange()
        scan.range_max = self.lidar.getMaxRange()
        # Корпус не должен попадать в costmap или очищать закрытые им лучи.
        for index, distance in enumerate(ranges):
            if math.isfinite(distance):
                angle = scan.angle_min + index * scan.angle_increment
                hit_x = LIDAR_X + distance * math.cos(angle)
                hit_y = distance * math.sin(angle)
                if abs(hit_x) <= 0.29 and abs(hit_y) <= 0.20:
                    ranges[index] = math.nan
        scan.ranges = ranges
        self.scan_pub.publish(scan)
        return scan

    def _on_velocity(self, velocity):
        if not self.goal_active:
            return
        vx, vy, omega = velocity.linear.x, velocity.linear.y, velocity.angular.z
        if not all(math.isfinite(value) for value in (vx, vy, omega)):
            self.stop()
            return
        speed = math.hypot(vx, vy)
        scale = V_MAX / max(V_MAX, speed)
        self.set_wheels(vx * scale, vy * scale, max(-W_MAX, min(W_MAX, omega)))
        self.last_command = self.robot.getTime()

    def _on_costmap(self, message):
        info = message.info
        x, y = info.origin.position.x, info.origin.position.y
        self.costmap_bounds = (
            x, y, x + info.width * info.resolution, y + info.height * info.resolution,
        )

    def _costmap_covers(self, x, y):
        if self.costmap_bounds is None:
            return False
        xmin, ymin, xmax, ymax = self.costmap_bounds
        return xmin < x < xmax and ymin < y < ymax

    def _wait_for(self, condition, step, timeout, description):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() >= deadline:
                raise TimeoutError(description)
            step()

    def wait_until_ready(self, step):
        if self.ready:
            return
        started = time.monotonic()
        future = None
        while time.monotonic() - started < STARTUP_TIMEOUT:
            if self.lifecycle.service_is_ready() and self.action.server_is_ready():
                if future is None:
                    future = self.lifecycle.call_async(GetState.Request())
                elif future.done():
                    if future.result().current_state.id == State.PRIMARY_STATE_ACTIVE and self.map.evidence.size:
                        self.ready = True
                        return
                    future = None
            step()
        raise TimeoutError('Nav2 не активирован. Запустите nav2/bringup.launch.py в том же ROS_DOMAIN_ID.')

    def navigate(self, goal_pose, step):
        """Возвращает False при отказе планирования или движения со стороны Nav2."""
        x, y, yaw = goal_pose
        if not all(math.isfinite(value) for value in goal_pose):
            raise ValueError(f'Некорректная цель Nav2: {goal_pose}')
        if self.map.cover((x, y), (x, y)):
            self.map_pub.publish(self.map.message(sim_stamp(self.robot.getTime())))
        self._wait_for(
            lambda: self._costmap_covers(x, y) and self._costmap_covers(*self.get_pose()[:2]),
            step, 10.0, f'Глобальная карта Nav2 не покрывает цель {goal_pose}',
        )
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.orientation = yaw_quaternion(yaw)
        goal.behavior_tree = str(BT_PATH)
        response = self.action.send_goal_async(goal)
        self._wait_for(response.done, step, 10.0, 'Nav2 не ответил на запрос цели')
        handle = response.result()
        if not handle.accepted:
            raise RuntimeError(f'Nav2 отклонил цель {goal_pose}')
        result = handle.get_result_async()
        deadline = self.robot.getTime() + NAVIGATION_TIMEOUT
        self.last_command = None
        self.goal_active = True
        try:
            while not result.done():
                if self.robot.getTime() >= deadline:
                    raise TimeoutError(f'Превышено время навигации к {goal_pose}')
                step()
            status = result.result().status
            if status == GoalStatus.STATUS_SUCCEEDED:
                return True
            if status == GoalStatus.STATUS_ABORTED:
                return False
            raise RuntimeError(f'Nav2 прервал навигацию к {goal_pose}, статус {status}')
        finally:
            self.goal_active = False
            self.stop()
            if not result.done() and self.context.ok():
                handle.cancel_goal_async()
