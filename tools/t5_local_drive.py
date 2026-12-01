#!/usr/bin/env python3
"""Local T5 drive: Send NavigateToPose like the Judge, log ArUco/odom/cmd_vel to /tmp/t5_drive.json."""
import json
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
from nav2_msgs.action import NavigateToPose
from nav2_msgs.msg import Costmap
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

GOAL_X, GOAL_Y, GOAL_YAW = 22.7, 0.0, 0.0
SIM_TIMEOUT = 600.0


class Drive(Node):
    def __init__(self):
        super().__init__('t5_local_drive', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.ids = {}
        self.vel_samples = 0
        self.back_samples = 0
        self.odom_last = None
        self.last_vel = None
        self.last_vel_nav = None
        self.grid_stats = None
        self.scan_stats = None
        self.plan_info = None
        self.plan_xy = []
        self.result_status = None
        self.t_start = None
        self.last_feedback_log = 0.0
        self.create_subscription(String, '/aruco/detections', self.on_aruco, 10)
        self.create_subscription(Twist, '/cmd_vel', self.on_vel, 10)
        self.create_subscription(Twist, '/cmd_vel_nav', self.on_vel_nav, 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(Costmap, '/local_costmap/costmap_raw', self.on_grid, 1)
        self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.create_subscription(Path, '/plan', self.on_plan, 10)
        self.ac = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_latest = None
        self.tf_tree = None

    def tf_snapshot(self):
        try:
            if self.tf_tree is None:
                self.tf_tree = self.tf_buffer.all_frames_as_string()
            bs = self.tf_buffer.lookup_transform('odom', 'base_scan', Time(), timeout=Duration(seconds=0.1))
            tr = self.tf_buffer.lookup_transform('odom', 'trunk', Time(), timeout=Duration(seconds=0.1))
            at_stamp = at_plus = 'fail'
            age = None
            if getattr(self, 'scan_stamp', None):
                st = Time(seconds=self.scan_stamp[0], nanoseconds=self.scan_stamp[1])
                age = round(self.sim_now() - (self.scan_stamp[0] + self.scan_stamp[1] * 1e-9), 2)
                try:
                    b = self.tf_buffer.lookup_transform('odom', 'base_scan', st, timeout=Duration(seconds=0.0))
                    at_stamp = (round(b.transform.translation.x, 2), round(b.transform.translation.y, 2))
                except Exception:
                    at_stamp = 'fail'
                try:
                    b2 = self.tf_buffer.lookup_transform('odom', 'base_scan', st + Duration(seconds=0.05), timeout=Duration(seconds=0.0))
                    at_plus = (round(b2.transform.translation.x, 2), round(b2.transform.translation.y, 2))
                except Exception:
                    at_plus = 'fail'
            return (round(bs.transform.translation.x, 2), round(bs.transform.translation.y, 2),
                    round(tr.transform.translation.x, 2), round(tr.transform.translation.y, 2),
                    at_stamp, at_plus, age)
        except Exception:
            return None

    def on_plan(self, msg):
        if not msg.poses:
            self.plan_info = (0, None, None)
            return
        f = msg.poses[0].pose.position
        l = msg.poses[-1].pose.position
        self.plan_info = (len(msg.poses), (round(f.x, 2), round(f.y, 2)), (round(l.x, 2), round(l.y, 2)))
        self.plan_xy = [(round(p.pose.position.x, 2), round(p.pose.position.y, 2)) for p in msg.poses[::10]]

    def on_scan(self, msg):
        rs = [r for r in msg.ranges if r == r and r != float('inf')]
        self.scan_stats = (msg.header.frame_id, len(rs), min(rs) if rs else None)
        self.scan_stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)

    def on_grid(self, msg):
        d = msg.data
        self.grid_stats = (d.count(254), d.count(253), sum(1 for v in d if 200 <= v < 253))

    def sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_aruco(self, msg):
        t = self.sim_now()
        for i in json.loads(msg.data).get('ids', []):
            self.ids.setdefault(int(i), t)

    def on_vel(self, msg):
        self.vel_samples += 1
        self.last_vel = (round(msg.linear.x, 3), round(msg.linear.y, 3), round(msg.angular.z, 3))
        if msg.linear.x < -0.02:
            self.back_samples += 1

    def on_vel_nav(self, msg):
        self.last_vel_nav = (round(msg.linear.x, 3), round(msg.linear.y, 3), round(msg.angular.z, 3))

    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom_last = [p.x, p.y, yaw]

    def feedback_cb(self, fb):
        t = self.sim_now()
        if t - self.last_feedback_log >= 10.0:
            self.last_feedback_log = t
            self.tf_latest = self.tf_snapshot()
            d = fb.feedback.distance_remaining
            self.get_logger().info(
                f't={t:.1f} dist={d:.2f} grid={self.grid_stats} scan={self.scan_stats} plan={self.plan_info} '
                f'tf(bs,trunk)={self.tf_latest} vel={self.last_vel} nav={self.last_vel_nav} odom={self.odom_last}')

    def run(self):
        if not self.ac.wait_for_server(timeout_sec=120.0):
            self.get_logger().error('navigate_to_pose server not available')
            self.result_status = 'no_server'
            return
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.pose.position.x = GOAL_X
        goal.pose.pose.position.y = GOAL_Y
        goal.pose.pose.orientation.z = math.sin(GOAL_YAW / 2)
        goal.pose.pose.orientation.w = math.cos(GOAL_YAW / 2)
        handle = None
        for attempt in range(40):
            fut = self.ac.send_goal_async(goal, feedback_callback=self.feedback_cb)
            rclpy.spin_until_future_complete(self, fut)
            handle = fut.result()
            if handle.accepted:
                break
            self.get_logger().info(f'goal rejected (attempt {attempt}), retry in 5s')
            handle = None
            time.sleep(5)
        if handle is None:
            self.result_status = 'rejected'
            return
        self.t_start = self.sim_now()
        self.get_logger().info('goal accepted')
        res_fut = handle.get_result_async()
        last_sim = self.sim_now()
        last_wall = time.time()
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.2)
            now_sim = self.sim_now()
            now_wall = time.time()
            if now_sim - last_sim > 1e-6:
                last_sim = now_sim
                last_wall = now_wall
            elif now_wall - last_wall > 30.0:
                self.result_status = 'sim_stall'
                break
            if res_fut.done():
                self.result_status = res_fut.result().status
                break
            if self.sim_now() - self.t_start > SIM_TIMEOUT:
                self.result_status = 'timeout'
                handle.cancel_goal_async()
                break


def main():
    rclpy.init()
    node = Drive()
    try:
        node.run()
    finally:
        out = {
            'status': node.result_status,
            'goal': [GOAL_X, GOAL_Y, GOAL_YAW],
            'aruco_ids': sorted(node.ids),
            'aruco_first_seen': {str(k): v for k, v in sorted(node.ids.items())},
            'cmd_vel_samples': node.vel_samples,
            'cmd_vel_backward_samples': node.back_samples,
            'final_odom': node.odom_last,
            'plan_xy': node.plan_xy,
            'tf_tree': node.tf_tree,
            'sim_duration': (node.sim_now() - node.t_start) if node.t_start is not None else None,
        }
        with open('/tmp/t5_drive.json', 'w') as f:
            json.dump(out, f, indent=1)
        node.get_logger().info('RESULT ' + json.dumps(out))
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
