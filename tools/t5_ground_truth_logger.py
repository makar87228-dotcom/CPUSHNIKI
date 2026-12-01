#!/usr/bin/env python3
"""Write public simulator ground truth in the local T5 scorer's format."""

import math
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node


class GroundTruthLogger(Node):
    def __init__(self):
        super().__init__("t5_local_ground_truth_logger")
        self.next_sample = 0.0
        self.subscription = self.create_subscription(
            Odometry, "/odom/ground_truth", self.record_pose, 1
        )

    def record_pose(self, message):
        now = time.monotonic()
        if now < self.next_sample or message.header.stamp.sec < 1:
            return
        self.next_sample = now + 0.25
        p = message.pose.pose.position
        q = message.pose.pose.orientation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        pitch_sine = 2 * (q.w * q.y - q.z * q.x)
        pitch = math.asin(max(-1.0, min(1.0, pitch_sine)))
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        fields = " ".join(f"{value:.9f}" for value in (p.x, p.y, p.z, roll, pitch, yaw))
        print(f"=== {time.time():.9f}\n{fields}", flush=True)


def main():
    rclpy.init()
    node = GroundTruthLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
