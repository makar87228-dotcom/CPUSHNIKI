from collections import deque

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


class ScanRelay(Node):
    def __init__(self):
        super().__init__("t5_scan_relay_small", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.pending = deque(maxlen=32)
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self)
        self.publisher = self.create_publisher(LaserScan, "/scan_nav", qos_profile_sensor_data)
        self.subscription = self.create_subscription(LaserScan, "/scan", self.pending.append, 10)
        self.timer = self.create_timer(0.025, self.forward_ready_scans)
        self.forwarded = 0

    def forward_ready_scans(self):
        now = self.get_clock().now()
        while self.pending:
            scan = self.pending[0]
            stamp = Time.from_msg(scan.header.stamp)
            age = (now - stamp).nanoseconds
            if age < 250_000_000:
                break
            if age > 800_000_000:
                self.pending.popleft()
                continue
            end = stamp + Duration(seconds=0.05)
            if not self.buffer.can_transform("map", scan.header.frame_id, end):
                break
            if not self.buffer.can_transform("map", scan.header.frame_id, stamp):
                self.pending.popleft()
                continue
            scan = self.pending.popleft()
            scan.ranges = scan.ranges[::3]
            scan.intensities = []
            scan.angle_increment *= 3
            scan.angle_max = scan.angle_min + (len(scan.ranges) - 1) * scan.angle_increment
            scan.time_increment *= 3
            self.publisher.publish(scan)
            self.forwarded += 1
            if self.forwarded == 1 or self.forwarded % 50 == 0:
                self.get_logger().info(f"forwarded={self.forwarded} scan_age={age / 1e9:.3f}s")


def main():
    rclpy.init()
    node = ScanRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()