#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan

class DoorAssist(Node):
    def __init__(self):
        super().__init__('door_assist')
        try:
            self.set_parameters([rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])
        except Exception:
            pass
        scan_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=5)
        self.create_subscription(LaserScan, '/scan', self.scan_cb, scan_qos)
        self.create_subscription(Twist, '/cmd_vel_raw', self.cmd_cb, 10)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_timer(0.05, self.timer_cb)
        self.stats = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        self.last_cmd = Twist()
        self.last_cmd_t = 0.0
        self.blocked_since = None
        self.rec_until = 0.0
        self.rec_cooldown = 0.0
        self.rec_dir = 1.0

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def scan_cb(self, s):
        fc, lg, rg, cl, cr = 1.0, 1.0, 1.0, 1.0, 1.0
        ls = rs = 0.0; ln = rn = 0
        rmin = max(0.08, s.range_min)
        for i, r in enumerate(s.ranges):
            if math.isnan(r) or math.isinf(r) or r < rmin or r > s.range_max: continue
            a = s.angle_min + i * s.angle_increment
            x, y = r * math.cos(a), r * math.sin(a)
            if 0.12 <= x <= 0.75 and -0.20 <= y <= 0.20: fc = min(fc, x - 0.15)
            if -0.15 <= x <= 0.30 and 0.19 <= y <= 0.65: lg = min(lg, y - 0.19)
            if -0.15 <= x <= 0.30 and -0.65 <= y <= -0.19: rg = min(rg, -y - 0.19)
            if 0.0 <= x <= 0.42 and 0.18 <= y <= 0.40: cl = min(cl, math.hypot(max(0.0, x - 0.15), y - 0.19))
            if 0.0 <= x <= 0.42 and -0.40 <= y <= -0.18: cr = min(cr, math.hypot(max(0.0, x - 0.15), -y - 0.19))
            if -0.05 <= x <= 0.90 and 0.19 <= y <= 1.20: ls += r; ln += 1
            elif -0.05 <= x <= 0.90 and -1.20 <= y <= -0.19: rs += r; rn += 1
        al = ls / ln if ln else 1.0
        ar = rs / rn if rn else 1.0
        self.stats = (fc, lg, rg, cl, cr, (1.0 if al >= ar else -1.0))

    def filter_cmd(self, msg):
        out = Twist()
        out.linear.x, out.linear.y, out.angular.z = msg.linear.x, msg.linear.y, msg.angular.z
        fc, lg, rg, cl, cr, open_dir = self.stats
        if out.linear.x > 0.03:
            if fc < 0.06:
                out.linear.x, out.linear.y, out.angular.z = 0.0, 0.16 * open_dir, 0.35 * open_dir
                return out
            if fc < 0.20: out.linear.x = min(out.linear.x, 0.36 * (fc - 0.04) / 0.16)
            el, er = min(lg, cl), min(rg, cr)
            vyc = wzc = 0.0
            if el < 0.14 and el < er:
                vyc = -0.18 * (0.14 - el) / 0.14
                if cl < 0.15: wzc = -0.35 * (0.15 - cl) / 0.15
            elif er < 0.14 and er < el:
                vyc = 0.18 * (0.14 - er) / 0.14
                if cr < 0.15: wzc = 0.35 * (0.15 - cr) / 0.15
            out.linear.y = max(-0.24, min(0.24, out.linear.y + vyc))
            out.angular.z = max(-0.85, min(0.85, out.angular.z + wzc))
        return out

    def cmd_cb(self, msg):
        t = self.now_s()
        self.last_cmd, self.last_cmd_t = msg, t
        if t >= self.rec_until: self.pub_cmd.publish(self.filter_cmd(msg))

    def timer_cb(self):
        t = self.now_s()
        if t <= 0.0: return
        if t < self.rec_until:
            out = Twist()
            out.linear.x, out.linear.y, out.angular.z = -0.14, 0.18 * self.rec_dir, 0.35 * self.rec_dir
            self.pub_cmd.publish(out)
            return
        if (t - self.last_cmd_t) < 0.5 and self.last_cmd.linear.x > 0.03:
            fc, _, _, _, _, open_dir = self.stats
            if fc < 0.05:
                if self.blocked_since is None: self.blocked_since = t
                elif (t - self.blocked_since) > 1.8 and t > self.rec_cooldown:
                    self.rec_dir, self.rec_until, self.rec_cooldown = open_dir, t + 0.7, t + 5.0
                    self.blocked_since = None
                    self.get_logger().info(f'Unstuck recovery dir={open_dir}')
            else: self.blocked_since = None
        else: self.blocked_since = None

def main():
    rclpy.init(); rclpy.spin(DoorAssist()); rclpy.shutdown()
if __name__ == '__main__': main()
