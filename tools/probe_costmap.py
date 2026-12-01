#!/usr/bin/env python3
"""Probe local costmap and scan while stuck: are obstacles present at all?"""
import json
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from nav2_msgs.msg import Costmap
from sensor_msgs.msg import LaserScan


class Probe(Node):
    def __init__(self):
        super().__init__('costmap_probe', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', rclpy.parameter.Parameter.Type.BOOL, True)])
        self.grid = None
        self.ggrid = None
        self.scan = None
        self.create_subscription(Costmap, '/local_costmap/costmap_raw', self.on_grid, 1)
        self.create_subscription(Costmap, '/global_costmap/costmap_raw', self.on_ggrid, 1)
        self.create_subscription(LaserScan, '/scan', self.on_scan, 10)

    def on_grid(self, msg):
        self.grid = msg

    def on_ggrid(self, msg):
        self.ggrid = msg

    def on_scan(self, msg):
        self.scan = msg


def main():
    rclpy.init()
    n = Probe()
    import time
    t0 = time.time()
    while time.time() - t0 < 15 and (n.grid is None or n.scan is None):
        rclpy.spin_once(n, timeout_sec=0.2)
    try:
        from rcl_interfaces.srv import SetLoggerLevels
        from rcl_interfaces.msg import LoggerLevel
        cli = n.create_client(SetLoggerLevels, '/controller_server/set_logger_levels')
        if cli.wait_for_service(timeout_sec=3.0):
            req = SetLoggerLevels.Request()
            lv = LoggerLevel()
            lv.name = 'controller_server'
            lv.level = 10
            req.levels = [lv]
            fut = cli.call_async(req)
            rclpy.spin_until_future_complete(n, fut, timeout_sec=3.0)
    except Exception as e:
        print('logger service fail', e)
    out = {}
    if n.grid is not None:
        g = n.grid
        data = list(g.data)
        out['grid'] = {'w': g.metadata.width, 'h': g.metadata.height, 'res': g.metadata.resolution,
                       'origin': [g.metadata.origin.position.x, g.metadata.origin.position.y],
                       'lethal': data.count(254), 'inscribed': data.count(253),
                       'high': sum(1 for v in data if 200 <= v < 253),
                       'nonzero': sum(1 for v in data if v > 0)}
    if n.ggrid is not None:
        g = n.ggrid
        data = list(g.data)
        out['global'] = {'w': g.metadata.width, 'h': g.metadata.height,
                         'lethal': data.count(254), 'inscribed': data.count(253),
                         'high': sum(1 for v in data if 200 <= v < 253)}
    if n.scan is not None:
        s = n.scan
        rs = [r for r in s.ranges if r == r and r != float('inf')]
        out['scan'] = {'n': len(s.ranges), 'finite': len(rs),
                       'min': min(rs) if rs else None,
                       'lt1m': sum(1 for r in rs if r < 1.0),
                       'lt2m': sum(1 for r in rs if r < 2.0)}
    print(json.dumps(out))
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()