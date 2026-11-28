#!/usr/bin/env python3
import json
import threading
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from sensor_msgs.msg import Image
from std_msgs.msg import String

CAMERA_TOPICS = [
    "/camera/image_raw",
    "/camera_chin/image_raw",
    "/camera_left/image_raw",
    "/camera_right/image_raw",
    "/camera_rearDown/image_raw",
]


def image_msg_to_bgr(msg: Image):
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None
    enc = msg.encoding.lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc == "rgb8" and buf.size >= h * msg.step:
        arr = buf[: h * msg.step].reshape((h, msg.step))[:, : w * 3].reshape((h, w, 3))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if enc == "bgr8" and buf.size >= h * msg.step:
        return buf[: h * msg.step].reshape((h, msg.step))[:, : w * 3].reshape((h, w, 3))
    return None


class MultiCamArucoNode(Node):
    def __init__(self):
        super().__init__(
            "aruco_detector",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.lock = threading.Lock()
        self.cam_detections = {t: set() for t in CAMERA_TOPICS}

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if hasattr(cv2.aruco, "DetectorParameters"):
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self.detector = cv2.aruco.ArucoDetector(aruco_dict, params)
            self.use_new_api = True
        else:
            self.aruco_dict = aruco_dict
            self.aruco_params = cv2.aruco.DetectorParameters_create()
            self.use_new_api = False

        cam_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.pub_det = self.create_publisher(String, "/aruco/detections", pub_qos)
        self.subs = [
            self.create_subscription(
                Image, topic, lambda msg, t=topic: self.on_image(t, msg), cam_qos
            )
            for topic in CAMERA_TOPICS
        ]
        self.timer = self.create_timer(1.0 / 15.0, self.on_timer)
        self.get_logger().info("Multi-camera ArUco detector started (5 cameras, DICT_4X4_50)")

    def on_image(self, topic: str, msg: Image):
        bgr = image_msg_to_bgr(msg)
        if bgr is None:
            return
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.use_new_api:
            corners, ids, _ = self.detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray, self.aruco_dict, parameters=self.aruco_params
            )
        found = set()
        if ids is not None and len(ids) > 0:
            for c, mid in zip(corners, ids.flatten()):
                mid_int = int(mid)
                if 0 <= mid_int < 50 and cv2.arcLength(c.astype(np.float32), True) >= 16.0:
                    found.add(mid_int)
        with self.lock:
            self.cam_detections[topic] = found

    def on_timer(self):
        if self.get_clock().now().nanoseconds == 0:
            return
        with self.lock:
            current_ids = sorted(set().union(*self.cam_detections.values()))
        out = String()
        out.data = json.dumps({"ids": current_ids})
        self.pub_det.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = MultiCamArucoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
