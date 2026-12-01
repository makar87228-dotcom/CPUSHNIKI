#!/bin/bash
# Ground truth via ROS /odom/ground_truth (gazebo_ros_p3d). Runs in the SIM container.
source /opt/ros/humble/setup.bash
nohup python3 /tmp/t5_ground_truth_logger.py >/tmp/gt_raw.log 2>&1 &
wait