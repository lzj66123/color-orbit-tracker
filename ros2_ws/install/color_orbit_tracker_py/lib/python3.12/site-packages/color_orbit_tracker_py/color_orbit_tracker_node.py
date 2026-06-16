#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS 2 Jazzy Python version of the color orbit tracker node.

功能：
1. 使用 Intel RealSense USB 深度摄像头获取彩色图像和深度图；
2. HSV 颜色识别 red/green/blue/yellow；
3. 使用 RealSense 深度图计算目标原始深度 depth_z_m；
4. 支持摄像头偏航角 camera_yaw_offset_deg 补偿；
5. 支持摄像头光心相对小车中心的前后/左右安装位置补偿；
6. 可选择使用 .md 理论推导形式计算 v 与 omega；
7. 发布 /cmd_vel 控制小车，发布 /debug_image 便于调试。
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import time

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except Exception:  # pragma: no cover - 在没有 RealSense SDK 的电脑上允许节点给出清晰错误
    rs = None

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.msg import SetParametersResult


@dataclass
class DetectionResult:
    """保存单帧图像中的颜色目标检测结果。"""
    found: bool = False
    center: Tuple[float, float] = (0.0, 0.0)
    area: float = 0.0
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h
    contour: Optional[np.ndarray] = None
    # 补偿后，小车中心/控制参考点到目标的距离，单位 m。
    distance_m: float = float("nan")
    # 原始相机系 bearing：目标在摄像头图像右侧为正，单位 rad。
    bearing_rad: float = float("nan")
    # 补偿后车体系 bearing：目标在小车右侧为正，单位 rad。
    bearing_robot_rad: float = float("nan")
    # RealSense 原始 Z 深度，单位 m，用于调试。
    depth_z_m: float = float("nan")
    depth_valid_count: int = 0


class ColorOrbitTrackerNode(Node):
    """
    颜色识别 + RealSense 深度测距 + 摄像头安装补偿 + 环绕控制节点。

    距离处理逻辑：
    - RealSense depth frame 得到的是目标相对摄像头光轴的原始深度 depth_z_m；
    - 若启用 enable_camera_position_compensation，则根据 camera_offset_x_m、camera_offset_y_m、
      camera_yaw_offset_deg，把目标从摄像头坐标系转换到小车车体系；
    - DetectionResult.distance_m 表示补偿后“小车中心/控制参考点到目标”的距离；
    - DetectionResult.bearing_robot_rad 表示补偿后“目标相对小车车头方向”的方位角，右侧为正。

    控制器：
    - use_theory_controller=true 时，使用 .md 推导结果形式计算 v 和 omega；
    - use_theory_controller=false 时，退回原来的视觉伺服近似控制。
    """

    def __init__(self) -> None:
        super().__init__("color_orbit_tracker_py")

        # --------------------------
        # 1. 参数声明
        # --------------------------
        # 优先使用 RealSense 深度测距。false 时保留 OpenCV 普通摄像头/ROS 图像的兼容模式。
        self.declare_parameter("use_realsense_depth", True)
        self.declare_parameter("realsense_serial", "")
        self.declare_parameter("width", 640)
        self.declare_parameter("height", 480)
        self.declare_parameter("fps", 30.0)
        self.declare_parameter("depth_width", 640)
        self.declare_parameter("depth_height", 480)
        self.declare_parameter("depth_fps", 30.0)
        self.declare_parameter("enable_hole_filling_filter", True)

        # 兼容模式：不用 RealSense SDK 时，可以继续 OpenCV 打开 /dev/videoX 或订阅 ROS 图像。
        self.declare_parameter("use_ros_image", False)
        self.declare_parameter("image_topic", "/image_raw")
        self.declare_parameter("camera_device", "/dev/video6")
        self.declare_parameter("camera_index", 6)

        # 话题名称
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("debug_image_topic", "/debug_image")

        # 颜色识别参数
        self.declare_parameter("target_color", "red")
        self.declare_parameter("min_contour_area", 1500.0)
        self.declare_parameter("show_mask", False)
        self.declare_parameter("morph_kernel_size", 5)

        # 调试图像美化参数
        self.declare_parameter("pretty_debug", True)
        self.declare_parameter("show_fps", True)
        self.declare_parameter("show_mini_mask", False)
        self.declare_parameter("ui_scale", 1.0)

        # RealSense 深度测距参数
        self.declare_parameter("depth_roi_radius_px", 8)
        self.declare_parameter("depth_min_valid_pixels", 8)
        self.declare_parameter("min_depth_m", 0.15)
        self.declare_parameter("max_depth_m", 4.00)
        self.declare_parameter("distance_filter_alpha", 0.65)

        # bearing 需要焦距像素值；它只用于估算水平角，不再用于距离计算。
        self.declare_parameter("camera_focal_px", 0.0)
        self.declare_parameter("camera_horizontal_fov_deg", 60.0)

        # ============================================================
        # 摄像头安装补偿参数
        # ============================================================
        # 偏航角补偿：摄像头光轴相对小车车头向右偏为正，向左偏为负。
        self.declare_parameter("enable_camera_yaw_compensation", True)
        self.declare_parameter("camera_yaw_offset_deg", 0.0)
        self.declare_parameter("show_uncompensated_ref_line", True)

        # 平移补偿：摄像头光心 P 相对小车中心/控制参考点 C 的安装位置。
        # x：小车前方为正；y：小车右侧为正。
        self.declare_parameter("enable_camera_position_compensation", True)
        self.declare_parameter("camera_offset_x_m", 0.0)
        self.declare_parameter("camera_offset_y_m", 0.0)

        # 是否使用补偿后的 bearing 误差做备用转向控制。
        self.declare_parameter("use_bearing_error_control", True)
        self.declare_parameter("kp_bearing", 1.8)
        self.declare_parameter("deadband_bearing_deg", 1.5)

        # ============================================================
        # .md 理论公式控制器参数
        # ============================================================
        self.declare_parameter("use_theory_controller", True)
        # 理论公式中的 d_p：控制点 S 相对机器人参考点的纵向偏置距离，单位 m，不能为 0。
        self.declare_parameter("control_point_offset_m", 0.20)
        # 期望环绕角速度 omega_c，单位 rad/s；正负号决定理论环绕方向。
        self.declare_parameter("desired_orbit_angular_speed_rad_s", 0.20)
        # bearing_robot_rad 采用目标在右侧为正；若 .md 中 phi 按左/逆时针为正，默认取 -bearing。
        self.declare_parameter("bearing_to_phi_sign", -1.0)

        # desired_distance_m <= 0 且 auto_set_desired_distance=true 时，启动后自动锁定当前目标距离为期望距离。
        self.declare_parameter("desired_distance_m", 0.45)
        self.declare_parameter("auto_set_desired_distance", False)
        self.declare_parameter("auto_desired_distance_samples", 12)
        self.declare_parameter("use_distance_control", True)
        self.declare_parameter("desired_area_ratio", 0.08)

        # 跟踪与环绕控制参数
        self.declare_parameter("orbit_side", "left")
        self.declare_parameter("left_x_ratio", 0.35)
        self.declare_parameter("right_x_ratio", 0.65)

        # ============================================================
        # 侧向摄像头固定目标方位角参数
        # ============================================================
        # 当摄像头不是朝前，而是左侧/右侧 90° 安装时，不能再只用 left_x_ratio/right_x_ratio
        # 推导目标参考线，否则 YAW REF 容易跑到画面边缘。
        # true  ：直接指定目标在小车车体系中的期望方位角；
        # false ：保持原来的前向摄像头模式。
        self.declare_parameter("use_fixed_target_bearing_robot", False)
        # 目标相对小车车头方向的期望方位角，单位 deg。
        # 代码约定：目标在小车右侧为正，目标在小车左侧为负。
        # 逆时针环绕 + 左侧 90° 摄像头：通常设为 -90.0。
        # 顺时针环绕 + 右侧 90° 摄像头：通常设为 +90.0。
        self.declare_parameter("desired_target_bearing_robot_deg", 0.0)

        self.declare_parameter("base_forward_speed", 0.03)
        self.declare_parameter("kp_distance", 0.45)
        self.declare_parameter("kp_area", 0.9)
        self.declare_parameter("kp_x", 2.8)
        self.declare_parameter("deadband_x_ratio", 0.015)
        self.declare_parameter("deadband_distance_m", 0.03)
        self.declare_parameter("max_linear_speed", 0.18)
        self.declare_parameter("max_angular_speed", 1.20)
        self.declare_parameter("search_angular_speed", 0.45)
        self.declare_parameter("lost_timeout_sec", 0.60)
        self.declare_parameter("reverse_angular_direction", False)

        # 搜索方向与速度平滑参数
        # search_angular_sign=+1：丢失目标后按 angular.z 正方向搜索；-1：按负方向搜索。
        self.declare_parameter("search_angular_sign", 1.0)
        # 是否对最终 /cmd_vel 做低通滤波，减少顿挫。
        self.declare_parameter("enable_cmd_smoothing", True)
        # 速度滤波系数：越小越平滑，越大响应越快。
        self.declare_parameter("cmd_smoothing_alpha", 0.35)
        # 最大线速度变化率，单位 m/s^2。
        self.declare_parameter("max_linear_accel", 0.25)
        # 最大角速度变化率，单位 rad/s^2。
        self.declare_parameter("max_angular_accel", 0.80)

        # --------------------------
        # 2. 参数读取
        # --------------------------
        self.use_realsense_depth = bool(self.get_parameter("use_realsense_depth").value)
        self.realsense_serial = str(self.get_parameter("realsense_serial").value)
        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.fps = float(self.get_parameter("fps").value)
        self.depth_width = int(self.get_parameter("depth_width").value)
        self.depth_height = int(self.get_parameter("depth_height").value)
        self.depth_fps = float(self.get_parameter("depth_fps").value)
        self.enable_hole_filling_filter = bool(self.get_parameter("enable_hole_filling_filter").value)

        self.use_ros_image = bool(self.get_parameter("use_ros_image").value)
        self.image_topic = str(self.get_parameter("image_topic").value)
        self.camera_device = str(self.get_parameter("camera_device").value)
        self.camera_index = int(self.get_parameter("camera_index").value)

        self.cmd_vel_topic = str(self.get_parameter("cmd_vel_topic").value)
        self.debug_image_topic = str(self.get_parameter("debug_image_topic").value)

        self.target_color = str(self.get_parameter("target_color").value).lower()
        self.min_contour_area = float(self.get_parameter("min_contour_area").value)
        self.show_mask = bool(self.get_parameter("show_mask").value)
        self.morph_kernel_size = int(self.get_parameter("morph_kernel_size").value)

        self.pretty_debug = bool(self.get_parameter("pretty_debug").value)
        self.show_fps = bool(self.get_parameter("show_fps").value)
        self.show_mini_mask = bool(self.get_parameter("show_mini_mask").value)
        self.ui_scale = float(self.get_parameter("ui_scale").value)

        self.depth_roi_radius_px = int(self.get_parameter("depth_roi_radius_px").value)
        self.depth_min_valid_pixels = int(self.get_parameter("depth_min_valid_pixels").value)
        self.min_depth_m = float(self.get_parameter("min_depth_m").value)
        self.max_depth_m = float(self.get_parameter("max_depth_m").value)
        self.distance_filter_alpha = float(self.get_parameter("distance_filter_alpha").value)
        self.camera_focal_px_param = float(self.get_parameter("camera_focal_px").value)
        self.camera_focal_px = self.camera_focal_px_param
        self.camera_horizontal_fov_deg = float(self.get_parameter("camera_horizontal_fov_deg").value)

        self.enable_camera_yaw_compensation = bool(self.get_parameter("enable_camera_yaw_compensation").value)
        self.camera_yaw_offset_deg = float(self.get_parameter("camera_yaw_offset_deg").value)
        self.camera_yaw_offset_rad = math.radians(self.camera_yaw_offset_deg)
        self.show_uncompensated_ref_line = bool(self.get_parameter("show_uncompensated_ref_line").value)

        self.enable_camera_position_compensation = bool(
            self.get_parameter("enable_camera_position_compensation").value
        )
        self.camera_offset_x_m = float(self.get_parameter("camera_offset_x_m").value)
        self.camera_offset_y_m = float(self.get_parameter("camera_offset_y_m").value)

        self.use_bearing_error_control = bool(self.get_parameter("use_bearing_error_control").value)
        self.kp_bearing = float(self.get_parameter("kp_bearing").value)
        self.deadband_bearing_deg = float(self.get_parameter("deadband_bearing_deg").value)
        self.deadband_bearing_rad = math.radians(self.deadband_bearing_deg)

        self.use_theory_controller = bool(self.get_parameter("use_theory_controller").value)
        self.control_point_offset_m = float(self.get_parameter("control_point_offset_m").value)
        self.desired_orbit_angular_speed_rad_s = float(
            self.get_parameter("desired_orbit_angular_speed_rad_s").value
        )
        self.bearing_to_phi_sign = float(self.get_parameter("bearing_to_phi_sign").value)

        self.desired_distance_m = float(self.get_parameter("desired_distance_m").value)
        self.auto_set_desired_distance = bool(self.get_parameter("auto_set_desired_distance").value)
        self.auto_desired_distance_samples = int(self.get_parameter("auto_desired_distance_samples").value)
        self.use_distance_control = bool(self.get_parameter("use_distance_control").value)
        self.desired_area_ratio = float(self.get_parameter("desired_area_ratio").value)

        self.orbit_side = str(self.get_parameter("orbit_side").value).lower()
        self.left_x_ratio = float(self.get_parameter("left_x_ratio").value)
        self.right_x_ratio = float(self.get_parameter("right_x_ratio").value)
        self.use_fixed_target_bearing_robot = bool(
            self.get_parameter("use_fixed_target_bearing_robot").value
        )
        self.desired_target_bearing_robot_deg = float(
            self.get_parameter("desired_target_bearing_robot_deg").value
        )
        self.desired_target_bearing_robot_rad = math.radians(
            self.desired_target_bearing_robot_deg
        )
        self.base_forward_speed = float(self.get_parameter("base_forward_speed").value)
        self.kp_distance = float(self.get_parameter("kp_distance").value)
        self.kp_area = float(self.get_parameter("kp_area").value)
        self.kp_x = float(self.get_parameter("kp_x").value)
        self.deadband_x_ratio = float(self.get_parameter("deadband_x_ratio").value)
        self.deadband_distance_m = float(self.get_parameter("deadband_distance_m").value)
        self.max_linear_speed = float(self.get_parameter("max_linear_speed").value)
        self.max_angular_speed = float(self.get_parameter("max_angular_speed").value)
        self.search_angular_speed = float(self.get_parameter("search_angular_speed").value)
        self.lost_timeout_sec = float(self.get_parameter("lost_timeout_sec").value)
        self.reverse_angular_direction = bool(self.get_parameter("reverse_angular_direction").value)
        self.search_angular_sign = float(self.get_parameter("search_angular_sign").value)
        self.enable_cmd_smoothing = bool(self.get_parameter("enable_cmd_smoothing").value)
        self.cmd_smoothing_alpha = float(self.get_parameter("cmd_smoothing_alpha").value)
        self.max_linear_accel = float(self.get_parameter("max_linear_accel").value)
        self.max_angular_accel = float(self.get_parameter("max_angular_accel").value)

        if self.orbit_side not in ("left", "right"):
            self.get_logger().warn("orbit_side should be 'left' or 'right'. Fallback to 'left'.")
            self.orbit_side = "left"

        self.update_camera_focal_px(log_result=True)
        self.update_camera_yaw_offset(log_result=True)

        # --------------------------
        # 3. ROS 通信对象与图像源
        # --------------------------
        self.bridge = CvBridge()
        self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.debug_pub = self.create_publisher(Image, self.debug_image_topic, 10)

        self.latest_frame: Optional[np.ndarray] = None
        self.latest_depth_image: Optional[np.ndarray] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.opened_source = ""

        self.rs_pipeline = None
        self.rs_align = None
        self.rs_hole_filter = None
        self.rs_depth_scale = 0.001

        if self.use_realsense_depth:
            if not self.open_realsense():
                self.get_logger().error("Failed to open Intel RealSense depth camera. Node will keep trying...")
        elif self.use_ros_image:
            self.image_sub = self.create_subscription(Image, self.image_topic, self.image_callback, 10)
            self.get_logger().info(f"Subscribed image topic: {self.image_topic}")
        else:
            if not self.open_camera():
                self.get_logger().error("Failed to open OpenCV camera at startup. Node will keep trying...")

        self.last_seen_time = self.get_clock().now()
        self.last_cmd = Twist()
        self.filtered_distance_m = float("nan")
        self.auto_desired_distance_buffer: List[float] = []
        self.last_debug_time = time.time()
        self.display_fps = 0.0
        self.last_cmd_time = time.time()

        # 调试缓存：用于 /debug_image 显示补偿与理论控制中间量。
        self.last_nominal_ref_x_ratio = 0.5
        self.last_compensated_ref_x_ratio = 0.5
        self.last_desired_bearing_robot_rad = float("nan")
        self.last_desired_bearing_camera_rad = float("nan")
        self.last_bearing_robot_rad = float("nan")
        self.last_error_bearing_rad = float("nan")
        self.last_phi_rad = float("nan")
        self.last_theory_v = float("nan")
        self.last_theory_omega = float("nan")
        self.last_effective_omega_c = float("nan")

        self.add_on_set_parameters_callback(self.on_parameter_update)

        safe_fps = max(1.0, self.fps)
        self.timer = self.create_timer(1.0 / safe_fps, self.timer_callback)

    # --------------------------
    # 基础工具函数
    # --------------------------
    @staticmethod
    def clamp(value: float, min_value: float, max_value: float) -> float:
        return max(min_value, min(max_value, value))

    @staticmethod
    def apply_deadband(value: float, band: float) -> float:
        return 0.0 if abs(value) < band else value

    def update_camera_focal_px(self, log_result: bool = False) -> None:
        """根据标定焦距或水平视场角更新 camera_focal_px。这里只用于 bearing，不参与距离计算。"""
        if self.camera_focal_px_param > 0.0:
            self.camera_focal_px = self.camera_focal_px_param
            if log_result:
                self.get_logger().info(f"camera_focal_px loaded from parameter: {self.camera_focal_px:.2f}px")
            return
        fov_rad = math.radians(max(1.0, min(179.0, self.camera_horizontal_fov_deg)))
        self.camera_focal_px = (self.width * 0.5) / math.tan(fov_rad * 0.5)
        if log_result:
            self.get_logger().info(
                f"camera_focal_px estimated from FOV for bearing only: {self.camera_focal_px:.2f}px"
            )

    def update_camera_yaw_offset(self, log_result: bool = False) -> None:
        """更新摄像头相对车体的偏航角补偿。"""
        self.camera_yaw_offset_rad = math.radians(self.camera_yaw_offset_deg)
        self.deadband_bearing_rad = math.radians(self.deadband_bearing_deg)
        if log_result:
            yaw_state = "enabled" if self.enable_camera_yaw_compensation else "disabled"
            pos_state = "enabled" if self.enable_camera_position_compensation else "disabled"
            self.get_logger().info(
                f"camera yaw compensation {yaw_state}: offset={self.camera_yaw_offset_deg:+.2f} deg; "
                f"position compensation {pos_state}: "
                f"x={self.camera_offset_x_m:+.3f} m, y={self.camera_offset_y_m:+.3f} m"
            )

    def get_yaw_offset_rad(self) -> float:
        """返回当前启用的摄像头偏航补偿角。"""
        return self.camera_yaw_offset_rad if self.enable_camera_yaw_compensation else 0.0

    def image_x_ratio_to_bearing(self, x_ratio: float) -> float:
        """把图像横向比例换算成摄像头坐标系水平角；目标在右侧为正。"""
        x_ratio = self.clamp(float(x_ratio), 0.0, 1.0)
        x_px = x_ratio * float(self.width)
        return math.atan2(x_px - self.width * 0.5, self.camera_focal_px)

    def bearing_to_image_x_ratio(self, bearing_rad: float) -> float:
        """把摄像头坐标系水平角换算成图像横向比例。"""
        if not math.isfinite(bearing_rad):
            return 0.5
        x_px = self.width * 0.5 + self.camera_focal_px * math.tan(bearing_rad)
        return x_px / float(self.width)

    def get_compensated_reference(self, nominal_x_ratio: float) -> Tuple[float, float, float, float, float]:
        """
        把车体系期望参考角换算成相机图像中的参考线。

        nominal_x_ratio：摄像头正装时希望目标出现的图像比例位置。
        摄像头斜装时，图像参考线需要反向补偿 yaw_offset。
        """
        if self.use_fixed_target_bearing_robot:
            # 侧向摄像头模式：
            # 直接指定目标在小车车体系中的期望方位角。
            # 例如左侧 90° 摄像头进行逆时针环绕时，目标应在小车左侧，取 -90 deg。
            desired_bearing_robot = self.desired_target_bearing_robot_rad
        else:
            # 前向摄像头模式：
            # 通过 left_x_ratio / right_x_ratio 得到车体系中的期望参考角。
            desired_bearing_robot = self.image_x_ratio_to_bearing(nominal_x_ratio)

        yaw_offset = self.get_yaw_offset_rad()

        # 把车体系期望角转换成摄像头图像坐标系中的期望角。
        # 当 camera_yaw_offset_deg=-90 且 desired_target_bearing_robot_deg=-90 时，
        # desired_bearing_camera=0，YAW REF 会落在图像中央，方便侧向摄像头持续捕获目标。
        desired_bearing_camera = desired_bearing_robot - yaw_offset
        raw_x_ratio = self.bearing_to_image_x_ratio(desired_bearing_camera)
        compensated_x_ratio = self.clamp(raw_x_ratio, 0.03, 0.97)
        return compensated_x_ratio, desired_bearing_robot, desired_bearing_camera, yaw_offset, raw_x_ratio

    def compensate_camera_to_robot(
        self,
        depth_z_m: float,
        bearing_camera_rad: float,
    ) -> Tuple[float, float]:
        """
        将“目标相对摄像头光心 P”的深度/方位角，补偿成“目标相对小车中心 C”的距离/方位角。

        坐标约定：
        - 小车 x 轴：车头前方为正；
        - 小车 y 轴：车体右侧为正；
        - camera_offset_x_m > 0：摄像头在小车中心前方；
        - camera_offset_y_m > 0：摄像头在小车中心右侧；
        - camera_yaw_offset_deg > 0：摄像头光轴相对车头向右偏。

        返回：
        - distance_robot_m：小车中心 C 到目标的水平距离；
        - bearing_robot_rad：目标相对小车车头方向的方位角，右侧为正。
        """
        if not math.isfinite(depth_z_m) or depth_z_m <= 0.0:
            return float("nan"), float("nan")

        yaw_offset = self.get_yaw_offset_rad()

        # 不启用平移补偿时，仅做偏航角补偿。此时距离仍近似取 RealSense Z 深度。
        if not self.enable_camera_position_compensation:
            return depth_z_m, bearing_camera_rad + yaw_offset

        # RealSense 深度是沿相机光轴的 Z 值；结合 bearing 得到相机水平平面坐标。
        x_cam_forward = depth_z_m
        y_cam_right = depth_z_m * math.tan(bearing_camera_rad)

        # 相机坐标旋转到车体系。yaw_offset > 0 表示相机光轴向车体右侧偏。
        cos_yaw = math.cos(yaw_offset)
        sin_yaw = math.sin(yaw_offset)
        x_from_camera_in_robot = x_cam_forward * cos_yaw - y_cam_right * sin_yaw
        y_from_camera_in_robot = x_cam_forward * sin_yaw + y_cam_right * cos_yaw

        # 加上摄像头光心相对小车中心的安装平移量。
        x_target_robot = self.camera_offset_x_m + x_from_camera_in_robot
        y_target_robot = self.camera_offset_y_m + y_from_camera_in_robot

        distance_robot_m = math.hypot(x_target_robot, y_target_robot)
        bearing_robot_rad = math.atan2(y_target_robot, x_target_robot)
        return distance_robot_m, bearing_robot_rad

    def on_parameter_update(self, params) -> SetParametersResult:
        """允许运行中修改目标颜色、期望距离、深度范围和控制参数。"""
        for param in params:
            name = param.name
            value = param.value
            if name == "target_color":
                self.target_color = str(value).lower()
            elif name == "desired_distance_m":
                self.desired_distance_m = float(value)
                self.auto_desired_distance_buffer.clear()
            elif name == "auto_set_desired_distance":
                self.auto_set_desired_distance = bool(value)
                self.auto_desired_distance_buffer.clear()
            elif name == "auto_desired_distance_samples":
                self.auto_desired_distance_samples = int(value)
                self.auto_desired_distance_buffer.clear()
            elif name == "depth_roi_radius_px":
                self.depth_roi_radius_px = int(value)
            elif name == "depth_min_valid_pixels":
                self.depth_min_valid_pixels = int(value)
            elif name == "min_depth_m":
                self.min_depth_m = float(value)
            elif name == "max_depth_m":
                self.max_depth_m = float(value)
            elif name == "distance_filter_alpha":
                self.distance_filter_alpha = float(value)
            elif name == "camera_focal_px":
                self.camera_focal_px_param = float(value)
            elif name == "camera_horizontal_fov_deg":
                self.camera_horizontal_fov_deg = float(value)
            elif name == "enable_camera_yaw_compensation":
                self.enable_camera_yaw_compensation = bool(value)
            elif name == "camera_yaw_offset_deg":
                self.camera_yaw_offset_deg = float(value)
            elif name == "show_uncompensated_ref_line":
                self.show_uncompensated_ref_line = bool(value)
            elif name == "enable_camera_position_compensation":
                self.enable_camera_position_compensation = bool(value)
            elif name == "camera_offset_x_m":
                self.camera_offset_x_m = float(value)
            elif name == "camera_offset_y_m":
                self.camera_offset_y_m = float(value)
            elif name == "use_bearing_error_control":
                self.use_bearing_error_control = bool(value)
            elif name == "kp_bearing":
                self.kp_bearing = float(value)
            elif name == "deadband_bearing_deg":
                self.deadband_bearing_deg = float(value)
            elif name == "use_theory_controller":
                self.use_theory_controller = bool(value)
            elif name == "control_point_offset_m":
                self.control_point_offset_m = float(value)
            elif name == "desired_orbit_angular_speed_rad_s":
                self.desired_orbit_angular_speed_rad_s = float(value)
            elif name == "bearing_to_phi_sign":
                self.bearing_to_phi_sign = float(value)
            elif name == "use_fixed_target_bearing_robot":
                self.use_fixed_target_bearing_robot = bool(value)
            elif name == "desired_target_bearing_robot_deg":
                self.desired_target_bearing_robot_deg = float(value)
                self.desired_target_bearing_robot_rad = math.radians(self.desired_target_bearing_robot_deg)
            elif name == "base_forward_speed":
                self.base_forward_speed = float(value)
            elif name == "kp_distance":
                self.kp_distance = float(value)
            elif name == "kp_x":
                self.kp_x = float(value)
            elif name == "max_linear_speed":
                self.max_linear_speed = float(value)
            elif name == "max_angular_speed":
                self.max_angular_speed = float(value)
            elif name == "reverse_angular_direction":
                self.reverse_angular_direction = bool(value)
            elif name == "search_angular_sign":
                self.search_angular_sign = float(value)
            elif name == "enable_cmd_smoothing":
                self.enable_cmd_smoothing = bool(value)
            elif name == "cmd_smoothing_alpha":
                self.cmd_smoothing_alpha = float(value)
            elif name == "max_linear_accel":
                self.max_linear_accel = float(value)
            elif name == "max_angular_accel":
                self.max_angular_accel = float(value)
        self.update_camera_focal_px(log_result=True)
        self.update_camera_yaw_offset(log_result=True)
        return SetParametersResult(successful=True)

    # --------------------------
    # RealSense / OpenCV / ROS 图像读取
    # --------------------------
    def open_realsense(self) -> bool:
        if rs is None:
            self.get_logger().error("pyrealsense2 is not installed. Install it before using RealSense depth mode.")
            return False
        if self.rs_pipeline is not None:
            return True

        try:
            pipeline = rs.pipeline()
            config = rs.config()
            if self.realsense_serial:
                config.enable_device(self.realsense_serial)
            config.enable_stream(rs.stream.depth, self.depth_width, self.depth_height, rs.format.z16, int(self.depth_fps))
            config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, int(self.fps))

            profile = pipeline.start(config)
            depth_sensor = profile.get_device().first_depth_sensor()
            self.rs_depth_scale = float(depth_sensor.get_depth_scale())
            self.rs_align = rs.align(rs.stream.color)
            self.rs_pipeline = pipeline
            if self.enable_hole_filling_filter:
                self.rs_hole_filter = rs.hole_filling_filter()

            self.opened_source = "Intel RealSense color+depth"
            self.get_logger().info(
                f"RealSense opened successfully: color={self.width}x{self.height}@{self.fps:.0f}, "
                f"depth={self.depth_width}x{self.depth_height}@{self.depth_fps:.0f}, depth_scale={self.rs_depth_scale:.6f}"
            )
            return True
        except Exception as exc:
            self.rs_pipeline = None
            self.rs_align = None
            self.get_logger().error(f"Open RealSense failed: {exc}")
            return False

    def read_realsense_frame(self) -> Optional[np.ndarray]:
        if self.rs_pipeline is None:
            if not self.open_realsense():
                return None
        try:
            frames = self.rs_pipeline.wait_for_frames(timeout_ms=1000)
            aligned_frames = self.rs_align.process(frames) if self.rs_align is not None else frames
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not depth_frame or not color_frame:
                self.get_logger().warn("RealSense frame missing color or depth.")
                return None

            if self.rs_hole_filter is not None:
                depth_frame = self.rs_hole_filter.process(depth_frame)

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self.rs_depth_scale

            self.latest_depth_image = depth_image
            return color_image
        except Exception as exc:
            self.get_logger().warn(f"Read RealSense frame failed: {exc}")
            return None

    def open_camera(self) -> bool:
        if self.cap is not None and self.cap.isOpened():
            return True
        if self.camera_device:
            self.cap = cv2.VideoCapture(self.camera_device, cv2.CAP_V4L2)
            if self.cap.isOpened():
                self.opened_source = f"{self.camera_device} (CAP_V4L2)"
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
            if self.cap.isOpened():
                self.opened_source = f"camera_index={self.camera_index} (CAP_V4L2)"
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.camera_index)
            if self.cap.isOpened():
                self.opened_source = f"camera_index={self.camera_index} (default backend)"
        if self.cap is None or not self.cap.isOpened():
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        self.cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        self.get_logger().info(
            f"OpenCV camera opened successfully: {self.opened_source}, requested size={self.width}x{self.height}"
        )
        return True

    def read_frame(self) -> Optional[np.ndarray]:
        if self.use_realsense_depth:
            return self.read_realsense_frame()
        self.latest_depth_image = None

        if self.use_ros_image:
            return None if self.latest_frame is None else self.latest_frame.copy()

        if self.cap is None or not self.cap.isOpened():
            if not self.open_camera():
                self.get_logger().warn("Camera not available. Check camera_device or camera_index.")
                return None
        ok, frame = self.cap.read()
        if not ok or frame is None or frame.size == 0:
            self.get_logger().warn("Failed to read frame from OpenCV camera.")
            return None
        return frame

    def image_callback(self, msg: Image) -> None:
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except CvBridgeError as exc:
            self.get_logger().warn(f"cv_bridge convert image failed: {exc}")

    # --------------------------
    # 颜色识别与深度测距
    # --------------------------
    def build_color_mask(self, hsv: np.ndarray) -> np.ndarray:
        color = self.target_color
        if color == "red":
            mask1 = cv2.inRange(hsv, np.array([0, 120, 80]), np.array([10, 255, 255]))
            mask2 = cv2.inRange(hsv, np.array([170, 150, 80]), np.array([179, 255, 255]))
            mask = cv2.bitwise_or(mask1, mask2)
        elif color == "green":
            mask = cv2.inRange(hsv, np.array([40, 80, 70]), np.array([85, 255, 255]))
        elif color == "blue":
            mask = cv2.inRange(hsv, np.array([100, 100, 60]), np.array([130, 255, 255]))
        elif color == "yellow":
            mask = cv2.inRange(hsv, np.array([22, 100, 100]), np.array([35, 255, 255]))
        else:
            self.get_logger().warn(f"Unknown target_color={color}, fallback to red.")
            mask1 = cv2.inRange(hsv, np.array([0, 120, 70]), np.array([10, 255, 255]))
            mask2 = cv2.inRange(hsv, np.array([170, 120, 70]), np.array([179, 255, 255]))
            mask = cv2.bitwise_or(mask1, mask2)

        k = max(1, int(self.morph_kernel_size))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def _valid_depth_values(self, depth_roi: np.ndarray) -> np.ndarray:
        if depth_roi is None or depth_roi.size == 0:
            return np.array([], dtype=np.float32)
        values = depth_roi[np.isfinite(depth_roi)]
        values = values[(values >= self.min_depth_m) & (values <= self.max_depth_m)]
        return values.astype(np.float32)

    def estimate_distance_and_bearing(
        self,
        bbox: Tuple[int, int, int, int],
        center_x: float,
        center_y: float,
        frame_w: int,
        frame_h: int,
    ) -> Tuple[float, float, int, float, float]:
        """
        使用 RealSense 深度图测距，并进行摄像头安装位置补偿。

        返回：
        - distance_m：补偿后的小车中心/控制参考点到目标距离，单位 m；
        - bearing_rad：原始相机系水平角，目标在图像右侧为正；
        - depth_valid_count：参与深度估计的有效像素数量；
        - bearing_robot_rad：补偿后车体系水平角，目标在小车右侧为正；
        - depth_z_m：RealSense 原始 Z 深度，单位 m。
        """
        bearing_rad = math.atan2(center_x - frame_w * 0.5, self.camera_focal_px)

        if self.latest_depth_image is None:
            return float("nan"), bearing_rad, 0, float("nan"), float("nan")

        depth = self.latest_depth_image
        dh, dw = depth.shape[:2]
        sx = dw / float(frame_w)
        sy = dh / float(frame_h)
        cx = int(round(center_x * sx))
        cy = int(round(center_y * sy))
        r = max(1, int(self.depth_roi_radius_px))

        x1 = max(0, cx - r)
        x2 = min(dw, cx + r + 1)
        y1 = max(0, cy - r)
        y2 = min(dh, cy + r + 1)
        values = self._valid_depth_values(depth[y1:y2, x1:x2])

        # 若中心点正好是深度空洞，则扩大到目标框区域内取中位数。
        if values.size < self.depth_min_valid_pixels:
            bx, by, bw, bh = bbox
            bx1 = max(0, int(round(bx * sx)))
            by1 = max(0, int(round(by * sy)))
            bx2 = min(dw, int(round((bx + bw) * sx)))
            by2 = min(dh, int(round((by + bh) * sy)))
            roi = depth[by1:by2, bx1:bx2]
            if roi.size > 0:
                # 目标框可能较大，抽样可降低计算量。
                step = max(1, int(math.sqrt(roi.size / 1200.0)))
                values = self._valid_depth_values(roi[::step, ::step])

        if values.size < self.depth_min_valid_pixels:
            return float("nan"), bearing_rad, int(values.size), float("nan"), float("nan")

        # RealSense depth frame 的数值是沿摄像头光轴方向的 Z 深度。
        depth_z_m = float(np.median(values))

        # 对原始 Z 深度做低通滤波，减少深度抖动。
        alpha = self.clamp(self.distance_filter_alpha, 0.0, 1.0)
        if math.isfinite(self.filtered_distance_m):
            depth_z_m = alpha * depth_z_m + (1.0 - alpha) * self.filtered_distance_m
        self.filtered_distance_m = depth_z_m

        # 将相机系深度/方位角补偿为车体系距离/方位角。
        distance_m, bearing_robot_rad = self.compensate_camera_to_robot(depth_z_m, bearing_rad)
        return distance_m, bearing_rad, int(values.size), bearing_robot_rad, depth_z_m

    def detect_target(self, frame: np.ndarray) -> Tuple[DetectionResult, np.ndarray]:
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        mask = self.build_color_mask(hsv)
        contours, _hierarchy = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return DetectionResult(), mask

        best_contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(best_contour))
        x, y, w, h = cv2.boundingRect(best_contour)

        # 避免太细长的干扰物
        aspect_ratio = w / float(h + 1e-6)
        if aspect_ratio < 0.3 or aspect_ratio > 3.0:
           return DetectionResult(), mask

        # 填充率 = 轮廓面积 / 外接矩形面积
        extent = area / float(w * h + 1e-6)
        if extent < 0.25:
           return DetectionResult(), mask
        if area < self.min_contour_area:
           return DetectionResult(), mask

        mu = cv2.moments(best_contour)
        if abs(mu["m00"]) < 1e-6:
            return DetectionResult(), mask

        cx = float(mu["m10"] / mu["m00"])
        cy = float(mu["m01"] / mu["m00"])
        bbox = cv2.boundingRect(best_contour)
        distance_m, bearing_rad, depth_valid_count, bearing_robot_rad, depth_z_m = self.estimate_distance_and_bearing(
            bbox, cx, cy, frame.shape[1], frame.shape[0]
        )

        return DetectionResult(
            found=True,
            center=(cx, cy),
            area=area,
            bbox=bbox,
            contour=best_contour,
            distance_m=distance_m,
            bearing_rad=bearing_rad,
            bearing_robot_rad=bearing_robot_rad,
            depth_z_m=depth_z_m,
            depth_valid_count=depth_valid_count,
        ), mask

    # --------------------------
    # 控制器
    # --------------------------
    def update_auto_desired_distance(self, distance_m: float) -> None:
        if not self.auto_set_desired_distance:
            return
        if self.desired_distance_m > 0.0:
            return
        if not math.isfinite(distance_m) or distance_m <= 0.0:
            return

        samples = max(1, self.auto_desired_distance_samples)
        self.auto_desired_distance_buffer.append(distance_m)
        if len(self.auto_desired_distance_buffer) < samples:
            return
        self.desired_distance_m = float(np.median(np.array(self.auto_desired_distance_buffer[-samples:], dtype=float)))
        self.auto_desired_distance_buffer.clear()
        self.get_logger().info(f"desired_distance_m auto locked by RealSense depth: {self.desired_distance_m:.3f} m")

    def compute_theory_control(self, d: float, phi: float, error_distance: float) -> Tuple[float, float]:
        """
        按 .md 理论推导结果形式计算 v 和 omega。

            v     = k_d(d-d_des)cos(phi) + d*omega_c*sin(phi)
            omega = [k_d(d-d_des)sin(phi) - d*omega_c*cos(phi)] / d_p

        其中：
        - d 使用补偿后的“小车中心/控制参考点到目标距离”；
        - phi 使用补偿后的车体系方位角换算得到；
        - d_p 为 control_point_offset_m，不应为 0。
        """
        d_p = float(self.control_point_offset_m)
        if abs(d_p) < 1e-4:
            # d_p 过小时 omega 公式会奇异，这里做保护，避免程序崩溃。
            d_p = 1e-4 if d_p >= 0.0 else -1e-4

        k_d = float(self.kp_distance)
        omega_c = float(self.desired_orbit_angular_speed_rad_s)

        v = k_d * error_distance * math.cos(phi) + d * omega_c * math.sin(phi)
        omega = (k_d * error_distance * math.sin(phi) - d * omega_c * math.cos(phi)) / d_p
        return v, omega

    def compute_control(self, det: DetectionResult, frame: np.ndarray) -> Tuple[Twist, float, float, float]:
        cmd = Twist()
        frame_h, frame_w = frame.shape[:2]
        frame_area = float(frame_w * frame_h)

        # nominal_x_ratio 是“车体系期望参考线”。如果摄像头正装，它就是图像参考线。
        # 摄像头斜装时，将车体系参考角换算到相机图像中，得到 compensated_x_ratio。
        nominal_x_ratio = self.left_x_ratio if self.orbit_side == "left" else self.right_x_ratio
        (
            desired_x_ratio,
            desired_bearing_robot,
            desired_bearing_camera,
            yaw_offset,
            raw_ref_x_ratio,
        ) = self.get_compensated_reference(nominal_x_ratio)
        desired_x = desired_x_ratio * float(frame_w)

        error_x = (det.center[0] - desired_x) / float(frame_w)
        error_x = self.apply_deadband(error_x, self.deadband_x_ratio)

        # det.bearing_robot_rad 已经包含：
        # 1. 摄像头偏航角补偿；
        # 2. 摄像头安装位置平移补偿。
        bearing_robot = det.bearing_robot_rad if math.isfinite(det.bearing_robot_rad) else float("nan")
        error_bearing = bearing_robot - desired_bearing_robot if math.isfinite(bearing_robot) else float("nan")
        if math.isfinite(error_bearing):
            error_bearing = self.apply_deadband(error_bearing, self.deadband_bearing_rad)

        self.last_nominal_ref_x_ratio = nominal_x_ratio
        self.last_compensated_ref_x_ratio = desired_x_ratio
        self.last_desired_bearing_robot_rad = desired_bearing_robot
        self.last_desired_bearing_camera_rad = desired_bearing_camera
        self.last_bearing_robot_rad = bearing_robot
        self.last_error_bearing_rad = error_bearing
        self.last_phi_rad = float("nan")
        self.last_theory_v = float("nan")
        self.last_theory_omega = float("nan")
        self.last_effective_omega_c = float("nan")

        if self.use_theory_controller and self.use_distance_control and math.isfinite(det.distance_m):
            # .md 理论结果形式控制器。
            self.update_auto_desired_distance(det.distance_m)
            if self.desired_distance_m > 0.0 and math.isfinite(bearing_robot):
                error_distance = det.distance_m - self.desired_distance_m
                error_distance = self.apply_deadband(error_distance, self.deadband_distance_m)

                # bearing_robot：目标在车体右侧为正；
                # 若理论文档中 phi 按左/逆时针为正，则默认 phi=-bearing_robot。
                phi = self.bearing_to_phi_sign * bearing_robot
                linear_x, angular_z = self.compute_theory_control(det.distance_m, phi, error_distance)

                # 侧向摄像头固定方位角模式下，给一个基础环绕角速度，
                # 避免 e_d 接近 0 时 angular.z 也接近 0，导致小车只向前不绕圈。
                if self.use_fixed_target_bearing_robot:
                    d_ref = max(0.2, self.desired_distance_m)

                    # 基础环绕角速度：v / R
                    omega_base = abs(linear_x) / d_ref

                    # 逆时针环绕，目标在左侧，ROS 标准下 angular.z 应为正。
                    if self.desired_target_bearing_robot_deg < 0.0:
                        omega_base = abs(omega_base)
                    else:
                        omega_base = -abs(omega_base)

                    # 距离修正：距离太远时多向目标内侧转，距离太近时少转或向外修正。
                    angular_z = omega_base + self.kp_distance * error_distance

                self.last_phi_rad = phi
                self.last_theory_v = linear_x
                self.last_theory_omega = angular_z
                self.last_effective_omega_c = self.desired_orbit_angular_speed_rad_s
            else:
                error_distance = float("nan")
                linear_x = 0.0
                angular_z = 0.0
        elif self.use_distance_control and math.isfinite(det.distance_m):
            # 备用：原视觉伺服近似控制器。
            self.update_auto_desired_distance(det.distance_m)
            if self.desired_distance_m > 0.0:
                error_distance = det.distance_m - self.desired_distance_m
                error_distance = self.apply_deadband(error_distance, self.deadband_distance_m)
                if error_distance > 0.0:
                    linear_x = self.base_forward_speed + self.kp_distance * error_distance
                elif error_distance < 0.0:
                    linear_x = self.kp_distance * error_distance
                else:
                    linear_x = 0.0
            else:
                error_distance = float("nan")
                linear_x = 0.0

            if self.use_bearing_error_control and math.isfinite(error_bearing):
                angular_z = -self.kp_bearing * error_bearing
            else:
                angular_z = -self.kp_x * error_x
        else:
            # 深度无效时的兜底：只根据颜色面积缓慢调整，不再计算真实距离。
            area_ratio = det.area / frame_area
            error_area = self.desired_area_ratio - area_ratio
            linear_x = self.base_forward_speed + self.kp_area * error_area
            error_distance = float("nan")
            angular_z = -self.kp_x * error_x

        if self.reverse_angular_direction:
            angular_z = -angular_z

        cmd.linear.x = self.clamp(linear_x, -self.max_linear_speed, self.max_linear_speed)
        cmd.angular.z = self.clamp(angular_z, -self.max_angular_speed, self.max_angular_speed)

        return cmd, desired_x_ratio, error_x, error_distance

    def smooth_cmd(self, raw_cmd: Twist) -> Twist:
        """对最终速度指令做低通滤波和加速度限制，减少实车顿挫。"""
        if not self.enable_cmd_smoothing:
            self.last_cmd_time = time.time()
            return raw_cmd

        now = time.time()
        dt = max(1.0 / max(1.0, self.fps), min(0.20, now - self.last_cmd_time))
        self.last_cmd_time = now

        alpha = self.clamp(float(self.cmd_smoothing_alpha), 0.0, 1.0)

        # 1）一阶低通滤波：先把突变速度变平滑。
        target_linear = alpha * raw_cmd.linear.x + (1.0 - alpha) * self.last_cmd.linear.x
        target_angular = alpha * raw_cmd.angular.z + (1.0 - alpha) * self.last_cmd.angular.z

        # 2）加速度限制：再限制每一帧最大变化量。
        max_dv = max(0.0, self.max_linear_accel) * dt
        max_dw = max(0.0, self.max_angular_accel) * dt

        smooth = Twist()
        smooth.linear.x = self.last_cmd.linear.x + self.clamp(
            target_linear - self.last_cmd.linear.x, -max_dv, max_dv
        )
        smooth.angular.z = self.last_cmd.angular.z + self.clamp(
            target_angular - self.last_cmd.angular.z, -max_dw, max_dw
        )

        smooth.linear.x = self.clamp(smooth.linear.x, -self.max_linear_speed, self.max_linear_speed)
        smooth.angular.z = self.clamp(smooth.angular.z, -self.max_angular_speed, self.max_angular_speed)
        return smooth

    def publish_stop(self) -> None:
        stop_cmd = Twist()
        self.cmd_pub.publish(stop_cmd)
        self.last_cmd = stop_cmd

    # --------------------------
    # 调试图发布
    # --------------------------
    def _ui(self, value: float) -> int:
        return max(1, int(round(value * max(0.5, self.ui_scale))))

    def draw_panel(self, image: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.58) -> None:
        h_img, w_img = image.shape[:2]
        x1 = max(0, min(w_img - 1, x))
        y1 = max(0, min(h_img - 1, y))
        x2 = max(0, min(w_img, x + w))
        y2 = max(0, min(h_img, y + h))
        if x2 <= x1 or y2 <= y1:
            return
        roi = image[y1:y2, x1:x2]
        overlay = roi.copy()
        cv2.rectangle(overlay, (0, 0), (x2 - x1, y2 - y1), (20, 20, 20), -1)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
        cv2.rectangle(image, (x1, y1), (x2, y2), (75, 75, 75), 1)

    def draw_text(self, image: np.ndarray, text: str, x: int, y: int, scale: float = 0.55,
                  color: Tuple[int, int, int] = (245, 245, 245), thickness: int = 1) -> None:
        cv2.putText(
            image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
            scale * max(0.5, self.ui_scale), color, max(1, self._ui(thickness)), cv2.LINE_AA
        )

    def draw_dashed_line(self, image: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int],
                         color: Tuple[int, int, int], thickness: int = 1,
                         dash_len: int = 12, gap_len: int = 8) -> None:
        x1, y1 = pt1
        x2, y2 = pt2
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist < 1.0:
            return
        vx = (x2 - x1) / dist
        vy = (y2 - y1) / dist
        step = dash_len + gap_len
        n = int(dist // step) + 1
        for i in range(n):
            start = i * step
            end = min(start + dash_len, dist)
            sx = int(round(x1 + vx * start))
            sy = int(round(y1 + vy * start))
            ex = int(round(x1 + vx * end))
            ey = int(round(y1 + vy * end))
            cv2.line(image, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)

    def draw_corner_box(self, image: np.ndarray, x: int, y: int, w: int, h: int,
                        color: Tuple[int, int, int] = (0, 255, 120), thickness: int = 2) -> None:
        corner = max(self._ui(14), min(w, h) // 4)
        t = max(1, self._ui(thickness))
        x2, y2 = x + w, y + h
        cv2.line(image, (x, y), (x + corner, y), color, t, cv2.LINE_AA)
        cv2.line(image, (x, y), (x, y + corner), color, t, cv2.LINE_AA)
        cv2.line(image, (x2, y), (x2 - corner, y), color, t, cv2.LINE_AA)
        cv2.line(image, (x2, y), (x2, y + corner), color, t, cv2.LINE_AA)
        cv2.line(image, (x, y + h), (x + corner, y + h), color, t, cv2.LINE_AA)
        cv2.line(image, (x, y + h), (x, y + h - corner), color, t, cv2.LINE_AA)
        cv2.line(image, (x2, y + h), (x2 - corner, y + h), color, t, cv2.LINE_AA)
        cv2.line(image, (x2, y + h), (x2, y + h - corner), color, t, cv2.LINE_AA)

    def draw_bar(self, image: np.ndarray, x: int, y: int, w: int, h: int, value: float,
                 min_value: float, max_value: float, label: str, unit: str = "") -> None:
        if max_value <= min_value:
            return
        value_clamped = self.clamp(value, min_value, max_value)
        ratio = (value_clamped - min_value) / (max_value - min_value)
        cv2.rectangle(image, (x, y), (x + w, y + h), (70, 70, 70), 1)
        cv2.rectangle(image, (x + 1, y + 1), (x + int((w - 2) * ratio), y + h - 1), (80, 210, 255), -1)
        if min_value < 0.0 < max_value:
            zero_x = x + int(w * ((0.0 - min_value) / (max_value - min_value)))
            cv2.line(image, (zero_x, y - self._ui(2)), (zero_x, y + h + self._ui(2)), (230, 230, 230), 1)
        self.draw_text(image, f"{label}: {value:.3f}{unit}", x, y - self._ui(5), 0.42)

    def publish_debug_image(self, frame: np.ndarray, mask: np.ndarray, det: DetectionResult,
                            cmd: Twist, desired_x_ratio: float, error_x: float,
                            error_distance: float) -> None:
        vis = frame.copy()
        h, w = vis.shape[:2]

        now = time.time()
        dt = max(1e-6, now - self.last_debug_time)
        instant_fps = 1.0 / dt
        self.display_fps = 0.85 * self.display_fps + 0.15 * instant_fps if self.display_fps > 0.0 else instant_fps
        self.last_debug_time = now

        if self.show_mask:
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            mask_bgr[:, :, 0] = 0
            mask_bgr[:, :, 1] = mask
            mask_bgr[:, :, 2] = mask
            vis = cv2.addWeighted(vis, 0.82, mask_bgr, 0.28, 0.0)

        desired_x = int(desired_x_ratio * float(w))
        center_x = w // 2
        nominal_x = int(self.last_nominal_ref_x_ratio * float(w))
        self.draw_dashed_line(vis, (center_x, 0), (center_x, h), (95, 95, 95), 1)
        if self.show_uncompensated_ref_line and self.enable_camera_yaw_compensation:
            self.draw_dashed_line(vis, (nominal_x, 0), (nominal_x, h), (160, 120, 255), 1)
            self.draw_text(vis, "RAW REF", nominal_x + self._ui(6), self._ui(72), 0.40, (160, 120, 255), 1)
        self.draw_dashed_line(vis, (desired_x, 0), (desired_x, h), (0, 230, 255), 2)
        self.draw_text(vis, "CENTER", center_x + self._ui(6), self._ui(24), 0.45, (120, 120, 120), 1)
        self.draw_text(vis, "YAW REF", desired_x + self._ui(6), self._ui(48), 0.45, (0, 230, 255), 1)

        self.draw_panel(vis, self._ui(10), self._ui(10), self._ui(360), self._ui(122), alpha=0.62)
        status = "TRACKING" if det.found else "SEARCHING"
        status_color = (90, 255, 120) if det.found else (0, 190, 255)
        source_txt = "RealSense + theory" if (self.use_realsense_depth and self.use_theory_controller) else ("RealSense depth" if self.use_realsense_depth else "color only")
        self.draw_text(vis, "COLOR ORBIT TRACKER", self._ui(22), self._ui(36), 0.58)
        self.draw_text(vis, f"STATUS: {status}", self._ui(22), self._ui(62), 0.52, status_color, 1)
        fixed_txt = "fixed" if self.use_fixed_target_bearing_robot else self.orbit_side
        self.draw_text(vis, f"target={self.target_color} ref={fixed_txt}", self._ui(150), self._ui(62), 0.42)
        self.draw_text(vis, f"distance source: {source_txt}", self._ui(22), self._ui(82), 0.40, (220, 220, 220), 1)
        yaw_state = "ON" if self.enable_camera_yaw_compensation else "OFF"
        pos_state = "ON" if self.enable_camera_position_compensation else "OFF"
        self.draw_text(vis, f"yaw: {yaw_state} {self.camera_yaw_offset_deg:+.1f} deg", self._ui(22), self._ui(102), 0.40, (220, 220, 220), 1)
        self.draw_text(vis, f"pos: {pos_state} x={self.camera_offset_x_m:+.2f} y={self.camera_offset_y_m:+.2f} m", self._ui(170), self._ui(102), 0.40, (220, 220, 220), 1)

        if self.show_fps:
            self.draw_panel(vis, w - self._ui(118), self._ui(10), self._ui(105), self._ui(42), alpha=0.55)
            self.draw_text(vis, f"FPS {self.display_fps:4.1f}", w - self._ui(105), self._ui(38), 0.55)

        area_ratio = 0.0
        if det.found:
            x, y, bw, bh = det.bbox
            area_ratio = det.area / float(w * h)
            cv2.drawContours(vis, [det.contour], -1, (0, 180, 255), 1, cv2.LINE_AA)
            self.draw_corner_box(vis, x, y, bw, bh, (80, 255, 120), 2)
            cv2.circle(vis, (int(det.center[0]), int(det.center[1])), self._ui(5), (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(vis, (int(det.center[0]), int(det.center[1])), self._ui(11), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(vis, (desired_x, int(det.center[1])), (int(det.center[0]), int(det.center[1])), (0, 230, 255), 2, cv2.LINE_AA)

            tag_y = max(self._ui(24), y - self._ui(10))
            tag_x = max(self._ui(8), min(w - self._ui(205), x))
            self.draw_panel(vis, tag_x, tag_y - self._ui(24), self._ui(200), self._ui(24), alpha=0.56)
            dist_txt = "nan" if not math.isfinite(det.distance_m) else f"{det.distance_m:.2f} m"
            self.draw_text(vis, f"TARGET  depth={dist_txt}", tag_x + self._ui(7), tag_y - self._ui(6), 0.42)
        else:
            cx, cy = w // 2, h // 2
            cv2.circle(vis, (cx, cy), self._ui(42), (0, 180, 255), 2, cv2.LINE_AA)
            self.draw_text(vis, "TARGET LOST", cx - self._ui(75), cy - self._ui(8), 0.64, (0, 190, 255), 2)
            self.draw_text(vis, "searching by angular.z", cx - self._ui(92), cy + self._ui(22), 0.45)

        panel_w = self._ui(300)
        panel_h = self._ui(278)
        px = w - panel_w - self._ui(10)
        py = h - panel_h - self._ui(12)
        self.draw_panel(vis, px, py, panel_w, panel_h, alpha=0.62)
        self.draw_text(vis, "CONTROL DATA", px + self._ui(13), py + self._ui(28), 0.55)
        distance_txt = "nan" if not (det.found and math.isfinite(det.distance_m)) else f"{det.distance_m:.3f} m"
        depth_z_txt = "nan" if not (det.found and math.isfinite(det.depth_z_m)) else f"{det.depth_z_m:.3f} m"
        bearing_cam_txt = "nan" if not (det.found and math.isfinite(det.bearing_rad)) else f"{math.degrees(det.bearing_rad):+.1f} deg"
        bearing_robot_txt = "nan" if not (det.found and math.isfinite(det.bearing_robot_rad)) else f"{math.degrees(det.bearing_robot_rad):+.1f} deg"
        e_bearing_txt = "nan" if not math.isfinite(self.last_error_bearing_rad) else f"{math.degrees(self.last_error_bearing_rad):+.1f} deg"
        phi_txt = "nan" if not math.isfinite(self.last_phi_rad) else f"{math.degrees(self.last_phi_rad):+.1f} deg"
        omega_c_txt = "nan" if not math.isfinite(self.last_effective_omega_c) else f"{self.last_effective_omega_c:+.3f} rad/s"
        ed_txt = "nan" if not math.isfinite(error_distance) else f"{error_distance:+.3f} m"
        desired_txt = f"{self.desired_distance_m:.3f} m" if self.desired_distance_m > 0.0 else "AUTO locking"
        self.draw_text(vis, f"depth_z raw: {depth_z_txt}", px + self._ui(13), py + self._ui(56), 0.40)
        self.draw_text(vis, f"distance C: {distance_txt}", px + self._ui(13), py + self._ui(78), 0.40)
        self.draw_text(vis, f"desired   : {desired_txt}", px + self._ui(13), py + self._ui(100), 0.40)
        self.draw_text(vis, f"cam bearing  : {bearing_cam_txt}", px + self._ui(13), py + self._ui(122), 0.40)
        self.draw_text(vis, f"robot bearing: {bearing_robot_txt}", px + self._ui(13), py + self._ui(144), 0.40)
        self.draw_text(vis, f"e_bearing    : {e_bearing_txt}", px + self._ui(13), py + self._ui(166), 0.40)
        self.draw_text(vis, f"depth valid px: {det.depth_valid_count}", px + self._ui(13), py + self._ui(188), 0.40)
        self.draw_text(vis, f"e_x={error_x:+.3f} e_d={ed_txt}", px + self._ui(13), py + self._ui(210), 0.40)
        self.draw_text(vis, f"phi(md): {phi_txt}", px + self._ui(13), py + self._ui(232), 0.40)
        self.draw_text(vis, f"omega_c: {omega_c_txt}", px + self._ui(13), py + self._ui(254), 0.40)

        bx = self._ui(18)
        by = h - self._ui(58)
        bw_bar = min(self._ui(255), max(self._ui(160), w - self._ui(365)))
        self.draw_panel(vis, bx - self._ui(8), by - self._ui(30), self._ui(290), self._ui(78), alpha=0.55)
        self.draw_bar(vis, bx, by, bw_bar, self._ui(13), cmd.linear.x, -self.max_linear_speed, self.max_linear_speed, "linear.x", " m/s")
        self.draw_bar(vis, bx, by + self._ui(34), bw_bar, self._ui(13), cmd.angular.z, -self.max_angular_speed, self.max_angular_speed, "angular.z", " rad/s")

        if self.show_mini_mask:
            mini_w = self._ui(130)
            mini_h = self._ui(92)
            mask_small = cv2.resize(mask, (mini_w, mini_h), interpolation=cv2.INTER_NEAREST)
            mask_small_bgr = cv2.cvtColor(mask_small, cv2.COLOR_GRAY2BGR)
            mx = self._ui(12)
            my = h - mini_h - self._ui(96)
            if my > self._ui(90):
                self.draw_panel(vis, mx - self._ui(4), my - self._ui(24), mini_w + self._ui(8), mini_h + self._ui(28), alpha=0.45)
                vis[my:my + mini_h, mx:mx + mini_w] = mask_small_bgr
                cv2.rectangle(vis, (mx, my), (mx + mini_w, my + mini_h), (180, 180, 180), 1)
                self.draw_text(vis, "MASK", mx, my - self._ui(7), 0.42)

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = "realsense_color_optical_frame" if self.use_realsense_depth else "camera"
        msg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
        msg.header = header
        self.debug_pub.publish(msg)

    # --------------------------
    # 主循环
    # --------------------------
    def timer_callback(self) -> None:
        frame = self.read_frame()
        if frame is None:
            self.publish_stop()
            return

        det, mask = self.detect_target(frame)
        cmd = Twist()
        nominal_x_ratio = self.left_x_ratio if self.orbit_side == "left" else self.right_x_ratio
        desired_x_ratio, *_ = self.get_compensated_reference(nominal_x_ratio)
        error_x = 0.0
        error_distance = float("nan")

        if det.found:
            self.last_seen_time = self.get_clock().now()
            cmd, desired_x_ratio, error_x, error_distance = self.compute_control(det, frame)
        else:
            lost_time = (self.get_clock().now() - self.last_seen_time).nanoseconds * 1e-9
            if lost_time < self.lost_timeout_sec:
                cmd = Twist()
                cmd.linear.x = 0.8 * self.last_cmd.linear.x
                cmd.angular.z = 0.8 * self.last_cmd.angular.z
            else:
                cmd.linear.x = 0.0
                # 侧向摄像头模式下，搜索方向不要再由 orbit_side 决定，
                # 直接用 search_angular_sign 指定，避免目标丢失后固定顺时针原地转。
                sign = 1.0 if self.search_angular_sign >= 0.0 else -1.0
                cmd.angular.z = sign * abs(self.search_angular_speed)

        # 对最终速度指令做平滑处理，减少目标检测抖动造成的顿挫。
        cmd = self.smooth_cmd(cmd)
        self.cmd_pub.publish(cmd)
        self.last_cmd = cmd
        self.publish_debug_image(frame, mask, det, cmd, desired_x_ratio, error_x, error_distance)

    def destroy_node(self) -> bool:
        self.publish_stop()
        time.sleep(0.05)
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        if self.rs_pipeline is not None:
            try:
                self.rs_pipeline.stop()
            except Exception:
                pass
            self.rs_pipeline = None
        return super().destroy_node()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = ColorOrbitTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
