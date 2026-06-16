# color_orbit_tracker_py

ROS 2 Jazzy Python package for color-based orbit tracking using Intel RealSense depth.

This version uses the result form from `单机器人静止目标环绕控制.md` for the core controller:

```text
v     = k_d(d-d_des)cos(phi) + d*omega_c*sin(phi)
omega = [k_d(d-d_des)sin(phi) - d*omega_c*cos(phi)] / d_p
```

Key parameters are in `config/params.yaml`:

- `use_theory_controller`: true to use the Markdown theoretical controller.
- `desired_distance_m`: desired orbit radius `d_des`.
- `kp_distance`: distance gain `k_d`.
- `control_point_offset_m`: control-point offset `d_p`; must be greater than zero.
- `desired_orbit_angular_speed_rad_s`: desired orbit angular speed `omega_c`; positive is counterclockwise in the theory convention.
- `camera_yaw_offset_deg`: D435i yaw mounting compensation; right positive, left negative.
- `bearing_to_phi_sign`: default `-1.0`, because code bearing is right-positive while the Markdown local angle phi is left/CCW-positive.

Build and run:

```bash
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select color_orbit_tracker_py
source install/setup.bash
ros2 launch color_orbit_tracker_py color_orbit_tracker.launch.py
```
