# Level 1 Engineering Answers

1. **Language & Routing Approach:** I chose JavaScript ES modules. The controller reads the object and destination poses and the obstacle list from the scan, builds candidate detours from obstacle bounds, solves IK at each waypoint, and accepts a segment only after the simulator reports no swept collision. Routes use the same process for approach, pickup, carry, and release.

2. **Physical Limits & Swept Collisions:** Swept collision checking mattered most: a clear gripper endpoint does not mean the arm links or carried module clear an obstacle. The planner checks every candidate joint-space segment, and the controller approaches from above before grasping and releases close to the destination surface.

3. **Fault & Uncertainty Recovery:** The controller checks both the close result and `inspectGripper()`. If a slip occurs or the module is not held, it opens the gripper and retries from the sensed object pose; it uses reported sensor positions directly without adding an XY correction. It only applies a destination yaw correction when `yawTolerance` is non-null; otherwise it preserves the pickup yaw.

4. **Custom Scenario & Verification:** I added `double_obstacle_two_slips.json`, with a box and a tall cylinder centered at `[0.66, 0.10, 0.40]`, rotated source yaw, bounded sensor noise, and two injected slip attempts. It passed the sim CLI at seed 2024 with zero collisions and violations; dense obstacle layouts that block all candidate routes could still defeat the planner. One detail I verified myself: TODO (human to fill)
