# PROJECT ATLAS Level 2 handover

## Current state

The JavaScript candidate is in `candidate/controller/missionController.js`; its obstacle-derived waypoint planner is `candidate/strategies/planner.js`. The planner now commands `speedScale: 1.0`, which is the simulator's documented maximum. It still solves IK for each waypoint and checks every segment with the simulator's swept collision checker. The controller reads object, destination, and obstacle data at runtime, verifies grasp state, retries after slip, and only corrects placement yaw when the destination has a non-null `yawTolerance`.

The six-scenario baseline is in `candidate/experiments/baseline_metrics.json`. On seeds 100 and 101, speed 1.0 reduced average simulated time from **7.4998 s to 5.8036 s (22.62%)**. Joint movement remained 12.2683 rad, path length remained about 2.112 m, and command count remained 8.5. Both benchmark sets passed 12/12 with zero collisions and zero constraint violations. The scenario-by-scenario before/after values are in `handover.json`.

## Grounded facts and traps

- The allowed `speedScale` range is `[0.05, 1.0]`, not `[0.05, 0.80]` (`packages/robot-model/index.js:111-114`, `packages/simulation-engine/index.js:552-561`).
- The raw kinematics `solveIK` defaults to home joints, but the public `tools.solveIK` wrapper seeds from current engine joints when omitted (`packages/kinematics/index.js:393-395`, `packages/robot-tools/index.js:58-60`). Pass explicit previous joints when maintaining a route; do not repeat the old public-API claim without this distinction.
- The barrier in the current obstacle and soak scenarios is 0.42 m, not the replaced 0.28 m barrier (`scenarios/public/obstacle_barrier.json:53-56`, `scenarios/public/soak_test_fault.json:53-56`). The separate `efficiency_corridor` lower baffle is 0.28 m high and has an overhead duct (`scenarios/public/efficiency_corridor.json:53-64`).
- Carried-object collision geometry is included (`packages/collision-engine/index.js:408-421,559-560`). The energy module is 0.08 m tall (`scenarios/public/efficiency_corridor.json:35-39`).
- A close can fail with a deterministic injected `GRIPPER_SLIP_FAULT`; inspect the gripper, open, and retry. The raw trace's fault diagnosis points to slip, not IK (`packages/simulation-engine/index.js:919-932`, `assessment/level-02/shift-records/06_raw_fault_trace.json`).
- The public fault scenario is named `soak_test_fault`; `soak_test_station_a` in REC-06 is not a registered public scenario ID.

## Optimization and trade-off

The baseline controller used speed 0.55 and averaged 8.5 move commands, so command overhead was fixed and command count did not explain the reducible motion time. Raising speed to 1.0 changed no waypoints, collision margins, or command count. Swept checking remained enabled and all six scenarios stayed collision-free. The simulator does not model real actuator vibration, heat, or settling, so the real-world effect of maximum speed remains unverified.

## Runbook

```bash
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --save-baseline
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline
npm run sim -- --scenario efficiency_corridor --seed 42
npm run validate -- --level 1
npm run validate -- --level 2
```

Full record-by-record claim statuses, exact metric means, API response caveats, and remaining uncertainties are in `candidate/black-box/handover.json`. The current planner uses a finite detour candidate set; an unseen dense obstacle layout may still defeat it. No Level 3 context is needed for Level 2.
