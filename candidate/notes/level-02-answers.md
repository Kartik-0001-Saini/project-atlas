# Level 2 Engineering Answers

1. **Black Box Design:** I chose a machine-readable `candidate/black-box/handover.json` plus a short `handover.md`. The JSON separates source-grounded facts from verified, false, obsolete, and unverified shift-record claims, and it stores the exact benchmark means and run commands for cold handoff.

2. **Contradictions Caught:** REC-01's 0.28 m central-barrier assumption is obsolete: the current obstacle and soak scenarios use 0.42 m barriers (scenario files, obstacle entries). REC-02's claimed 0.80 speed cap is false: `packages/robot-model/index.js` sets the maximum to 1.0 and `packages/simulation-engine/index.js` enforces that value; the optimized six-scenario benchmark passed at 1.0.

3. **Optimization Hypothesis & Result:** The baseline averaged 8.5 move commands, while the controller limited each move to speedScale 0.55; fixed command overhead made reducing motion duration a better target than removing commands. I raised speedScale to 1.0: across six scenarios and two seeds each, mean simTime fell from 7.4998 s to 5.8036 s (22.62%), with joint movement 12.2683 rad before and after, path length 2.1123 m to 2.1121 m, and command count unchanged at 8.5.

4. **Trade-Offs & Continuity:** The change did not reduce geometric clearance or bypass swept checks, and both benchmark sets had zero collisions and violations; it did increase commanded speed to the simulator's maximum, while real vibration and settling behavior are not modeled. The handover is designed to be self-contained, but I did not test it in a fresh AI chat: **TODO (human to fill)**.
