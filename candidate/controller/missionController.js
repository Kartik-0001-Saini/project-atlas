import { executeRoute } from '../strategies/planner.js';

const data = (r) => {
  if (!r?.ok) throw new Error(`${r?.code ?? 'TOOL_ERROR'}: ${r?.message ?? ''}`);
  return r.data;
};

export async function runMission(tools, context = {}) {
  const env = data(tools.scanEnvironment());
  const object = env.objects.find((o) => o.id === (env.destination?.targetObjectId ?? 'EM-01')) ?? env.objects[0];
  if (!object || !env.destination) throw new Error('Environment is missing the target object or destination.');

  // Sensor readings are used as reported: adding a compensating XY offset would
  // turn bounded uncertainty into a systematic placement error.
  const source = data(tools.getObjectPose(object.id));
  const pickYaw = Number.isFinite(source.yaw) ? source.yaw : 0;
  // Only correct the carried object's yaw when the mission evaluates yaw.
  // A null yawTolerance means preserve the grasp orientation through placement.
  const dyaw = env.destination.yawTolerance != null
    ? (( ((env.destination.yaw ?? 0) - pickYaw + Math.PI) % (2 * Math.PI) + (2 * Math.PI)) % (2 * Math.PI)) - Math.PI
    : 0;
  const placeYaw = pickYaw + dyaw;
  const pick = source.position;
  const drop = env.destination.position;
  const approach = 0.16;

  // Pre-check the same place pose and yaw that the route planner will execute.
  const placeReachability = tools.solveIK(
    { position: [drop[0], drop[1], drop[2] + approach], yaw: placeYaw },
    { seedJoints: data(tools.getJointPositions()) },
  );
  if (!placeReachability.ok) throw new Error(`Destination approach is unreachable: ${placeReachability.message}`);

  executeRoute(tools, [pick[0], pick[1], pick[2] + approach], pickYaw, env);
  executeRoute(tools, pick, pickYaw, env);
  let grasped = false;
  for (let attempt = 0; attempt < 3; attempt++) {
    const close = tools.closeGripper();
    const gripper = data(tools.inspectGripper());
    if (close.ok && gripper.holdingObjectId === object.id) { grasped = true; break; }
    if (close.code === 'GRIPPER_SLIP_FAULT' || gripper.holdingObjectId !== object.id) {
      data(tools.openGripper());
      if (attempt === 2) throw new Error(`Unable to grasp ${object.id} after bounded retries (${close.code}).`);
      // Retry at the same sensed object location after reopening the jaws.
      executeRoute(tools, [pick[0], pick[1], pick[2] + approach], pickYaw, env);
      executeRoute(tools, pick, pickYaw, env);
      continue;
    }
    throw new Error(`Gripper close failed: ${close.message ?? close.code}`);
  }
  if (!grasped) throw new Error(`Gripper is not holding ${object.id}.`);

  const carriedEnv = { ...env, obstacles: env.obstacles };
  executeRoute(tools, [pick[0], pick[1], pick[2] + approach], pickYaw, carriedEnv);
  executeRoute(tools, [drop[0], drop[1], drop[2] + approach], placeYaw, carriedEnv);
  // The destination pose is the module center. Its 80 mm center height here is
  // 40 mm above the platform surface, within the safe release envelope.
  const releaseZ = drop[2];
  executeRoute(tools, [drop[0], drop[1], releaseZ], placeYaw, carriedEnv);
  data(tools.openGripper());
  const afterRelease = data(tools.inspectGripper());
  if (afterRelease.holdingObjectId) throw new Error('Object remained held after release.');
  const status = data(tools.getMissionStatus());
  return {
    controller: 'level-1-dynamic-cartesian-planner',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    missionStatus: status,
  };
}

export default runMission;
