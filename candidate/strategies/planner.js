// Deterministic Cartesian waypoint planner using only the public robot tools.
// Each edge is accepted only when a swept joint-space collision check is clear.
const unwrap = (r) => { if (!r?.ok) throw new Error(`${r?.code ?? 'TOOL_ERROR'}: ${r?.message ?? ''}`); return r.data; };

function ikCandidates(tools, position, yaw, seed) {
  const result = tools.solveIK({ position, yaw }, { seedJoints: seed });
  if (!result.ok) return [];
  return (result.data.allSolutions ?? []).map((s) => s.joints);
}

function edge(tools, from, to) {
  return unwrap(tools.checkCollision({ fromJoints: from, toJoints: to })).colliding === false;
}

// Make candidate routes around the sensed obstacle volumes. The route candidates
// are derived from obstacle bounds and are then checked against full swept geometry.
export function planCartesianRoute(tools, fromJoints, target, yaw, env) {
  const obstacles = env.obstacles ?? [];
  const source = unwrap(tools.computeFK(fromJoints)).tcp.position;
  const midX = (source[0] + target[0]) / 2;
  const midY = (source[1] + target[1]) / 2;
  const routes = [[]];
  const detours = [];
  for (const o of obstacles) {
    const p = o.position ?? o.center;
    if (!p) continue;
    const size = o.size ?? [2 * (o.radius ?? 0), 2 * (o.radius ?? 0), o.height ?? 0];
    const radius = Math.max(size[0] ?? 0, size[1] ?? 0) / 2;
    const high = (p[2] ?? 0) + (size[2] ?? 0) / 2 + 0.16;
    for (const clearance of [0.10, 0.22, 0.34, 0.48, 0.60]) {
      // Prefer a reachable lateral pass around tall fixtures; only approach their
      // top when the required clearance stays inside the arm's reachable volume.
      const z = Math.max(source[2], target[2], Math.min(high, 0.68));
      const r = radius + clearance;
      detours.push(
        [p[0] - r, p[1], z], [p[0] + r, p[1], z],
        [p[0], p[1] - r, z], [p[0], p[1] + r, z],
        [p[0] - r, p[1] - r, z], [p[0] - r, p[1] + r, z],
        [p[0] + r, p[1] - r, z], [p[0] + r, p[1] + r, z],
      );
    }
  }
  // Singles and pairs cover multiple obstacles without imposing scenario coordinates.
  for (const d of detours) routes.push([d]);
  for (let i = 0; i < detours.length; i++) for (let j = i + 1; j < detours.length; j++) routes.push([detours[i], detours[j]]);
  routes.sort((a, b) => a.length - b.length || routeLength(a, source, target) - routeLength(b, source, target));
  for (const route of routes) {
    let seed = fromJoints;
    let ok = true;
    const joints = [];
    for (const point of [...route, target]) {
      const candidates = ikCandidates(tools, point, yaw, seed);
      const next = candidates.find((q) => edge(tools, seed, q));
      if (!next) { ok = false; break; }
      joints.push(next); seed = next;
    }
    if (ok) return joints;
  }
  throw new Error(`No collision-free route found to [${target.map((v) => v.toFixed(3)).join(', ')}]`);
}

function routeLength(route, source, target) {
  let prev = source, sum = 0;
  for (const p of [...route, target]) { sum += Math.hypot(p[0]-prev[0], p[1]-prev[1], p[2]-prev[2]); prev = p; }
  return sum;
}

export function executeRoute(tools, target, yaw, env, options = {}) {
  const current = unwrap(tools.getJointPositions());
  const route = planCartesianRoute(tools, current, target, yaw, env);
  for (const joints of route) unwrap(tools.moveJoints(joints, { speedScale: options.speedScale ?? 0.55 }));
}
