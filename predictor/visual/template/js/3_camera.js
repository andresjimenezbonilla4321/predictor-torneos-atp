// La cámara acompaña a la señal y al final se aleja para que se vea la red entera.
const mix = (a, b, u) => a + (b - a) * u;

function ease(u) {
  const v = Math.min(1, Math.max(0, u));
  return v * v * (3 - 2 * v);
}

function camera(t) {
  const { net, turn, width, height } = view;
  let front = net.xs[0];
  for (let k = 1; k <= net.last; k++) {
    const start = net.span[k - 1][0];
    front = mix(front, net.xs[k], ease((t - start) / (net.span[k][1] - start)));
  }
  const out = ease((t - net.done + 0.5) / 1.8);
  const wide = Math.min(1, width / height / 1.5);
  return {
    x: mix(front * 0.80 + 40, 105, out),
    yaw: mix(-0.95 + 0.035 * t, -0.50, out) + turn[0],
    pitch: mix(0.17, 0.13, out) + turn[1],
    distance: mix(730, 1060, out) / wide,
  };
}

// Devuelve la función que pasa un punto en 3D a la pantalla: [x, y, tamaño].
function projector(cam) {
  const { width, height } = view;
  const cosYaw = Math.cos(cam.yaw), sinYaw = Math.sin(cam.yaw);
  const cosPitch = Math.cos(cam.pitch), sinPitch = Math.sin(cam.pitch);
  const focal = height * 1.18;
  return (x, y, z) => {
    const dx = x - cam.x;
    const x1 = dx * cosYaw + z * sinYaw;
    const z1 = -dx * sinYaw + z * cosYaw;
    const y1 = y * cosPitch - z1 * sinPitch;
    const depth = y * sinPitch + z1 * cosPitch + cam.distance;
    const scale = focal / Math.max(60, depth);
    return [width / 2 + x1 * scale, height * 0.50 - y1 * scale, scale];
  };
}
