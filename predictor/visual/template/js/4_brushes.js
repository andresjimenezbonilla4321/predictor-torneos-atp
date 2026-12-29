// Lo que se usa para pintar: resplandores, curvas y texto.

// Un dibujo pequeño por color, que se estampa miles de veces.
const glow = [...COLORS, WHITE].map(([r, green, b]) => {
  const stampCanvas = document.createElement("canvas");
  stampCanvas.width = stampCanvas.height = 64;
  const q = stampCanvas.getContext("2d");
  const light = q.createRadialGradient(32, 32, 0, 32, 32, 32);
  light.addColorStop(0, "rgba(255,255,255,1)");
  light.addColorStop(0.14, `rgba(${r},${green},${b},.95)`);
  light.addColorStop(0.4, `rgba(${r},${green},${b},.22)`);
  light.addColorStop(1, `rgba(${r},${green},${b},0)`);
  q.fillStyle = light;
  q.fillRect(0, 0, 64, 64);
  return stampCanvas;
});

function stamp(x, y, radius, alpha, color) {
  if (alpha <= 0.01) return;
  g.globalAlpha = Math.min(1, alpha);
  g.drawImage(glow[color], x - radius, y - radius, 2 * radius, 2 * radius);
}

// Los cuatro puntos de la curva que une dos neuronas.
function curve(a, b, at, project) {
  const from = view.net.nodes[a], to = view.net.nodes[b], middle = (from.x + to.x) / 2;
  return [at[a], project(middle, from.y, from.z), project(middle, to.y, to.z), at[b]];
}

function traceCurve(path, [p0, p1, p2, p3]) {
  path.moveTo(p0[0], p0[1]);
  path.bezierCurveTo(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]);
}

function pointOn(p, u) {
  const v = 1 - u;
  return [0, 1].map(k => v * v * v * p[0][k] + 3 * v * v * u * p[1][k] + 3 * v * u * u * p[2][k] + u * u * u * p[3][k]);
}

const font = (size, weight) => `${weight} ${size}px "Segoe UI", system-ui, sans-serif`;

function text(content, x, y, size, color, align = "center", weight = 400) {
  g.font = font(size, weight);
  g.textAlign = align;
  g.textBaseline = "middle";
  g.lineJoin = "round";
  g.lineWidth = size * 0.28;
  g.strokeStyle = "rgba(5,7,15,.85)";
  g.strokeText(content, x, y);
  g.fillStyle = color;
  g.fillText(content, x, y);
}

// Una frase centrada en la página: en pantallas estrechas se encoge hasta que cabe.
function sentence(content, width, y, size, color, weight = 400) {
  g.font = font(size, weight);
  const room = 0.94 * width / g.measureText(content).width;
  text(content, width / 2, y, size * Math.min(1, room), color, "center", weight);
}
