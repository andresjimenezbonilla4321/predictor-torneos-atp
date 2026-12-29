// Un fotograma. Cada función pinta una cosa; draw(t) las llama en orden, de atrás hacia delante.
const LEVELS = 10;            // tonos de las conexiones
const BRIGHTEST = 0.42;       // el tono más vivo

function drawBackground() {
  const { width, height } = view;
  const back = g.createRadialGradient(width / 2, height * 0.45, 0, width / 2, height * 0.45, Math.max(width, height) * 0.75);
  back.addColorStop(0, "#0c1328");
  back.addColorStop(1, "#04060c");
  g.fillStyle = back;
  g.fillRect(0, 0, width, height);
}

// Tenue antes de usarse, encendida al pasar la señal y después apagándose poco a poco.
function edgeLight(e, t) {
  if (t < e.go) return 0.03;
  if (t < e.end) return 0.05 + 0.10 * e.w;
  return 0.04 + e.w * (0.07 + 0.30 * Math.exp(-(t - e.end) / 0.35));
}

// Pinta todas las conexiones y devuelve las que llevan una señal ahora mismo.
function drawConnections(t, at, project, unit) {
  const paths = COLORS.map(() => Array.from({ length: LEVELS }, () => new Path2D()));
  const moving = [];
  for (const e of view.net.edges) {
    const side = view.net.nodes[e.a].side, points = curve(e.a, e.b, at, project);
    const level = Math.min(LEVELS - 1, Math.floor(edgeLight(e, t) * LEVELS / BRIGHTEST));
    traceCurve(paths[side][level], points);
    if (t >= e.go && t < e.end) moving.push([e, points, side]);
  }
  g.lineWidth = 0.9 * unit;
  paths.forEach((levels, side) => levels.forEach((path, k) => {
    g.globalAlpha = (k + 0.5) * BRIGHTEST / LEVELS;
    g.strokeStyle = rgb(side);
    g.stroke(path);
  }));
  return moving;
}

function drawSignals(t, moving, unit) {
  g.lineCap = "round";
  for (const [e, points, side] of moving) {
    const u = (t - e.go) / (e.end - e.go);
    const head = pointOn(points, u), tail = pointOn(points, Math.max(0, u - 0.10));
    g.globalAlpha = 0.25 + 0.45 * e.w;
    g.strokeStyle = rgb(side);
    g.lineWidth = (1.1 + 1.6 * e.w) * unit;
    g.beginPath();
    g.moveTo(...tail);
    g.lineTo(...head);
    g.stroke();
    stamp(...head, (6 + 7 * e.w) * unit, 0.6 + 0.4 * e.w, side);
  }
}

// La neurona elegida: lo que más pesa en ella, en blanco, y a quién avisa, en su color.
function drawChosenWires(at, project, unit) {
  const { chosen, net } = view;
  if (chosen < 0) return;
  const wire = (a, b, color, width) => {
    g.globalAlpha = 0.85;
    g.strokeStyle = color;
    g.lineWidth = width * unit;
    g.beginPath();
    traceCurve(g, curve(a, b, at, project));
    g.stroke();
  };
  for (const [from, share] of net.into[chosen] || []) {
    wire(from, chosen, "#eef3ff", 1 + Math.min(3, Math.abs(share) / 8));
  }
  for (const e of net.edges) {
    if (e.a === chosen) wire(chosen, e.b, rgb(net.nodes[chosen].side), 1 + 1.5 * e.w);
  }
}

function drawChosenRing(at, unit) {
  if (view.chosen < 0) return;
  const [x, y, scale] = at[view.chosen];
  g.strokeStyle = "#fff";
  g.lineWidth = 2.2 * unit;
  g.beginPath();
  g.arc(x, y, Math.max(9 * unit, 8 * scale), 0, 7);
  g.stroke();
}

// Destello al recibir la señal y después su brillo real.
function drawNeurons(t, at) {
  view.net.nodes.forEach((v, i) => {
    const [x, y, scale] = at[i], since = t - v.at, big = v.layer === view.net.last ? 3.2 : 1;
    stamp(x, y, 6.5 * scale * big, since < 0 ? 0.30 : 0.12, 2);
    if (since < 0) return;
    const flash = Math.exp(-since / 0.28), rise = Math.min(1, since / 0.06);
    const alpha = rise * Math.min(1, 0.18 + 0.62 * v.act + 0.5 * flash);
    stamp(x, y, (6.5 + 5 * v.act + 8 * flash) * scale * big, alpha, v.side);
  });
}

function drawLayerNames(t, project, unit) {
  for (const [label, x, y, z, layer] of view.net.labels) {
    const [px, py] = project(x, y, z);
    if (py < 48 * unit || (px < 210 * unit && py < 100 * unit)) continue;      // no pisa el título ni los nombres
    g.globalAlpha = 0.25 + 0.65 * ease((t - view.net.span[layer][0] + 0.3) / 0.4);
    text(label, px, py, 15 * unit, "#b9c6e4");
  }
}

// Las neuronas que se entienden dicen su nombre cuando les llega la señal; en gris, las que se quedan apagadas.
function drawNeuronNames(t, at, project, unit) {
  const size = 14 * unit, line = 1.35 * size, placed = [];
  const tags = view.net.tags.map(([i, name, lit]) => ({
    node: view.net.nodes[i], lit, label: lit ? name : `${name} (apagada)`, x: at[i][0], y: at[i][1], radius: 7 * at[i][2],
  }));
  for (const tag of tags.sort((m, n) => n.y - m.y)) {
    const weight = tag.lit ? 600 : 400;
    g.font = font(size, weight);
    const left = tag.x < project(tag.node.x, tag.node.y, 0)[0], width = g.measureText(tag.label).width;
    const textX = tag.x + (left ? -1 : 1) * (tag.radius + 7 * unit), start = left ? textX - width : textX;
    const box = { a: start - 6 * unit, b: start + width + 6 * unit, y: tag.y };
    for (const other of placed) {                                               // sin pisarse
      const overlaps = box.a < other.b && other.a < box.b && box.y > other.y - line && box.y < other.y + line;
      if (overlaps) box.y = other.y - line;
    }
    placed.push(box);

    // aparece al llegar la señal y se desvanece si se sale por el borde o llega al título
    const show = ease((t - tag.node.at) / 0.35) * ease((start - 2 * unit) / (24 * unit)) * ease((box.y - 46 * unit) / (14 * unit));
    if (show <= 0) continue;
    g.globalAlpha = show * (tag.lit ? 1 : 0.8);
    g.strokeStyle = tag.lit ? "#fff" : "#8d9ab8";
    g.lineWidth = 1.4 * unit;
    g.beginPath();
    g.arc(tag.x, tag.y, tag.radius, 0, 7);
    g.stroke();
    if (box.y !== tag.y) {
      g.beginPath();
      g.moveTo(tag.x, tag.y - tag.radius);
      g.lineTo(textX - (left ? -4 : 4) * unit, box.y);
      g.stroke();
    }
    text(tag.label, textX, box.y, size, tag.lit ? "#fff" : "#b4bfd8", left ? "right" : "left", weight);
  }
}

function drawTitles(t, unit) {
  const { net, width, height, foot } = view;
  g.globalAlpha = 1;
  text(net.title, width / 2, 30 * unit, 23 * unit, "#eef3ff", "center", 600);
  net.names.forEach((name, side) => {
    text(name, 26 * unit, side ? height - foot - 76 * unit : 72 * unit, 22 * unit, rgb(side), "left", 600);
  });
  if (t > net.done) return;
  let step = 0;
  for (let k = 1; k <= net.last; k++) {
    if (t > net.span[k - 1][0] + (k === 1 ? 1.2 : 0.35)) step = k;
  }
  text(net.steps[step], width / 2, height - foot - 34 * unit, 20 * unit, "#d5def3");
}

function drawAnswer(t, at, unit) {
  const { net, width, height, foot } = view;
  const show = ease((t - net.done + 0.05) / 0.5);
  if (show <= 0) return;
  g.globalAlpha = show;
  net.nodes.forEach((v, i) => {
    if (v.layer !== net.last) return;
    const [x, y] = at[i], p = net.answer[v.side], wins = p >= 0.5;
    text(`${Math.round(100 * p)} %`, x + 34 * unit, y - 4 * unit, (wins ? 50 : 36) * unit, rgb(v.side), "left", 700);
    text(surname(v.side), x + 36 * unit, y + (wins ? 34 : 26) * unit, 18 * unit, "#dfe7f7", "left");
  });
  text(net.verdict, width / 2, height - foot - 34 * unit, 20 * unit, "#d5def3");
  g.globalAlpha = 1;
}

function draw(t) {
  const project = projector(camera(t)), unit = view.height / 720;
  const at = view.net.nodes.map(v => project(v.x, v.y, v.z));
  view.spots = at;

  g.globalCompositeOperation = "source-over";
  g.globalAlpha = 1;
  drawBackground();

  g.globalCompositeOperation = "lighter";             // las luces se suman
  drawSignals(t, drawConnections(t, at, project, unit), unit);
  drawChosenWires(at, project, unit);
  drawNeurons(t, at);

  g.globalCompositeOperation = "source-over";
  g.globalAlpha = 1;
  drawChosenRing(at, unit);
  drawLayerNames(t, project, unit);
  drawNeuronNames(t, at, project, unit);
  drawTitles(t, unit);
  drawAnswer(t, at, unit);
}
