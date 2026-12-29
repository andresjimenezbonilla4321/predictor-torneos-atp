// Cuándo se enciende cada neurona: cuando le llega la última señal. Solo entonces la envía a las siguientes.
function random(seed) {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}

function readNodes(match) {
  const nodes = match.nodes.map(([x, y, z, act, side, layer]) => ({ x, y, z, act, side, layer, at: 0 }));
  const lastOrder = Math.max(...match.nodes.map(v => v[6]));
  match.nodes.forEach((v, i) => {
    if (v[5] === 0) nodes[i].at = 0.35 + 2.4 * v[6] / (lastOrder || 1);
  });
  return nodes;
}

function lightLayer(layer, nodes, edges, rnd) {
  const into = edges.filter(e => nodes[e.b].layer === layer);
  const arrival = new Map();
  const ready = Math.min(...into.map(e => nodes[e.a].at));

  // las neuronas de una capa no se encienden a la vez: la señal cruza la capa como una ola
  for (const e of into) {
    e.go = nodes[e.a].at + 0.35 * rnd();
    e.end = e.go + TRAVEL * (0.85 + 0.35 * rnd());
    arrival.set(e.b, Math.max(arrival.get(e.b) || 0, e.end));
  }
  nodes.forEach((v, i) => {
    if (v.layer === layer) v.at = arrival.get(i) || ready + TRAVEL;
  });
}

function schedule(match) {
  const rnd = random(7);
  const nodes = readNodes(match);
  const edges = match.edges.map(([a, b, w]) => ({ a, b, w, go: 0, end: 0 }));
  const last = Math.max(...nodes.map(v => v.layer));
  const layers = Array.from({ length: last + 1 }, (_, k) => k);

  for (const layer of layers.slice(1)) lightLayer(layer, nodes, edges, rnd);

  const inLayer = k => nodes.filter(v => v.layer === k);
  const span = layers.map(k => {                      // cuándo empieza y acaba de encenderse cada capa
    const times = inLayer(k).map(v => v.at).sort((a, b) => a - b);
    return [times[Math.floor(times.length * 0.05)], times[times.length - 1]];
  });
  const xs = layers.map(k => inLayer(k).reduce((sum, v) => sum + v.x, 0) / inLayer(k).length);

  return { ...match, nodes, edges, span, xs, last, done: span[last][1], total: span[last][1] + END_HOLD };
}
