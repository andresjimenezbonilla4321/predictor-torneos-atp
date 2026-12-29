// El panel que explica la neurona elegida. Los nombres se escriben como texto, nunca como HTML.
function put(parent, tag, content) {
  const element = document.createElement(tag);
  if (content) element.textContent = content;
  parent.append(element);
  return element;
}

function putList(title, rows) {
  if (!rows.length) return;
  put(panel, "h3", title);
  const list = put(panel, "ul");
  for (const [neuron, label] of rows) {
    put(put(list, "li"), "button", label).onclick = () => select(neuron);
  }
}

function select(i) {
  const { net } = view;
  view.chosen = i;
  panel.hidden = i < 0;
  panel.replaceChildren();
  fit();
  if (i < 0) return;

  const node = net.nodes[i], [name, value] = net.info[i];
  const ofOnePlayer = node.layer < 4, isAnswer = node.layer === net.last;
  put(panel, "h2", name);
  if (ofOnePlayer) put(panel, "p", net.names[node.side]).style.color = rgb(node.side);
  put(panel, "p", value);

  // en el duelo se juntan los dos jugadores: hay que decir de quién es cada neurona
  const label = k => net.info[k][0] + (ofOnePlayer || net.nodes[k].layer > 3 ? "" : ` (${surname(net.nodes[k].side)})`);
  putList(isAnswer ? "Lo que más pesa (▲ a favor, ▼ en contra)" : "Lo que más pesa en ella (▲ la enciende, ▼ la apaga)",
          (net.into[i] || []).map(([k, share]) => [k, `${share > 0 ? "▲" : "▼"} ${Math.abs(share)} %  ${label(k)}`]));
  const out = net.edges.filter(e => e.a === i).sort((a, b) => b.w - a.w).slice(0, 6);
  putList("Avisa sobre todo a", out.map(e => [e.b, net.info[e.b][0]]));

  const close = put(panel, "button", "×");
  close.className = "close";
  close.setAttribute("aria-label", "Cerrar");
  close.onclick = () => select(-1);
}

// La neurona más cercana al puntero, si hay alguna a menos de 16 píxeles.
function nearest(event) {
  const ratio = view.width / canvas.clientWidth, x = event.clientX * ratio, y = event.clientY * ratio;
  let best = -1, gap = (16 * ratio) ** 2;
  view.spots.forEach(([px, py], i) => {
    const distance = (px - x) ** 2 + (py - y) ** 2;
    if (distance < gap) {
      gap = distance;
      best = i;
    }
  });
  return best;
}
