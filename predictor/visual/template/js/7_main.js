// Arranque: tamaño, botones, ratón y el reloj de la animación.
const capturing = /frames=(\d+)x(\d+)x(\d+)/.exec(location.hash);

function resize(width, height, ratio) {
  view.width = canvas.width = width * ratio;
  view.height = canvas.height = height * ratio;
}

// Ajusta el dibujo a la ventana. El panel de la neurona va al lado, sin tapar nada, salvo en pantallas estrechas.
function fit() {
  if (capturing) return;
  const ratio = Math.min(2, devicePixelRatio || 1);
  const beside = panel.hidden || innerWidth < 760 ? 0 : panel.offsetWidth + 24;
  canvas.style.width = `${innerWidth - beside}px`;
  resize(innerWidth - beside, innerHeight, ratio);
  view.foot = (document.getElementById("bar").offsetHeight + 8) * ratio;
}

function choose(i) {
  view.net = schedule(MATCHES[i]);
  view.clock = 0;
  select(-1);
}

// capture.py pide así los fotogramas de la imagen animada: los deja escritos en la propia página.
function capture([width, height, fps]) {
  document.body.className = "capture";
  resize(width, height, 1);
  choose(0);
  const shots = [];
  for (let t = 0; t < view.net.total; t += 1 / fps) {
    draw(t);
    shots.push(canvas.toDataURL("image/webp", 0.95));
  }
  put(document.body, "pre", shots.join("\n")).id = "frames";
}

function connectButtons(picker) {
  const play = document.getElementById("play");
  MATCHES.forEach((match, i) => picker.add(new Option(match.title, i)));
  picker.hidden = MATCHES.length < 2;
  picker.onchange = () => choose(+picker.value);
  document.getElementById("speed").onchange = event => { view.speed = +event.target.value; };
  document.getElementById("again").onclick = () => { view.clock = 0; };
  play.onclick = () => {
    view.playing = !view.playing;
    play.textContent = view.playing ? "Pausa" : "Seguir";
  };
}

// Arrastrar gira la red; pulsar sin mover elige una neurona.
function connectMouse() {
  let from = null;
  canvas.onpointerdown = event => {
    from = { x: event.clientX, y: event.clientY, turn: [...view.turn] };
    canvas.setPointerCapture(event.pointerId);
  };
  canvas.onpointermove = event => {
    if (!from) {
      canvas.style.cursor = nearest(event) < 0 ? "" : "pointer";
      return;
    }
    const pitch = from.turn[1] + (event.clientY - from.y) * 0.004;
    view.turn = [from.turn[0] + (event.clientX - from.x) * 0.005, Math.max(-1, Math.min(1, pitch))];
  };
  canvas.onpointerup = event => {
    const still = from && Math.hypot(event.clientX - from.x, event.clientY - from.y) < 5;
    if (still) select(nearest(event));
    from = null;
  };
  canvas.onpointercancel = () => { from = null; };
  addEventListener("keydown", event => {
    if (event.key === "Escape") select(-1);
  });
}

function run(picker) {
  let before = performance.now();
  function tick(now) {
    requestAnimationFrame(tick);
    const seconds = Math.min(0.05, (now - before) / 1000);
    before = now;
    if (!view.width || !view.height) return;          // dentro de la web, en una pestaña que aún no se ve
    if (view.playing) view.clock += seconds * view.speed;
    if (view.clock > view.net.total) {
      if (MATCHES.length < 2 || view.chosen >= 0) {   // con un solo partido, o mirando una neurona, se queda en el final
        view.clock = view.net.total;
      } else {
        picker.value = (+picker.value + 1) % MATCHES.length;
        choose(+picker.value);
      }
    }
    draw(view.clock);
  }
  tick(before);
}

if (capturing) {
  capture(capturing.slice(1).map(Number));
} else {
  const picker = document.getElementById("match");
  connectButtons(picker);
  connectMouse();
  addEventListener("resize", fit);
  fit();
  choose(0);
  run(picker);
}
