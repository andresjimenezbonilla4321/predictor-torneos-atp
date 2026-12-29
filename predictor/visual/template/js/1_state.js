// Datos y estado de la página. MATCHES lo escribe page.py: son las activaciones reales de la red en cada partido.
const MATCHES = /*DATA*/[];

const COLORS = [[70, 175, 255], [255, 150, 60]];      // jugador A y jugador B
const WHITE = [225, 235, 255];
const TRAVEL = 0.8;                                   // segundos que tarda una señal en llegar
const END_HOLD = 4.5;                                 // segundos que se queda la respuesta en pantalla

const canvas = document.getElementById("canvas");
const g = canvas.getContext("2d");
const panel = document.getElementById("panel");

const view = {
  width: 0,             // del dibujo, en píxeles reales
  height: 0,
  foot: 0,              // hueco de los botones, para que no tapen el texto
  net: null,            // el partido que se dibuja
  clock: 0,             // segundos de animación
  playing: true,
  speed: 1,
  turn: [0, 0],         // giro hecho con el ratón
  chosen: -1,           // neurona elegida
  spots: [],            // dónde está cada neurona en la pantalla
};

const rgb = side => `rgb(${COLORS[side]})`;
const surname = side => view.net.names[side].split(" ").pop();
