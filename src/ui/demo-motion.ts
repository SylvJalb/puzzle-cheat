export const phone = { x: 162, y: 465, angle: -21 };
export const board = { x: 134, y: 62 };
export const pieces = [
  { id: "beacon", column: 1, row: 1, angle: -13 },
  { id: "boat", column: 4, row: 3, angle: 42 },
  { id: "pine", column: 5, row: 1, angle: -26 },
];

const duration = 10_500;
const ease = "cubic-bezier(.27,.02,.22,1)";

function pose(x: number, y: number, angle: number, scale: number) {
  return `translate(${x}px, ${y}px) rotate(${angle}deg) scale(${scale})`;
}

// Times in ms relative to the beginning of a single loop. No per-frame React updates.
type Cue = [time: number, values: Keyframe];
function fade(time: number, opacity: number): Cue {
  return [time, { opacity }];
}

export function animateDemo(root: HTMLElement) {
  const animations: Animation[] = [];
  function track(layer: string, cues: Cue[], parent: Element = root) {
    const target = parent.querySelector(`[data-layer="${layer}"]`)!;
    animations.push(target.animate(cues.map(([time, frame]) => ({ offset: time / duration, ...frame })),
      { duration, iterations: Infinity }));
    return target;
  }

  const imported = pose(board.x + 350, board.y + 250, 0, 1);
  track("gallery", [fade(0, 1), fade(980, 1), fade(1200, 0), fade(8700, 0), fade(9030, 1), fade(duration, 1)]);
  track("still", [fade(0, 0), fade(duration, 0)]);
  track("import", [
    [0, { opacity: 0, transform: pose(phone.x, phone.y, phone.angle, .28) }],
    [240, { opacity: 1, transform: pose(phone.x, phone.y, phone.angle, .28), easing: ease }],
    [1000, { opacity: 1, transform: imported }],
    [1190, { opacity: 0, transform: imported }],
    fade(duration, 0),
  ]);
  track("cuts", [fade(0, 0), fade(910, 0), fade(1300, 1), fade(9930, 1), fade(10300, 0), fade(duration, 0)]);

  const shutters: Cue[] = [], taps: Cue[] = [], flashes: Cue[] = [], focus: Cue[] = [], cutouts: Cue[] = [];
  pieces.forEach(({ id, column, row, angle }, index) => {
    const t = 1200 + index * 2500;
    const x = phone.x - (board.x + column * 100 + 50);
    const y = phone.y - (board.y + row * 100 + 50);
    const turned = phone.angle + angle;
    const start = pose(x, y, turned, 1.12);
    const end = pose(0, 0, 0, 1);
    const piece = track(id, [
      [0, { opacity: 0, transform: start }],
      [t - 100, { opacity: 0, transform: pose(x - 15, y, turned - 8, .91), easing: ease }],
      [t + 260, { opacity: 1, transform: start }],
      [t + 875, { transform: start, easing: ease }],
      [t + 1210, { transform: pose(x, y - 10, turned, 1.29), easing: "ease-in" }],
      [t + 1580, { transform: pose(x * .54, y * .44 - 87, turned * .4, 1.4), easing: "ease-out" }],
      [t + 1970, { transform: pose(0, -6, 0, 1.09), easing: "ease-in" }],
      [t + 2090, { transform: pose(0, 0, 0, .978), easing: "ease-out" }],
      [t + 2210, { transform: end }],
      [9930, { opacity: 1, transform: end }],
      [10300, { opacity: 0, transform: end }],
      fade(duration, 0),
    ]);
    track("shade", [
      [t + 860, { opacity: .24, transform: "translateY(0px)" }],
      [t + 1520, { opacity: .28, transform: "translateY(31px)" }],
      [t + 2080, { opacity: .23, transform: "translateY(0px)" }],
    ], piece);
    track(id + "-trace", [fade(t + 980, 0), fade(t + 1270, .85), fade(t + 1750, .7), fade(t + 2130, 0)]);
    track("outline", [fade(t + 830, 0), fade(t + 1000, 1), fade(t + 2120, 1), fade(t + 2410, 0)], piece);
    track(id + "-shine", [
      [t + 2060, { opacity: 0, transform: "scale(.84)" }],
      [t + 2160, { opacity: 1, transform: "scale(1)" }],
      [t + 2440, { opacity: 0, transform: "scale(1.34)" }],
    ]);

    focus.push([t - 100, { opacity: 0, transform: "scale(1.1)" }],
      [t + 310, { opacity: 1, transform: "scale(.94)" }], [t + 590, { opacity: 1, transform: "scale(1)" }], fade(t + 870, 0));
    shutters.push([t + 470, { transform: "scale(1)" }], [t + 600, { transform: "scale(.76)" }],
      [t + 810, { transform: "scale(1)" }]);
    taps.push([t + 440, { opacity: 0, transform: "scale(.6)" }], [t + 580, { opacity: 1, transform: "scale(.88)" }],
      [t + 900, { opacity: 0, transform: "scale(1.45)" }]);
    flashes.push(fade(t + 570, 0), fade(t + 640, .9), fade(t + 810, 0));
    cutouts.push(fade(t + 800, 0), fade(t + 1050, .86), fade(t + 1560, .86), fade(t + 2180, 0));
  });
  track("shutter", shutters);
  track("tap", taps);
  track("flash", flashes);
  track("cutout", cutouts);
  track("focus", [fade(0, 0), ...focus, fade(duration, 0)]);
  return animations;
}
