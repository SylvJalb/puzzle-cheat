import { useEffectEvent, useLayoutEffect, useRef, useState } from "react";
import { Coast } from "./coast";
import { animateDemo, board, pieces, phone } from "./demo-motion";
import { useLocale } from "./locale-provider";

// One symmetric cut, rotated around each 100 × 100 tile. Adjacent edges share
// a curve, so a moving piece and its recess have exactly the same silhouette.
function tile(column: number, row: number) {
  function edge(dx: number, dy: number, side: number) {
    const point = (x: number, y: number) => `${dx * x - dy * side * y} ${dy * x + dx * side * y}`;
    return side === 0 ? `l${point(100, 0)}` : [
      `c${point(19, 0)} ${point(44, 5)} ${point(39, -5)}`,
      `c${point(-12, -25)} ${point(34, -25)} ${point(22, 0)}`,
      `c${point(-5, 10)} ${point(20, 5)} ${point(39, 5)}`,
    ].join(" ");
  }
  const horizontal = (y: number) => (column + y * 3) % 4 < 2 ? 1 : -1;
  const vertical = (x: number) => (x * 3 + row * 2) % 5 < 3 ? 1 : -1;
  return `M${column * 100} ${row * 100}`
    + edge(1, 0, row === 0 ? 0 : horizontal(row))
    + edge(0, 1, column === 6 ? 0 : vertical(column + 1))
    + edge(-1, 0, row === 4 ? 0 : -horizontal(row + 1))
    + edge(0, -1, column === 0 ? 0 : -vertical(column)) + "Z";
}

const seams = Array.from({ length: 35 }, (_, i) => tile(i % 7, Math.floor(i / 7))).join("");

function Cardboard({ id, column, row }: { id: string; column: number; row: number }) {
  const x = -column * 100 - 50, y = -row * 100 - 50;
  return <>
    <path id={id + "-shape"} transform={`translate(${x} ${y})`} d={tile(column, row)} />
    <clipPath id={id + "-mask"}><use href={`#${id}-shape`} /></clipPath>
    <g id={id}>
      <use href={`#${id}-shape`} fill="#986336" stroke="#996533" strokeWidth="2" y="6" />
      <use href={`#${id}-shape`} fill="#d7a268" stroke="#b37c44" strokeWidth="2" y="3" />
      <g clipPath={`url(#${id}-mask)`}><use href="#coast" x={x} y={y} /></g>
      <use href={`#${id}-shape`} fill="none" stroke="#fff9db" strokeOpacity=".8" strokeWidth="2" />
    </g>
  </>;
}

const phonePosition = `translate(${phone.x} ${phone.y}) rotate(${phone.angle})`;
const boardPosition = `translate(${board.x} ${board.y})`;

function Camera() {
  return <g transform={phonePosition}>
    <defs>
      <linearGradient id="titanium" x2="1" y2=".3">
        <stop stopColor="#0d1315" /><stop offset=".08" stopColor="#7e8381" /><stop offset=".1" stopColor="#414643" />
        <stop offset=".38" stopColor="#232626" /><stop offset=".87" stopColor="#777873" /><stop offset="1" stopColor="#131b1c" />
      </linearGradient>
      <linearGradient id="glass" x2=".8" y2="1">
        <stop stopColor="#424443" /><stop offset=".38" stopColor="#101314" /><stop offset="1" stopColor="#232724" />
      </linearGradient>
      <linearGradient id="table" x2=".6" y2="1">
        <stop stopColor="#fff5df" /><stop offset=".52" stopColor="#f4e5cf" /><stop offset="1" stopColor="#dfc9a9" />
      </linearGradient>
    </defs>
    <rect x="-118" y="-197" width="236" height="444" rx="44" fill="url(#titanium)" stroke="#252921" strokeWidth="2" />
    <path d="M-120-105v20m0 21v36m0 11v36m240-74v61" stroke="#4d504d" strokeWidth="5" strokeLinecap="round" />
    <rect x="-118" y="-207" width="236" height="446" rx="45" fill="#121414" stroke="#111312" strokeWidth="2" />
    <rect x="-116" y="-205" width="232" height="442" rx="44" fill="none" stroke="#979c9a" strokeWidth="2.5" />
    <rect x="-106" y="-195" width="212" height="422" rx="34" fill="url(#glass)" />
    <rect x="-34" y="-187" width="68" height="20" rx="10" fill="#050808" />
    <circle cx="23" cy="-177" r="5" fill="#1e252c" /><circle cx="24" cy="-178" r="2" fill="#404e5e" />
    <path fill="#fff" d="M-78-182h9l-7 9h6l-12 11 4-9h-5z" />
    <path stroke="#fff" d="M69-179h14m-14 5h14m-14 5h14" strokeWidth="2" />
    <rect x="-106" y="-145" width="212" height="278" fill="url(#table)" />
    <path d="M-94-145q8 33 0 101t3 177m32-278q-12 81-3 109t6 84l-4 85M18-145q-3 68 3 98t-2 180m52-278q8 52 5 80t-3 76l5 122"
      stroke="#af8355" strokeOpacity=".13" strokeWidth="2" fill="none" />
    <g data-layer="gallery" opacity="0">
      <rect x="-106" y="-145" width="212" height="278" fill="#353835" />
      <use href="#coast" transform="translate(-99 -79) scale(.283)" />
      <circle cx="72" cy="36" r="15" fill="#156f50" stroke="white" strokeWidth="2" />
      <path d="m65 36 5 5 9-10" fill="none" stroke="white" strokeWidth="3" />
    </g>
    <rect data-layer="flash" x="-106" y="-145" width="212" height="278" fill="#fff" opacity="0" />
    <rect data-layer="cutout" x="-106" y="-145" width="212" height="278" fill="#36524a" opacity="0" />
    {pieces.map(({ id, angle }) => <use key={id} href={`#${id}-shape`} data-layer={id + "-trace"}
      opacity="0" transform={`rotate(${angle}) scale(1.12)`} fill="#fff" fillOpacity=".08" stroke="white" strokeWidth="2.5" strokeDasharray="5 5" />)}
    <g data-layer="focus" stroke="white" strokeWidth="4" strokeLinecap="round" fill="none">
      <path d="M-85-59v-21h21M85-59v-21H64M-85 59v21h21M85 59v21H64" />
    </g>
    <g transform="translate(0 174)">
      <g data-layer="shutter">
        <circle r="29" stroke="#fff" strokeWidth="3.5" fill="none" />
        <circle r="23" fill="white" />
      </g>
      <g data-layer="tap" opacity="0">
        <circle r="32" fill="#ffefbd" fillOpacity=".45" stroke="#fff" strokeWidth="2" />
      </g>
      <rect x="-86" y="-16" width="32" height="32" rx="7" fill="#78cbd0" />
      <use href="#coast" transform="translate(-85 -11) scale(.043)" />
      <circle cx="70" r="17" fill="#424643" />
      <path d="M62-3a9 9 0 0 1 16-2l1-5m0 5-5-1m4 10a9 9 0 0 1-16 1l-1 5m0-5 5 1"
        fill="none" stroke="#fff" strokeWidth="2" strokeLinejoin="round" />
    </g>
    <rect x="-37" y="215" width="74" height="4" rx="2" fill="white" />
    <use data-layer="still" href="#beacon" transform="rotate(-13) scale(1.13)" />
  </g>;
}

// Keep the paper and broad shadows on a separate surface. Repainting those
// filters for every animation frame is particularly expensive in WebKit.
function Table() {
  return <svg viewBox="0 0 920 760" aria-hidden="true">
    <defs>
      <Coast />
      <filter id="shadow" x="-60%" y="-70%" width="220%" height="260%" colorInterpolationFilters="sRGB">
        <feGaussianBlur stdDeviation="17" />
      </filter>
      <filter id="soft" x="-60%" y="-70%" width="220%" height="260%"><feGaussianBlur stdDeviation="5" /></filter>
      <filter id="paper" x="0" y="0" width="100%" height="100%">
        <feTurbulence type="fractalNoise" baseFrequency=".66" numOctaves="3" stitchTiles="stitch" />
        <feColorMatrix type="saturate" values="0" />
      </filter>
      <path id="seams" d={seams} fill="none" />
      {pieces.map(piece => <Cardboard key={piece.id} {...piece} />)}
      <Cardboard id="petals" column={1} row={4} />
      <Cardboard id="water" column={3} row={3} />
    </defs>

    <g transform={boardPosition}>
      <rect x="4" y="23" width="703" height="504" rx="8" fill="#674924" filter="url(#shadow)" opacity=".32" />
      <rect y="10" width="701" height="504" rx="6" fill="#684522" filter="url(#soft)" opacity=".36" />
      <rect width="700" height="512" rx="5" fill="#a16f41" />
      <rect width="700" height="509" rx="4" fill="#cfa36e" />
      <use href="#coast" />
      <rect width="700" height="500" filter="url(#paper)" opacity=".14" />
    </g>

    <g transform="translate(477 664) rotate(-17)">
      <use href="#petals-shape" y="16" fill="#583b19" opacity=".38" filter="url(#soft)" />
      <use href="#petals" />
    </g>
    <g transform="translate(693 662) rotate(21)">
      <use href="#water-shape" y="16" fill="#583b19" opacity=".34" filter="url(#soft)" />
      <use href="#water" />
    </g>
    <g transform={phonePosition}>
      <rect x="-113" y="-180" width="237" height="447" rx="50" filter="url(#shadow)" fill="#503719" opacity=".34" />
    </g>
  </svg>;
}

function Action() {
  return <svg viewBox="0 0 920 760" aria-hidden="true">
    <g transform={boardPosition}>
      <g data-layer="cuts">
        <use href="#seams" stroke="#ffffea" strokeOpacity=".54" strokeWidth="2.8" y="1.25" />
        <use href="#seams" stroke="#13302e" strokeOpacity=".44" strokeWidth="1.9" />
        {pieces.map(({ id, column, row }) =>
          <use key={id} href={`#${id}-shape`} x={column * 100 + 50} y={row * 100 + 50}
            fill="#f3e7d2" fillOpacity=".75" stroke="#49412c" strokeOpacity=".45" strokeWidth="3" />)}
      </g>
    </g>
    <Camera />
    <g data-layer="import" opacity="0">
      <rect x="-358" y="-258" width="716" height="516" rx="9" fill="#fff" />
      <use href="#coast" x="-350" y="-250" />
    </g>
    {pieces.map(({ id, column, row }) => <g key={id} transform={`translate(${board.x + column * 100 + 50} ${board.y + row * 100 + 50})`}>
      <g data-layer={id}>
        <g data-layer="shade" fill="#2f261c" opacity=".25">
          <use href={`#${id}-shape`} opacity=".55" y="8" />
          <use href={`#${id}-shape`} opacity=".35" y="12" />
        </g>
        <use href={`#${id}`} />
        <use data-layer="outline" href={`#${id}-shape`} stroke="#fff" strokeWidth="4" fill="none" opacity="0" />
      </g>
      <path data-layer={id + "-shine"} d="M-65-43l-16-8m33-13-7-17m113 27 14-14m2 38 15-3"
        stroke="#fff5c3" strokeWidth="7" strokeLinecap="round" opacity="0" />
    </g>)}
  </svg>;
}

const sceneLayers = <><Table /><Action /></>;

export function PuzzleDemo() {
  const { messages: { landing } } = useLocale();
  const scene = useRef<HTMLDivElement>(null);
  const [paused, setPaused] = useState(false);

  const start = useEffectEvent((root: HTMLDivElement) => {
    const animations = animateDemo(root);
    if (paused) animations.forEach(animation => animation.pause());
    return animations;
  });

  useLayoutEffect(() => {
    const root = scene.current!;
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    let animations: Animation[] = [];
    function syncMotion() {
      animations.forEach(animation => animation.cancel());
      animations = reduced.matches ? [] : start(root);
    }
    syncMotion();
    reduced.addEventListener("change", syncMotion);
    return () => {
      reduced.removeEventListener("change", syncMotion);
      animations.forEach(animation => animation.cancel());
    };
  }, []);

  function toggle() {
    scene.current?.getAnimations({ subtree: true }).forEach(animation => paused ? animation.play() : animation.pause());
    setPaused(!paused);
  }

  return <figure className="puzzle-demo">
    <div ref={scene} className="demo-scene" role="img" aria-label={landing.demo}>{sceneLayers}</div>
    <button className="motion-button" type="button" onClick={toggle} aria-label={paused ? landing.play : landing.pause}>
      <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
        <path d={paused ? "M6 4v16l14-8Z" : "M6 5h4v14H6zm8 0h4v14h-4z"} />
      </svg>
    </button>
  </figure>;
}
