"use client";

import {
  useEffect, useLayoutEffect, useRef, type CSSProperties, type KeyboardEvent, type PointerEvent, type RefObject,
} from "react";
import type { Photo, Placement, Point, Pose, Reference } from "../types";
import { useLocale } from "./locale-provider";

type GestureKind = "move" | "rotate" | "scale";
type Gesture = { pointerId: number; pieceId: string; kind: GestureKind; origin: Point; pose?: Pose };
type ActivePiece = { id: string; cutout: Photo; pose: Pose; proposed: boolean; animate: boolean };
type NumberedPlacement = { piece: Placement; number: number };

type ImageProps = {
  photo: Photo;
  alt: string;
  className?: string;
  style?: CSSProperties;
  imageRef?: RefObject<HTMLImageElement | null>;
};

export function BlobImage({ photo, alt, className, style, imageRef }: ImageProps) {
  const internalRef = useRef<HTMLImageElement>(null);
  const ref = imageRef ?? internalRef;
  useEffect(() => {
    const url = URL.createObjectURL(photo.image);
    if (ref.current) ref.current.src = url;
    return () => URL.revokeObjectURL(url);
  }, [photo.image, ref]);

  // Blob URLs are created on the device and have no server-side optimizer.
  // eslint-disable-next-line @next/next/no-img-element
  return <img ref={ref} alt={alt} width={photo.width} height={photo.height} className={className} style={style} />;
}

function poseStyle(reference: Reference, cutout: Photo, pose: Pose): CSSProperties {
  return {
    left: `${100 * pose.x / reference.width}%`,
    top: `${100 * pose.y / reference.height}%`,
    width: `${100 * cutout.width * pose.scale / reference.width}%`,
    transform: `translate(-50%, -50%) rotate(${pose.angle}rad)`,
  };
}

function EditablePiece({ reference, active, frameRef, previewRef, disabled, startGesture, onPose }: {
  reference: Reference;
  active: ActivePiece;
  frameRef: RefObject<HTMLDivElement | null>;
  previewRef: RefObject<HTMLImageElement | null>;
  disabled: boolean;
  startGesture: (event: PointerEvent<HTMLElement>, kind: GestureKind) => void;
  onPose: (pose: Pose) => void;
}) {
  const { messages: { pose: labels } } = useLocale();
  const { cutout, pose, proposed, animate } = active;
  const overlayRef = useRef<HTMLDivElement>(null);
  const previous = useRef<Pose | null>(null);
  useLayoutEffect(() => {
    const from = previous.current;
    previous.current = pose;
    const overlay = overlayRef.current;
    const frame = frameRef.current?.getBoundingClientRect();
    const preview = previewRef.current?.getBoundingClientRect();
    if (!animate || !overlay || !frame || (!from && !preview) || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const unit = frame.width / reference.width;
    const targetX = frame.left + pose.x * unit;
    const targetY = frame.top + pose.y * unit;
    const targetWidth = cutout.width * pose.scale * unit;
    const startX = from ? frame.left + from.x * unit : preview!.left + preview!.width / 2;
    const startY = from ? frame.top + from.y * unit : preview!.top + preview!.height / 2;
    const startWidth = from ? cutout.width * from.scale * unit : preview!.width;
    const delta = (from?.angle ?? 0) - pose.angle;
    const startAngle = pose.angle + Math.atan2(Math.sin(delta), Math.cos(delta));
    if (targetWidth < 1 || startWidth < 1) return;
    const animation = overlay.animate([
      { transform: `translate(-50%, -50%) translate(${startX - targetX}px, ${startY - targetY}px) rotate(${startAngle}rad) scale(${startWidth / targetWidth})` },
      { transform: `translate(-50%, -50%) rotate(${pose.angle}rad)` },
    ], { duration: from ? 390 : 620, easing: "cubic-bezier(.22,.74,.23,1)" });
    return () => animation.cancel();
  }, [animate, cutout.width, frameRef, pose, previewRef, reference.width]);

  function nudge(event: KeyboardEvent<HTMLDivElement>) {
    if (disabled || event.target !== event.currentTarget) return;
    const distance = event.shiftKey ? 10 : 1;
    let { x, y } = pose;
    switch (event.key) {
      case "ArrowLeft": x -= distance; break;
      case "ArrowRight": x += distance; break;
      case "ArrowUp": y -= distance; break;
      case "ArrowDown": y += distance; break;
      default: return;
    }
    event.preventDefault();
    onPose({ ...pose, x, y });
  }

  function grab(event: PointerEvent<HTMLElement>, kind: GestureKind) {
    overlayRef.current?.getAnimations().forEach((animation) => animation.cancel());
    startGesture(event, kind);
  }

  return <div ref={overlayRef} className="piece-overlay editable" style={poseStyle(reference, cutout, pose)}
    data-editable={!disabled} role="group" aria-label={labels.move} aria-describedby="pose-tip" tabIndex={disabled ? -1 : 0}
    onPointerDown={(event) => grab(event, "move")} onKeyDown={nudge}>
    <BlobImage photo={cutout} alt={proposed ? labels.proposed : labels.inProgress} />
    {!disabled && <>
      <button className="pose-handle rotate-handle" type="button" aria-label={labels.rotate} title={labels.rotate} tabIndex={-1}
        onPointerDown={(event) => grab(event, "rotate")}>↻</button>
      <button className="pose-handle resize-handle" type="button" aria-label={labels.resize} title={labels.resize} tabIndex={-1}
        onPointerDown={(event) => grab(event, "scale")}>↘</button>
    </>}
  </div>;
}

export function ReferenceImage({ reference, placements, active, previewRef, disabled, onSelect, onPose }: {
  reference: Reference;
  placements: NumberedPlacement[];
  active: ActivePiece | undefined;
  previewRef: RefObject<HTMLImageElement | null>;
  disabled: boolean;
  onSelect: (id: string) => void;
  onPose: (pose: Pose) => void;
}) {
  const { messages, numbers } = useLocale();
  const frame = useRef<HTMLDivElement>(null);
  const gesture = useRef<Gesture | null>(null);

  function imagePoint(event: PointerEvent<HTMLElement>, rectangle: DOMRect): Point {
    return {
      x: (event.clientX - rectangle.left) * reference.width / rectangle.width,
      y: (event.clientY - rectangle.top) * reference.height / rectangle.height,
    };
  }

  function startGesture(event: PointerEvent<HTMLElement>, kind: GestureKind) {
    const element = frame.current;
    if (!active || disabled || !element || gesture.current || !event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    event.currentTarget.focus({ preventScroll: true });
    gesture.current = {
      pointerId: event.pointerId, pieceId: active.id, kind,
      origin: imagePoint(event, element.getBoundingClientRect()),
    };
    element.setPointerCapture(event.pointerId);
  }

  function moveGesture(event: PointerEvent<HTMLDivElement>) {
    const current = gesture.current;
    if (disabled || !active || !current || current.pointerId !== event.pointerId || current.pieceId !== active.id) return;
    // Pointer down can blur a pose field. Start from its committed value on the first move.
    const pose = current.pose ??= active.pose;
    const { origin, kind } = current;
    const point = imagePoint(event, event.currentTarget.getBoundingClientRect());
    if (kind === "move") {
      onPose({ ...pose, x: pose.x + point.x - origin.x, y: pose.y + point.y - origin.y });
      return;
    }
    const dx = point.x - pose.x, dy = point.y - pose.y;
    const startX = origin.x - pose.x, startY = origin.y - pose.y;
    if (kind === "rotate") {
      onPose({ ...pose, angle: pose.angle + Math.atan2(dy, dx) - Math.atan2(startY, startX) });
      return;
    }
    onPose({ ...pose, scale: pose.scale * Math.hypot(dx, dy) / Math.max(1, Math.hypot(startX, startY)) });
  }

  function endGesture(event: PointerEvent<HTMLDivElement>) {
    if (gesture.current?.pointerId === event.pointerId) gesture.current = null;
  }

  return <div ref={frame} className="reference-image" style={{ "--ratio": reference.width / reference.height } as CSSProperties}
    onPointerMove={moveGesture} onPointerUp={endGesture} onPointerCancel={endGesture} onLostPointerCapture={endGesture}>
    <BlobImage photo={reference} alt={messages.workbench.referenceAlt} className="reference-photo" />
    {placements.filter(({ piece }) => piece.id !== active?.id).map(({ piece, number }) =>
      <button key={piece.id} type="button" aria-label={messages.pose.editConfirmed(numbers.format(number))}
        className="piece-overlay confirmed" style={poseStyle(reference, piece, piece.pose)}
        disabled={disabled} onClick={() => onSelect(piece.id)}>
        <BlobImage photo={piece} alt={messages.pose.confirmed} />
      </button>)}
    {active && <EditablePiece key={active.id} reference={reference} active={active} disabled={disabled}
      frameRef={frame} previewRef={previewRef} startGesture={startGesture} onPose={onPose} />}
  </div>;
}
