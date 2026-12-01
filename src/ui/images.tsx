"use client";

import { useEffect, useLayoutEffect, useRef, type CSSProperties, type RefObject } from "react";
import type { Photo, Placement, Pose, Reference } from "../types";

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

function CandidateImage({ reference, cutout, pose, frameRef, previewRef }: {
  reference: Reference; cutout: Photo; pose: Pose;
  frameRef: RefObject<HTMLDivElement | null>; previewRef: RefObject<HTMLImageElement | null>;
}) {
  const overlayRef = useRef<HTMLImageElement>(null);
  const previous = useRef<Pose | null>(null);
  useLayoutEffect(() => {
    const from = previous.current;
    previous.current = pose;
    const overlay = overlayRef.current;
    const frame = frameRef.current?.getBoundingClientRect();
    const preview = previewRef.current?.getBoundingClientRect();
    if (!overlay || !frame || !preview || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const unit = frame.width / reference.width;
    const targetX = frame.left + pose.x * unit;
    const targetY = frame.top + pose.y * unit;
    const targetWidth = cutout.width * pose.scale * unit;
    const startX = from ? frame.left + from.x * unit : preview.left + preview.width / 2;
    const startY = from ? frame.top + from.y * unit : preview.top + preview.height / 2;
    const startWidth = from ? cutout.width * from.scale * unit : preview.width;
    const delta = (from?.angle ?? 0) - pose.angle;
    const startAngle = pose.angle + Math.atan2(Math.sin(delta), Math.cos(delta));
    if (targetWidth < 1 || startWidth < 1) return;
    const animation = overlay.animate([
      { transform: `translate(-50%, -50%) translate(${startX - targetX}px, ${startY - targetY}px) rotate(${startAngle}rad) scale(${startWidth / targetWidth})` },
      { transform: `translate(-50%, -50%) rotate(${pose.angle}rad)` },
    ], { duration: from ? 390 : 620, easing: "cubic-bezier(.22,.74,.23,1)" });
    return () => animation.cancel();
  }, [cutout.width, frameRef, pose, previewRef, reference.width]);

  return <BlobImage photo={cutout} alt="Emplacement proposé" imageRef={overlayRef}
    className="piece-overlay proposed" style={poseStyle(reference, cutout, pose)} />;
}

export function ReferenceImage({ reference, placements, active, previewRef }: {
  reference: Reference; placements: Placement[]; active?: { cutout: Photo; pose: Pose };
  previewRef: RefObject<HTMLImageElement | null>;
}) {
  const frame = useRef<HTMLDivElement>(null);
  return <div ref={frame} className="reference-image" style={{ "--ratio": reference.width / reference.height } as CSSProperties}>
    <BlobImage photo={reference} alt="Image de référence du puzzle" className="reference-photo" />
    {placements.map((piece) => <BlobImage key={piece.id} photo={piece} alt="Pièce confirmée"
      className="piece-overlay confirmed" style={poseStyle(reference, piece, piece.pose)} />)}
    {active && <CandidateImage reference={reference} cutout={active.cutout} pose={active.pose}
      frameRef={frame} previewRef={previewRef} />}
  </div>;
}
