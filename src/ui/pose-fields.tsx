"use client";

import { useState } from "react";
import type { Pose } from "../types";

function PoseNumber({ label, value, disabled, onChange }: {
  label: string;
  value: number;
  disabled: boolean;
  onChange: (value: number) => void;
}) {
  const [entry, setEntry] = useState<string | null>(null);

  function commit() {
    if (entry === null) return;
    const text = entry.trim().replace(",", ".");
    const parsed = Number(text);
    if (text && Number.isFinite(parsed)) onChange(parsed);
    setEntry(null);
  }

  return <label className="pose-number">
    {label}
    <input type="text" inputMode="decimal" disabled={disabled}
      value={entry ?? String(Number(value.toFixed(2)))}
      onChange={(event) => setEntry(event.currentTarget.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") event.currentTarget.blur();
        if (event.key === "Escape") setEntry(null);
      }} />
  </label>;
}

export function PoseFields({ pose, disabled, onPose }: {
  pose: Pose; disabled: boolean; onPose: (pose: Pose) => void;
}) {
  return <div className="pose-fields">
    <PoseNumber label="Angle (°)" value={(pose.angle * 180 / Math.PI + 360) % 360} disabled={disabled}
      onChange={(angle) => onPose({ ...pose, angle: (angle % 360) * Math.PI / 180 })} />
    <PoseNumber label="Taille (%)" value={100 * pose.scale} disabled={disabled}
      onChange={(scale) => onPose({ ...pose, scale: scale / 100 })} />
  </div>;
}
