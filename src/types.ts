export type Point = { x: number; y: number };
export type Size = { width: number; height: number };
export type Rect = Point & Size;
export type Raster = Size & { data: Uint8ClampedArray };
export type Photo = Size & { image: Blob };
export type Reference = Photo & { id: string };

// The pose describes the centre of the cutout in reference-image corner coordinates.
export type Pose = { x: number; y: number; scale: number; angle: number };
export type Candidate = { pose: Pose; inliers: number; rmse: number; quality: number };
export type Proposal =
  | (Candidate & { source: "geometry"; uncertain: boolean })
  | { pose: Pose; source: "visual"; correlation: number; uncertain: true };
export type Placement = Photo & { id: string; pose: Pose; proposals?: Proposal[]; createdAt?: number };
