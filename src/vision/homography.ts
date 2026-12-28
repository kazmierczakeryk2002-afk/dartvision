import { CALIBRATION_ANCHORS, type Point2D, WARP_CENTER, WARP_SIZE } from './boardGeometry';

// Row-major 3x3 projective transformation matrix
export type Matrix3x3 = [
  number, number, number,
  number, number, number,
  number, number, number
];

/**
 * Solve 8x8 linear system A * x = b using Gaussian elimination with partial pivoting.
 */
function solveLinear8(A: number[][], b: number[]): number[] | null {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(M[r][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) return null;

    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let c = col; c <= n; c++) {
      M[col][c] /= pivot;
    }

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (Math.abs(factor) < 1e-15) continue;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  return M.map((row) => row[n]);
}

/**
 * Compute projective homography H mapping src[i] -> dst[i] for 4 point pairs.
 */
export function computeHomography(
  src: readonly [Point2D, Point2D, Point2D, Point2D],
  dst: readonly [Point2D, Point2D, Point2D, Point2D]
): Matrix3x3 | null {
  const A: number[][] = [];
  const b: number[] = [];

  for (let i = 0; i < 4; i++) {
    const { x, y } = src[i];
    const { x: u, y: v } = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }

  const h = solveLinear8(A, b);
  if (!h) return null;

  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

export function applyHomography(H: Matrix3x3, pt: Point2D): Point2D {
  const w = H[6] * pt.x + H[7] * pt.y + H[8];
  const invW = Math.abs(w) > 1e-9 ? 1 / w : 1;
  return {
    x: (H[0] * pt.x + H[1] * pt.y + H[2]) * invW,
    y: (H[3] * pt.x + H[4] * pt.y + H[5]) * invW,
  };
}

export function invertHomography(H: Matrix3x3): Matrix3x3 | null {
  const [a, b, c, d, e, f, g, h, i] = H;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const Hc = -(a * f - c * d);
  const I = a * e - b * d;

  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;

  const invDet = 1 / det;
  return [
    A * invDet, D * invDet, G * invDet,
    B * invDet, E * invDet, Hc * invDet,
    C * invDet, F * invDet, I * invDet,
  ];
}

export interface BoardCalibration {
  // 4 image points in normalized [0..1] video coordinates corresponding to CALIBRATION_ANCHORS
  pointsNorm: [Point2D, Point2D, Point2D, Point2D];
  ringScale: number; // fine adjustment (default 1.0)
  timestamp: number;
}

export interface HomographyBundle {
  srcToCanonical: Matrix3x3;
  canonicalToSrc: Matrix3x3;
  // Estimated direction in canonical plane that a protruding dart flight leans toward
  // due to tripod camera off-axis perspective (unit vector or null if near-perpendicular)
  parallaxDir: Point2D | null;
  perspectiveSkew: number; // 0 = dead-on perpendicular, >0.05 = angled tripod
}

/**
 * Build forward & inverse homographies from normalized [0..1] calibration points
 * for a given video/frame resolution (srcW x srcH).
 */
export function buildHomographyBundle(
  pointsNorm: readonly [Point2D, Point2D, Point2D, Point2D],
  srcW: number,
  srcH: number
): HomographyBundle | null {
  const srcPx: [Point2D, Point2D, Point2D, Point2D] = [
    { x: pointsNorm[0].x * srcW, y: pointsNorm[0].y * srcH },
    { x: pointsNorm[1].x * srcW, y: pointsNorm[1].y * srcH },
    { x: pointsNorm[2].x * srcW, y: pointsNorm[2].y * srcH },
    { x: pointsNorm[3].x * srcW, y: pointsNorm[3].y * srcH },
  ];

  const dstCanonical: [Point2D, Point2D, Point2D, Point2D] = [
    CALIBRATION_ANCHORS[0].canonical,
    CALIBRATION_ANCHORS[1].canonical,
    CALIBRATION_ANCHORS[2].canonical,
    CALIBRATION_ANCHORS[3].canonical,
  ];

  const srcToCanonical = computeHomography(srcPx, dstCanonical);
  if (!srcToCanonical) return null;
  const canonicalToSrc = invertHomography(srcToCanonical);
  if (!canonicalToSrc) return null;

  // Estimate perspective foreshortening gradient from projective denominator w(u, v) = h6*u + h7*v + h8.
  // In canonicalToSrc, image scale ~ 1/w:
  //   - Smaller w = closer to camera (camera side of the board)
  //   - Larger w  = farther from camera (opposite side of the board)
  // By 3D similar triangles, a dart protruding perpendicular (+Z) out of the board toward the room
  // projects along the camera ray OVER the FARTHER side of the board — i.e., in the direction of +grad(w)!
  // Example: camera mounted on the LEFT -> right side has larger w -> flight projects to the RIGHT (+x).
  const h6 = canonicalToSrc[6];
  const h7 = canonicalToSrc[7];
  const h8 = canonicalToSrc[8];
  const wCenter = h6 * WARP_CENTER + h7 * WARP_CENTER + h8;
  const signW = wCenter >= 0 ? 1 : -1;
  const gradX = (h6 * 170 * signW) / (Math.abs(wCenter) + 1e-6);
  const gradY = (h7 * 170 * signW) / (Math.abs(wCenter) + 1e-6);
  const skew = Math.hypot(gradX, gradY);

  const parallaxDir =
    skew > 0.02
      ? { x: gradX / skew, y: gradY / skew }
      : null;

  return {
    srcToCanonical,
    canonicalToSrc,
    parallaxDir,
    perspectiveSkew: skew,
  };
}

export interface SourceRoiRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Compute the integer bounding rectangle in source video coordinates covering
 * the canonical board area (with optional padding), clamped to [0..srcW] x [0..srcH].
 */
export function computeBoardSourceRoi(
  canonicalToSrc: Matrix3x3,
  srcW: number,
  srcH: number,
  padPx = 12
): SourceRoiRect {
  const half = WARP_SIZE / 2;
  const samplePts: readonly Point2D[] = [
    { x: 0, y: 0 },
    { x: half, y: 0 },
    { x: WARP_SIZE, y: 0 },
    { x: WARP_SIZE, y: half },
    { x: WARP_SIZE, y: WARP_SIZE },
    { x: half, y: WARP_SIZE },
    { x: 0, y: WARP_SIZE },
    { x: 0, y: half },
  ];

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const pt of samplePts) {
    const src = applyHomography(canonicalToSrc, pt);
    if (!Number.isFinite(src.x) || !Number.isFinite(src.y)) continue;
    if (src.x < minX) minX = src.x;
    if (src.y < minY) minY = src.y;
    if (src.x > maxX) maxX = src.x;
    if (src.y > maxY) maxY = src.y;
  }

  if (!Number.isFinite(minX) || !Number.isFinite(maxX)) {
    return { x: 0, y: 0, width: Math.max(2, srcW), height: Math.max(2, srcH) };
  }

  const x0 = Math.max(0, Math.floor(minX - padPx));
  const y0 = Math.max(0, Math.floor(minY - padPx));
  const x1 = Math.min(srcW, Math.ceil(maxX + padPx));
  const y1 = Math.min(srcH, Math.ceil(maxY + padPx));

  const width = Math.max(2, Math.min(srcW - x0, x1 - x0));
  const height = Math.max(2, Math.min(srcH - y0, y1 - y0));

  return { x: x0, y: y0, width, height };
}

/**
 * Exact projective shift of canonicalToSrc so it indexes into a cropped ROI
 * whose top-left corner in the original full-resolution frame is (roiX, roiY).
 */
export function offsetHomographyForRoi(
  canonicalToSrc: Matrix3x3,
  roiX: number,
  roiY: number
): Matrix3x3 {
  const [h0, h1, h2, h3, h4, h5, h6, h7, h8] = canonicalToSrc;
  return [
    h0 - roiX * h6,
    h1 - roiX * h7,
    h2 - roiX * h8,
    h3 - roiY * h6,
    h4 - roiY * h7,
    h5 - roiY * h8,
    h6,
    h7,
    h8,
  ];
}

/**
 * Warp a source RGBA frame into a square outSize x outSize RGB Float32 buffer (3 channels, 0..255)
 * representing the same canonical [0..WARP_SIZE] board plane using bilinear interpolation.
 */
export function warpFrameToSizeRGB(
  srcRGBA: Uint8ClampedArray | Uint8Array,
  srcW: number,
  srcH: number,
  canonicalToSrc: Matrix3x3,
  outSize: number,
  outRGB?: Float32Array
): Float32Array {
  const rgb =
    outRGB && outRGB.length === outSize * outSize * 3
      ? outRGB
      : new Float32Array(outSize * outSize * 3);
  const [h0, h1, h2, h3, h4, h5, h6, h7, h8] = canonicalToSrc;

  const scale = WARP_SIZE / outSize;
  const maxX = srcW - 2;
  const maxY = srcH - 2;

  let dstIdx = 0;
  for (let oy = 0; oy < outSize; oy++) {
    const y = oy * scale;
    const h1y = h1 * y + h2;
    const h4y = h4 * y + h5;
    const h7y = h7 * y + h8;

    for (let ox = 0; ox < outSize; ox++) {
      const x = ox * scale;
      const w = h6 * x + h7y;
      const invW = 1 / w;
      const sx = (h0 * x + h1y) * invW;
      const sy = (h3 * x + h4y) * invW;

      if (sx < 0 || sy < 0 || sx > maxX || sy > maxY) {
        rgb[dstIdx] = 0;
        rgb[dstIdx + 1] = 0;
        rgb[dstIdx + 2] = 0;
        dstIdx += 3;
        continue;
      }

      const x0 = sx | 0;
      const y0 = sy | 0;
      const fx = sx - x0;
      const fy = sy - y0;
      const ifx = 1 - fx;
      const ify = 1 - fy;

      const w00 = ifx * ify;
      const w10 = fx * ify;
      const w01 = ifx * fy;
      const w11 = fx * fy;

      const row0 = (y0 * srcW + x0) * 4;
      const row1 = row0 + srcW * 4;

      rgb[dstIdx] =
        srcRGBA[row0] * w00 +
        srcRGBA[row0 + 4] * w10 +
        srcRGBA[row1] * w01 +
        srcRGBA[row1 + 4] * w11;
      rgb[dstIdx + 1] =
        srcRGBA[row0 + 1] * w00 +
        srcRGBA[row0 + 5] * w10 +
        srcRGBA[row1 + 1] * w01 +
        srcRGBA[row1 + 5] * w11;
      rgb[dstIdx + 2] =
        srcRGBA[row0 + 2] * w00 +
        srcRGBA[row0 + 6] * w10 +
        srcRGBA[row1 + 2] * w01 +
        srcRGBA[row1 + 6] * w11;

      dstIdx += 3;
    }
  }

  return rgb;
}

/**
 * Warp a source RGBA frame into a canonical WARP_SIZE x WARP_SIZE RGB Float32 buffer (3 channels, 0..255)
 * using bilinear interpolation. Reusing an output buffer avoids GC pauses on mobile Safari/Chrome.
 */
export function warpFrameToCanonicalRGB(
  srcRGBA: Uint8ClampedArray | Uint8Array,
  srcW: number,
  srcH: number,
  canonicalToSrc: Matrix3x3,
  outRGB?: Float32Array
): Float32Array {
  return warpFrameToSizeRGB(srcRGBA, srcW, srcH, canonicalToSrc, WARP_SIZE, outRGB);
}
