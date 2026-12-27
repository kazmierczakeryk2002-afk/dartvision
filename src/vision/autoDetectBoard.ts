import { CALIBRATION_ANCHORS, type Point2D } from './boardGeometry';

export interface AutoDetectResult {
  pointsNorm: [Point2D, Point2D, Point2D, Point2D];
  centerNorm: Point2D;
  radiusNormX: number;
  radiusNormY: number;
  rotationOffsetDeg: number;
  confidence: number; // 0..1
}

/**
 * Classify whether a pixel belongs to the dartboard's vibrant crimson-red
 * or emerald-green scoring rings (double, treble, or bullseye).
 * Uses normalized RGB chroma differences so it stays robust under dim light
 * and rejects warm brown/tan wood backgrounds (like OSB boards).
 */
function classifyDartRingColor(r: number, g: number, b: number): 'red' | 'green' | null {
  const sum = r + g + b;
  if (sum < 42) return null; // too dark / pure black

  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const sat = max > 0 ? (max - min) / max : 0;
  if (sat < 0.28) return null;

  // Dartboard crimson red: R clearly above both G and B, and G is relatively close to B
  // (unlike warm yellow/tan OSB wood where G is much higher than B!)
  if (r > g * 1.32 && r > b * 1.35 && r - g > 24 && g - b < (r - g) * 0.72) {
    return 'red';
  }

  // Dartboard emerald green: G clearly above both R and B
  if (g > r * 1.24 && g > b * 1.15 && g - r > 18) {
    return 'green';
  }

  return null;
}

/**
 * Automatic dartboard detector designed to work on real walls (including wood/OSB)
 * and low-light conditions. Locates the red/green scoring rings & bullseye,
 * fits the outer double ellipse, estimates subtle board roll angle, and returns
 * the 4 normalized calibration points [5|20, 13|6, 17|3, 8|11].
 */
export function autoDetectDartboard(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): AutoDetectResult {
  // Sample stride to keep execution under ~25ms even on 1080p frames
  const stride = Math.max(1, Math.floor(Math.max(width, height) / 360));
  const ringPts: { x: number; y: number; color: 'red' | 'green' }[] = [];

  for (let y = 0; y < height; y += stride) {
    const rowOff = y * width * 4;
    for (let x = 0; x < width; x += stride) {
      const idx = rowOff + x * 4;
      const cls = classifyDartRingColor(rgba[idx], rgba[idx + 1], rgba[idx + 2]);
      if (cls) {
        ringPts.push({ x, y, color: cls });
      }
    }
  }

  // Fallback if camera is covered or no board visible
  if (ringPts.length < 40) {
    const r = 0.34;
    const aspect = width / height;
    const rx = aspect >= 1 ? r / aspect : r;
    const ry = aspect >= 1 ? r : r * aspect;
    return buildResultFromEllipse(0.5, 0.5, rx, ry, 0, 0.1);
  }

  // 1. Robust center estimate using coordinate medians (trimmed against wall clutter)
  const xs = ringPts.map((p) => p.x).sort((a, b) => a - b);
  const ys = ringPts.map((p) => p.y).sort((a, b) => a - b);
  let cx = xs[Math.floor(xs.length * 0.5)];
  let cy = ys[Math.floor(ys.length * 0.5)];

  // 2. Refine center iteratively by filtering outliers beyond 2.2 * MAD
  const madX =
    ringPts
      .map((p) => Math.abs(p.x - cx))
      .sort((a, b) => a - b)[Math.floor(ringPts.length * 0.5)] || width * 0.15;
  const madY =
    ringPts
      .map((p) => Math.abs(p.y - cy))
      .sort((a, b) => a - b)[Math.floor(ringPts.length * 0.5)] || height * 0.15;

  const inliers = ringPts.filter(
    (p) => Math.abs(p.x - cx) < madX * 2.4 && Math.abs(p.y - cy) < madY * 2.4
  );

  if (inliers.length >= 30) {
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (const p of inliers) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    cx = (minX + maxX) * 0.5;
    cy = (minY + maxY) * 0.5;

    // 3. Find the exact Bullseye cluster near (cx, cy) to lock the center to sub-percent precision!
    const approxR = Math.max((maxX - minX) * 0.5, (maxY - minY) * 0.5);
    const bullPts = inliers.filter(
      (p) => Math.hypot(p.x - cx, p.y - cy) < approxR * 0.16
    );
    if (bullPts.length >= 6) {
      let bx = 0;
      let by = 0;
      for (const p of bullPts) {
        bx += p.x;
        by += p.y;
      }
      cx = bx / bullPts.length;
      cy = by / bullPts.length;
    }

    // 4. Measure outer double ring boundary across 36 angular bins (10° each)
    // In each angular sector, the 97th percentile radius of ring pixels is the outer double wire!
    const numBins = 36;
    const binRadii: number[][] = Array.from({ length: numBins }, () => []);
    for (const p of inliers) {
      const dx = p.x - cx;
      const dy = p.y - cy;
      const r = Math.hypot(dx, dy);
      if (r < approxR * 0.68) continue; // ignore bullseye & treble ring
      let ang = Math.atan2(dy, dx);
      if (ang < 0) ang += Math.PI * 2;
      const bin = Math.min(numBins - 1, Math.floor((ang / (Math.PI * 2)) * numBins));
      binRadii[bin].push(r);
    }

    // Extract outer edge point per angular bin
    const outerPts: Point2D[] = [];
    for (let b = 0; b < numBins; b++) {
      const arr = binRadii[b];
      if (arr.length < 2) continue;
      arr.sort((a, c) => a - c);
      // 95th percentile captures the outer wire without stray noise
      const rOuter = arr[Math.min(arr.length - 1, Math.floor(arr.length * 0.95))];
      const ang = ((b + 0.5) / numBins) * Math.PI * 2;
      outerPts.push({
        x: cx + Math.cos(ang) * rOuter,
        y: cy + Math.sin(ang) * rOuter,
      });
    }

    if (outerPts.length >= 16) {
      // Fit axis-aligned ellipse (cx, cy, rx, ry) using robust outer points
      const oMinX = Math.min(...outerPts.map((p) => p.x));
      const oMaxX = Math.max(...outerPts.map((p) => p.x));
      const oMinY = Math.min(...outerPts.map((p) => p.y));
      const oMaxY = Math.max(...outerPts.map((p) => p.y));

      // Blend bullseye center with outer-ring center (bullseye is usually dead accurate!)
      const ringCx = (oMinX + oMaxX) * 0.5;
      const ringCy = (oMinY + oMaxY) * 0.5;
      if (bullPts.length >= 6) {
        cx = cx * 0.7 + ringCx * 0.3;
        cy = cy * 0.7 + ringCy * 0.3;
      } else {
        cx = ringCx;
        cy = ringCy;
      }

      // Compute radial fit for rx and ry via median of normalized ellipse radii
      const horizPts = outerPts.filter((p) => Math.abs(p.x - cx) > Math.abs(p.y - cy));
      const vertPts = outerPts.filter((p) => Math.abs(p.y - cy) >= Math.abs(p.x - cx));

      let rx = (oMaxX - oMinX) * 0.5;
      let ry = (oMaxY - oMinY) * 0.5;

      if (horizPts.length >= 4 && vertPts.length >= 4) {
        const rxEst = horizPts
          .map((p) => Math.hypot(p.x - cx, (p.y - cy) * (rx / Math.max(ry, 1))))
          .sort((a, b) => a - b);
        const ryEst = vertPts
          .map((p) => Math.hypot((p.x - cx) * (ry / Math.max(rx, 1)), p.y - cy))
          .sort((a, b) => a - b);
        rx = rxEst[Math.floor(rxEst.length * 0.55)];
        ry = ryEst[Math.floor(ryEst.length * 0.55)];
      }

      // 5. Fine-tune subtle board roll angle (-9°..+9°) by maximizing black/cream alternation
      // on the outer single ring (radius = 0.78 * R), where sector 20 at 0° is DARK (black)
      // and adjacent sectors 1 (+18°) & 5 (-18°) are BRIGHT (cream).
      const rotOffset = estimateSmallBoardRoll(rgba, width, height, cx, cy, rx, ry);

      const coverage = Math.min(1, outerPts.length / 32);
      const confidence = Math.min(0.96, 0.45 + coverage * 0.4 + (bullPts.length >= 6 ? 0.11 : 0));

      return buildResultFromEllipse(
        cx / width,
        cy / height,
        rx / width,
        ry / height,
        rotOffset,
        confidence
      );
    }
  }

  const fallbackRx = Math.min(0.42, (madX * 2.1) / width);
  const fallbackRy = Math.min(0.42, (madY * 2.1) / height);
  return buildResultFromEllipse(cx / width, cy / height, fallbackRx, fallbackRy, 0, 0.35);
}

function sampleLuma(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  x: number,
  y: number
): number {
  const ix = Math.max(0, Math.min(width - 1, Math.round(x)));
  const iy = Math.max(0, Math.min(height - 1, Math.round(y)));
  const idx = (iy * width + ix) * 4;
  return 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
}

/**
 * Search small board roll angles in [-9°, +9°] to lock onto exact sector wires.
 * Even-indexed sectors (20, 18, 13, 10, 2, 3, 7, 8, 14, 12) are DARK (black),
 * odd-indexed sectors (1, 4, 6, 15, 17, 19, 16, 11, 9, 5) are BRIGHT (cream).
 */
function estimateSmallBoardRoll(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  rx: number,
  ry: number
): number {
  let bestAngle = 0;
  let bestScore = -Infinity;

  for (let offsetDeg = -8.5; offsetDeg <= 8.5; offsetDeg += 0.5) {
    let score = 0;
    for (let s = 0; s < 20; s++) {
      // Sample 3 angular points inside each sector at r = 0.78 and r = 0.42
      const sign = s % 2 === 0 ? -1 : 1; // even = dark (-), odd = bright (+)
      const baseDeg = s * 18 + offsetDeg;
      for (const delta of [-4, 0, 4]) {
        const rad = ((baseDeg + delta - 90) * Math.PI) / 180;
        const l1 = sampleLuma(rgba, width, height, cx + Math.cos(rad) * rx * 0.78, cy + Math.sin(rad) * ry * 0.78);
        const l2 = sampleLuma(rgba, width, height, cx + Math.cos(rad) * rx * 0.42, cy + Math.sin(rad) * ry * 0.42);
        score += sign * (l1 + l2);
      }
    }
    if (score > bestScore) {
      bestScore = score;
      bestAngle = offsetDeg;
    }
  }

  return bestAngle;
}

function buildResultFromEllipse(
  cxNorm: number,
  cyNorm: number,
  rxNorm: number,
  ryNorm: number,
  rotationOffsetDeg: number,
  confidence: number
): AutoDetectResult {
  const pts = CALIBRATION_ANCHORS.map((anchor) => {
    const rad = ((anchor.angleDeg + rotationOffsetDeg - 90) * Math.PI) / 180;
    return {
      x: Math.max(0.02, Math.min(0.98, cxNorm + Math.cos(rad) * rxNorm)),
      y: Math.max(0.02, Math.min(0.98, cyNorm + Math.sin(rad) * ryNorm)),
    };
  }) as [Point2D, Point2D, Point2D, Point2D];

  return {
    pointsNorm: pts,
    centerNorm: { x: cxNorm, y: cyNorm },
    radiusNormX: rxNorm,
    radiusNormY: ryNorm,
    rotationOffsetDeg,
    confidence,
  };
}
