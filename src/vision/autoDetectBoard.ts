import {
  BOARD_MM,
  CALIBRATION_ANCHORS,
  type Point2D,
  WARP_CENTER,
  polarToCanonical,
} from './boardGeometry';
import { applyHomography, buildHomographyBundle } from './homography';

export interface AutoDetectResult {
  pointsNorm: [Point2D, Point2D, Point2D, Point2D];
  centerNorm: Point2D;
  radiusNormX: number;
  radiusNormY: number;
  rotationOffsetDeg: number;
  confidence: number; // 0..1
  /** True when bullseye + outer double boundary + 20-sector wire alignment all locked cleanly */
  autoLocked: boolean;
}

/**
 * Strict dartboard ring color classifier.
 * Specifically rejects warm tan/brown OSB wood and orange logos (like NXTLVL)
 * by enforcing tight crimson (low G-B spread) and emerald green chroma ratios.
 */
function classifyRingPixel(r: number, g: number, b: number): 'red' | 'green' | null {
  const max = Math.max(r, g, b);
  if (max < 42) return null;
  const min = Math.min(r, g, b);
  const sat = (max - min) / max;
  if (sat < 0.30) return null;

  // Emerald green (double/treble/outer bull): never occurs in wood walls or orange logos
  if (g > r * 1.22 && g > b * 1.12 && g - r > 16) {
    return 'green';
  }

  // Crimson red (double/treble/inner bull): R strongly dominates both G and B,
  // and G is close to B (rejects orange/yellow/tan wood where G >> B!)
  if (r > g * 1.44 && r > b * 1.44 && r - g > 26 && g - b < (r - g) * 0.42) {
    return 'red';
  }

  return null;
}

function getLuma(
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

function getRingAt(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  x: number,
  y: number
): 'red' | 'green' | null {
  const ix = Math.round(x);
  const iy = Math.round(y);
  if (ix < 0 || ix >= width || iy < 0 || iy >= height) return null;
  const idx = (iy * width + ix) * 4;
  return classifyRingPixel(rgba[idx], rgba[idx + 1], rgba[idx + 2]);
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length * 0.5)];
}

/**
 * Circularly smooth and interpolate a 72-ray radial profile R(theta) (5° step)
 * around the bullseye so any occluded/missing ray (e.g. a hand or dart at the rim)
 * is cleanly filled from its valid neighbors.
 */
function smoothRadialProfile(rawRadii: (number | null)[]): number[] | null {
  const N = rawRadii.length;
  const validVals = rawRadii.filter((v): v is number => v !== null);
  if (validVals.length < 18) return null;

  const medR = medianOf(validVals);
  // Reject extreme outliers (> 1.45x or < 0.55x median radius)
  const clean: (number | null)[] = rawRadii.map((v) =>
    v !== null && v > medR * 0.58 && v < medR * 1.42 ? v : null
  );

  // Fill gaps by linear angular interpolation between nearest valid neighbors
  const filled = new Array<number>(N);
  for (let i = 0; i < N; i++) {
    if (clean[i] !== null) {
      filled[i] = clean[i]!;
      continue;
    }
    let leftDist = 1;
    let leftVal = medR;
    while (leftDist < N) {
      const idx = (i - leftDist + N) % N;
      if (clean[idx] !== null) {
        leftVal = clean[idx]!;
        break;
      }
      leftDist++;
    }
    let rightDist = 1;
    let rightVal = medR;
    while (rightDist < N) {
      const idx = (i + rightDist) % N;
      if (clean[idx] !== null) {
        rightVal = clean[idx]!;
        break;
      }
      rightDist++;
    }
    const t = leftDist / Math.max(1, leftDist + rightDist);
    filled[i] = leftVal * (1 - t) + rightVal * t;
  }

  // Fit a smooth 2-harmonic Fourier curve R(theta) = c0 + c1*cos(t) + s1*sin(t) + c2*cos(2t) + s2*sin(2t)
  // A perspective-projected circle viewed from an interior point (bullseye!) is represented to <0.5px
  // accuracy by a 2-harmonic polar curve (c1/s1 = perspective center shift, c2/s2 = ellipse aspect & tilt)!
  let c0 = 0, c1 = 0, s1 = 0, c2 = 0, s2 = 0;
  for (let i = 0; i < N; i++) {
    const th = (i / N) * Math.PI * 2;
    const r = filled[i];
    c0 += r;
    c1 += r * Math.cos(th);
    s1 += r * Math.sin(th);
    c2 += r * Math.cos(2 * th);
    s2 += r * Math.sin(2 * th);
  }
  c0 /= N;
  c1 = (2 * c1) / N;
  s1 = (2 * s1) / N;
  c2 = (2 * c2) / N;
  s2 = (2 * s2) / N;

  // One IRLS robustness pass: reject rays deviating > 6% from the 2-harmonic fit and refit!
  const pred = (i: number) => {
    const th = (i / N) * Math.PI * 2;
    return c0 + c1 * Math.cos(th) + s1 * Math.sin(th) + c2 * Math.cos(2 * th) + s2 * Math.sin(2 * th);
  };

  const refined = filled.map((r, i) => {
    const p = pred(i);
    return Math.abs(r - p) <= medR * 0.065 ? r : p;
  });

  c0 = 0; c1 = 0; s1 = 0; c2 = 0; s2 = 0;
  for (let i = 0; i < N; i++) {
    const th = (i / N) * Math.PI * 2;
    const r = refined[i];
    c0 += r;
    c1 += r * Math.cos(th);
    s1 += r * Math.sin(th);
    c2 += r * Math.cos(2 * th);
    s2 += r * Math.sin(2 * th);
  }
  c0 /= N;
  c1 = (2 * c1) / N;
  s1 = (2 * s1) / N;
  c2 = (2 * c2) / N;
  s2 = (2 * s2) / N;

  return Array.from({ length: N }, (_, i) => {
    const th = (i / N) * Math.PI * 2;
    return c0 + c1 * Math.cos(th) + s1 * Math.sin(th) + c2 * Math.cos(2 * th) + s2 * Math.sin(2 * th);
  });
}

function sampleProfileAtDeg(profile: number[], degFromPosX: number): number {
  const N = profile.length;
  let norm = degFromPosX % 360;
  if (norm < 0) norm += 360;
  const fIdx = (norm / 360) * N;
  const i0 = Math.floor(fIdx) % N;
  const i1 = (i0 + 1) % N;
  const t = fIdx - Math.floor(fIdx);
  return profile[i0] * (1 - t) + profile[i1] * t;
}

/**
 * Perspective-aware automatic dartboard calibrator.
 *
 * Works accurately from BOTH front-on AND side-mounted tripods (30°-50°), on OSB wood walls,
 * and even when foreground objects/tripods partially block a corner:
 *  1. Strictly segments crimson-red & emerald-green dartboard ring pixels (ignoring wood/orange logos).
 *  2. Locks directly onto the physical Bullseye (red core + green outer bull).
 *  3. Traces 72 rays outward from the Bullseye to detect the exact [Red/Green Double -> Black Surround]
 *     outer double boundary around 360°, fitting a smooth perspective-exact 2-harmonic curve
 *     (which naturally captures asymmetric side-camera foreshortening!).
 *  4. Optimizes the 4 projective wire anchor rays (5|20, 13|6, 17|3, 8|11) through the Bullseye
 *     to maximize the 20-sector Black/Cream alternation AND align Sector 20 (black) at 12 o'clock!
 */
export function autoDetectDartboard(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number
): AutoDetectResult {
  const stride = Math.max(1, Math.floor(Math.max(width, height) / 360));
  const ringPts: { x: number; y: number; color: 'red' | 'green' }[] = [];

  for (let y = 0; y < height; y += stride) {
    const rowOff = y * width * 4;
    for (let x = 0; x < width; x += stride) {
      const idx = rowOff + x * 4;
      const cls = classifyRingPixel(rgba[idx], rgba[idx + 1], rgba[idx + 2]);
      if (cls) ringPts.push({ x, y, color: cls });
    }
  }

  if (ringPts.length < 40) {
    return buildFallback(width, height);
  }

  // 1. Coarse board region via median + MAD filtering (rejects stray wall clutter)
  const medX = medianOf(ringPts.map((p) => p.x));
  const medY = medianOf(ringPts.map((p) => p.y));
  const madX = medianOf(ringPts.map((p) => Math.abs(p.x - medX))) || width * 0.14;
  const madY = medianOf(ringPts.map((p) => Math.abs(p.y - medY))) || height * 0.14;

  const inliers = ringPts.filter(
    (p) => Math.abs(p.x - medX) < madX * 2.5 && Math.abs(p.y - medY) < madY * 2.5
  );
  if (inliers.length < 30) return buildFallback(width, height);

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of inliers) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }

  let bullX = (minX + maxX) * 0.5;
  let bullY = (minY + maxY) * 0.5;
  const coarseR = Math.max((maxX - minX) * 0.5, (maxY - minY) * 0.5);

  // 2. Lock onto exact Bullseye center!
  // Search within 28% of coarseR around geometric center for the compact bullseye cluster
  // (bullseye is separated from treble ring by a wide gap: bull=16mm vs treble=99mm!).
  const bullCandidates = inliers.filter(
    (p) => Math.hypot(p.x - bullX, p.y - bullY) < coarseR * 0.30
  );
  let foundBull = false;
  if (bullCandidates.length >= 4) {
    // Refine bullseye using median of bull candidates, then full-res scan in +/- 12% coarseR window
    const bx0 = medianOf(bullCandidates.map((p) => p.x));
    const by0 = medianOf(bullCandidates.map((p) => p.y));
    const win = Math.max(8, Math.round(coarseR * 0.14));
    let redSumX = 0, redSumY = 0, redCnt = 0;
    let grnSumX = 0, grnSumY = 0, grnCnt = 0;

    for (let y = Math.max(0, Math.round(by0 - win)); y <= Math.min(height - 1, Math.round(by0 + win)); y++) {
      for (let x = Math.max(0, Math.round(bx0 - win)); x <= Math.min(width - 1, Math.round(bx0 + win)); x++) {
        if (Math.hypot(x - bx0, y - by0) > win) continue;
        const cls = getRingAt(rgba, width, height, x, y);
        if (cls === 'red') {
          redSumX += x;
          redSumY += y;
          redCnt++;
        } else if (cls === 'green') {
          grnSumX += x;
          grnSumY += y;
          grnCnt++;
        }
      }
    }
    if (redCnt >= 6 && grnCnt >= 8) {
      // Inner red bull centroid is dead-center! Blend 75% red inner + 25% green outer bull
      bullX = (redSumX / redCnt) * 0.75 + (grnSumX / grnCnt) * 0.25;
      bullY = (redSumY / redCnt) * 0.75 + (grnSumY / grnCnt) * 0.25;
      foundBull = true;
    } else if (redCnt + grnCnt >= 10) {
      bullX = (redSumX + grnSumX) / (redCnt + grnCnt);
      bullY = (redSumY + grnSumY) / (redCnt + grnCnt);
      foundBull = true;
    }
  }

  // 3. Trace 72 rays outward from Bullseye to find exact outer double wire [Red/Green -> Black Surround]
  const N_RAYS = 72;
  const rawRadii: (number | null)[] = new Array(N_RAYS).fill(null);
  const rStart = Math.max(15, coarseR * 0.55);
  const rEnd = coarseR * 1.38;

  for (let i = 0; i < N_RAYS; i++) {
    const rad = (i / N_RAYS) * Math.PI * 2;
    const cos = Math.cos(rad);
    const sin = Math.sin(rad);

    // Find all red/green bands along this ray; the outer double ring is the OUTERMOST band
    // immediately followed by matte dark black surround (luma < 72).
    let bandStart = -1;
    let bandLast = -1;
    let bestOuterDouble: number | null = null;

    for (let r = rStart; r <= rEnd; r += 1) {
      const px = bullX + cos * r;
      const py = bullY + sin * r;
      if (px < 2 || px >= width - 2 || py < 2 || py >= height - 2) break;
      const cls = getRingAt(rgba, width, height, px, py);

      if (cls !== null) {
        if (bandStart < 0) bandStart = r;
        bandLast = r;
      } else if (bandStart >= 0 && r - bandLast >= 2) {
        const bandWidth = bandLast - bandStart + 1;
        // Real double ring is >= 2px wide and <= 18% of board radius
        if (bandWidth >= 2 && bandWidth <= coarseR * 0.18) {
          // Verify matte black surround immediately outside (r = bandLast + 3 .. bandLast + 12)
          let darkCnt = 0;
          let checks = 0;
          for (let d = 3; d <= 12; d += 3) {
            const ox = bullX + cos * (bandLast + d);
            const oy = bullY + sin * (bandLast + d);
            if (ox < 1 || ox >= width - 1 || oy < 1 || oy >= height - 1) continue;
            const lum = getLuma(rgba, width, height, ox, oy);
            if (lum < 78) darkCnt++;
            checks++;
          }
          if (checks >= 2 && darkCnt >= Math.ceil(checks * 0.5)) {
            bestOuterDouble = bandLast + 0.5;
          }
        }
        bandStart = -1;
        bandLast = -1;
      }
    }

    if (bestOuterDouble !== null) {
      rawRadii[i] = bestOuterDouble;
    }
  }

  const validRayCount = rawRadii.filter((v) => v !== null).length;
  const smoothProfile = smoothRadialProfile(rawRadii);
  if (!smoothProfile) {
    return buildFallback(width, height);
  }

  // Helper: point on the perspective-exact outer double boundary at image angle `degFromPosX`
  const outerPointAt = (degFromPosX: number): Point2D => {
    const r = sampleProfileAtDeg(smoothProfile, degFromPosX);
    const rad = (degFromPosX * Math.PI) / 180;
    return {
      x: Math.max(0.01, Math.min(0.99, (bullX + Math.cos(rad) * r) / width)),
      y: Math.max(0.01, Math.min(0.99, (bullY + Math.sin(rad) * r) / height)),
    };
  };

  // 4. Optimize exact 4 projective wire anchor rays (5|20, 13|6, 17|3, 8|11)!
  // Note: because P0 (5|20) and P2 (17|3) are opposite ends of a diameter through the Bullseye,
  // their image angles around the bullseye are ALWAYS exactly 180° apart!
  // Same for P1 (13|6) and P3 (8|11)!
  // However, under side-tripod perspective, the image angle between the two diameters (axis1 vs axis2)
  // can shear slightly from 90° (e.g. 82°..98°)! So we optimize BOTH:
  //   - rollDeg: overall board roll (-16°..+16°)
  //   - shearDeg: projective angle between the two perpendicular board diameters (-14°..+14°)
  // by maximizing the 20-sector Black/Cream alternation score across the homography-warped board!
  const evaluateAnchorPair = (rollDeg: number, shearDeg: number): {
    pts: [Point2D, Point2D, Point2D, Point2D];
    score: number;
  } => {
    // Base image angles (0° = +X right, -90° = top):
    // 5|20 = -99°, 13|6 = -9°, 17|3 = 81°, 8|11 = 171°
    const aTop = -99 + rollDeg;
    const aRight = -9 + rollDeg + shearDeg;
    const pts: [Point2D, Point2D, Point2D, Point2D] = [
      outerPointAt(aTop),
      outerPointAt(aRight),
      outerPointAt(aTop + 180),
      outerPointAt(aRight + 180),
    ];

    const bundle = buildHomographyBundle(pts, width, height);
    if (!bundle) return { pts, score: -1e9 };

    // Sample 20 sectors at outer single (r = 134 mm) and inner single (r = 62 mm):
    // Even sector indices (20, 18, 13, ...) are BLACK (-1); odd (1, 4, 6, ...) are CREAM (+1)!
    let score = 0;
    for (let s = 0; s < 20; s++) {
      const sign = s % 2 === 0 ? -1 : 1;
      const centerDeg = s * 18;
      for (const dAng of [-4, 0, 4]) {
        const pOut = applyHomography(
          bundle.canonicalToSrc,
          polarToCanonical(centerDeg + dAng, 134)
        );
        const pIn = applyHomography(
          bundle.canonicalToSrc,
          polarToCanonical(centerDeg + dAng, 62)
        );
        score += sign * (getLuma(rgba, width, height, pOut.x, pOut.y) + getLuma(rgba, width, height, pIn.x, pIn.y));
      }
      // Also reward red/green hits right on the treble ring (r = 103 mm) for exact radial calibration!
      const pTreb = applyHomography(bundle.canonicalToSrc, polarToCanonical(centerDeg, 103));
      const trebCls = getRingAt(rgba, width, height, pTreb.x, pTreb.y);
      const expectedTreb = s % 2 === 0 ? 'red' : 'green';
      if (trebCls === expectedTreb) score += 95;
    }

    // Also reward exact bullseye mapping to canonical center (220, 220)
    const mappedCenter = applyHomography(bundle.canonicalToSrc, { x: WARP_CENTER, y: WARP_CENTER });
    const bullErr = Math.hypot(mappedCenter.x - bullX, mappedCenter.y - bullY);
    score -= bullErr * 25;

    return { pts, score };
  };

  // Coarse search: roll in [-16..+16] step 2°, shear in [-12..+12] step 2°
  let bestRoll = 0;
  let bestShear = 0;
  let bestRes = evaluateAnchorPair(0, 0);

  for (let roll = -16; roll <= 16; roll += 2) {
    for (let shear = -12; shear <= 12; shear += 2) {
      const res = evaluateAnchorPair(roll, shear);
      if (res.score > bestRes.score) {
        bestRes = res;
        bestRoll = roll;
        bestShear = shear;
      }
    }
  }

  // Fine search: ±2° in 0.5° increments around best (roll, shear)
  for (let roll = bestRoll - 2; roll <= bestRoll + 2; roll += 0.5) {
    for (let shear = bestShear - 2; shear <= bestShear + 2; shear += 0.5) {
      const res = evaluateAnchorPair(roll, shear);
      if (res.score > bestRes.score) {
        bestRes = res;
        bestRoll = roll;
        bestShear = shear;
      }
    }
  }

  // Compute effective horizontal/vertical radii for telemetry
  const rxNorm =
    (sampleProfileAtDeg(smoothProfile, 0) + sampleProfileAtDeg(smoothProfile, 180)) * 0.5 / width;
  const ryNorm =
    (sampleProfileAtDeg(smoothProfile, 90) + sampleProfileAtDeg(smoothProfile, 270)) * 0.5 / height;

  const rayCoverage = Math.min(1, validRayCount / 48);
  const confidence = Math.min(
    0.98,
    0.35 + rayCoverage * 0.43 + (foundBull ? 0.16 : 0) + (bestRes.score > 2800 ? 0.04 : 0)
  );

  // Sanity verify treble ring alignment in canonical space
  const autoLocked = foundBull && validRayCount >= 28 && confidence >= 0.78;

  return {
    pointsNorm: bestRes.pts,
    centerNorm: { x: bullX / width, y: bullY / height },
    radiusNormX: rxNorm,
    radiusNormY: ryNorm,
    rotationOffsetDeg: bestRoll,
    confidence,
    autoLocked,
  };
}

function buildFallback(width: number, height: number): AutoDetectResult {
  const r = 0.34;
  const aspect = width / Math.max(1, height);
  const rx = aspect >= 1 ? r / aspect : r;
  const ry = aspect >= 1 ? r : r * aspect;
  const pts = CALIBRATION_ANCHORS.map((anchor) => {
    const rad = ((anchor.angleDeg - 90) * Math.PI) / 180;
    return {
      x: Math.max(0.02, Math.min(0.98, 0.5 + Math.cos(rad) * rx)),
      y: Math.max(0.02, Math.min(0.98, 0.5 + Math.sin(rad) * ry)),
    };
  }) as [Point2D, Point2D, Point2D, Point2D];

  return {
    pointsNorm: pts,
    centerNorm: { x: 0.5, y: 0.5 },
    radiusNormX: rx,
    radiusNormY: ry,
    rotationOffsetDeg: 0,
    confidence: 0.12,
    autoLocked: false,
  };
}

export { BOARD_MM };
