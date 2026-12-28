import {
  BOARD_MM,
  type DartScoreResult,
  type Point2D,
  WARP_CENTER,
  WARP_SIZE,
  computeWireProximity,
  scoreFromCanonicalPoint,
} from './boardGeometry';
import type { ForegroundAnalysis } from './shadowInvariant';

export interface DartDetection {
  tip: Point2D;
  flight: Point2D;
  axisAngleRad: number;
  dartLengthMm: number;
  confidence: number; // 0..1
  areaPx: number;
  shadowPixelsRejected: number;
  score: DartScoreResult;
  /** Which cue dominated tip-vs-flight disambiguation (useful for diagnostics) */
  tipDisambiguation: 'taper' | 'parallax' | 'boundary' | 'combined';
  /** Distance (mm) to the nearest radial or circular wire */
  wireDistanceMm: number;
  /** Top 2 neighboring fields for one-tap correction on close/ambiguous darts */
  neighborCandidates: DartScoreResult[];
  /** Number of settled frames agreeing on this detection (multi-frame consensus) */
  frameVotes?: number;
  /** Backend that produced this detection */
  backend?: 'heuristic' | 'onnx' | 'hybrid';
}

interface ComponentStats {
  pixels: number[]; // flat indices y * W + x
  weightSum: number;
  meanX: number;
  meanY: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  elongation: number;
  axisUx: number;
  axisUy: number;
}

/**
 * 3x3 morphological closing + speckle erosion on the confidence mask to connect
 * thin steel points to their barrels while discarding isolated high-ISO noise specks.
 */
function buildCleanBinaryMask(
  confidence: Float32Array,
  gradInnovation: Float32Array,
  threshold: number,
  lumaScale = 1.0
): Uint8Array {
  const W = WARP_SIZE;
  const raw = new Uint8Array(W * W);

  // Hysteresis thresholding: strong core pixels (> threshold) + weak edge-supported tip pixels
  const weakThresh = threshold * 0.62;
  const weakGradThresh = 15 * lumaScale;
  for (let i = 0; i < raw.length; i++) {
    if (confidence[i] >= threshold) {
      raw[i] = 2; // strong
    } else if (confidence[i] >= weakThresh || (confidence[i] >= threshold * 0.45 && gradInnovation[i] > weakGradThresh)) {
      raw[i] = 1; // weak candidate (e.g. thin steel point)
    }
  }

  // Promote weak pixels within 2px of a strong pixel (connects thin steel needle to barrel)
  const promoted = new Uint8Array(W * W);
  for (let y = 2; y < W - 2; y++) {
    const row = y * W;
    for (let x = 2; x < W - 2; x++) {
      const idx = row + x;
      if (raw[idx] === 2) {
        promoted[idx] = 1;
      } else if (raw[idx] === 1) {
        let nearStrong = false;
        for (let ky = -2; ky <= 2 && !nearStrong; ky++) {
          const r = (y + ky) * W + x;
          for (let kx = -2; kx <= 2; kx++) {
            if (raw[r + kx] === 2) {
              nearStrong = true;
              break;
            }
          }
        }
        if (nearStrong) promoted[idx] = 1;
      }
    }
  }

  // Remove 1-pixel isolated speckles (must have at least 2 active neighbors in 3x3)
  const cleaned = new Uint8Array(W * W);
  for (let y = 1; y < W - 1; y++) {
    const row = y * W;
    for (let x = 1; x < W - 1; x++) {
      const idx = row + x;
      if (!promoted[idx]) continue;
      let nb = 0;
      for (let ky = -1; ky <= 1; ky++) {
        const r = (y + ky) * W + x;
        for (let kx = -1; kx <= 1; kx++) {
          nb += promoted[r + kx];
        }
      }
      if (nb >= 3) cleaned[idx] = 1;
    }
  }

  return cleaned;
}

/**
 * Connected component labeling (8-connectivity) over the cleaned dart mask,
 * returning physically plausible dart candidates and fragments.
 */
function extractComponents(
  mask: Uint8Array,
  confidence: Float32Array
): ComponentStats[] {
  const W = WARP_SIZE;
  const visited = new Uint8Array(W * W);
  const queue = new Int32Array(W * W);
  const components: ComponentStats[] = [];

  for (let y = 2; y < W - 2; y++) {
    for (let x = 2; x < W - 2; x++) {
      const start = y * W + x;
      if (!mask[start] || visited[start]) continue;

      let head = 0;
      let tail = 0;
      queue[tail++] = start;
      visited[start] = 1;

      const pixels: number[] = [];
      let wSum = 0;
      let sx = 0;
      let sy = 0;
      let minX = x, maxX = x, minY = y, maxY = y;

      while (head < tail) {
        const cur = queue[head++];
        pixels.push(cur);
        const cx = cur % W;
        const cy = (cur / W) | 0;
        const w = Math.max(0.15, confidence[cur]);
        wSum += w;
        sx += cx * w;
        sy += cy * w;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        // 8-neighbors
        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 1 || ny >= W - 1) continue;
          const nRow = ny * W;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = cx + dx;
            if (nx < 1 || nx >= W - 1) continue;
            const nIdx = nRow + nx;
            if (mask[nIdx] && !visited[nIdx]) {
              visited[nIdx] = 1;
              queue[tail++] = nIdx;
            }
          }
        }
      }

      // Keep smaller satellite fragments (>= 10 px) so a thin steel tip/barrel split across
      // a dark matte shaft can be merged back with the main dart body!
      // Max area 14500 handles steep side-tripod projections (up to ~150mm projected length).
      if (pixels.length < 10 || pixels.length > 14500) continue;

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const diag = Math.hypot(bw, bh);
      if (diag < 4 || diag > 195) continue;

      const meanX = sx / wSum;
      const meanY = sy / wSum;

      // Compute elongation & principal axis via eigenvalues of 2x2 covariance
      let cxx = 0, cyy = 0, cxy = 0;
      for (let i = 0; i < pixels.length; i++) {
        const idx = pixels[i];
        const dx = (idx % W) - meanX;
        const dy = ((idx / W) | 0) - meanY;
        const w = Math.max(0.15, confidence[idx]);
        cxx += dx * dx * w;
        cyy += dy * dy * w;
        cxy += dx * dy * w;
      }
      cxx /= wSum;
      cyy /= wSum;
      cxy /= wSum;
      const trace = cxx + cyy;
      const det = Math.max(0, (cxx - cyy) * (cxx - cyy) * 0.25 + cxy * cxy);
      const l1 = trace * 0.5 + Math.sqrt(det);
      const l2 = Math.max(0.5, trace * 0.5 - Math.sqrt(det));
      const elongation = Math.sqrt(l1 / l2);
      const ang = 0.5 * Math.atan2(2 * cxy, cxx - cyy);

      components.push({
        pixels,
        weightSum: wSum,
        meanX,
        meanY,
        minX,
        maxX,
        minY,
        maxY,
        elongation,
        axisUx: Math.cos(ang),
        axisUy: Math.sin(ang),
      });
    }
  }

  return components;
}

/**
 * Group connected components into 1..maxDarts distinct physical dart clusters.
 *
 * Key safety invariants vs naive merging:
 *  - Only merges satellite fragments that are COLLINEAR with the seed dart's axis/parallax!
 *  - NEVER chains fragments beyond a physical dart's max projected length (176 mm diagonal)!
 *  - NEVER merges two large independent dart bodies thrown quickly in the same frame!
 */
function clusterDartComponents(
  components: ComponentStats[],
  parallaxDir: Point2D | null | undefined,
  maxClusters: number
): ComponentStats[] {
  if (components.length === 0 || maxClusters <= 0) return [];

  // Score components by density * elongation bonus (darts are solid & elongated)
  const sorted = [...components].sort(
    (a, b) =>
      b.weightSum * Math.min(3.0, 0.7 + b.elongation * 0.35) -
      a.weightSum * Math.min(3.0, 0.7 + a.elongation * 0.35)
  );

  const used = new Uint8Array(sorted.length);
  const clusters: ComponentStats[] = [];

  for (let s = 0; s < sorted.length && clusters.length < maxClusters; s++) {
    if (used[s]) continue;
    const seed = sorted[s];
    if (seed.pixels.length < 28) continue;

    used[s] = 1;
    const mergedPixels = [...seed.pixels];
    let wSum = seed.weightSum;
    let sx = seed.meanX * seed.weightSum;
    let sy = seed.meanY * seed.weightSum;
    let minX = seed.minX,
      maxX = seed.maxX,
      minY = seed.minY,
      maxY = seed.maxY;

    // Reference axis for collinearity check: seed's principal axis (or parallaxDir if foreshortened)
    let refUx = seed.axisUx;
    let refUy = seed.axisUy;
    if (seed.elongation < 1.55 && parallaxDir) {
      refUx = parallaxDir.x;
      refUy = parallaxDir.y;
    }

    // Up to 3 passes (strictly bounded by 176mm physical dart diagonal) to reconnect Flight -> Shaft -> Barrel -> Tip
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 0; i < sorted.length; i++) {
        if (used[i]) continue;
        const c = sorted[i];
        if (c.pixels.length < 10) continue;
        if (mergedPixels.length + c.pixels.length > 14500) continue;

        const gapX = Math.max(0, Math.max(minX - c.maxX, c.minX - maxX));
        const gapY = Math.max(0, Math.max(minY - c.maxY, c.minY - maxY));
        const gap = Math.hypot(gapX, gapY);
        if (gap > 38) continue;

        // Hard physical length cap: combined bounding box diagonal can NEVER exceed 176 mm!
        const nextMinX = Math.min(minX, c.minX);
        const nextMaxX = Math.max(maxX, c.maxX);
        const nextMinY = Math.min(minY, c.minY);
        const nextMaxY = Math.max(maxY, c.maxY);
        const nextDiag = Math.hypot(nextMaxX - nextMinX + 1, nextMaxY - nextMinY + 1);
        if (nextDiag > 176) continue;

        let perpParallax = Infinity;
        if (parallaxDir) {
          const curMeanX = sx / wSum;
          const curMeanY = sy / wSum;
          const dx = c.meanX - curMeanX;
          const dy = c.meanY - curMeanY;
          perpParallax = Math.abs(-dx * parallaxDir.y + dy * parallaxDir.x);
        }

        // Protect against fusing 2 separate fast-thrown darts that landed near each other:
        // Only treat two large bodies as separate darts in multi-dart mode AND when they are
        // offset sideways from the parallax ray (or separated by > 24mm without parallax alignment).
        // A single long dart split over a black shaft is collinear along parallaxDir (perpParallax <= 12mm)!
        if (maxClusters > 1 && mergedPixels.length >= 340 && c.pixels.length >= 250) {
          const isSideBySide = parallaxDir ? perpParallax > 12 : gap > 24;
          if (isSideBySide) continue;
        }

        const alignedParallax = Boolean(parallaxDir) && gap <= 38 && perpParallax <= 16;

        // Reconnect Flight -> Shaft -> Barrel -> Tip within 28mm (or 38mm along 3D parallax axis)
        if (gap <= 28 || alignedParallax) {
          used[i] = 1;
          for (let k = 0; k < c.pixels.length; k++) mergedPixels.push(c.pixels[k]);
          wSum += c.weightSum;
          sx += c.meanX * c.weightSum;
          sy += c.meanY * c.weightSum;
          minX = nextMinX;
          maxX = nextMaxX;
          minY = nextMinY;
          maxY = nextMaxY;
        }
      }
    }

    clusters.push({
      pixels: mergedPixels,
      weightSum: wSum,
      meanX: sx / wSum,
      meanY: sy / wSum,
      minX,
      maxX,
      minY,
      maxY,
      elongation: seed.elongation,
      axisUx: refUx,
      axisUy: refUy,
    });
  }

  return clusters;
}

export interface TipLocateOptions {
  ringScale?: number;
  parallaxDir?: Point2D | null;
  perspectiveSkew?: number;
  confidenceThreshold?: number;
  /** Enable 1D dark-trough & black-on-black sisal tracing for matte-black coated steel points */
  blackPointsMode?: boolean;
}

/**
 * Analyze a single isolated dart cluster and pinpoint its exact sub-pixel steel tip
 * using PCA + width taper + 3D parallax + contiguous forward tip tracing.
 */
function analyzeSingleDartCluster(
  dart: ComponentStats,
  analysis: ForegroundAnalysis,
  threshold: number,
  options: TipLocateOptions
): DartDetection | null {
  const { confidence, gradInnovation, shadowPixelsRejected } = analysis;
  const ringScale = options.ringScale ?? 1.0;
  const W = WARP_SIZE;

  // Guard A: Minimum core sharpness & physical confidence check
  let strongCorePx = 0;
  let gradSum = 0;
  let scoringZonePx = 0;
  const scoringR2 = 176 * 176;
  for (let i = 0; i < dart.pixels.length; i++) {
    const idx = dart.pixels[i];
    if (confidence[idx] >= Math.min(0.6, threshold + 0.12)) strongCorePx++;
    gradSum += gradInnovation[idx];
    const px = idx % W;
    const py = (idx / W) | 0;
    const r2 = (px - WARP_CENTER) * (px - WARP_CENTER) + (py - WARP_CENTER) * (py - WARP_CENTER);
    if (r2 <= scoringR2) scoringZonePx++;
  }
  const meanGrad = gradSum / Math.max(1, dart.pixels.length);
  const meanConf = dart.weightSum / Math.max(1, dart.pixels.length);
  const lumaScaleGuard = Math.max(0.45, Math.min(1.15, analysis.meanLuma / 105));
  if (strongCorePx < 24 || (meanGrad < 9.5 * lumaScaleGuard && meanConf < 0.48)) return null;

  // 1. Weighted PCA to find principal axis u = (ux, uy) and perpendicular v = (-uy, ux)
  let cxx = 0,
    cyy = 0,
    cxy = 0;
  for (let i = 0; i < dart.pixels.length; i++) {
    const idx = dart.pixels[i];
    const dx = (idx % W) - dart.meanX;
    const dy = ((idx / W) | 0) - dart.meanY;
    const w = Math.max(0.15, confidence[idx]);
    cxx += dx * dx * w;
    cyy += dy * dy * w;
    cxy += dx * dy * w;
  }
  cxx /= dart.weightSum;
  cyy /= dart.weightSum;
  cxy /= dart.weightSum;
  const trace = cxx + cyy;
  const det = Math.max(0, (cxx - cyy) * (cxx - cyy) * 0.25 + cxy * cxy);
  const l1 = trace * 0.5 + Math.sqrt(det);
  const l2 = Math.max(0.5, trace * 0.5 - Math.sqrt(det));
  const clusterElongation = Math.sqrt(l1 / l2);

  let axisAngle = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  // If the dart is viewed nearly head-on (low elongation < 1.65), wide flight wings can be wider
  // than the foreshortened barrel length and hijack PCA by 90°. Fall back to the exact 3D camera parallax axis!
  if (clusterElongation < 1.65 && options.parallaxDir) {
    axisAngle = Math.atan2(options.parallaxDir.y, options.parallaxDir.x);
  }
  let ux = Math.cos(axisAngle);
  let uy = Math.sin(axisAngle);
  let vx = -uy;
  let vy = ux;

  // Project pixels onto (t, w_perp) coordinates along the principal axis
  const n = dart.pixels.length;
  const ts = new Float32Array(n);
  const ws = new Float32Array(n);
  let tMin = Infinity;
  let tMax = -Infinity;

  for (let i = 0; i < n; i++) {
    const idx = dart.pixels[i];
    const dx = (idx % W) - dart.meanX;
    const dy = ((idx / W) | 0) - dart.meanY;
    const t = dx * ux + dy * uy;
    const wPerp = dx * vx + dy * vy;
    ts[i] = t;
    ws[i] = wPerp;
    if (t < tMin) tMin = t;
    if (t > tMax) tMax = t;
  }

  const totalLen = tMax - tMin;
  // Guard B: Physical dart projected length MUST be within [11 mm, 174 mm]!
  // Kills giant 350-400mm surround logo / vibration artifacts immediately.
  if (totalLen < 11 || totalLen > 174) return null;

  // 2. Build 1D cross-sectional width profile along [tMin, tMax] in 16 slices
  const numSlices = 16;
  const sliceMinW = new Float32Array(numSlices).fill(Infinity);
  const sliceMaxW = new Float32Array(numSlices).fill(-Infinity);
  const sliceCount = new Int32Array(numSlices);
  const sliceMeanW = new Float32Array(numSlices);

  for (let i = 0; i < n; i++) {
    const frac = (ts[i] - tMin) / (totalLen + 1e-6);
    const s = Math.min(numSlices - 1, Math.max(0, Math.floor(frac * numSlices)));
    const wp = ws[i];
    if (wp < sliceMinW[s]) sliceMinW[s] = wp;
    if (wp > sliceMaxW[s]) sliceMaxW[s] = wp;
    sliceMeanW[s] += wp;
    sliceCount[s]++;
  }

  // Guard C: Longitudinal Continuity check — a real dart is a continuous physical rod+flight.
  // Two disconnected vibration blobs far apart leave huge empty gaps along the axis!
  let occupiedSlices = 0;
  const sliceWidths = new Float32Array(numSlices);
  for (let s = 0; s < numSlices; s++) {
    if (sliceCount[s] > 0) {
      occupiedSlices++;
      sliceWidths[s] = sliceMaxW[s] - sliceMinW[s] + 1;
      sliceMeanW[s] /= sliceCount[s];
    }
  }
  if (occupiedSlices < 8) return null;

  // Compare cross-sectional width of the two ends:
  // End A = slices 0..5 (near tMin), End B = slices 10..15 (near tMax)
  const avgWidth = (start: number, end: number) => {
    let sum = 0;
    let cnt = 0;
    let peak = 0;
    for (let s = start; s <= end; s++) {
      if (sliceCount[s] > 0) {
        sum += sliceWidths[s];
        if (sliceWidths[s] > peak) peak = sliceWidths[s];
        cnt++;
      }
    }
    return { mean: cnt > 0 ? sum / cnt : 0, peak };
  };

  const endA = avgWidth(0, 5);
  const endB = avgWidth(10, 15);

  const ptA: Point2D = {
    x: dart.meanX + ux * tMin,
    y: dart.meanY + uy * tMin,
  };
  const ptB: Point2D = {
    x: dart.meanX + ux * tMax,
    y: dart.meanY + uy * tMax,
  };

  // --- MULTI-CUE TIP vs FLIGHT DISAMBIGUATION ---
  // Positive vote => End A (tMin) is the TIP, End B (tMax) is the FLIGHT
  // Negative vote => End B (tMax) is the TIP, End A (tMin) is the FLIGHT
  let voteA = 0;
  let dominantCue: DartDetection['tipDisambiguation'] = 'combined';

  // Cue 1: Cross-sectional width taper (flights are 2-5x wider than steel tips)
  const widthDiff = endB.peak - endA.peak + (endB.mean - endA.mean) * 0.8;
  const widthRatio = (endB.peak + 1) / (endA.peak + 1);
  if (Math.abs(widthDiff) > 2.2) {
    const taperVote = Math.max(-3.0, Math.min(3.0, widthDiff * 0.28));
    voteA += taperVote;
    if (Math.abs(taperVote) >= 1.2) dominantCue = 'taper';
  }

  // Cue 2: Board interior sanity (if one end sticks outside scoring area >174mm, it's the flight!)
  const distA = Math.hypot(ptA.x - WARP_CENTER, ptA.y - WARP_CENTER);
  const distB = Math.hypot(ptB.x - WARP_CENTER, ptB.y - WARP_CENTER);
  if (distB > BOARD_MM.DOUBLE_OUTER_R + 4 && distA <= BOARD_MM.DOUBLE_OUTER_R + 2) {
    voteA += 3.4;
    if (dominantCue === 'combined') dominantCue = 'boundary';
  } else if (distA > BOARD_MM.DOUBLE_OUTER_R + 4 && distB <= BOARD_MM.DOUBLE_OUTER_R + 2) {
    voteA -= 3.4;
    if (dominantCue === 'combined') dominantCue = 'boundary';
  }

  // Cue 3: 3D Side-Tripod Camera Parallax Prior (+grad(w) points from tip toward flight!)
  if (options.parallaxDir) {
    const dotAB = (ptB.x - ptA.x) * options.parallaxDir.x + (ptB.y - ptA.y) * options.parallaxDir.y;
    const parallaxNorm = dotAB / (totalLen + 1e-6);
    const skew = options.perspectiveSkew ?? 0.08;
    const parallaxWeight = 1.8 + Math.min(3.6, skew * 26);
    voteA += parallaxNorm * parallaxWeight;
    if (Math.abs(parallaxNorm) > 0.45 && (skew > 0.06 || Math.abs(widthDiff) <= 2.4)) {
      dominantCue = 'parallax';
    }
  }

  // Cue 4: Mass density prior (flight half holds more pixels than needle half)
  let massA = 0;
  let massB = 0;
  for (let s = 0; s < 6; s++) massA += sliceCount[s];
  for (let s = 10; s < 16; s++) massB += sliceCount[s];
  if (massA + massB > 20) {
    const massBias = (massB - massA) / (massA + massB);
    voteA += massBias * 1.15;
  }

  // Orient axis u so that u points FROM FLIGHT -> TOWARD TIP!
  const tipIsEndA = voteA >= 0;
  if (tipIsEndA) {
    ux = -ux;
    uy = -uy;
    vx = -vx;
    vy = -vy;
    for (let i = 0; i < n; i++) {
      ts[i] = -ts[i];
      ws[i] = -ws[i];
    }
    const oldMin = tMin;
    tMin = -tMax;
    tMax = -oldMin;
  }

  // 3. Refine the barrel/point line using ONLY the front (tip) 55% of the dart!
  const barrelCutT = tMin + totalLen * 0.45;
  let bWSum = 0,
    bSx = 0,
    bSy = 0;
  for (let i = 0; i < n; i++) {
    if (ts[i] < barrelCutT) continue;
    const idx = dart.pixels[i];
    const w = Math.max(0.2, confidence[idx]) / (1 + Math.abs(ws[i]) * 0.15);
    bWSum += w;
    bSx += (idx % W) * w;
    bSy += ((idx / W) | 0) * w;
  }

  let refMeanX = dart.meanX;
  let refMeanY = dart.meanY;
  let refUx = ux;
  let refUy = uy;

  if (bWSum > 4) {
    refMeanX = bSx / bWSum;
    refMeanY = bSy / bWSum;
    let bcxx = 0,
      bcyy = 0,
      bcxy = 0;
    for (let i = 0; i < n; i++) {
      if (ts[i] < barrelCutT) continue;
      const idx = dart.pixels[i];
      const dx = (idx % W) - refMeanX;
      const dy = ((idx / W) | 0) - refMeanY;
      const w = Math.max(0.2, confidence[idx]) / (1 + Math.abs(ws[i]) * 0.15);
      bcxx += dx * dx * w;
      bcyy += dy * dy * w;
      bcxy += dx * dy * w;
    }
    const bAng = 0.5 * Math.atan2(2 * bcxy, bcxx - bcyy);
    let candUx = Math.cos(bAng);
    let candUy = Math.sin(bAng);
    if (candUx * ux + candUy * uy < 0) {
      candUx = -candUx;
      candUy = -candUy;
    }
    if (candUx * ux + candUy * uy > 0.927) {
      refUx = candUx;
      refUy = candUy;
    }
  }

  // 4. SEGMENT-BASED CONTINUITY TIP LOCALIZATION along the refined barrel axis!
  // Allows legitimate matte-black shaft gaps between Flight and Barrel+Tip (substantial forward mass),
  // while rejecting tiny isolated stray wire/vibration specks > 10mm ahead on empty sisal!
  const tipProjections: { t: number; x: number; y: number; w: number; perp: number }[] = [];
  let flightT = Infinity;
  let minProjT = Infinity;
  let maxProjT = -Infinity;

  for (let i = 0; i < n; i++) {
    const idx = dart.pixels[i];
    const px = idx % W;
    const py = (idx / W) | 0;
    const dx = px - refMeanX;
    const dy = py - refMeanY;
    const t = dx * refUx + dy * refUy;
    const perpSigned = -dx * refUy + dy * refUx;
    const perp = Math.abs(perpSigned);

    if (t < flightT) flightT = t;

    if (perp <= 5.5) {
      tipProjections.push({ t, x: px, y: py, w: confidence[idx], perp: perpSigned });
      if (t < minProjT) minProjT = t;
      if (t > maxProjT) maxProjT = t;
    }
  }

  if (tipProjections.length < 4) return null;

  // Group centerline pixels into 2mm longitudinal bins and find contiguous runs (bridging <= 8mm gaps)
  const binSize = 2.0;
  const numBins = Math.max(1, Math.min(120, Math.ceil((maxProjT - minProjT) / binSize) + 1));
  const binWeights = new Float32Array(numBins);
  for (let i = 0; i < tipProjections.length; i++) {
    const b = Math.min(numBins - 1, Math.max(0, Math.floor((tipProjections[i].t - minProjT) / binSize)));
    binWeights[b] += tipProjections[i].w;
  }

  interface BinRun {
    startBin: number;
    endBin: number;
    weight: number;
  }
  const runs: BinRun[] = [];
  let curStart = -1;
  let curEnd = -1;
  let curW = 0;
  let emptyGap = 0;

  for (let b = 0; b < numBins; b++) {
    if (binWeights[b] >= 0.25) {
      if (curStart === -1) {
        curStart = b;
        curEnd = b;
        curW = binWeights[b];
      } else {
        curEnd = b;
        curW += binWeights[b];
      }
      emptyGap = 0;
    } else if (curStart !== -1) {
      emptyGap++;
      if (emptyGap > 4) {
        runs.push({ startBin: curStart, endBin: curEnd, weight: curW });
        curStart = -1;
        curEnd = -1;
        curW = 0;
        emptyGap = 0;
      }
    }
  }
  if (curStart !== -1) {
    runs.push({ startBin: curStart, endBin: curEnd, weight: curW });
  }

  // Discard trailing tiny stray specks separated by > 12mm from the real dart body,
  // while preserving genuine collinear Barrel+Tip runs (weight >= 4.5) across matte-black shafts!
  let tipRunIdx = runs.length - 1;
  while (tipRunIdx > 0) {
    const tail = runs[tipRunIdx];
    const prev = runs[tipRunIdx - 1];
    const gapMm = (tail.startBin - prev.endBin) * binSize;
    if (gapMm > 12 && tail.weight < 4.5) {
      tipRunIdx--;
    } else {
      break;
    }
  }
  const contigMaxT =
    runs.length > 0 ? minProjT + (runs[tipRunIdx].endBin + 1) * binSize + 0.5 : maxProjT + 0.5;

  const validTips = tipProjections
    .filter((p) => p.t <= contigMaxT)
    .sort((a, b) => b.t - a.t);

  if (validTips.length < 3) return null;

  // Narrow centerline corridor (|perp| <= 3.0 px, fallback to <= 5.5 px if empty) so side cast
  // shadows along the barrel flank never bias the ray-tracer starting point!
  const tightTips = validTips.filter((p) => Math.abs(p.perp) <= 3.0);
  const centerTips = tightTips.length >= 3 ? tightTips : validTips;

  const topK = Math.min(3, centerTips.length);
  let tipT = 0;
  let tipW = 0;
  let tipPerp = 0;
  for (let i = 0; i < topK; i++) {
    const item = centerTips[i];
    const w = Math.max(0.2, item.w);
    tipT += item.t * w;
    tipPerp += item.perp * w;
    tipW += w;
  }
  tipT /= tipW;
  tipPerp /= tipW;

  // Conservative 1-2 mm needle extension ONLY along exact non-shadow high-confidence centerline
  let tipX = refMeanX + refUx * tipT - refUy * tipPerp;
  let tipY = refMeanY + refUy * tipT + refUx * tipPerp;

  for (let step = 1; step <= 2; step++) {
    const cx = Math.round(tipX + refUx);
    const cy = Math.round(tipY + refUy);
    if (cx < 2 || cx >= W - 2 || cy < 2 || cy >= W - 2) break;
    const idx = cy * W + cx;
    if (confidence[idx] >= threshold * 0.72 && analysis.shadowMask[idx] === 0) {
      tipX += refUx;
      tipY += refUy;
    } else {
      break;
    }
  }

  const flightX = refMeanX + refUx * flightT;
  const flightY = refMeanY + refUy * flightT;
  const preTraceLen = Math.hypot(tipX - flightX, tipY - flightY);

  // 5. BLACK POINTS (CZARNE GROTY) SPECIALIZED 1D RAY-TRACER
  // Solves two physical challenges unique to matte-black steel points:
  //  (a) Over Cream/Red/Green sisal: thin 2px black points blur into alpha ~0.28..0.55 and can be clipped
  //      by shadow suppression. Probing strictly along the known 1D barrel axis (refUx, refUy) and comparing
  //      the centerline against flanking sisal at ±5px recovers the exact dark trough while rejecting broad shadows!
  //  (b) Over Matte-Black sisal (Single 20, 18, 13, 10, 2, 3, 7, 8, 14, 12): a black point has ~0 contrast
  //      against black sisal, leaving a blunt barrel nose (>= 4.0px wide). We project at most 18mm blind
  //      along the exact centerline, stopping before any bright segment/wire unless a dark trough confirms it!
  if (options.blackPointsMode !== false && preTraceLen >= 14) {
    const { refLuma, lumaDiff, alphaMap, meanLuma } = analysis;
    const lumaScale = Math.max(0.45, Math.min(1.15, meanLuma / 105));
    const perpX = -refUy;
    const perpY = refUx;

    const sampleIdx = (x: number, y: number): number => {
      const ix = Math.round(x);
      const iy = Math.round(y);
      if (ix < 2 || ix >= W - 2 || iy < 2 || iy >= W - 2) return -1;
      return iy * W + ix;
    };

    // Check whether the detected front end is already a bright/silver steel point!
    // Silver/chrome points are genuinely bright (curL > 62*lumaScale AND brighter than sisal),
    // whereas a dark tungsten barrel over matte-black sisal is still dark (curL ~25..40) despite +12 dL!
    let frontDL = 0;
    let frontCurL = 0;
    let frontSamples = 0;
    for (let s = 0; s <= 4; s++) {
      const k = sampleIdx(tipX - refUx * s, tipY - refUy * s);
      if (k >= 0) {
        frontDL += lumaDiff[k];
        frontCurL += refLuma[k] + lumaDiff[k];
        frontSamples++;
      }
    }
    const frontMeanDL = frontSamples > 0 ? frontDL / frontSamples : 0;
    const frontMeanCurL = frontSamples > 0 ? frontCurL / frontSamples : 0;
    const frontIsBrightSilver =
      frontSamples > 0 && frontMeanDL > 10 * lumaScale && frontMeanCurL > 62 * lumaScale;

    const probeDarkTrough = (px: number, py: number): { isBlackPoint: boolean; refL: number } => {
      const cIdx = sampleIdx(px, py);
      if (cIdx < 0) return { isBlackPoint: false, refL: 128 };
      const refL = refLuma[cIdx];

      // Minimum luma drop & alpha across tight 3px centerline (-1, 0, +1 px perpendicular)
      let centerDL = lumaDiff[cIdx];
      let centerAlpha = alphaMap[cIdx];
      let centerNcc = analysis.nccDissimilarity[cIdx];
      for (const off of [-1, 1]) {
        const k = sampleIdx(px + perpX * off, py + perpY * off);
        if (k >= 0) {
          if (lumaDiff[k] < centerDL) centerDL = lumaDiff[k];
          if (alphaMap[k] < centerAlpha) centerAlpha = alphaMap[k];
          if (analysis.nccDissimilarity[k] > centerNcc) centerNcc = analysis.nccDissimilarity[k];
        }
      }

      // Flanking sisal ±5px left and right of the needle (immune to broad lamp shadows!)
      const lIdx = sampleIdx(px + perpX * -5, py + perpY * -5);
      const rIdx = sampleIdx(px + perpX * 5, py + perpY * 5);
      if (lIdx < 0 || rIdx < 0) return { isBlackPoint: false, refL };
      const flankL = lumaDiff[lIdx];
      const flankR = lumaDiff[rIdx];
      const avgFlank = 0.5 * (flankL + flankR);
      const troughDepth = avgFlank - centerDL;

      const bothFlanksBrighter = centerDL < flankL - 6.0 && centerDL < flankR - 6.0;

      // Strict matte-black opacity gate: a real matte-black coated steel point over cream/red/green sisal
      // drops alpha < 0.41 with deep localized trough, whereas broad side-lamp cast shadows fail troughDepth!
      const isBlackPoint =
        refL > 28 * lumaScale &&
        centerDL < -12 * lumaScale &&
        centerAlpha < 0.41 &&
        troughDepth > 10.5 * lumaScale &&
        (bothFlanksBrighter || centerNcc > 0.32 || centerAlpha < 0.26);

      return { isBlackPoint, refL };
    };

    // Measure actual front-end cross-sectional width (blunt barrel nose vs tapered steel needle)
    let noseMinP = Infinity;
    let noseMaxP = -Infinity;
    let noseCount = 0;
    let tipEndMinP = Infinity;
    let tipEndMaxP = -Infinity;
    let tipEndCount = 0;
    for (let i = 0; i < validTips.length; i++) {
      const vt = validTips[i];
      if (vt.t >= tipT - 8) {
        if (vt.perp < noseMinP) noseMinP = vt.perp;
        if (vt.perp > noseMaxP) noseMaxP = vt.perp;
        noseCount++;
      }
      if (vt.t >= tipT - 3) {
        if (vt.perp < tipEndMinP) tipEndMinP = vt.perp;
        if (vt.perp > tipEndMaxP) tipEndMaxP = vt.perp;
        tipEndCount++;
      }
    }
    const frontNoseWidth = noseCount >= 3 ? noseMaxP - noseMinP + 1 : 0;
    const tipEndWidth = tipEndCount >= 2 ? tipEndMaxP - tipEndMinP + 1 : frontNoseWidth;
    const isAlreadyNeedleTip = tipEndCount >= 2 && tipEndWidth < 3.2;

    if (!frontIsBrightSilver) {
      // Stage 5A: Trace visible opaque black point trough over cream/red/green sisal
      const maxTraceMm = Math.min(32, Math.max(10, Math.round(preTraceLen * 0.38)));
      let bestStep = 0;
      let missStreak = 0;
      for (let step = 1; step <= maxTraceMm; step++) {
        const px = tipX + refUx * step;
        const py = tipY + refUy * step;
        const probe = probeDarkTrough(px, py);
        if (probe.isBlackPoint) {
          bestStep = step;
          missStreak = 0;
        } else {
          missStreak++;
          if (missStreak > 2) break;
        }
      }

      if (bestStep > 0) {
        tipX += refUx * bestStep;
        tipY += refUy * bestStep;
      }

      // Stage 5B: Black point embedded in MATTE-BLACK sisal (0 pixel contrast!)
      // Strictly requires a genuine blunt barrel nose (>= 4.0 px) that has NOT already tapered
      // to a thin steel needle (< 3.2 px), and caps blind advance at 18mm to avoid crossing wires!
      const skewPointMm = options.perspectiveSkew ? Math.round(6 + options.perspectiveSkew * 145) : 0;
      const expectedPointMm = Math.min(
        18,
        Math.max(6, Math.round(preTraceLen * 0.22), skewPointMm)
      );
      const remainingPointMm = expectedPointMm - bestStep;
      if (remainingPointMm >= 4 && !isAlreadyNeedleTip && frontNoseWidth >= 4.0) {
        const darkSisalThresh = Math.max(22, meanLuma * 0.46);
        let darkAhead = 0;
        let checkedAhead = 0;
        for (let step = 2; step <= 10; step++) {
          const idx = sampleIdx(tipX + refUx * step, tipY + refUy * step);
          if (idx >= 0) {
            checkedAhead++;
            if (refLuma[idx] < darkSisalThresh) darkAhead++;
          }
        }

        if (checkedAhead >= 5 && darkAhead / checkedAhead >= 0.75) {
          const brightExitThresh = Math.max(28, meanLuma * 0.62);
          let blackAdvance = 0;
          for (let step = 1; step <= remainingPointMm; step++) {
            const px = tipX + refUx * step;
            const py = tipY + refUy * step;
            const probe = probeDarkTrough(px, py);
            if (probe.refL < brightExitThresh) {
              blackAdvance = step;
            } else if (probe.isBlackPoint) {
              blackAdvance = step;
            } else {
              break;
            }
          }
          if (blackAdvance > 0) {
            tipX += refUx * blackAdvance;
            tipY += refUy * blackAdvance;
          }
        }
      }
    }
  }

  const dartLengthMm = Math.hypot(tipX - flightX, tipY - flightY);

  // Final physical length check after contiguous truncation & black-point trace
  if (dartLengthMm < 10 || dartLengthMm > 176) return null;

  const score = scoreFromCanonicalPoint(tipX, tipY, ringScale);

  // Overall detection confidence based on mean core confidence + taper clarity
  const meanCoreConf = Math.min(1, dart.weightSum / Math.max(1, dart.pixels.length));
  const taperBoost = Math.abs(Math.log(Math.max(0.25, Math.min(4, widthRatio)))) * 0.14;
  const overallConfidence = Math.max(0.35, Math.min(0.99, meanCoreConf * 0.85 + taperBoost + 0.1));

  // Guard D: Reject weak diffuse artifacts (e.g. 49% confidence noise) and surround-only logo triggers!
  if (overallConfidence < 0.52) return null;
  if (score.ring === 'MISS') {
    const tipR = Math.hypot(tipX - WARP_CENTER, tipY - WARP_CENTER);
    if (tipR > 192 && scoringZonePx < 25) return null;
    if (overallConfidence < 0.64 || dart.pixels.length < 85 || strongCorePx < 45) return null;
  }

  const prox = computeWireProximity(tipX, tipY, ringScale);

  return {
    tip: { x: tipX, y: tipY },
    flight: { x: flightX, y: flightY },
    axisAngleRad: Math.atan2(refUy, refUx),
    dartLengthMm,
    confidence: overallConfidence,
    areaPx: dart.pixels.length,
    shadowPixelsRejected,
    score,
    tipDisambiguation: dominantCue,
    wireDistanceMm: prox.wireDistanceMm,
    neighborCandidates: prox.neighborCandidates,
    backend: 'heuristic',
  };
}

/**
 * Detect 1 to `maxDarts` distinct darts that landed in the same settled frame!
 * Enables fast/rapid-fire throwing tempos without ever forcing the player to wait
 * between throws or fusing two nearby darts into one bogus diagonal blob.
 */
export function locateDartsInFrame(
  analysis: ForegroundAnalysis,
  options: TipLocateOptions = {},
  maxDarts = 3
): DartDetection[] {
  const { confidence, gradInnovation } = analysis;
  const threshold = options.confidenceThreshold ?? 0.34;
  const limit = Math.max(1, Math.min(3, maxDarts));
  const lumaScale = Math.max(0.45, Math.min(1.15, analysis.meanLuma / 105));

  const binary = buildCleanBinaryMask(confidence, gradInnovation, threshold, lumaScale);

  // Guard 1: Board-wide lighting/camera-bump guard!
  // Up to 3 darts simultaneously change at most ~16% of the board (~28,000 px); 1 dart ~12,500 px.
  let totalBinaryPx = 0;
  for (let i = 0; i < binary.length; i++) totalBinaryPx += binary[i];
  const maxAllowedPx = limit === 1 ? 19500 : 28500;
  if (totalBinaryPx < 48 || totalBinaryPx > maxAllowedPx) return [];

  const components = extractComponents(binary, confidence);
  const clusters = clusterDartComponents(components, options.parallaxDir, limit);
  if (clusters.length === 0) return [];

  // Guard 2: Spatial concentration guard across accepted clusters!
  // Real dart(s) concentrate foreground pixels into compact dart clusters; diffuse AWB/flicker
  // scatters specks across the whole board (< 44% captured by top clusters) -> REJECT!
  let clusteredPx = 0;
  for (let i = 0; i < clusters.length; i++) clusteredPx += clusters[i].pixels.length;
  const concentration = clusteredPx / Math.max(1, totalBinaryPx);
  if (concentration < 0.44) return [];

  const detections: DartDetection[] = [];
  for (let i = 0; i < clusters.length; i++) {
    const det = analyzeSingleDartCluster(clusters[i], analysis, threshold, options);
    if (!det) continue;

    // Deduplicate overlapping detections (two fragments of the same tip within 7 mm)
    const isDup = detections.some(
      (prev) => Math.hypot(prev.tip.x - det.tip.x, prev.tip.y - det.tip.y) < 7
    );
    if (!isDup) {
      detections.push(det);
    }
  }

  return detections;
}

/**
 * Pinpoint the single strongest dart tip (backward-compatible API for tests & single-throw eval).
 */
export function locateDartTip(
  analysis: ForegroundAnalysis,
  options: TipLocateOptions = {}
): DartDetection | null {
  const results = locateDartsInFrame(analysis, options, 1);
  return results.length > 0 ? results[0] : null;
}
