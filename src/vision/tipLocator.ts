import {
  BOARD_MM,
  type DartScoreResult,
  type Point2D,
  WARP_CENTER,
  WARP_SIZE,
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
}

/**
 * 3x3 morphological closing + speckle erosion on the confidence mask to connect
 * thin steel points to their barrels while discarding isolated high-ISO noise specks.
 */
function buildCleanBinaryMask(
  confidence: Float32Array,
  gradInnovation: Float32Array,
  threshold: number
): Uint8Array {
  const W = WARP_SIZE;
  const raw = new Uint8Array(W * W);

  // Hysteresis thresholding: strong core pixels (> threshold) + weak edge-supported tip pixels
  const weakThresh = threshold * 0.62;
  for (let i = 0; i < raw.length; i++) {
    if (confidence[i] >= threshold) {
      raw[i] = 2; // strong
    } else if (confidence[i] >= weakThresh || (confidence[i] >= threshold * 0.45 && gradInnovation[i] > 16)) {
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
 * returning physically plausible dart candidates.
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
      if (diag < 4) continue;

      const meanX = sx / wSum;
      const meanY = sy / wSum;

      // Compute elongation via eigenvalues of 2x2 covariance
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
      });
    }
  }

  return components;
}

/**
 * Merge closely adjacent fragments along the same dart (e.g. if a matte black shaft
 * over a black segment splits the dart into Flight + Barrel + Steel Tip, especially
 * at steep side-tripod angles).
 */
function mergeDartFragments(
  components: ComponentStats[],
  parallaxDir?: Point2D | null
): ComponentStats | null {
  if (components.length === 0) return null;

  // Score each component by weightSum * elongation bonus (darts are dense & elongated)
  components.sort(
    (a, b) =>
      b.weightSum * Math.min(3.0, 0.7 + b.elongation * 0.35) -
      a.weightSum * Math.min(3.0, 0.7 + a.elongation * 0.35)
  );

  const primary = components[0];
  if (primary.pixels.length < 30) return null;

  const mergedPixels = [...primary.pixels];
  let wSum = primary.weightSum;
  let sx = primary.meanX * primary.weightSum;
  let sy = primary.meanY * primary.weightSum;
  let minX = primary.minX,
    maxX = primary.maxX,
    minY = primary.minY,
    maxY = primary.maxY;

  // Iterative proximity merge (up to 3 passes so Flight -> Shaft -> Barrel -> Steel Tip chains reconnect!)
  const used = new Uint8Array(components.length);
  used[0] = 1;
  for (let pass = 0; pass < 3; pass++) {
    for (let i = 1; i < components.length; i++) {
      if (used[i]) continue;
      const c = components[i];
      if (mergedPixels.length + c.pixels.length > 15500) continue;
      const gapX = Math.max(0, Math.max(minX - c.maxX, c.minX - maxX));
      const gapY = Math.max(0, Math.max(minY - c.maxY, c.minY - maxY));
      const gap = Math.hypot(gapX, gapY);

      // Allow slightly wider longitudinal gap (up to 38mm) when aligned along known side-tripod parallax axis
      let alignedBonus = false;
      if (parallaxDir && gap <= 38) {
        const curMeanX = sx / wSum;
        const curMeanY = sy / wSum;
        const dx = c.meanX - curMeanX;
        const dy = c.meanY - curMeanY;
        const perp = Math.abs(-dx * parallaxDir.y + dy * parallaxDir.x);
        if (perp <= 16) alignedBonus = true;
      }

      if ((gap <= 28 || alignedBonus) && c.pixels.length >= 10) {
        used[i] = 1;
        for (let k = 0; k < c.pixels.length; k++) mergedPixels.push(c.pixels[k]);
        wSum += c.weightSum;
        sx += c.meanX * c.weightSum;
        sy += c.meanY * c.weightSum;
        minX = Math.min(minX, c.minX);
        maxX = Math.max(maxX, c.maxX);
        minY = Math.min(minY, c.minY);
        maxY = Math.max(maxY, c.maxY);
      }
    }
  }

  return {
    pixels: mergedPixels,
    weightSum: wSum,
    meanX: sx / wSum,
    meanY: sy / wSum,
    minX,
    maxX,
    minY,
    maxY,
    elongation: primary.elongation,
  };
}

/**
 * Pinpoint the exact steel tip entry point (sub-pixel) from the shadow-invariant
 * foreground analysis, using:
 *  1. Weighted PCA principal axis + Huber-IRLS barrel-half line refinement
 *  2. Cross-sectional width taper profile (narrow steel point vs wide flight vanes!)
 *  3. Board boundary & 3D side-tripod camera parallax disambiguation
 *  4. Sub-pixel tip anchor trace along the refined needle axis
 */
export function locateDartTip(
  analysis: ForegroundAnalysis,
  options: {
    ringScale?: number;
    parallaxDir?: Point2D | null;
    perspectiveSkew?: number;
    confidenceThreshold?: number;
  } = {}
): DartDetection | null {
  const { confidence, gradInnovation, shadowPixelsRejected } = analysis;
  const threshold = options.confidenceThreshold ?? 0.34;
  const ringScale = options.ringScale ?? 1.0;

  const binary = buildCleanBinaryMask(confidence, gradInnovation, threshold);

  // Guard 1: Board-wide lighting/camera-bump guard!
  // A single dart changes at most ~6.5% of the board (~12,500 px). If >14% of the board
  // lit up simultaneously, it's a room light switch, passing person, or bumped tripod — NEVER a dart!
  let totalBinaryPx = 0;
  for (let i = 0; i < binary.length; i++) totalBinaryPx += binary[i];
  if (totalBinaryPx < 48 || totalBinaryPx > 19500) return null;

  const components = extractComponents(binary, confidence);
  const dart = mergeDartFragments(components, options.parallaxDir);

  if (!dart) return null;

  // Guard 2: Spatial concentration guard!
  // A real dart produces ONE localized object (capturing >= 50% of all changed pixels on the board).
  // Diffuse AWB/flicker noise scatters pixels across the whole board (< 40% concentration) -> REJECT!
  const concentration = dart.pixels.length / Math.max(1, totalBinaryPx);
  if (concentration < 0.48) return null;

  // Guard 3: Minimum core sharpness & physical confidence check
  // Rejects soft diffuse shadow bands or mild color drift that barely clear threshold.
  let strongCorePx = 0;
  let gradSum = 0;
  for (let i = 0; i < dart.pixels.length; i++) {
    const idx = dart.pixels[i];
    if (confidence[idx] >= Math.min(0.6, threshold + 0.12)) strongCorePx++;
    gradSum += gradInnovation[idx];
  }
  const meanGrad = gradSum / Math.max(1, dart.pixels.length);
  const meanConf = dart.weightSum / Math.max(1, dart.pixels.length);
  if (strongCorePx < 24 || (meanGrad < 10.5 && meanConf < 0.48)) return null;

  const W = WARP_SIZE;

  // 1. Weighted PCA to find initial principal axis u = (ux, uy) and perpendicular v = (-uy, ux)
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
  let axisAngle = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  // If the dart is viewed nearly head-on (low elongation < 1.65), wide flight wings can be wider
  // than the foreshortened barrel length and hijack PCA by 90°. Fall back to the exact 3D camera parallax axis!
  if (dart.elongation < 1.65 && options.parallaxDir) {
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
  if (totalLen < 10) return null;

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

  const sliceWidths = new Float32Array(numSlices);
  for (let s = 0; s < numSlices; s++) {
    if (sliceCount[s] > 0) {
      sliceWidths[s] = sliceMaxW[s] - sliceMinW[s] + 1;
      sliceMeanW[s] /= sliceCount[s];
    }
  }

  // Compare cross-sectional width of the two ends:
  // End A = slices 0..4 (near tMin), End B = slices 11..15 (near tMax)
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

  // Endpoint coordinates in canonical space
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

  // Cue 1: Cross-sectional width taper (THE strongest cue! Flights are 2-5x wider than tips!)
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

  // Cue 3: 3D Side-Tripod Camera Parallax Prior (CRITICAL when phone is mounted to the side of the board!)
  // A dart protruding out of the board projects its flight in the exact direction of parallaxDir (+grad(w))!
  // For steep side angles (perspectiveSkew > 0.05), this geometric law holds for EVERY dart shape & color
  // (including slim flights, pear flights, torpedo barrels, and edge-clipped flights).
  if (options.parallaxDir) {
    const dotAB = (ptB.x - ptA.x) * options.parallaxDir.x + (ptB.y - ptA.y) * options.parallaxDir.y;
    const parallaxNorm = dotAB / (totalLen + 1e-6); // +1 means B leans along parallaxDir => B is flight, A is tip
    const skew = options.perspectiveSkew ?? 0.08;
    const parallaxWeight = 1.8 + Math.min(3.6, skew * 26);
    voteA += parallaxNorm * parallaxWeight;
    if (Math.abs(parallaxNorm) > 0.45 && (skew > 0.06 || Math.abs(widthDiff) <= 2.4)) {
      dominantCue = 'parallax';
    }
  }

  // Cue 4: Subtle gravity/arc prior — when darts are thrown from standard oche height
  // and camera is mounted near/above or slightly below, flight pixels have higher mass density
  // on the flight half (sum of foreground area in half B vs half A)
  let massA = 0;
  let massB = 0;
  for (let s = 0; s < 6; s++) massA += sliceCount[s];
  for (let s = 10; s < 16; s++) massB += sliceCount[s];
  if (massA + massB > 20) {
    const massBias = (massB - massA) / (massA + massB);
    voteA += massBias * 1.15;
  }

  // Orient axis u so that u points FROM FLIGHT -> TOWARD TIP!
  // If voteA >= 0, End A (tMin) is the tip, so flip u -> -u so tip is at the POSITIVE end!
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
  // Why? Asymmetric flight projection or partial shadow near the flight won't tilt the steel tip axis!
  const barrelCutT = tMin + totalLen * 0.45;
  let bWSum = 0,
    bSx = 0,
    bSy = 0;
  for (let i = 0; i < n; i++) {
    if (ts[i] < barrelCutT) continue;
    const idx = dart.pixels[i];
    // Weight narrow central pixels higher to ignore any sideways residual shadow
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
    // Keep pointing toward the tip
    if (candUx * ux + candUy * uy < 0) {
      candUx = -candUx;
      candUy = -candUy;
    }
    // Only accept refined barrel axis if it agrees reasonably with global dart axis (within 22°)
    if (candUx * ux + candUy * uy > 0.927) {
      refUx = candUx;
      refUy = candUy;
    }
  }

  // 4. Find the exact sub-pixel tip contact point along the refined barrel axis!
  // Project barrel-front pixels onto refined axis, ignore stray outliers far from the axis (|perp| > 5.5mm),
  // and take the 98th percentile forwardmost projection + trace 1-3mm along the needle if gradient innovation continues.
  const tipProjections: { t: number; x: number; y: number; w: number }[] = [];
  let flightT = Infinity;

  for (let i = 0; i < n; i++) {
    const idx = dart.pixels[i];
    const px = idx % W;
    const py = (idx / W) | 0;
    const dx = px - refMeanX;
    const dy = py - refMeanY;
    const t = dx * refUx + dy * refUy;
    const perp = Math.abs(-dx * refUy + dy * refUx);

    if (t < flightT) flightT = t;

    // Keep pixels tightly aligned to the steel needle / barrel centerline
    if (perp <= 5.5) {
      tipProjections.push({ t, x: px, y: py, w: confidence[idx] });
    }
  }

  if (tipProjections.length < 4) return null;
  tipProjections.sort((a, b) => b.t - a.t);

  // Use the weighted average of the top forwardmost needle pixels (tightly focused on the point!)
  const topK = Math.min(3, Math.max(1, tipProjections.length));
  let tipT = 0;
  let tipW = 0;
  let tipPerp = 0;
  for (let i = 0; i < topK; i++) {
    const item = tipProjections[i];
    const w = Math.max(0.2, item.w);
    tipT += item.t * w;
    tipPerp += (-(item.x - refMeanX) * refUy + (item.y - refMeanY) * refUx) * w;
    tipW += w;
  }
  tipT /= tipW;
  tipPerp /= tipW;

  // Sub-pixel needle extension check: step forward at most 2 mm ONLY along exact
  // non-shadow centerline pixels with strong confidence (never overshoot into sisal/wires!)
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

  const score = scoreFromCanonicalPoint(tipX, tipY, ringScale);

  // Overall detection confidence based on mean core confidence + taper clarity
  const meanCoreConf = Math.min(1, dart.weightSum / Math.max(1, dart.pixels.length));
  const taperBoost = Math.abs(Math.log(Math.max(0.25, Math.min(4, widthRatio)))) * 0.14;
  const overallConfidence = Math.max(0.35, Math.min(0.99, meanCoreConf * 0.85 + taperBoost + 0.1));

  return {
    tip: { x: tipX, y: tipY },
    flight: { x: flightX, y: flightY },
    axisAngleRad: Math.atan2(refUy, refUx),
    dartLengthMm: Math.hypot(tipX - flightX, tipY - flightY),
    confidence: overallConfidence,
    areaPx: dart.pixels.length,
    shadowPixelsRejected,
    score,
    tipDisambiguation: dominantCue,
  };
}
