import { BOARD_MM, WARP_CENTER, WARP_SIZE } from './boardGeometry';

const N_PIXELS = WARP_SIZE * WARP_SIZE;

// Precomputed radial masks:
// - BOARD_ROI_MASK: scoring area + margin for protruding flights (r <= 212 mm)
// - SCORING_ROI_MASK: official scoring area + narrow 4mm outer double margin (r <= 174 mm)
const BOARD_ROI_MASK = new Uint8Array(N_PIXELS);
export const SCORING_ROI_MASK = new Uint8Array(N_PIXELS);
// Peripheral ring mask used to estimate tripod stability & global exposure gain
const EXPOSURE_SAMPLE_INDICES: number[] = [];
// Coarse grid inside scoring zone for fast sub-pixel board vibration alignment
const ALIGN_SAMPLE_COORDS: Int16Array = (() => {
  const coords: number[] = [];
  const maxR2 = 166 * 166;
  for (let y = 16; y < WARP_SIZE - 16; y += 8) {
    const dy = y - WARP_CENTER;
    for (let x = 16; x < WARP_SIZE - 16; x += 8) {
      const dx = x - WARP_CENTER;
      if (dx * dx + dy * dy <= maxR2) {
        coords.push(x, y);
      }
    }
  }
  return new Int16Array(coords);
})();

(() => {
  const maxR2 = 216 * 216;
  const scoringR2 = 174 * 174;
  for (let y = 0; y < WARP_SIZE; y++) {
    const dy = y - WARP_CENTER;
    for (let x = 0; x < WARP_SIZE; x++) {
      const dx = x - WARP_CENTER;
      const r2 = dx * dx + dy * dy;
      const idx = y * WARP_SIZE + x;
      if (r2 <= maxR2) {
        BOARD_ROI_MASK[idx] = 1;
        if (r2 <= scoringR2) {
          SCORING_ROI_MASK[idx] = 1;
        }
        // Subsample every 4th pixel inside the board for fast robust exposure statistics
        if ((x & 3) === 0 && (y & 3) === 0 && r2 <= BOARD_MM.DOUBLE_OUTER_R * BOARD_MM.DOUBLE_OUTER_R) {
          EXPOSURE_SAMPLE_INDICES.push(idx);
        }
      }
    }
  }
})();

export interface RoomLightingMetrics {
  meanLuma: number; // 0..255
  noiseSigma: number; // estimated temporal per-channel std dev
  isLowLight: boolean;
  /** Measure of uneven side-lamp brightness ratio across board (1.0 = even, >1.35 = strong side lamp) */
  sideGradientRatio: number;
  qualityScore: number; // 0..100
  statusLabel: 'Doskonałe' | 'Dobre' | 'Słabe światło (tryb nocny)' | 'Bardzo ciemno';
  recommendedProfile: string;
}

export interface DetectionConfig {
  /** Base sensitivity multiplier: 0.7 = conservative, 1.0 = balanced, 1.35 = sensitive */
  sensitivity: number;
  /** Strength of side-lamp shadow suppression: 0.5..1.5 (default 1.0) */
  shadowSuppression: number;
  /** Measured single-frame room temporal noise sigma (auto-calibrated) */
  noiseSigma: number;
  /** Number of frames averaged in the temporal stack (reduces noise by sqrt(N)) */
  stackedFrames?: number;
  /** Low-light boost enabled */
  lowLightMode: boolean;
  /** Enhanced optical & geometric tracing for matte-black coated steel points (czarne groty) */
  blackPointsMode?: boolean;
}

export const DEFAULT_DETECTION_CONFIG: DetectionConfig = {
  sensitivity: 1.0,
  shadowSuppression: 1.0,
  noiseSigma: 3.0,
  stackedFrames: 6,
  lowLightMode: true,
  blackPointsMode: true,
};

/**
 * Automatically derive optimal CV detection parameters for the room's
 * measured lighting, side-lamp brightness gradient, and high-ISO noise floor.
 * Tuned for snappy multi-tempo dart play (~100-200ms settle at 30fps).
 */
export function buildAutoCalibratedConfig(
  metrics: RoomLightingMetrics
): DetectionConfig {
  const veryDark = metrics.meanLuma < 42;
  const lowLight = metrics.isLowLight;
  const strongSideLamp = metrics.sideGradientRatio > 1.28;

  return {
    sensitivity: veryDark ? 1.12 : lowLight ? 1.06 : 1.0,
    shadowSuppression: strongSideLamp ? 1.22 : lowLight ? 1.12 : 1.02,
    noiseSigma: metrics.noiseSigma,
    stackedFrames: veryDark ? 6 : lowLight ? 5 : 3,
    lowLightMode: lowLight || veryDark,
    blackPointsMode: true,
  };
}

export interface ForegroundAnalysis {
  /** Fused shadow-resistant dart foreground confidence per pixel (0..1) */
  confidence: Float32Array;
  /** Pixels explicitly classified as cast shadow (1 = shadow, 0 = not shadow) */
  shadowMask: Uint8Array;
  /** Brightness-normalized gradient innovation magnitude per pixel */
  gradInnovation: Float32Array;
  /** Local 5x5 NCC structural dissimilarity (1 - NCC), 0..1 */
  nccDissimilarity: Float32Array;
  /** Reference luma map (0..255) for black-on-black sisal & dark-trough point tracing */
  refLuma: Float32Array;
  /** Signed luma difference (curL - refL) after alignment & local illumination normalization */
  lumaDiff: Float32Array;
  /** Horprasert brightness ratio alpha (cur / ref) per pixel */
  alphaMap: Float32Array;
  /** Number of pixels rejected specifically as side-lamp cast shadow */
  shadowPixelsRejected: number;
  /** Global exposure gain applied to align current frame with reference */
  exposureGain: [number, number, number];
  /** Mean frame luma (for low-light telemetry) */
  meanLuma: number;
  /** Fraction (0..1) of scoring-zone samples matching refRGB after alignment & local illumination norm */
  boardSimilarity: number;
  /** Sub-pixel board/tripod micro-shift compensated before differencing */
  shiftApplied: { dx: number; dy: number };
}

/**
 * Temporal Frame Stacker — averages N consecutive canonical RGB frames to
 * reduce high-ISO low-light sensor noise by sqrt(N) and measure room noise floor.
 */
export class FrameStacker {
  private sum = new Float32Array(N_PIXELS * 3);
  private sqSum = new Float32Array(N_PIXELS);
  private count = 0;

  reset(): void {
    this.sum.fill(0);
    this.sqSum.fill(0);
    this.count = 0;
  }

  get frameCount(): number {
    return this.count;
  }

  addFrame(rgb: Float32Array): void {
    const len = N_PIXELS * 3;
    for (let i = 0; i < len; i++) {
      this.sum[i] += rgb[i];
    }
    // Track luma squared sum for temporal noise estimation
    for (let p = 0; p < N_PIXELS; p++) {
      const i = p * 3;
      const l = 0.299 * rgb[i] + 0.587 * rgb[i + 1] + 0.114 * rgb[i + 2];
      this.sqSum[p] += l * l;
    }
    this.count++;
  }

  finalize(): { rgb: Float32Array; metrics: RoomLightingMetrics } {
    const n = Math.max(1, this.count);
    const invN = 1 / n;
    const rgb = new Float32Array(N_PIXELS * 3);
    for (let i = 0; i < rgb.length; i++) {
      rgb[i] = this.sum[i] * invN;
    }

    let lumaSum = 0;
    let varSum = 0;
    let samples = 0;
    let leftSum = 0, leftCnt = 0;
    let rightSum = 0, rightCnt = 0;
    let topSum = 0, topCnt = 0;
    let botSum = 0, botCnt = 0;

    for (let s = 0; s < EXPOSURE_SAMPLE_INDICES.length; s++) {
      const p = EXPOSURE_SAMPLE_INDICES[s];
      const x = p % WARP_SIZE;
      const y = (p / WARP_SIZE) | 0;
      const i = p * 3;
      const meanL = 0.299 * rgb[i] + 0.587 * rgb[i + 1] + 0.114 * rgb[i + 2];
      lumaSum += meanL;
      if (x < WARP_CENTER - 20) { leftSum += meanL; leftCnt++; }
      else if (x > WARP_CENTER + 20) { rightSum += meanL; rightCnt++; }
      if (y < WARP_CENTER - 20) { topSum += meanL; topCnt++; }
      else if (y > WARP_CENTER + 20) { botSum += meanL; botCnt++; }

      if (n >= 2) {
        const variance = Math.max(0, this.sqSum[p] * invN - meanL * meanL);
        varSum += variance;
      }
      samples++;
    }

    const meanLuma = samples > 0 ? lumaSum / samples : 100;
    const lMean = leftCnt > 0 ? leftSum / leftCnt : meanLuma;
    const rMean = rightCnt > 0 ? rightSum / rightCnt : meanLuma;
    const tMean = topCnt > 0 ? topSum / topCnt : meanLuma;
    const bMean = botCnt > 0 ? botSum / botCnt : meanLuma;
    const hRatio = Math.max(lMean, rMean) / Math.max(8, Math.min(lMean, rMean));
    const vRatio = Math.max(tMean, bMean) / Math.max(8, Math.min(tMean, bMean));
    const sideGradientRatio = Math.max(hRatio, vRatio);

    const rawSigma = n >= 2 && samples > 0 ? Math.sqrt(varSum / samples) : 3.0;
    const noiseSigma = Math.max(1.2, Math.min(18.0, rawSigma));
    const isLowLight = meanLuma < 72 || noiseSigma > 6.5;

    let statusLabel: RoomLightingMetrics['statusLabel'] = 'Doskonałe';
    let qualityScore = 95;
    if (meanLuma < 36) {
      statusLabel = 'Bardzo ciemno';
      qualityScore = Math.max(28, Math.round(meanLuma * 1.4));
    } else if (isLowLight) {
      statusLabel = 'Słabe światło (tryb nocny)';
      qualityScore = Math.max(48, Math.min(78, Math.round(50 + (meanLuma - 30) * 0.65 - noiseSigma * 1.2)));
    } else if (meanLuma < 105) {
      statusLabel = 'Dobre';
      qualityScore = Math.max(76, Math.min(92, Math.round(88 - noiseSigma * 1.1)));
    } else {
      qualityScore = Math.max(85, Math.min(99, Math.round(98 - noiseSigma)));
    }

    const lampNote = sideGradientRatio > 1.28 ? ' + boczne światło (wzmocniony filtr cienia)' : '';
    const stackNote = meanLuma < 42 ? ' · stacking 6 kl.' : isLowLight ? ' · stacking 5 kl.' : ' · stacking 3 kl.';
    const recommendedProfile = `${statusLabel}${lampNote}${stackNote}`;

    return {
      rgb,
      metrics: {
        meanLuma,
        noiseSigma,
        isLowLight,
        sideGradientRatio,
        qualityScore,
        statusLabel,
        recommendedProfile,
      },
    };
  }
}

/**
 * Exposure-invariant frame-to-frame motion detector.
 * First removes global brightness shift (iPhone AE/AWB breathing!) before measuring
 * localized pixel motion, so camera exposure adjustments NEVER trigger false "Wykryto ruch...".
 */
export function computeMotionEnergy(
  prevRGB: Float32Array,
  currRGB: Float32Array,
  noiseSigma = 3.0
): {
  meanAbsDiff: number;
  changedFraction: number;
} {
  const count = EXPOSURE_SAMPLE_INDICES.length;
  let sumPrev = 0;
  let sumCurr = 0;
  for (let s = 0; s < count; s++) {
    const i = EXPOSURE_SAMPLE_INDICES[s] * 3;
    sumPrev += prevRGB[i] + prevRGB[i + 1] + prevRGB[i + 2];
    sumCurr += currRGB[i] + currRGB[i + 1] + currRGB[i + 2];
  }
  const gain = sumCurr > 100 ? Math.max(0.65, Math.min(1.55, sumPrev / sumCurr)) : 1.0;
  const changeThresh = Math.max(10, noiseSigma * 3.8);

  let diffSum = 0;
  let changed = 0;
  for (let s = 0; s < count; s++) {
    const i = EXPOSURE_SAMPLE_INDICES[s] * 3;
    const d =
      (Math.abs(currRGB[i] * gain - prevRGB[i]) +
        Math.abs(currRGB[i + 1] * gain - prevRGB[i + 1]) +
        Math.abs(currRGB[i + 2] * gain - prevRGB[i + 2])) *
      0.3333;
    diffSum += d;
    if (d > changeThresh) changed++;
  }
  return {
    meanAbsDiff: count > 0 ? diffSum / count : 0,
    changedFraction: count > 0 ? changed / count : 0,
  };
}

const GRID_N = 4;
const TILE_SIZE = WARP_SIZE / GRID_N; // 110 mm per tile (resilient to 2-3 dart clusters + shadows)

/**
 * Robust 4x4 Block-Wise Illumination, White-Balance & Black-Level Normalization:
 *  1. Computes global median R/G/B gain across the board.
 *  2. Computes per-tile (110x110 mm) inlier-only median R/G/B gains across a 4x4 grid,
 *     discarding pixels that deviate > ±32% from the global gain (darts & deep cast shadows).
 *  3. Estimates a gentle additive black-level offset per channel (ref ≈ a*curr + b) on
 *     inlier dark-to-mid pixels to compensate for non-linear Smart HDR tone-mapping.
 *  4. Bilinearly interpolates the 4x4 gain field across every pixel of the board.
 */
export function normalizeExposureToRef(
  currRGB: Float32Array,
  refRGB: Float32Array
): { normalized: Float32Array; gains: [number, number, number]; meanLuma: number } {
  const globalR: number[] = [];
  const globalG: number[] = [];
  const globalB: number[] = [];
  let lumaSum = 0;

  for (let s = 0; s < EXPOSURE_SAMPLE_INDICES.length; s++) {
    const p = EXPOSURE_SAMPLE_INDICES[s];
    const i = p * 3;
    const rr = refRGB[i], rg = refRGB[i + 1], rb = refRGB[i + 2];
    const cr = currRGB[i], cg = currRGB[i + 1], cb = currRGB[i + 2];
    lumaSum += 0.299 * cr + 0.587 * cg + 0.114 * cb;

    if (rr > 20 && cr > 12) globalR.push(rr / cr);
    if (rg > 20 && cg > 12) globalG.push(rg / cg);
    if (rb > 20 && cb > 12) globalB.push(rb / cb);
  }

  const meanLuma = EXPOSURE_SAMPLE_INDICES.length > 0 ? lumaSum / EXPOSURE_SAMPLE_INDICES.length : 100;

  const medianClamped = (arr: number[], fallback: number, lo = 0.5, hi = 2.0): number => {
    if (arr.length < 12) return fallback;
    arr.sort((a, b) => a - b);
    const med = arr[Math.floor(arr.length * 0.5)];
    return Math.max(lo, Math.min(hi, med));
  };

  const gR = medianClamped(globalR, 1.0, 0.52, 1.92);
  const gG = medianClamped(globalG, 1.0, 0.52, 1.92);
  const gB = medianClamped(globalB, 1.0, 0.52, 1.92);

  // Gentle additive black-level offset (Smart HDR tone-mapping: ref ≈ a * curr + b)
  const estimateChannelOffset = (ch: 0 | 1 | 2, gain: number): number => {
    const loBound = 3;
    const hiBound = Math.max(55, meanLuma * 0.72);
    const residuals: number[] = [];
    for (let s = 0; s < EXPOSURE_SAMPLE_INDICES.length; s++) {
      const i = EXPOSURE_SAMPLE_INDICES[s] * 3 + ch;
      const rv = refRGB[i];
      const cv = currRGB[i];
      if (rv >= loBound && rv <= hiBound && cv >= 2) {
        const res = rv - cv * gain;
        if (Math.abs(res) < 20) {
          residuals.push(res);
        }
      }
    }
    if (residuals.length < 24) return 0;
    residuals.sort((a, b) => a - b);
    const medRes = residuals[Math.floor(residuals.length * 0.5)];
    // Ignore tiny residuals (<= 1.5) and damp gently so matte-black darts keep full contrast
    if (Math.abs(medRes) <= 1.5) return 0;
    return Math.max(-12, Math.min(12, medRes * 0.45));
  };

  const offR = estimateChannelOffset(0, gR);
  const offG = estimateChannelOffset(1, gG);
  const offB = estimateChannelOffset(2, gB);

  // Build 4x4 local tile gain grid using inlier-only ratios within ±32% of global gain
  const tileR = new Float32Array(GRID_N * GRID_N);
  const tileG = new Float32Array(GRID_N * GRID_N);
  const tileB = new Float32Array(GRID_N * GRID_N);

  const gRLo = gR * 0.68, gRHi = gR * 1.32;
  const gGLo = gG * 0.68, gGHi = gG * 1.32;
  const gBLo = gB * 0.68, gBHi = gB * 1.32;

  for (let ty = 0; ty < GRID_N; ty++) {
    const y0 = Math.floor(ty * TILE_SIZE);
    const y1 = Math.min(WARP_SIZE, Math.floor((ty + 1) * TILE_SIZE));
    for (let tx = 0; tx < GRID_N; tx++) {
      const x0 = Math.floor(tx * TILE_SIZE);
      const x1 = Math.min(WARP_SIZE, Math.floor((tx + 1) * TILE_SIZE));

      const lr: number[] = [];
      const lg: number[] = [];
      const lb: number[] = [];

      for (let y = y0; y < y1; y += 3) {
        const row = y * WARP_SIZE;
        for (let x = x0; x < x1; x += 3) {
          const p = row + x;
          if (!BOARD_ROI_MASK[p]) continue;
          const i = p * 3;
          const rr = refRGB[i], rg = refRGB[i + 1], rb = refRGB[i + 2];
          const cr = currRGB[i], cg = currRGB[i + 1], cb = currRGB[i + 2];
          if (rr > 18 && cr > 10) {
            const ratio = rr / cr;
            if (ratio >= gRLo && ratio <= gRHi) lr.push(ratio);
          }
          if (rg > 18 && cg > 10) {
            const ratio = rg / cg;
            if (ratio >= gGLo && ratio <= gGHi) lg.push(ratio);
          }
          if (rb > 18 && cb > 10) {
            const ratio = rb / cb;
            if (ratio >= gBLo && ratio <= gBHi) lb.push(ratio);
          }
        }
      }

      const idx = ty * GRID_N + tx;
      const locR = medianClamped(lr, gR, gRLo, gRHi);
      const locG = medianClamped(lg, gG, gGLo, gGHi);
      const locB = medianClamped(lb, gB, gBLo, gBHi);

      // 72% local inlier + 28% global smoothly removes gradual moving shadows & uneven AWB
      tileR[idx] = locR * 0.72 + gR * 0.28;
      tileG[idx] = locG * 0.72 + gG * 0.28;
      tileB[idx] = locB * 0.72 + gB * 0.28;
    }
  }

  // Bilinearly apply the 4x4 local gain field + gentle black-level offset across every canonical pixel
  const normalized = new Float32Array(N_PIXELS * 3);
  for (let y = 0; y < WARP_SIZE; y++) {
    const fy = (y + 0.5) / TILE_SIZE - 0.5;
    const ty0 = Math.max(0, Math.min(GRID_N - 1, Math.floor(fy)));
    const ty1 = Math.max(0, Math.min(GRID_N - 1, ty0 + 1));
    const wy = Math.max(0, Math.min(1, fy - ty0));
    const iwy = 1 - wy;
    const row = y * WARP_SIZE;

    for (let x = 0; x < WARP_SIZE; x++) {
      const fx = (x + 0.5) / TILE_SIZE - 0.5;
      const tx0 = Math.max(0, Math.min(GRID_N - 1, Math.floor(fx)));
      const tx1 = Math.max(0, Math.min(GRID_N - 1, tx0 + 1));
      const wx = Math.max(0, Math.min(1, fx - tx0));
      const iwx = 1 - wx;

      const w00 = iwx * iwy;
      const w10 = wx * iwy;
      const w01 = iwx * wy;
      const w11 = wx * wy;

      const k00 = ty0 * GRID_N + tx0;
      const k10 = ty0 * GRID_N + tx1;
      const k01 = ty1 * GRID_N + tx0;
      const k11 = ty1 * GRID_N + tx1;

      const mR = tileR[k00] * w00 + tileR[k10] * w10 + tileR[k01] * w01 + tileR[k11] * w11;
      const mG = tileG[k00] * w00 + tileG[k10] * w10 + tileG[k01] * w01 + tileG[k11] * w11;
      const mB = tileB[k00] * w00 + tileB[k10] * w10 + tileB[k01] * w01 + tileB[k11] * w11;

      const i = (row + x) * 3;
      normalized[i] = Math.max(0, Math.min(255, currRGB[i] * mR + offR));
      normalized[i + 1] = Math.max(0, Math.min(255, currRGB[i + 1] * mG + offG));
      normalized[i + 2] = Math.max(0, Math.min(255, currRGB[i + 2] * mB + offB));
    }
  }

  return {
    normalized,
    gains: [gR, gG, gB],
    meanLuma,
  };
}

/**
 * Compute grayscale luma + 3x3 Gaussian pre-smoothed luma for noise-resilient
 * low-light gradient and NCC computation.
 */
function computeSmoothedLuma(rgb: Float32Array, applySmooth: boolean): Float32Array {
  const raw = new Float32Array(N_PIXELS);
  for (let p = 0; p < N_PIXELS; p++) {
    const i = p * 3;
    raw[p] = 0.299 * rgb[i] + 0.587 * rgb[i + 1] + 0.114 * rgb[i + 2];
  }
  if (!applySmooth) return raw;

  // Gentle [1, 4, 1]/6 separable blur in low light: suppresses shot noise while preserving 2px steel tips!
  const tmp = new Float32Array(N_PIXELS);
  const out = new Float32Array(N_PIXELS);
  const W = WARP_SIZE;
  const inv6 = 1 / 6;

  for (let y = 0; y < W; y++) {
    const row = y * W;
    tmp[row] = raw[row];
    tmp[row + W - 1] = raw[row + W - 1];
    for (let x = 1; x < W - 1; x++) {
      tmp[row + x] = (raw[row + x - 1] + 4 * raw[row + x] + raw[row + x + 1]) * inv6;
    }
  }
  for (let y = 1; y < W - 1; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      out[row + x] = (tmp[row - W + x] + 4 * tmp[row + x] + tmp[row + W + x]) * inv6;
    }
  }
  return out;
}

/**
 * Fast trimmed-Huber ±2px sub-pixel translation alignment.
 * Eliminates 0.3–2.5px OSB wall impact vibration & tripod micro-bump shifts that
 * otherwise light up spider wires and outer surround logos (GOAT / EVERSCORE).
 * Capping per-sample error at 24 makes alignment completely immune to newly landed darts!
 */
export function alignFrameToRef(
  currRGB: Float32Array,
  refRGB: Float32Array
): { aligned: Float32Array; dx: number; dy: number } {
  const W = WARP_SIZE;
  const nPts = ALIGN_SAMPLE_COORDS.length >> 1;

  // Quick global gain ratio so exposure breathing doesn't skew alignment error
  let sumRef = 0;
  let sumCur = 0;
  for (let k = 0; k < nPts; k++) {
    const x = ALIGN_SAMPLE_COORDS[k * 2];
    const y = ALIGN_SAMPLE_COORDS[k * 2 + 1];
    const i = (y * W + x) * 3;
    sumRef += refRGB[i] + refRGB[i + 1] + refRGB[i + 2];
    sumCur += currRGB[i] + currRGB[i + 1] + currRGB[i + 2];
  }
  const gain = sumCur > 100 ? Math.max(0.55, Math.min(1.85, sumRef / sumCur)) : 1.0;

  const evalShift = (sdx: number, sdy: number): number => {
    let err = 0;
    for (let k = 0; k < nPts; k++) {
      const x = ALIGN_SAMPLE_COORDS[k * 2];
      const y = ALIGN_SAMPLE_COORDS[k * 2 + 1];
      const ri = (y * W + x) * 3;
      const ci = ((y + sdy) * W + (x + sdx)) * 3;
      const rL = 0.299 * refRGB[ri] + 0.587 * refRGB[ri + 1] + 0.114 * refRGB[ri + 2];
      const cL = (0.299 * currRGB[ci] + 0.587 * currRGB[ci + 1] + 0.114 * currRGB[ci + 2]) * gain;
      const d = Math.abs(cL - rL);
      // Huber cap at 24 so a dart covering ~3% of samples cannot pull the global board shift
      err += d < 24 ? d : 24;
    }
    return err / Math.max(1, nPts);
  };

  const grid = new Float32Array(25);
  let bestDx = 0;
  let bestDy = 0;
  let bestErr = Infinity;
  let zeroErr = Infinity;

  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) {
      const e = evalShift(dx, dy);
      grid[(dy + 2) * 5 + (dx + 2)] = e;
      if (dx === 0 && dy === 0) zeroErr = e;
      if (e < bestErr) {
        bestErr = e;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }

  // Quadratic parabolic sub-pixel refinement around (bestDx, bestDy)
  let subDx = bestDx;
  let subDy = bestDy;
  if (bestDx > -2 && bestDx < 2) {
    const eL = grid[(bestDy + 2) * 5 + (bestDx + 1)];
    const eC = grid[(bestDy + 2) * 5 + (bestDx + 2)];
    const eR = grid[(bestDy + 2) * 5 + (bestDx + 3)];
    const denom = eL - 2 * eC + eR;
    if (denom > 1e-4) {
      subDx += Math.max(-0.5, Math.min(0.5, (0.5 * (eL - eR)) / denom));
    }
  }
  if (bestDy > -2 && bestDy < 2) {
    const eT = grid[(bestDy + 1) * 5 + (bestDx + 2)];
    const eC = grid[(bestDy + 2) * 5 + (bestDx + 2)];
    const eB = grid[(bestDy + 3) * 5 + (bestDx + 2)];
    const denom = eT - 2 * eC + eB;
    if (denom > 1e-4) {
      subDy += Math.max(-0.5, Math.min(0.5, (0.5 * (eT - eB)) / denom));
    }
  }

  // Skip resampling when board did not shift (preserves full sharpness on stationary frames)
  const shiftMag = Math.hypot(subDx, subDy);
  if (shiftMag < 0.14 || (bestDx === 0 && bestDy === 0 && shiftMag < 0.22 && bestErr >= zeroErr * 0.985)) {
    return { aligned: currRGB, dx: 0, dy: 0 };
  }
  if (bestDx !== 0 || bestDy !== 0) {
    if (bestErr > zeroErr * 0.965) {
      return { aligned: currRGB, dx: 0, dy: 0 };
    }
  }

  // Bilinear shift currRGB by (+subDx, +subDy) so curr(x+subDx, y+subDy) aligns to ref(x, y)
  const aligned = new Float32Array(currRGB.length);
  for (let y = 0; y < W; y++) {
    const sy = Math.max(0, Math.min(W - 1.001, y + subDy));
    const y0 = Math.floor(sy);
    const y1 = Math.min(W - 1, y0 + 1);
    const wy = sy - y0;
    const iwy = 1 - wy;
    const rowOut = y * W;
    const row0 = y0 * W;
    const row1 = y1 * W;

    for (let x = 0; x < W; x++) {
      const sx = Math.max(0, Math.min(W - 1.001, x + subDx));
      const x0 = Math.floor(sx);
      const x1 = Math.min(W - 1, x0 + 1);
      const wx = sx - x0;
      const iwx = 1 - wx;

      const w00 = iwx * iwy;
      const w10 = wx * iwy;
      const w01 = iwx * wy;
      const w11 = wx * wy;

      const i00 = (row0 + x0) * 3;
      const i10 = (row0 + x1) * 3;
      const i01 = (row1 + x0) * 3;
      const i11 = (row1 + x1) * 3;
      const dst = (rowOut + x) * 3;

      aligned[dst] = currRGB[i00] * w00 + currRGB[i10] * w10 + currRGB[i01] * w01 + currRGB[i11] * w11;
      aligned[dst + 1] =
        currRGB[i00 + 1] * w00 + currRGB[i10 + 1] * w10 + currRGB[i01 + 1] * w01 + currRGB[i11 + 1] * w11;
      aligned[dst + 2] =
        currRGB[i00 + 2] * w00 + currRGB[i10 + 2] * w10 + currRGB[i01 + 2] * w01 + currRGB[i11 + 2] * w11;
    }
  }

  return { aligned, dx: subDx, dy: subDy };
}

/**
 * Multi-System Shadow-Invariant & Low-Light Dart Foreground Detector.
 *
 * Combines 5 complementary physical layers:
 *  0. Fast Huber-trimmed ±2px sub-pixel registration (eliminates wall/tripod impact vibration)
 *  1. Local 8x8 block-wise illumination/AWB normalization + Horprasert alpha & chromaticity distortion
 *  2. Local 5x5 Normalized Cross-Correlation (NCC) — strictly invariant to linear shadows (a*I + b)
 *  3. Brightness-Normalized Sobel Gradient Innovation — cancels multiplicative shadow attenuation
 *     with static outer-surround logo (GOAT / EVERSCORE) vibration suppression
 *  4. Non-Shadow Positive Luminance / Specular Highlight & Deep Opaque Black Occlusion Boost
 */
export function analyzeDartDifference(
  currRGBRaw: Float32Array,
  refRGB: Float32Array,
  config: DetectionConfig = DEFAULT_DETECTION_CONFIG
): ForegroundAnalysis {
  const { aligned: currAligned, dx: shiftDx, dy: shiftDy } = alignFrameToRef(currRGBRaw, refRGB);
  const { normalized: currRGB, gains, meanLuma } = normalizeExposureToRef(currAligned, refRGB);

  // Smooth gently in low light / high ISO noise
  const heavyLowLight = config.lowLightMode && (meanLuma < 75 || config.noiseSigma > 5.0);
  const refL = computeSmoothedLuma(refRGB, heavyLowLight);
  const curL = computeSmoothedLuma(currRGB, heavyLowLight);

  const W = WARP_SIZE;
  const confidence = new Float32Array(N_PIXELS);
  const shadowMask = new Uint8Array(N_PIXELS);
  const gradInnovation = new Float32Array(N_PIXELS);
  const nccDissimilarity = new Float32Array(N_PIXELS);

  // Post-stacking difference noise:
  //  - config.noiseSigma from FrameStacker is ALREADY luminance noise!
  //  - refL/curL also pass through [1,4,1]/6 smoothing in heavyLowLight (variance factor ~0.55).
  //  - chromaDistMap uses UN-SMOOTHED 3-channel RGB (~1.48x per-channel noise vs luma).
  const stackN = Math.max(1, config.stackedFrames ?? 4);
  const smoothVarFactor = heavyLowLight ? 0.55 : 1.0;
  const lumaSigmaDiff = Math.max(1.8, config.noiseSigma * Math.sqrt((2 / stackN) * smoothVarFactor));
  const rgbSigmaDiff = Math.max(2.0, config.noiseSigma * 1.48 * Math.sqrt(2 / stackN));
  const lumaScale = Math.max(0.55, Math.min(1.15, meanLuma / 105));
  const sens = Math.max(0.6, Math.min(1.5, config.sensitivity));
  const shadowStr = Math.max(0.5, Math.min(1.6, config.shadowSuppression));

  // Precompute local alpha (brightness ratio) map, chroma distortion, and log-luminance maps
  const alphaMap = new Float32Array(N_PIXELS);
  const chromaDistMap = new Float32Array(N_PIXELS);
  const lumaDiffMap = new Float32Array(N_PIXELS);
  const refLogL = new Float32Array(N_PIXELS);
  const curLogL = new Float32Array(N_PIXELS);

  const bias = Math.max(3.5, Math.min(11, meanLuma * 0.085));
  const logEps = Math.max(6, meanLuma * 0.12);
  const logScale = Math.max(32, meanLuma) * 0.25;

  for (let p = 0; p < N_PIXELS; p++) {
    if (!BOARD_ROI_MASK[p]) {
      alphaMap[p] = 1.0;
      continue;
    }
    const i = p * 3;
    const rr = refRGB[i];
    const rg = refRGB[i + 1];
    const rb = refRGB[i + 2];
    const cr = currRGB[i];
    const cg = currRGB[i + 1];
    const cb = currRGB[i + 2];

    // Regularized dot-product brightness ratio alpha = (curr . ref) / (|ref|^2 + eps)
    const rrB = rr + bias;
    const rgB = rg + bias;
    const rbB = rb + bias;
    const crB = cr + bias;
    const cgB = cg + bias;
    const cbB = cb + bias;

    const refNorm2 = rrB * rrB + rgB * rgB + rbB * rbB;
    const dot = crB * rrB + cgB * rgB + cbB * rbB;
    const alpha = dot / (refNorm2 + 1e-4);
    alphaMap[p] = alpha;

    // Orthogonal chromaticity distortion: distance from current RGB to the shadow ray alpha * ref
    const dr = crB - alpha * rrB;
    const dg = cgB - alpha * rgB;
    const db = cbB - alpha * rbB;
    chromaDistMap[p] = Math.sqrt(dr * dr + dg * dg + db * db);
    lumaDiffMap[p] = curL[p] - refL[p];
    refLogL[p] = Math.log(refL[p] + logEps);
    curLogL[p] = Math.log(curL[p] + logEps);
  }

  // Board-level structural similarity over scoring circle (used for bulletproof pullout detection)
  const simLumaTol = Math.max(12, lumaSigmaDiff * 3.8);
  const simCdTol = Math.max(13, rgbSigmaDiff * 3.5);
  let simMatches = 0;
  for (let s = 0; s < EXPOSURE_SAMPLE_INDICES.length; s++) {
    const p = EXPOSURE_SAMPLE_INDICES[s];
    if (Math.abs(lumaDiffMap[p]) <= simLumaTol && chromaDistMap[p] <= simCdTol) {
      simMatches++;
    }
  }
  const boardSimilarity =
    EXPOSURE_SAMPLE_INDICES.length > 0 ? simMatches / EXPOSURE_SAMPLE_INDICES.length : 1;

  // Cue 2: Fast 5x5 local Normalized Cross-Correlation (NCC) using sliding sums
  // Invariant to ANY local linear shadow/lighting change: I_curr = a * I_ref + b!
  // Uses luma noise directly (no 1.48 RGB multiplier), scaled by stackN & smoothing and clamped
  // to [24..110] so dim high-ISO scenes (noiseSigma = 7..12) never silence or flood the NCC channel.
  const nccVarFloor = Math.max(
    24,
    Math.min(110, ((config.noiseSigma * config.noiseSigma * 2) / stackN) * (heavyLowLight ? 6.5 : 8.0))
  );
  for (let y = 2; y < W - 2; y++) {
    const rowOff = y * W;
    for (let x = 2; x < W - 2; x++) {
      const p = rowOff + x;
      if (!BOARD_ROI_MASK[p]) continue;

      const absDL = Math.abs(lumaDiffMap[p]);
      if (absDL < lumaSigmaDiff * 1.35 && chromaDistMap[p] < rgbSigmaDiff * 1.55) {
        continue;
      }

      let sumR = 0, sumC = 0;
      let sumRR = 0, sumCC = 0, sumRC = 0;

      for (let ky = -2; ky <= 2; ky++) {
        const rIdx = (y + ky) * W + x;
        for (let kx = -2; kx <= 2; kx++) {
          const rv = refL[rIdx + kx];
          const cv = curL[rIdx + kx];
          sumR += rv;
          sumC += cv;
          sumRR += rv * rv;
          sumCC += cv * cv;
          sumRC += rv * cv;
        }
      }

      const inv25 = 0.04;
      const meanR = sumR * inv25;
      const meanC = sumC * inv25;
      const varR = Math.max(0, sumRR * inv25 - meanR * meanR);
      const varC = Math.max(0, sumCC * inv25 - meanC * meanC);
      const cov = sumRC * inv25 - meanR * meanC;

      if (varR > nccVarFloor || varC > nccVarFloor) {
        const denom = Math.sqrt((varR + nccVarFloor * 0.5) * (varC + nccVarFloor * 0.5));
        const ncc = Math.max(-1, Math.min(1, cov / denom));
        nccDissimilarity[p] = Math.max(0, Math.min(1, (1 - ncc) * 0.78));
      }
    }
  }

  // Cue 3: Log-Luminance Sobel Gradient Innovation + Final 4-Cue Fusion
  // Multiplicative shadows become pure additive constants in log(L + logEps), vanishing from Sobel
  // without the 3x noise amplification caused by dividing by alpha.
  let shadowPixelsRejected = 0;
  const sigmaDiff = lumaSigmaDiff;
  const cdThreshold = Math.max(8.0, (7.5 * lumaScale + rgbSigmaDiff * 2.2) / sens);
  const gradThreshold = Math.max(15.5, (15.0 * lumaScale + lumaSigmaDiff * 3.6) / sens);
  const brightGainMin = 1.0 + 0.16 / sens;

  for (let y = 2; y < W - 2; y++) {
    const row = y * W;
    for (let x = 2; x < W - 2; x++) {
      const p = row + x;
      if (!BOARD_ROI_MASK[p]) continue;

      const alpha = alphaMap[p];
      const cd = chromaDistMap[p];
      const dL = lumaDiffMap[p];
      const absDL = Math.abs(dL);

      // Fast reject completely unchanged pixels
      if (absDL < lumaSigmaDiff * 1.9 && cd < rgbSigmaDiff * 2.1 && nccDissimilarity[p] < 0.12) {
        continue;
      }

      // Compute linear reference gradient (used for static surround logo suppression & local threshold)
      const rTL = refL[p - W - 1], rT = refL[p - W], rTR = refL[p - W + 1];
      const rL = refL[p - 1], rR = refL[p + 1];
      const rBL = refL[p + W - 1], rB = refL[p + W], rBR = refL[p + W + 1];

      const gxR = -rTL + rTR - 2 * rL + 2 * rR - rBL + rBR;
      const gyR = -rTL - 2 * rT - rTR + rBL + 2 * rB + rBR;
      const refGrad = Math.hypot(gxR, gyR) * 0.25;

      // Compute Sobel gradient difference in log-luminance space (invariant to multiplicative shadows)
      const rlTL = refLogL[p - W - 1], rlT = refLogL[p - W], rlTR = refLogL[p - W + 1];
      const rlL = refLogL[p - 1], rlR = refLogL[p + 1];
      const rlBL = refLogL[p + W - 1], rlB = refLogL[p + W], rlBR = refLogL[p + W + 1];
      const gxRL = -rlTL + rlTR - 2 * rlL + 2 * rlR - rlBL + rlBR;
      const gyRL = -rlTL - 2 * rlT - rlTR + rlBL + 2 * rlB + rlBR;

      const clTL = curLogL[p - W - 1], clT = curLogL[p - W], clTR = curLogL[p - W + 1];
      const clL = curLogL[p - 1], clR = curLogL[p + 1];
      const clBL = curLogL[p + W - 1], clB = curLogL[p + W], clBR = curLogL[p + W + 1];
      const gxCL = -clTL + clTR - 2 * clL + 2 * clR - clBL + clBR;
      const gyCL = -clTL - 2 * clT - clTR + clBL + 2 * clB + clBR;

      const gInnov = Math.hypot(gxCL - gxRL, gyCL - gyRL) * logScale;
      gradInnovation[p] = gInnov;

      const inScoringZone = SCORING_ROI_MASK[p] === 1;
      const nccD = nccDissimilarity[p];
      const localGradThresh = inScoringZone
        ? gradThreshold + Math.min(7.5, refGrad * 0.12)
        : gradThreshold + Math.min(24.0, refGrad * 0.48);

      // --- CAST SHADOW & PENUMBRA CLASSIFIER ---
      // Physics of a side-lamp cast shadow (both umbra interior AND soft penumbra edge):
      //  1) Purely darkening: alpha in [0.24, 0.95] and dL < 0 (a shadow NEVER brightens, and ambient bounce
      //     keeps real shadows above alpha ~0.24, whereas matte-black darts on cream drop below alpha ~0.22!)
      //  2) Chromaticity-preserving: currRGB lies tightly on the ray alpha * refRGB (low cd)
      //  3) Smooth penumbra edges create mild Sobel/NCC ramps, NEVER crisp chromatic or extreme texture breaks!
      //  4) Black-Points rescue: a razor-thin 2px matte-black point on bright cream/red/green sisal gets
      //     partially blended to alpha ~0.25..0.44 by bilinear resampling, yet produces a sharp NCC/Sobel ridge!
      const blackPoints = config.blackPointsMode !== false;
      const isDarkened = alpha >= 0.24 && alpha <= 0.95 && dL < -(2.5 * lumaScale + sigmaDiff * 0.85);
      const chromaPreserved = cd < cdThreshold * (1.35 * shadowStr);
      const isSharpBlackNeedle =
        blackPoints &&
        inScoringZone &&
        alpha < 0.44 &&
        refL[p] > 38 * lumaScale &&
        (nccD > 0.36 || gInnov > localGradThresh * 1.28);
      const penumbraSoftEdge =
        !isSharpBlackNeedle &&
        nccD < 0.48 * shadowStr &&
        gInnov < localGradThresh * (1.85 * shadowStr);

      if (isDarkened && chromaPreserved && penumbraSoftEdge) {
        shadowMask[p] = 1;
        shadowPixelsRejected++;
        confidence[p] = 0;
        continue;
      }

      // Static high-contrast surround logo/wire vibration suppression (r > 174mm, e.g. GOAT / EVERSCORE):
      // White printed lettering on matte black surround has huge refGrad (>20). Sub-pixel tripod vibration
      // lights up those static letter edges without any real dart; suppress them while preserving flights
      // protruding over the low-gradient matte black surround!
      if (!inScoringZone && refGrad > 20 && absDL < refGrad * 0.62 && cd < cdThreshold * 1.45) {
        confidence[p] = 0;
        continue;
      }

      // --- 4-CUE FOREGROUND CONFIDENCE FUSION ---
      const cdScore = Math.max(0, Math.min(1, (cd - cdThreshold * 0.65) / (cdThreshold * 1.35)));
      const gradScore = Math.max(
        0,
        Math.min(1, (gInnov - localGradThresh * 0.62) / (localGradThresh * 1.42))
      );
      const nccScore = Math.max(0, Math.min(1, (nccD - 0.17 / sens) / 0.35));

      // Non-shadow brightening score (steel tip / white-silver dart / bright flight over dark sisal)
      let brightScore = 0;
      if (dL > sigmaDiff * 2.4 && alpha > brightGainMin) {
        brightScore = Math.max(0, Math.min(1, (dL - sigmaDiff * 2.1) / ((20 * lumaScale + 4) / sens)));
      }

      // Deep opaque occlusion (matte-black stealth darts, black points, black shafts/flights over sisal!)
      // Even without chromatic shift, an opaque black object drops alpha deeply with sharp edges or texture loss.
      let deepOcclusionScore = 0;
      const blackAlphaCap = blackPoints ? 0.36 : 0.28;
      if (
        alpha < blackAlphaCap &&
        refL[p] > 28 * lumaScale &&
        (gInnov > localGradThresh * 0.48 || nccD > 0.20 || alpha < 0.20)
      ) {
        deepOcclusionScore =
          Math.max(0, Math.min(1, (blackAlphaCap + 0.02 - alpha) / (blackPoints ? 0.20 : 0.16))) *
          0.94;
      }

      let fused =
        Math.max(
          cdScore * 0.92,
          gradScore * 0.88,
          brightScore * 0.96,
          deepOcclusionScore
        ) *
          0.65 +
        (cdScore * 0.32 + gradScore * 0.34 + nccScore * 0.34) * 0.55;

      // Extra attenuation for any mild darkened chromaticity-preserving pixel that barely cleared penumbra gate
      if (isDarkened && chromaPreserved && !isSharpBlackNeedle) {
        fused *= 0.35 / shadowStr;
        if (fused < 0.26) {
          shadowMask[p] = 1;
          shadowPixelsRejected++;
          fused = 0;
        }
      }

      // Outer surround outside double ring is weighted slightly lower so stray surround specks
      // cannot dominate over real darts inside the scoring circle
      if (!inScoringZone) {
        fused *= 0.82;
      }

      confidence[p] = Math.max(0, Math.min(1, fused));
    }
  }

  return {
    confidence,
    shadowMask,
    gradInnovation,
    nccDissimilarity,
    refLuma: refL,
    lumaDiff: lumaDiffMap,
    alphaMap,
    shadowPixelsRejected,
    exposureGain: gains,
    meanLuma,
    boardSimilarity,
    shiftApplied: { dx: shiftDx, dy: shiftDy },
  };
}

/**
 * Render an RGBA diagnostic heatmap of the CV pipeline onto a 440x440 Uint8ClampedArray
 * so the user can visually verify shadow rejection, NCC structure, and dart detection!
 *   - Blue/Amber tint = Rejected cast shadow from side lamp
 *   - Emerald/Lime = Accepted dart foreground confidence
 */
export function renderDiagnosticOverlay(
  currRGB: Float32Array,
  analysis: ForegroundAnalysis,
  outRGBA?: Uint8ClampedArray
): Uint8ClampedArray {
  const rgba = outRGBA ?? new Uint8ClampedArray(N_PIXELS * 4);
  const { confidence, shadowMask } = analysis;

  for (let p = 0; p < N_PIXELS; p++) {
    const src = p * 3;
    const dst = p * 4;
    let r = currRGB[src] * 0.72;
    let g = currRGB[src + 1] * 0.72;
    let b = currRGB[src + 2] * 0.72;

    if (shadowMask[p]) {
      // Highlight rejected side-lamp cast shadows in cool translucent cyan-blue
      r = r * 0.45 + 24;
      g = g * 0.55 + 95;
      b = Math.min(255, b * 0.5 + 185);
    } else if (confidence[p] > 0.22) {
      const c = confidence[p];
      // Highlight accepted dart core in vivid emerald/lime
      r = r * (1 - c * 0.7) + 46 * c;
      g = Math.min(255, g * (1 - c * 0.4) + 230 * c);
      b = b * (1 - c * 0.7) + 118 * c;
    }

    rgba[dst] = Math.max(0, Math.min(255, r));
    rgba[dst + 1] = Math.max(0, Math.min(255, g));
    rgba[dst + 2] = Math.max(0, Math.min(255, b));
    rgba[dst + 3] = 255;
  }

  return rgba;
}
