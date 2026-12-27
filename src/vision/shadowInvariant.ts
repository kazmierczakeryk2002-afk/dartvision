import { BOARD_MM, WARP_CENTER, WARP_SIZE } from './boardGeometry';

const N_PIXELS = WARP_SIZE * WARP_SIZE;

// Precomputed radial mask: scoring area + slight margin for protruding flights (r <= 212 mm)
const BOARD_ROI_MASK = new Uint8Array(N_PIXELS);
// Peripheral ring mask used to estimate tripod stability & global exposure gain
const EXPOSURE_SAMPLE_INDICES: number[] = [];

(() => {
  const maxR2 = 218 * 218;
  for (let y = 0; y < WARP_SIZE; y++) {
    const dy = y - WARP_CENTER;
    for (let x = 0; x < WARP_SIZE; x++) {
      const dx = x - WARP_CENTER;
      const r2 = dx * dx + dy * dy;
      const idx = y * WARP_SIZE + x;
      if (r2 <= maxR2) {
        BOARD_ROI_MASK[idx] = 1;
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
}

export const DEFAULT_DETECTION_CONFIG: DetectionConfig = {
  sensitivity: 1.0,
  shadowSuppression: 1.0,
  noiseSigma: 3.0,
  stackedFrames: 6,
  lowLightMode: true,
};

/**
 * Automatically derive optimal CV detection parameters for the room's
 * measured lighting, side-lamp brightness gradient, and high-ISO noise floor.
 */
export function buildAutoCalibratedConfig(
  metrics: RoomLightingMetrics
): DetectionConfig {
  const veryDark = metrics.meanLuma < 42;
  const lowLight = metrics.isLowLight;
  const strongSideLamp = metrics.sideGradientRatio > 1.28;

  return {
    sensitivity: veryDark ? 1.15 : lowLight ? 1.08 : 1.0,
    shadowSuppression: strongSideLamp ? 1.2 : lowLight ? 1.1 : 1.0,
    noiseSigma: metrics.noiseSigma,
    stackedFrames: veryDark ? 12 : lowLight ? 10 : 6,
    lowLightMode: lowLight || veryDark,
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
  /** Number of pixels rejected specifically as side-lamp cast shadow */
  shadowPixelsRejected: number;
  /** Global exposure gain applied to align current frame with reference */
  exposureGain: [number, number, number];
  /** Mean frame luma (for low-light telemetry) */
  meanLuma: number;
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
    const stackNote = meanLuma < 42 ? ' · stacking 12 kl.' : isLowLight ? ' · stacking 10 kl.' : ' · stacking 6 kl.';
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
 * Compute fast motion energy between two consecutive canonical RGB frames.
 * Used to detect thrown darts / player hands and wait until the board is still.
 */
export function computeMotionEnergy(prevRGB: Float32Array, currRGB: Float32Array): {
  meanAbsDiff: number;
  changedFraction: number;
} {
  let diffSum = 0;
  let changed = 0;
  const count = EXPOSURE_SAMPLE_INDICES.length;
  for (let s = 0; s < count; s++) {
    const p = EXPOSURE_SAMPLE_INDICES[s];
    const i = p * 3;
    const d =
      (Math.abs(currRGB[i] - prevRGB[i]) +
        Math.abs(currRGB[i + 1] - prevRGB[i + 1]) +
        Math.abs(currRGB[i + 2] - prevRGB[i + 2])) *
      0.3333;
    diffSum += d;
    if (d > 11) changed++;
  }
  return {
    meanAbsDiff: count > 0 ? diffSum / count : 0,
    changedFraction: count > 0 ? changed / count : 0,
  };
}

/**
 * Robust per-channel exposure normalization:
 * Estimates global multiplicative gain per R/G/B channel using the median of
 * per-pixel ratios across the board (so a single dart + its shadow occupying
 * <5% of the board cannot bias the median!). Eliminates phone auto-exposure drift.
 */
export function normalizeExposureToRef(
  currRGB: Float32Array,
  refRGB: Float32Array
): { normalized: Float32Array; gains: [number, number, number]; meanLuma: number } {
  const ratiosR: number[] = [];
  const ratiosG: number[] = [];
  const ratiosB: number[] = [];
  let lumaSum = 0;

  for (let s = 0; s < EXPOSURE_SAMPLE_INDICES.length; s++) {
    const p = EXPOSURE_SAMPLE_INDICES[s];
    const i = p * 3;
    const rr = refRGB[i];
    const rg = refRGB[i + 1];
    const rb = refRGB[i + 2];
    const cr = currRGB[i];
    const cg = currRGB[i + 1];
    const cb = currRGB[i + 2];
    lumaSum += 0.299 * cr + 0.587 * cg + 0.114 * cb;

    // Only use reasonably lit pixels to avoid divide-by-noise in pure black segments
    if (rr > 24 && cr > 14) ratiosR.push(rr / cr);
    if (rg > 24 && cg > 14) ratiosG.push(rg / cg);
    if (rb > 24 && cb > 14) ratiosB.push(rb / cb);
  }

  const median = (arr: number[]): number => {
    if (arr.length < 16) return 1.0;
    arr.sort((a, b) => a - b);
    const med = arr[Math.floor(arr.length * 0.5)];
    return Math.max(0.55, Math.min(1.85, med));
  };

  const gR = median(ratiosR);
  const gG = median(ratiosG);
  const gB = median(ratiosB);

  const normalized = new Float32Array(N_PIXELS * 3);
  for (let p = 0; p < N_PIXELS; p++) {
    const i = p * 3;
    normalized[i] = Math.min(255, currRGB[i] * gR);
    normalized[i + 1] = Math.min(255, currRGB[i + 1] * gG);
    normalized[i + 2] = Math.min(255, currRGB[i + 2] * gB);
  }

  return {
    normalized,
    gains: [gR, gG, gB],
    meanLuma: EXPOSURE_SAMPLE_INDICES.length > 0 ? lumaSum / EXPOSURE_SAMPLE_INDICES.length : 100,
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
 * Multi-System Shadow-Invariant & Low-Light Dart Foreground Detector.
 *
 * Combines 4 complementary physical cues:
 *  1. Horprasert Brightness Ratio (alpha) & Chromaticity Distortion (CD)
 *  2. Local 5x5 Normalized Cross-Correlation (NCC) — strictly invariant to linear shadows (a*I + b)
 *  3. Brightness-Normalized Sobel Gradient Innovation — cancels multiplicative shadow attenuation
 *  4. Non-Shadow Positive Luminance / Specular Highlight & Chromaticity Shift Boost
 */
export function analyzeDartDifference(
  currRGBRaw: Float32Array,
  refRGB: Float32Array,
  config: DetectionConfig = DEFAULT_DETECTION_CONFIG
): ForegroundAnalysis {
  const { normalized: currRGB, gains, meanLuma } = normalizeExposureToRef(currRGBRaw, refRGB);

  // Smooth gently in low light / high ISO noise
  const heavyLowLight = config.lowLightMode && (meanLuma < 75 || config.noiseSigma > 5.0);
  const refL = computeSmoothedLuma(refRGB, heavyLowLight);
  const curL = computeSmoothedLuma(currRGB, heavyLowLight);

  const W = WARP_SIZE;
  const confidence = new Float32Array(N_PIXELS);
  const shadowMask = new Uint8Array(N_PIXELS);
  const gradInnovation = new Float32Array(N_PIXELS);
  const nccDissimilarity = new Float32Array(N_PIXELS);

  // Post-stacking difference noise: luma noise is ~0.67x of per-channel RGB noise,
  // and diff of two N-frame stacks has sqrt(2/N) factor -> effective channel diff sigma:
  const stackN = Math.max(1, config.stackedFrames ?? 6);
  const channelSigma = config.noiseSigma * 1.48;
  const sigmaDiff = Math.max(2.0, channelSigma * Math.sqrt(2 / stackN));
  const lumaScale = Math.max(0.55, Math.min(1.15, meanLuma / 105));
  const sens = Math.max(0.6, Math.min(1.5, config.sensitivity));
  const shadowStr = Math.max(0.5, Math.min(1.6, config.shadowSuppression));

  // Precompute local alpha (brightness ratio) map first so Sobel gradient innovation
  // can normalize current gradients by local illuminance factor!
  const alphaMap = new Float32Array(N_PIXELS);
  const chromaDistMap = new Float32Array(N_PIXELS);
  const lumaDiffMap = new Float32Array(N_PIXELS);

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
    const bias = 10 + 4 * lumaScale;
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
  }

  // Cue 2: Fast 5x5 local Normalized Cross-Correlation (NCC) using sliding sums
  // Invariant to ANY local linear shadow/lighting change: I_curr = a * I_ref + b!
  const nccVarFloor = Math.max(24, sigmaDiff * sigmaDiff * 6.5);
  for (let y = 2; y < W - 2; y++) {
    const rowOff = y * W;
    for (let x = 2; x < W - 2; x++) {
      const p = rowOff + x;
      if (!BOARD_ROI_MASK[p]) continue;

      const absDL = Math.abs(lumaDiffMap[p]);
      if (absDL < sigmaDiff * 1.3 && chromaDistMap[p] < sigmaDiff * 1.6) {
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

  // Cue 3: Brightness-Normalized Sobel Gradient Innovation + Final 4-Cue Fusion
  let shadowPixelsRejected = 0;
  const cdThreshold = Math.max(8.0, (7.5 * lumaScale + sigmaDiff * 2.2) / sens);
  const gradThreshold = Math.max(15.5, (15.0 * lumaScale + sigmaDiff * 3.4) / sens);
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

      // Fast reject completely unchanged pixels (above 2.0 * sigmaDiff noise floor)
      if (absDL < sigmaDiff * 1.8 && cd < sigmaDiff * 2.1 && nccDissimilarity[p] < 0.12) {
        continue;
      }

      // Compute Sobel gradients on ref and current
      const rTL = refL[p - W - 1], rT = refL[p - W], rTR = refL[p - W + 1];
      const rL = refL[p - 1], rR = refL[p + 1];
      const rBL = refL[p + W - 1], rB = refL[p + W], rBR = refL[p + W + 1];

      const gxR = -rTL + rTR - 2 * rL + 2 * rR - rBL + rBR;
      const gyR = -rTL - 2 * rT - rTR + rBL + 2 * rB + rBR;

      const cTL = curL[p - W - 1], cT = curL[p - W], cTR = curL[p - W + 1];
      const cL = curL[p - 1], cR = curL[p + 1];
      const cBL = curL[p + W - 1], cB = curL[p + W], cBR = curL[p + W + 1];

      const gxC = -cTL + cTR - 2 * cL + 2 * cR - cBL + cBR;
      const gyC = -cTL - 2 * cT - cTR + cBL + 2 * cB + cBR;

      // Normalize current gradient by local illuminance ratio alpha!
      const invAlpha = 1 / Math.max(0.32, Math.min(1.5, alpha));
      const dGx = gxC * invAlpha - gxR;
      const dGy = gyC * invAlpha - gyR;
      const gInnov = Math.hypot(dGx, dGy) * 0.25;
      gradInnovation[p] = gInnov;

      const nccD = nccDissimilarity[p];

      // --- CAST SHADOW & PENUMBRA CLASSIFIER ---
      // Physics of a side-lamp cast shadow (both umbra interior AND soft penumbra edge):
      //  1) Purely darkening: alpha in [0.24, 0.95] and dL < 0 (a shadow NEVER brightens, and ambient bounce
      //     keeps real shadows above alpha ~0.24, whereas matte-black darts on cream drop below alpha ~0.22!)
      //  2) Chromaticity-preserving: currRGB lies tightly on the ray alpha * refRGB (low cd)
      //  3) Smooth penumbra edges create mild Sobel/NCC ramps, NEVER crisp chromatic or extreme texture breaks!
      const isDarkened = alpha >= 0.24 && alpha <= 0.95 && dL < -(2.5 * lumaScale + sigmaDiff * 0.85);
      const chromaPreserved = cd < cdThreshold * (1.35 * shadowStr);
      const penumbraSoftEdge =
        nccD < 0.48 * shadowStr && gInnov < gradThreshold * (1.85 * shadowStr);

      if (isDarkened && chromaPreserved && penumbraSoftEdge) {
        shadowMask[p] = 1;
        shadowPixelsRejected++;
        confidence[p] = 0;
        continue;
      }

      // --- 4-CUE FOREGROUND CONFIDENCE FUSION ---
      const cdScore = Math.max(0, Math.min(1, (cd - cdThreshold * 0.65) / (cdThreshold * 1.35)));
      const gradScore = Math.max(0, Math.min(1, (gInnov - gradThreshold * 0.62) / (gradThreshold * 1.42)));
      const nccScore = Math.max(0, Math.min(1, (nccD - 0.17 / sens) / 0.35));

      // Non-shadow brightening score (steel tip / white-silver dart / bright flight over dark sisal)
      let brightScore = 0;
      if (dL > sigmaDiff * 2.4 && alpha > brightGainMin) {
        brightScore = Math.max(0, Math.min(1, (dL - sigmaDiff * 2.1) / ((20 * lumaScale + 4) / sens)));
      }

      // Deep opaque occlusion (matte-black stealth darts, black shafts/flights over cream/red/green sisal!)
      // Even without chromatic shift, an opaque black object drops alpha < 0.26 with sharp edges or texture loss.
      let deepOcclusionScore = 0;
      if (alpha < 0.28 && refL[p] > 28 * lumaScale && (gInnov > gradThreshold * 0.52 || nccD > 0.20 || alpha < 0.19)) {
        deepOcclusionScore = Math.max(0, Math.min(1, (0.30 - alpha) / 0.16)) * 0.92;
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
      if (isDarkened && chromaPreserved) {
        fused *= 0.35 / shadowStr;
        if (fused < 0.26) {
          shadowMask[p] = 1;
          shadowPixelsRejected++;
          fused = 0;
        }
      }

      confidence[p] = Math.max(0, Math.min(1, fused));
    }
  }

  return {
    confidence,
    shadowMask,
    gradInnovation,
    nccDissimilarity,
    shadowPixelsRejected,
    exposureGain: gains,
    meanLuma,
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
