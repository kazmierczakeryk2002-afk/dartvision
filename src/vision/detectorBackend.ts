import {
  type Point2D,
  WARP_CENTER,
  WARP_SIZE,
  computeWireProximity,
  scoreFromCanonicalPoint,
} from './boardGeometry';
import type { DetectionConfig, ForegroundAnalysis } from './shadowInvariant';
import { type DartDetection, locateDartsInFrame } from './tipLocator';

export const DEEPDARTS_INPUT_SIZE = 640;
export const DEEPDARTS_CLASSES = [
  'cal_top',
  'cal_right',
  'cal_bottom',
  'cal_left',
  'dart_tip',
] as const;
export const DART_TIP_CLASS_ID = 4;

export type BackendPreference = 'auto' | 'heuristic' | 'onnx';

export interface BackendStatus {
  preference: BackendPreference;
  activeBackend: 'heuristic' | 'onnx' | 'hybrid';
  onnxReady: boolean;
  provider: 'webgpu' | 'wasm' | null;
  modelName: string | null;
  statusText: string;
}

export interface TipDetectionInput {
  settledRGB440: Float32Array;
  highResRGB640?: Float32Array;
  analysis: ForegroundAnalysis;
  config: DetectionConfig;
  ringScale: number;
  parallaxDir: Point2D | null;
  perspectiveSkew: number;
  confidenceThreshold: number;
  maxDarts: number;
  knownTipsInTurn?: Point2D[];
}

export interface TipDetectionBackend {
  readonly id: 'heuristic' | 'onnx';
  isReady(): boolean;
  detect(input: TipDetectionInput): Promise<DartDetection[]>;
}

export interface LetterboxMeta {
  scale: number;
  padX: number;
  padY: number;
  srcW: number;
  srcH: number;
}

export interface RawYoloBox {
  cx: number;
  cy: number;
  w: number;
  h: number;
  confidence: number;
  classId: number;
}

/**
 * Preprocess an interleaved RGB Float32 buffer (0..255, srcW x srcH x 3)
 * into a letterboxed NCHW [1, 3, 640, 640] Float32 tensor normalized to [0..1].
 */
export function preprocessRgbToNchw640(
  rgb: Float32Array,
  srcW: number,
  srcH: number
): { tensor: Float32Array; meta: LetterboxMeta } {
  const S = DEEPDARTS_INPUT_SIZE;
  const planeSize = S * S;
  const tensor = new Float32Array(3 * planeSize);
  const inv255 = 1 / 255;

  // Fast path: exact 640x640 input (no letterbox padding needed)
  if (srcW === S && srcH === S) {
    for (let i = 0; i < planeSize; i++) {
      const s = i * 3;
      tensor[i] = Math.max(0, Math.min(1, rgb[s] * inv255));
      tensor[planeSize + i] = Math.max(0, Math.min(1, rgb[s + 1] * inv255));
      tensor[2 * planeSize + i] = Math.max(0, Math.min(1, rgb[s + 2] * inv255));
    }
    return {
      tensor,
      meta: { scale: 1, padX: 0, padY: 0, srcW, srcH },
    };
  }

  // Fill with standard YOLO neutral gray padding (114 / 255)
  const padVal = 114 / 255;
  tensor.fill(padVal);

  const scale = Math.min(S / srcW, S / srcH);
  const newW = Math.round(srcW * scale);
  const newH = Math.round(srcH * scale);
  const padX = Math.floor((S - newW) * 0.5);
  const padY = Math.floor((S - newH) * 0.5);

  for (let dy = 0; dy < newH; dy++) {
    const sy = Math.min(srcH - 1, Math.max(0, (dy + 0.5) / scale - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;
    const ify = 1 - fy;

    const dstRow = (padY + dy) * S + padX;
    for (let dx = 0; dx < newW; dx++) {
      const sx = Math.min(srcW - 1, Math.max(0, (dx + 0.5) / scale - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = sx - x0;
      const ifx = 1 - fx;

      const w00 = ifx * ify;
      const w10 = fx * ify;
      const w01 = ifx * fy;
      const w11 = fx * fy;

      const i00 = (y0 * srcW + x0) * 3;
      const i10 = (y0 * srcW + x1) * 3;
      const i01 = (y1 * srcW + x0) * 3;
      const i11 = (y1 * srcW + x1) * 3;

      const dstIdx = dstRow + dx;
      tensor[dstIdx] = (rgb[i00] * w00 + rgb[i10] * w10 + rgb[i01] * w01 + rgb[i11] * w11) * inv255;
      tensor[planeSize + dstIdx] =
        (rgb[i00 + 1] * w00 + rgb[i10 + 1] * w10 + rgb[i01 + 1] * w01 + rgb[i11 + 1] * w11) * inv255;
      tensor[2 * planeSize + dstIdx] =
        (rgb[i00 + 2] * w00 + rgb[i10 + 2] * w10 + rgb[i01 + 2] * w01 + rgb[i11 + 2] * w11) * inv255;
    }
  }

  return {
    tensor,
    meta: { scale, padX, padY, srcW, srcH },
  };
}

/**
 * Decode YOLO output tensor into raw boxes (cx, cy, w, h in 0..640 pixel space).
 * Supports:
 *  - YOLOv8 / YOLO11 layout: [1, 4 + numClasses, N]
 *  - Transposed YOLOv8/11:  [1, N, 4 + numClasses]
 *  - YOLOv5 layout:         [1, N, 5 + numClasses] (objectness * classScore)
 */
export function decodeYoloOutput(
  data: Float32Array,
  dims: readonly number[],
  confThreshold = 0.25,
  numClasses = DEEPDARTS_CLASSES.length
): RawYoloBox[] {
  if (dims.length !== 3 || dims[0] !== 1) return [];
  const d1 = dims[1];
  const d2 = dims[2];

  const boxes: RawYoloBox[] = [];
  let maxCoord = 0;

  if (d1 === 4 + numClasses && (d2 > d1 || d2 !== 4 + numClasses)) {
    // [1, 4+C, N] (YOLOv8 / YOLO11 default ONNX export)
    const numAnchors = d2;
    for (let i = 0; i < numAnchors; i++) {
      let bestCls = -1;
      let bestScore = confThreshold;
      for (let c = 0; c < numClasses; c++) {
        const score = data[(4 + c) * numAnchors + i];
        if (score > bestScore) {
          bestScore = score;
          bestCls = c;
        }
      }
      if (bestCls < 0) continue;
      const cx = data[0 * numAnchors + i];
      const cy = data[1 * numAnchors + i];
      const w = data[2 * numAnchors + i];
      const h = data[3 * numAnchors + i];
      if (cx > maxCoord) maxCoord = cx;
      if (cy > maxCoord) maxCoord = cy;
      boxes.push({ cx, cy, w, h, confidence: bestScore, classId: bestCls });
    }
  } else if (d2 === 4 + numClasses) {
    // [1, N, 4+C]
    const numAnchors = d1;
    const stride = d2;
    for (let i = 0; i < numAnchors; i++) {
      const base = i * stride;
      let bestCls = -1;
      let bestScore = confThreshold;
      for (let c = 0; c < numClasses; c++) {
        const score = data[base + 4 + c];
        if (score > bestScore) {
          bestScore = score;
          bestCls = c;
        }
      }
      if (bestCls < 0) continue;
      const cx = data[base];
      const cy = data[base + 1];
      const w = data[base + 2];
      const h = data[base + 3];
      if (cx > maxCoord) maxCoord = cx;
      if (cy > maxCoord) maxCoord = cy;
      boxes.push({ cx, cy, w, h, confidence: bestScore, classId: bestCls });
    }
  } else if (d2 === 5 + numClasses) {
    // [1, N, 5+C] (YOLOv5-style objectness * class)
    const numAnchors = d1;
    const stride = d2;
    for (let i = 0; i < numAnchors; i++) {
      const base = i * stride;
      const obj = data[base + 4];
      if (obj < confThreshold) continue;
      let bestCls = -1;
      let bestScore = confThreshold;
      for (let c = 0; c < numClasses; c++) {
        const score = obj * data[base + 5 + c];
        if (score > bestScore) {
          bestScore = score;
          bestCls = c;
        }
      }
      if (bestCls < 0) continue;
      const cx = data[base];
      const cy = data[base + 1];
      const w = data[base + 2];
      const h = data[base + 3];
      if (cx > maxCoord) maxCoord = cx;
      if (cy > maxCoord) maxCoord = cy;
      boxes.push({ cx, cy, w, h, confidence: bestScore, classId: bestCls });
    }
  }

  // Auto-scale normalized [0..1] box coordinates to 640px space
  if (boxes.length > 0 && maxCoord <= 1.5) {
    for (const b of boxes) {
      b.cx *= DEEPDARTS_INPUT_SIZE;
      b.cy *= DEEPDARTS_INPUT_SIZE;
      b.w *= DEEPDARTS_INPUT_SIZE;
      b.h *= DEEPDARTS_INPUT_SIZE;
    }
  }

  return boxes;
}

function boxIou(a: RawYoloBox, b: RawYoloBox): number {
  const ax1 = a.cx - a.w * 0.5;
  const ay1 = a.cy - a.h * 0.5;
  const ax2 = a.cx + a.w * 0.5;
  const ay2 = a.cy + a.h * 0.5;

  const bx1 = b.cx - b.w * 0.5;
  const by1 = b.cy - b.h * 0.5;
  const bx2 = b.cx + b.w * 0.5;
  const by2 = b.cy + b.h * 0.5;

  const ix1 = Math.max(ax1, bx1);
  const iy1 = Math.max(ay1, by1);
  const ix2 = Math.min(ax2, bx2);
  const iy2 = Math.min(ay2, by2);

  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;

  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  return inter / Math.max(1e-6, areaA + areaB - inter);
}

/**
 * Class-aware greedy Non-Maximum Suppression.
 */
export function nmsBoxes(boxes: readonly RawYoloBox[], iouThreshold = 0.45): RawYoloBox[] {
  const sorted = [...boxes].sort((a, b) => b.confidence - a.confidence);
  const kept: RawYoloBox[] = [];
  for (const cand of sorted) {
    const suppressed = kept.some(
      (k) => k.classId === cand.classId && boxIou(k, cand) > iouThreshold
    );
    if (!suppressed) kept.push(cand);
  }
  return kept;
}

/**
 * Map a YOLO box center in letterboxed 640x640 space back to canonical 440x440 board coordinates.
 */
export function mapBoxCenterToCanonical(box: RawYoloBox, meta: LetterboxMeta): Point2D {
  const unpadX = (box.cx - meta.padX) / meta.scale;
  const unpadY = (box.cy - meta.padY) / meta.scale;
  const scaleToCanonX = WARP_SIZE / meta.srcW;
  const scaleToCanonY = WARP_SIZE / meta.srcH;
  return {
    x: Math.max(0, Math.min(WARP_SIZE - 1, unpadX * scaleToCanonX)),
    y: Math.max(0, Math.min(WARP_SIZE - 1, unpadY * scaleToCanonY)),
  };
}

/**
 * Hybrid fusion: match ONNX-detected `dart_tip` keypoints against previously scored turn tips
 * and the `after - before` diff mask (both around the tip and along the barrel/flight corridor
 * for matte-black points embedded in black sisal).
 */
export function fuseOnnxTipsWithDiffMask(
  boxes: readonly RawYoloBox[],
  meta: LetterboxMeta,
  analysis: ForegroundAnalysis,
  options: {
    ringScale: number;
    maxDarts: number;
    parallaxDir?: Point2D | null;
    knownTipsInTurn?: readonly Point2D[];
    matchRadiusPx?: number;
    minMaskConfidence?: number;
  }
): DartDetection[] {
  const matchRadius = options.matchRadiusPx ?? 15;
  const minMaskConf = options.minMaskConfidence ?? 0.25;
  const knownTips = options.knownTipsInTurn;
  const tipBoxes = boxes
    .filter((b) => b.classId === DART_TIP_CLASS_ID)
    .sort((a, b) => b.confidence - a.confidence);

  // Unit vector along barrel/flight (+parallaxDir) when available
  let pUx = 0;
  let pUy = 0;
  let hasParallax = false;
  if (options.parallaxDir) {
    const plen = Math.hypot(options.parallaxDir.x, options.parallaxDir.y);
    if (plen > 1e-4) {
      pUx = options.parallaxDir.x / plen;
      pUy = options.parallaxDir.y / plen;
      hasParallax = true;
    }
  }

  const detections: DartDetection[] = [];
  const W = WARP_SIZE;

  for (const box of tipBoxes) {
    if (detections.length >= options.maxDarts) break;
    const tip = mapBoxCenterToCanonical(box, meta);

    // 1. Skip darts already scored earlier in this turn (< 9.5 mm)
    if (knownTips && knownTips.length > 0) {
      const isAlreadyScored = knownTips.some((k) => Math.hypot(k.x - tip.x, k.y - tip.y) < 9.5);
      if (isAlreadyScored) {
        continue;
      }
    }

    // 2. Check local neighborhood around the tip itself in the diff mask
    const cx = Math.round(tip.x);
    const cy = Math.round(tip.y);
    let maxLocalConf = 0;
    let activePx = 0;
    let sumX = 0;
    let sumY = 0;
    const r2 = matchRadius * matchRadius;

    for (let dy = -matchRadius; dy <= matchRadius; dy++) {
      const y = cy + dy;
      if (y < 0 || y >= W) continue;
      for (let dx = -matchRadius; dx <= matchRadius; dx++) {
        if (dx * dx + dy * dy > r2) continue;
        const x = cx + dx;
        if (x < 0 || x >= W) continue;
        const c = analysis.confidence[y * W + x];
        if (c > maxLocalConf) maxLocalConf = c;
        if (c >= minMaskConf) {
          activePx++;
          sumX += x;
          sumY += y;
        }
      }
    }

    let tipHit = maxLocalConf >= minMaskConf && activePx >= 6;
    let barrelHit = false;
    let barrelMaxConf = 0;
    let barrelActivePx = 0;
    let barrelSumX = 0;
    let barrelSumY = 0;

    // 3. Fallback for matte-black points embedded in matte-black sisal:
    // if contrast right around the tip is zero, check the barrel/flight corridor
    // from 10 mm to 45 mm along +parallaxDir (±7 mm cross-track width).
    if (!tipHit && hasParallax && box.confidence >= 0.45) {
      const perpX = -pUy;
      const perpY = pUx;
      for (let t = 10; t <= 45; t += 1) {
        const bx = tip.x + pUx * t;
        const by = tip.y + pUy * t;
        for (let perp = -7; perp <= 7; perp += 1) {
          const sx = Math.round(bx + perpX * perp);
          const sy = Math.round(by + perpY * perp);
          if (sx < 0 || sx >= W || sy < 0 || sy >= W) continue;
          const c = analysis.confidence[sy * W + sx];
          if (c > barrelMaxConf) barrelMaxConf = c;
          if (c >= minMaskConf) {
            barrelActivePx++;
            barrelSumX += sx;
            barrelSumY += sy;
          }
        }
      }
      barrelHit = barrelMaxConf >= minMaskConf && barrelActivePx >= 6;
    }

    if (!tipHit && !barrelHit) {
      // Neither tip nor barrel corridor shows a newly landed dart
      continue;
    }

    const bestLocalConf = tipHit ? maxLocalConf : barrelMaxConf;
    const bestActivePx = tipHit ? activePx : barrelActivePx;
    const bestSumX = tipHit ? sumX : barrelSumX;
    const bestSumY = tipHit ? sumY : barrelSumY;

    // Deduplicate against already-accepted tips within 7mm
    if (detections.some((d) => Math.hypot(d.tip.x - tip.x, d.tip.y - tip.y) < 7)) {
      continue;
    }

    // Estimate flight direction for visual overlay (parallax vector or local diff centroid)
    let flight: Point2D;
    if (hasParallax) {
      flight = {
        x: Math.max(0, Math.min(W - 1, tip.x + pUx * 65)),
        y: Math.max(0, Math.min(W - 1, tip.y + pUy * 65)),
      };
    } else if (bestActivePx > 0) {
      const mx = bestSumX / bestActivePx;
      const my = bestSumY / bestActivePx;
      const vx = mx - tip.x;
      const vy = my - tip.y;
      const len = Math.hypot(vx, vy) || 1;
      flight = {
        x: Math.max(0, Math.min(W - 1, tip.x + (vx / len) * 55)),
        y: Math.max(0, Math.min(W - 1, tip.y + (vy / len) * 55)),
      };
    } else {
      flight = { x: WARP_CENTER, y: WARP_CENTER };
    }

    const score = scoreFromCanonicalPoint(tip.x, tip.y, options.ringScale);
    const prox = computeWireProximity(tip.x, tip.y, options.ringScale);
    const fusedConf = Math.max(
      0.4,
      Math.min(0.99, box.confidence * 0.72 + bestLocalConf * 0.28)
    );

    detections.push({
      tip,
      flight,
      axisAngleRad: Math.atan2(tip.y - flight.y, tip.x - flight.x),
      dartLengthMm: Math.hypot(tip.x - flight.x, tip.y - flight.y),
      confidence: fusedConf,
      areaPx: bestActivePx,
      shadowPixelsRejected: analysis.shadowPixelsRejected,
      score,
      tipDisambiguation: 'combined',
      wireDistanceMm: prox.wireDistanceMm,
      neighborCandidates: prox.neighborCandidates,
      backend: 'onnx',
    });
  }

  return detections;
}

/**
 * Default High-Res heuristic backend wrapping the battle-tested shadow-invariant CV pipeline.
 */
export class HeuristicBackend implements TipDetectionBackend {
  readonly id = 'heuristic' as const;

  isReady(): boolean {
    return true;
  }

  async detect(input: TipDetectionInput): Promise<DartDetection[]> {
    return locateDartsInFrame(
      input.analysis,
      {
        ringScale: input.ringScale,
        parallaxDir: input.parallaxDir,
        perspectiveSkew: input.perspectiveSkew,
        confidenceThreshold: input.confidenceThreshold,
        blackPointsMode: input.config.blackPointsMode !== false,
      },
      input.maxDarts
    );
  }
}

interface OrtTensorLike {
  data: Float32Array | ArrayLike<number>;
  dims: readonly number[];
}

interface OrtSessionLike {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, OrtTensorLike>>;
  release?: () => Promise<void> | void;
}

interface OrtModuleLike {
  env: {
    wasm: {
      wasmPaths?: string;
      numThreads?: number;
      simd?: boolean;
    };
  };
  Tensor: new (type: 'float32', data: Float32Array, dims: readonly number[]) => unknown;
  InferenceSession: {
    create(
      buffer: ArrayBuffer | Uint8Array,
      options?: { executionProviders?: readonly string[]; graphOptimizationLevel?: string }
    ): Promise<OrtSessionLike>;
  };
}

/**
 * Browser-local ONNX DeepDarts/YOLO backend powered by onnxruntime-web.
 * Prefers WebGPU when available, gracefully falling back to WASM SIMD.
 */
export class OnnxDeepDartsBackend implements TipDetectionBackend {
  readonly id = 'onnx' as const;

  private ort: OrtModuleLike | null = null;
  private session: OrtSessionLike | null = null;
  private provider: 'webgpu' | 'wasm' | null = null;
  private modelName: string | null = null;
  private inputName = 'images';
  private outputName = 'output0';

  isReady(): boolean {
    return this.session !== null && this.ort !== null;
  }

  getProvider(): 'webgpu' | 'wasm' | null {
    return this.provider;
  }

  getModelName(): string | null {
    return this.modelName;
  }

  async loadFromBuffer(
    buffer: ArrayBuffer,
    modelName: string,
    wasmBasePath = './ort/'
  ): Promise<{ ok: boolean; provider: 'webgpu' | 'wasm' | null; error?: string }> {
    try {
      await this.dispose();
      const ort = (await import('onnxruntime-web')) as unknown as OrtModuleLike;
      ort.env.wasm.wasmPaths = wasmBasePath;
      ort.env.wasm.simd = true;
      // Avoid SharedArrayBuffer COOP/COEP requirement on GitHub Pages
      ort.env.wasm.numThreads = 1;

      const bytes = new Uint8Array(buffer);
      let session: OrtSessionLike | null = null;
      let chosenProvider: 'webgpu' | 'wasm' | null = null;

      // Prefer WebGPU when exposed in worker/browser, otherwise WASM SIMD
      const hasWebGpu = typeof (globalThis as { navigator?: { gpu?: unknown } }).navigator?.gpu !== 'undefined';
      if (hasWebGpu) {
        try {
          session = await ort.InferenceSession.create(bytes, {
            executionProviders: ['webgpu', 'wasm'],
            graphOptimizationLevel: 'all',
          });
          chosenProvider = 'webgpu';
        } catch {
          session = null;
        }
      }

      if (!session) {
        session = await ort.InferenceSession.create(bytes, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        chosenProvider = 'wasm';
      }

      this.ort = ort;
      this.session = session;
      this.provider = chosenProvider;
      this.modelName = modelName;
      this.inputName = session.inputNames[0] ?? 'images';
      this.outputName = session.outputNames[0] ?? 'output0';

      return { ok: true, provider: chosenProvider };
    } catch (err) {
      await this.dispose();
      return {
        ok: false,
        provider: null,
        error: err instanceof Error ? err.message : 'Nie udało się uruchomić modelu ONNX.',
      };
    }
  }

  async detect(input: TipDetectionInput): Promise<DartDetection[]> {
    if (!this.ort || !this.session) return [];

    const srcRgb = input.highResRGB640 ?? input.settledRGB440;
    const srcSize = input.highResRGB640 ? DEEPDARTS_INPUT_SIZE : WARP_SIZE;
    const { tensor, meta } = preprocessRgbToNchw640(srcRgb, srcSize, srcSize);

    const inputTensor = new this.ort.Tensor('float32', tensor, [
      1,
      3,
      DEEPDARTS_INPUT_SIZE,
      DEEPDARTS_INPUT_SIZE,
    ]);
    const outputs = await this.session.run({ [this.inputName]: inputTensor });
    const out = outputs[this.outputName] ?? Object.values(outputs)[0];
    if (!out) return [];

    const rawData =
      out.data instanceof Float32Array ? out.data : Float32Array.from(out.data as ArrayLike<number>);
    const decoded = decodeYoloOutput(rawData, out.dims, 0.25, DEEPDARTS_CLASSES.length);
    const nms = nmsBoxes(decoded, 0.45);

    return fuseOnnxTipsWithDiffMask(nms, meta, input.analysis, {
      ringScale: input.ringScale,
      maxDarts: input.maxDarts,
      parallaxDir: input.parallaxDir,
      knownTipsInTurn: input.knownTipsInTurn,
      matchRadiusPx: 15,
      minMaskConfidence: 0.24,
    });
  }

  async dispose(): Promise<void> {
    if (this.session?.release) {
      try {
        await this.session.release();
      } catch {
        // ignore
      }
    }
    this.session = null;
    this.ort = null;
    this.provider = null;
    this.modelName = null;
  }
}

/**
 * Coordinates HeuristicBackend and OnnxDeepDartsBackend in Auto / Heuristic / ONNX modes.
 */
export class HybridTipDetector {
  readonly heuristic = new HeuristicBackend();
  readonly onnx = new OnnxDeepDartsBackend();
  private preference: BackendPreference = 'auto';

  setPreference(pref: BackendPreference): void {
    this.preference = pref;
  }

  getPreference(): BackendPreference {
    return this.preference;
  }

  wantsHighRes640(): boolean {
    return this.preference !== 'heuristic' && this.onnx.isReady();
  }

  getStatus(): BackendStatus {
    const onnxReady = this.onnx.isReady();
    const provider = this.onnx.getProvider();
    const modelName = this.onnx.getModelName();

    if (this.preference === 'heuristic') {
      return {
        preference: 'heuristic',
        activeBackend: 'heuristic',
        onnxReady,
        provider,
        modelName,
        statusText: 'Heurystyka High-Res (ręcznie wybrana)',
      };
    }

    if (onnxReady) {
      const provLabel = provider === 'webgpu' ? 'WebGPU' : 'WASM SIMD';
      return {
        preference: this.preference,
        activeBackend: this.preference === 'onnx' ? 'onnx' : 'hybrid',
        onnxReady: true,
        provider,
        modelName,
        statusText: `ONNX aktywny (${provLabel}) · ${modelName ?? 'model'}`,
      };
    }

    return {
      preference: this.preference,
      activeBackend: 'heuristic',
      onnxReady: false,
      provider: null,
      modelName: null,
      statusText: 'ONNX: brak pliku modelu — aktywna Heurystyka High-Res',
    };
  }

  async detect(input: TipDetectionInput): Promise<DartDetection[]> {
    if (this.preference === 'heuristic' || !this.onnx.isReady()) {
      return this.heuristic.detect(input);
    }

    try {
      const onnxDets = await this.onnx.detect(input);
      if (onnxDets.length > 0) {
        return onnxDets.map((d) => ({
          ...d,
          backend: this.preference === 'onnx' ? 'onnx' : 'hybrid',
        }));
      }

      if (this.preference === 'auto') {
        const heurDets = await this.heuristic.detect(input);
        return heurDets.filter((d) => d.confidence >= 0.58);
      }
      return [];
    } catch {
      return this.heuristic.detect(input);
    }
  }
}
