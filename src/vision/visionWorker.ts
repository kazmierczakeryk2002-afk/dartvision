import { ML_WARP_SIZE, type Point2D, WARP_SIZE } from './boardGeometry';
import { DartVisionTracker, type TrackerTelemetry } from './dartTracker';
import {
  type BackendPreference,
  type BackendStatus,
  HybridTipDetector,
} from './detectorBackend';
import { type Matrix3x3, warpFrameToCanonicalRGB, warpFrameToSizeRGB } from './homography';
import {
  type DetectionConfig,
  type RoomLightingMetrics,
  analyzeDartDifference,
} from './shadowInvariant';
import type { DartDetection } from './tipLocator';

export interface WorkerConfigurePayload {
  ringScale?: number;
  parallaxDir?: Point2D | null;
  perspectiveSkew?: number;
  config?: Partial<DetectionConfig>;
  autoPullout?: boolean;
  acousticArmed?: boolean;
}

export interface WorkerFramePayload {
  rgbaBuffer: ArrayBuffer;
  srcW: number;
  srcH: number;
  roiCanonicalToSrc: Matrix3x3;
  nowMs: number;
  isHighRes: boolean;
  wantPreview: boolean;
  wantMl640?: boolean;
}

export type WorkerInboundMessage =
  | { type: 'configure'; payload: WorkerConfigurePayload }
  | { type: 'startReferenceCapture'; frames: number }
  | { type: 'syncTurnState'; dartsInTurn: number; turnComplete: boolean; adoptLiveAsRef: boolean }
  | { type: 'resetTurn'; recaptureIfAvailable: boolean }
  | { type: 'notifyAcoustic' }
  | { type: 'processRoiFrame'; payload: WorkerFramePayload }
  | { type: 'requestBeforeAfter'; requestId: number }
  | { type: 'requestDiagnostic' }
  | { type: 'setBackendPreference'; preference: BackendPreference }
  | { type: 'loadOnnxModel'; name: string; buffer: ArrayBuffer; wasmBasePath?: string }
  | { type: 'unloadOnnxModel' };

export type WorkerOutboundMessage =
  | { type: 'frameDone'; telemetry: TrackerTelemetry; wantsHighRes: boolean; previewRGBA?: ArrayBuffer }
  | { type: 'dartDetected'; detection: DartDetection; diagRGBA: ArrayBuffer }
  | { type: 'pulloutDetected' }
  | { type: 'referenceCaptured'; metrics: RoomLightingMetrics; tunedConfig: DetectionConfig }
  | { type: 'diagnosticRGBA'; diagRGBA: ArrayBuffer }
  | { type: 'backendStatus'; status: BackendStatus }
  | {
      type: 'beforeAfterSnapshot';
      requestId: number;
      beforeRGB: ArrayBuffer | null;
      afterRGB: ArrayBuffer | null;
      parallaxDir: Point2D | null;
      perspectiveSkew: number;
    };

interface WorkerGlobalLike {
  onmessage: ((ev: MessageEvent<WorkerInboundMessage>) => void) | null;
  postMessage: (message: WorkerOutboundMessage, transfer?: Transferable[]) => void;
}

const workerScope = globalThis as unknown as WorkerGlobalLike;
const warpRGB = new Float32Array(WARP_SIZE * WARP_SIZE * 3);
let warpRGB640: Float32Array | null = null;
let lastTelemetry: TrackerTelemetry | null = null;

const hybridDetector = new HybridTipDetector();

function postBackendStatus(): void {
  workerScope.postMessage({ type: 'backendStatus', status: hybridDetector.getStatus() });
}

function copyDiagnosticBuffer(src: Uint8ClampedArray): ArrayBuffer {
  const copy = new Uint8ClampedArray(src.length);
  copy.set(src);
  return copy.buffer;
}

function rgbFloatToRgbaBuffer(rgb: Float32Array): ArrayBuffer {
  const n = WARP_SIZE * WARP_SIZE;
  const out = new Uint8ClampedArray(n * 4);
  for (let p = 0; p < n; p++) {
    const s = p * 3;
    const d = p * 4;
    out[d] = rgb[s];
    out[d + 1] = rgb[s + 1];
    out[d + 2] = rgb[s + 2];
    out[d + 3] = 255;
  }
  return out.buffer;
}

const tracker = new DartVisionTracker({
  onDartDetected: (detection, diagRGBA) => {
    const diagBuf = copyDiagnosticBuffer(diagRGBA);
    workerScope.postMessage({ type: 'dartDetected', detection, diagRGBA: diagBuf }, [diagBuf]);
  },
  onPulloutDetected: () => {
    workerScope.postMessage({ type: 'pulloutDetected' });
  },
  onReferenceCaptured: (metrics, tunedConfig) => {
    workerScope.postMessage({ type: 'referenceCaptured', metrics, tunedConfig });
  },
  onTelemetry: (telemetry) => {
    lastTelemetry = telemetry;
  },
});

async function handleFrame(payload: WorkerFramePayload): Promise<void> {
  const { rgbaBuffer, srcW, srcH, roiCanonicalToSrc, nowMs, wantPreview, isHighRes } = payload;
  const rgba = new Uint8ClampedArray(rgbaBuffer);
  warpFrameToCanonicalRGB(rgba, srcW, srcH, roiCanonicalToSrc, warpRGB);

  const useOnnx = hybridDetector.wantsHighRes640();
  tracker.setDeferEvaluation(useOnnx);
  tracker.processCanonicalFrame(warpRGB, nowMs, isHighRes);

  const pending = tracker.consumePendingEvaluation();
  if (pending && useOnnx) {
    const ctx = tracker.getDetectionContext();
    if (ctx.currentStepRef && !ctx.turnLockedComplete && ctx.dartCountOnBoard < 3) {
      let mlRgb: Float32Array | undefined;
      if (isHighRes || payload.wantMl640) {
        if (!warpRGB640) warpRGB640 = new Float32Array(ML_WARP_SIZE * ML_WARP_SIZE * 3);
        warpFrameToSizeRGB(rgba, srcW, srcH, roiCanonicalToSrc, ML_WARP_SIZE, warpRGB640);
        mlRgb = warpRGB640;
      }
      const analysis = analyzeDartDifference(pending.settledRGB, ctx.currentStepRef, ctx.config);
      const slotsLeft = Math.max(1, 3 - ctx.dartCountOnBoard);
      const confThresh = ctx.recentAcoustic ? 0.34 : 0.38;
      const detected = await hybridDetector.detect({
        settledRGB440: pending.settledRGB,
        highResRGB640: mlRgb,
        analysis,
        config: ctx.config,
        ringScale: ctx.ringScale,
        parallaxDir: ctx.parallaxDir,
        perspectiveSkew: ctx.perspectiveSkew,
        confidenceThreshold: confThresh,
        maxDarts: slotsLeft,
        knownTipsInTurn: ctx.knownTipsInTurn,
      });
      tracker.evaluateMultiFrameSettled(
        pending.frames,
        pending.settledRGB,
        pending.nowMs,
        detected.length > 0 ? detected : null
      );
    } else {
      tracker.evaluateMultiFrameSettled(pending.frames, pending.settledRGB, pending.nowMs);
    }
  }

  const telemetry: TrackerTelemetry = lastTelemetry ?? {
    state: tracker.getState(),
    motionEnergy: 0,
    dartCountOnBoard: 0,
    lighting: tracker.getLightingMetrics(),
    lastShadowPixelsRejected: 0,
    lastConfidence: 0,
    wantsHighRes: tracker.wantsHighResFrame(),
    acousticArmed: false,
    lastAcousticSpikeMs: -1,
    perspectiveSkew: 0,
  };

  const transfer: Transferable[] = [];
  let previewRGBA: ArrayBuffer | undefined;
  if (wantPreview) {
    previewRGBA = rgbFloatToRgbaBuffer(warpRGB);
    transfer.push(previewRGBA);
  }

  workerScope.postMessage(
    {
      type: 'frameDone',
      telemetry,
      wantsHighRes: tracker.wantsHighResFrame(),
      previewRGBA,
    },
    transfer
  );
}

workerScope.onmessage = (ev: MessageEvent<WorkerInboundMessage>) => {
  const msg = ev.data;
  if (!msg) return;

  switch (msg.type) {
    case 'configure': {
      const p = msg.payload;
      if (typeof p.ringScale === 'number') {
        tracker.setGeometryContext(p.ringScale, p.parallaxDir ?? null, p.perspectiveSkew ?? 0);
      }
      if (p.config) tracker.updateConfig(p.config);
      if (typeof p.autoPullout === 'boolean') tracker.setAutoPullout(p.autoPullout);
      if (typeof p.acousticArmed === 'boolean') tracker.setAcousticArmed(p.acousticArmed);
      break;
    }
    case 'setBackendPreference':
      hybridDetector.setPreference(msg.preference);
      postBackendStatus();
      break;
    case 'loadOnnxModel': {
      void hybridDetector.onnx
        .loadFromBuffer(msg.buffer, msg.name, msg.wasmBasePath ?? '../ort/')
        .then((res) => {
          if (!res.ok && res.error) {
            const st = hybridDetector.getStatus();
            workerScope.postMessage({
              type: 'backendStatus',
              status: {
                ...st,
                statusText: `Błąd ONNX: ${res.error} — używam Heurystyki High-Res`,
              },
            });
          } else {
            postBackendStatus();
          }
        });
      break;
    }
    case 'unloadOnnxModel':
      void hybridDetector.onnx.dispose().then(() => {
        postBackendStatus();
      });
      break;
    case 'startReferenceCapture':
      tracker.startReferenceCapture(msg.frames);
      break;
    case 'syncTurnState':
      tracker.syncWithTurnState(msg.dartsInTurn, msg.turnComplete, msg.adoptLiveAsRef);
      break;
    case 'resetTurn':
      tracker.resetForNextTurn(msg.recaptureIfAvailable);
      break;
    case 'notifyAcoustic':
      tracker.notifyAcousticImpact();
      break;
    case 'requestDiagnostic': {
      const diagBuf = copyDiagnosticBuffer(tracker.getLastDiagnosticRGBA());
      workerScope.postMessage({ type: 'diagnosticRGBA', diagRGBA: diagBuf }, [diagBuf]);
      break;
    }
    case 'requestBeforeAfter': {
      const snap = tracker.getLastBeforeAfter();
      if (!snap) {
        workerScope.postMessage({
          type: 'beforeAfterSnapshot',
          requestId: msg.requestId,
          beforeRGB: null,
          afterRGB: null,
          parallaxDir: null,
          perspectiveSkew: 0,
        });
        break;
      }
      const beforeCopy = new Float32Array(snap.beforeRGB);
      const afterCopy = new Float32Array(snap.afterRGB);
      workerScope.postMessage(
        {
          type: 'beforeAfterSnapshot',
          requestId: msg.requestId,
          beforeRGB: beforeCopy.buffer,
          afterRGB: afterCopy.buffer,
          parallaxDir: snap.parallaxDir,
          perspectiveSkew: snap.perspectiveSkew,
        },
        [beforeCopy.buffer, afterCopy.buffer]
      );
      break;
    }
    case 'processRoiFrame':
      void handleFrame(msg.payload);
      break;
  }
};

// Emit initial backend status immediately so UI never displays stale state
postBackendStatus();
