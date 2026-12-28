import { WARP_SIZE } from './boardGeometry';
import { type BeforeAfterSnapshot, DartVisionTracker, type TrackerTelemetry } from './dartTracker';
import type { BackendPreference, BackendStatus } from './detectorBackend';
import { warpFrameToCanonicalRGB } from './homography';
import type { DetectionConfig, RoomLightingMetrics } from './shadowInvariant';
import type { DartDetection } from './tipLocator';
import type {
  WorkerConfigurePayload,
  WorkerFramePayload,
  WorkerOutboundMessage,
} from './visionWorker';

export interface VisionWorkerCallbacks {
  onDartDetected: (detection: DartDetection, diagRGBA: Uint8ClampedArray) => void;
  onPulloutDetected: () => void;
  onReferenceCaptured: (metrics: RoomLightingMetrics, tunedConfig: DetectionConfig) => void;
  onTelemetry?: (telemetry: TrackerTelemetry) => void;
  onPreviewFrame?: (previewRGBA: Uint8ClampedArray) => void;
  onDiagnosticRGBA?: (diagRGBA: Uint8ClampedArray) => void;
  onBackendStatus?: (status: BackendStatus) => void;
}

/**
 * Main-thread client for visionWorker.ts with:
 *  - Drop-oldest frame policy (never builds a laggy backlog during rapid throws).
 *  - Automatic synchronous fallback when Worker is unavailable or errors out.
 *  - Hybrid ONNX/Heuristic backend control messages.
 */
export class VisionWorkerClient {
  private worker: Worker | null = null;
  private fallbackTracker: DartVisionTracker | null = null;
  private fallbackWarpRGB: Float32Array | null = null;
  private callbacks: VisionWorkerCallbacks;

  private busy = false;
  private pendingFrame: WorkerFramePayload | null = null;
  private _wantsHighRes = true;
  private nextReqId = 1;
  private snapshotResolvers = new Map<number, (snap: BeforeAfterSnapshot | null) => void>();
  private disposed = false;

  constructor(callbacks: VisionWorkerCallbacks) {
    this.callbacks = callbacks;
    this.initWorker();
  }

  private initWorker(): void {
    if (typeof Worker === 'undefined') {
      this.enableFallback();
      return;
    }
    try {
      const worker = new Worker(new URL('./visionWorker.ts', import.meta.url), {
        type: 'module',
      });
      worker.onmessage = (ev: MessageEvent<WorkerOutboundMessage>) => {
        this.handleWorkerMessage(ev.data);
      };
      worker.onerror = () => {
        if (!this.disposed && !this.fallbackTracker) {
          this.worker?.terminate();
          this.worker = null;
          this.busy = false;
          this.pendingFrame = null;
          this.enableFallback();
        }
      };
      this.worker = worker;
    } catch {
      this.enableFallback();
    }
  }

  private enableFallback(): void {
    if (this.fallbackTracker) return;
    this.fallbackWarpRGB = new Float32Array(WARP_SIZE * WARP_SIZE * 3);
    this.fallbackTracker = new DartVisionTracker({
      onDartDetected: (det, diag) => this.callbacks.onDartDetected(det, diag),
      onPulloutDetected: () => this.callbacks.onPulloutDetected(),
      onReferenceCaptured: (m, c) => this.callbacks.onReferenceCaptured(m, c),
      onTelemetry: (tel) => {
        this._wantsHighRes = Boolean(tel.wantsHighRes);
        this.callbacks.onTelemetry?.(tel);
      },
    });
    this.callbacks.onBackendStatus?.({
      preference: 'auto',
      activeBackend: 'heuristic',
      onnxReady: false,
      provider: null,
      modelName: null,
      statusText: 'Tryb awaryjny bez Workera — aktywna Heurystyka High-Res',
    });
  }

  private handleWorkerMessage(msg: WorkerOutboundMessage): void {
    if (this.disposed || !msg) return;
    switch (msg.type) {
      case 'frameDone': {
        this.busy = false;
        this._wantsHighRes = msg.wantsHighRes;
        this.callbacks.onTelemetry?.(msg.telemetry);
        if (msg.previewRGBA) {
          this.callbacks.onPreviewFrame?.(new Uint8ClampedArray(msg.previewRGBA));
        }
        // Dispatch latest pending frame (drop-oldest policy)
        if (this.pendingFrame) {
          const next = this.pendingFrame;
          this.pendingFrame = null;
          this.sendFrameToWorker(next);
        }
        break;
      }
      case 'dartDetected':
        this.callbacks.onDartDetected(msg.detection, new Uint8ClampedArray(msg.diagRGBA));
        break;
      case 'pulloutDetected':
        this.callbacks.onPulloutDetected();
        break;
      case 'referenceCaptured':
        this.callbacks.onReferenceCaptured(msg.metrics, msg.tunedConfig);
        break;
      case 'diagnosticRGBA':
        this.callbacks.onDiagnosticRGBA?.(new Uint8ClampedArray(msg.diagRGBA));
        break;
      case 'backendStatus':
        this.callbacks.onBackendStatus?.(msg.status);
        break;
      case 'beforeAfterSnapshot': {
        const resolver = this.snapshotResolvers.get(msg.requestId);
        if (resolver) {
          this.snapshotResolvers.delete(msg.requestId);
          if (msg.beforeRGB && msg.afterRGB) {
            resolver({
              beforeRGB: new Float32Array(msg.beforeRGB),
              afterRGB: new Float32Array(msg.afterRGB),
              parallaxDir: msg.parallaxDir,
              perspectiveSkew: msg.perspectiveSkew,
            });
          } else {
            resolver(null);
          }
        }
        break;
      }
    }
  }

  private sendFrameToWorker(payload: WorkerFramePayload): void {
    if (!this.worker) return;
    this.busy = true;
    this.worker.postMessage({ type: 'processRoiFrame', payload }, [payload.rgbaBuffer]);
  }

  wantsHighRes(): boolean {
    return this.fallbackTracker ? this.fallbackTracker.wantsHighResFrame() : this._wantsHighRes;
  }

  configure(payload: WorkerConfigurePayload): void {
    if (this.worker) {
      this.worker.postMessage({ type: 'configure', payload });
    } else if (this.fallbackTracker) {
      if (typeof payload.ringScale === 'number') {
        this.fallbackTracker.setGeometryContext(
          payload.ringScale,
          payload.parallaxDir ?? null,
          payload.perspectiveSkew ?? 0
        );
      }
      if (payload.config) this.fallbackTracker.updateConfig(payload.config);
      if (typeof payload.autoPullout === 'boolean') {
        this.fallbackTracker.setAutoPullout(payload.autoPullout);
      }
      if (typeof payload.acousticArmed === 'boolean') {
        this.fallbackTracker.setAcousticArmed(payload.acousticArmed);
      }
    }
  }

  setBackendPreference(preference: BackendPreference): void {
    if (this.worker) {
      this.worker.postMessage({ type: 'setBackendPreference', preference });
    }
  }

  loadOnnxModel(name: string, buffer: ArrayBuffer): void {
    if (!this.worker) return;
    const copy = buffer.slice(0);
    // Compute absolute URL to ./ort/ relative to current document (works with GitHub Pages /dartvision/)
    const wasmBasePath =
      typeof window !== 'undefined' ? new URL('./ort/', window.location.href).href : './ort/';
    this.worker.postMessage({ type: 'loadOnnxModel', name, buffer: copy, wasmBasePath }, [copy]);
  }

  unloadOnnxModel(): void {
    if (this.worker) {
      this.worker.postMessage({ type: 'unloadOnnxModel' });
    }
  }

  startReferenceCapture(frames = 10): void {
    this._wantsHighRes = true;
    if (this.worker) {
      this.worker.postMessage({ type: 'startReferenceCapture', frames });
    } else {
      this.fallbackTracker?.startReferenceCapture(frames);
    }
  }

  syncTurnState(dartsInTurn: number, turnComplete: boolean, adoptLiveAsRef = false): void {
    if (this.worker) {
      this.worker.postMessage({
        type: 'syncTurnState',
        dartsInTurn,
        turnComplete,
        adoptLiveAsRef,
      });
    } else {
      this.fallbackTracker?.syncWithTurnState(dartsInTurn, turnComplete, adoptLiveAsRef);
    }
  }

  resetTurn(recaptureIfAvailable = false): void {
    if (this.worker) {
      this.worker.postMessage({ type: 'resetTurn', recaptureIfAvailable });
    } else {
      this.fallbackTracker?.resetForNextTurn(recaptureIfAvailable);
    }
  }

  notifyAcousticImpact(): void {
    if (this.worker) {
      this.worker.postMessage({ type: 'notifyAcoustic' });
    } else {
      this.fallbackTracker?.notifyAcousticImpact();
    }
  }

  requestDiagnostic(): void {
    if (this.worker) {
      this.worker.postMessage({ type: 'requestDiagnostic' });
    } else if (this.fallbackTracker) {
      this.callbacks.onDiagnosticRGBA?.(this.fallbackTracker.getLastDiagnosticRGBA());
    }
  }

  requestBeforeAfter(): Promise<BeforeAfterSnapshot | null> {
    if (this.fallbackTracker) {
      return Promise.resolve(this.fallbackTracker.getLastBeforeAfter());
    }
    if (!this.worker) return Promise.resolve(null);
    const requestId = this.nextReqId++;
    return new Promise((resolve) => {
      const timer = globalThis.setTimeout(() => {
        if (this.snapshotResolvers.delete(requestId)) resolve(null);
      }, 1500);
      this.snapshotResolvers.set(requestId, (snap) => {
        globalThis.clearTimeout(timer);
        resolve(snap);
      });
      this.worker?.postMessage({ type: 'requestBeforeAfter', requestId });
    });
  }

  /**
   * Submit a frame (either low-res motion frame or full-res cropped board ROI).
   * If the worker is busy, any older pending frame is dropped in favor of this newest frame.
   */
  submitFrame(payload: WorkerFramePayload): void {
    if (this.disposed) return;

    if (this.worker) {
      if (this.busy) {
        this.pendingFrame = payload;
      } else {
        this.sendFrameToWorker(payload);
      }
      return;
    }

    if (this.fallbackTracker && this.fallbackWarpRGB) {
      const rgba = new Uint8ClampedArray(payload.rgbaBuffer);
      warpFrameToCanonicalRGB(
        rgba,
        payload.srcW,
        payload.srcH,
        payload.roiCanonicalToSrc,
        this.fallbackWarpRGB
      );
      this.fallbackTracker.processCanonicalFrame(
        this.fallbackWarpRGB,
        payload.nowMs,
        payload.isHighRes
      );
      this._wantsHighRes = this.fallbackTracker.wantsHighResFrame();
      if (payload.wantPreview) {
        const n = WARP_SIZE * WARP_SIZE;
        const preview = new Uint8ClampedArray(n * 4);
        for (let p = 0; p < n; p++) {
          const s = p * 3;
          const d = p * 4;
          preview[d] = this.fallbackWarpRGB[s];
          preview[d + 1] = this.fallbackWarpRGB[s + 1];
          preview[d + 2] = this.fallbackWarpRGB[s + 2];
          preview[d + 3] = 255;
        }
        this.callbacks.onPreviewFrame?.(preview);
      }
    }
  }

  dispose(): void {
    this.disposed = true;
    this.pendingFrame = null;
    for (const resolve of this.snapshotResolvers.values()) resolve(null);
    this.snapshotResolvers.clear();
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.fallbackTracker = null;
  }
}
