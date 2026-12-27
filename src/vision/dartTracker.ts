import { type Point2D, WARP_SIZE } from './boardGeometry';
import {
  DEFAULT_DETECTION_CONFIG,
  type DetectionConfig,
  type ForegroundAnalysis,
  FrameStacker,
  type RoomLightingMetrics,
  analyzeDartDifference,
  buildAutoCalibratedConfig,
  computeMotionEnergy,
  renderDiagnosticOverlay,
} from './shadowInvariant';
import { type DartDetection, locateDartTip } from './tipLocator';

export type TrackerState =
  | 'NEEDS_REFERENCE'
  | 'CALIBRATING_REF'
  | 'IDLE_READY'
  | 'MOTION'
  | 'STABILIZING'
  | 'WAIT_PULLOUT';

export interface TrackerTelemetry {
  state: TrackerState;
  motionEnergy: number;
  dartCountOnBoard: number;
  lighting: RoomLightingMetrics;
  lastShadowPixelsRejected: number;
  lastConfidence: number;
  acousticArmed: boolean;
  lastAcousticSpikeMs: number;
  perspectiveSkew: number;
}

export interface TrackerCallbacks {
  onDartDetected: (detection: DartDetection, diagnosticRGBA: Uint8ClampedArray) => void;
  onPulloutDetected: () => void;
  onReferenceCaptured: (metrics: RoomLightingMetrics, tunedConfig: DetectionConfig) => void;
  onTelemetry?: (telemetry: TrackerTelemetry) => void;
}

const N_PIXELS = WARP_SIZE * WARP_SIZE;

/**
 * Stateful real-time multi-dart tracker for a tripod-mounted phone camera.
 */
export class DartVisionTracker {
  private state: TrackerState = 'NEEDS_REFERENCE';
  private emptyBoardRef: Float32Array | null = null;
  private currentStepRef: Float32Array | null = null;
  private prevLiveFrame: Float32Array | null = null;

  private stacker = new FrameStacker();
  private calmFramesCount = 0;
  private motionFramesCount = 0;
  private dartCountOnBoard = 0;
  private lastDartTimestamp = 0;
  private lastAcousticImpactAt = 0;
  private acousticArmed = false;

  private lighting: RoomLightingMetrics = {
    meanLuma: 110,
    noiseSigma: 3.0,
    isLowLight: false,
    sideGradientRatio: 1.05,
    qualityScore: 85,
    statusLabel: 'Dobre',
    recommendedProfile: 'Dobre · stacking 6 kl.',
  };

  private lastShadowPixelsRejected = 0;
  private lastConfidence = 0;
  private lastAnalysis: ForegroundAnalysis | null = null;
  private lastDiagnosticRGBA = new Uint8ClampedArray(N_PIXELS * 4);

  private config: DetectionConfig = { ...DEFAULT_DETECTION_CONFIG };
  private ringScale = 1.0;
  private parallaxDir: Point2D | null = null;
  private perspectiveSkew = 0;
  private autoPulloutEnabled = true;
  private refTargetFrames = 10;

  private callbacks: TrackerCallbacks;

  constructor(callbacks: TrackerCallbacks) {
    this.callbacks = callbacks;
  }

  updateConfig(partial: Partial<DetectionConfig>): void {
    this.config = { ...this.config, ...partial };
  }

  setGeometryContext(
    ringScale: number,
    parallaxDir: Point2D | null,
    perspectiveSkew = 0
  ): void {
    this.ringScale = ringScale;
    this.parallaxDir = parallaxDir;
    this.perspectiveSkew = perspectiveSkew;
  }

  setAutoPullout(enabled: boolean): void {
    this.autoPulloutEnabled = enabled;
  }

  setAcousticArmed(armed: boolean): void {
    this.acousticArmed = armed;
  }

  /** Called by AcousticImpactDetector when a sharp sisal thud is heard */
  notifyAcousticImpact(): void {
    this.lastAcousticImpactAt = performance.now();
    if (this.state === 'IDLE_READY' && this.dartCountOnBoard < 3) {
      this.state = 'MOTION';
      this.motionFramesCount = 1;
      this.calmFramesCount = 0;
    }
  }

  /** Capture a fresh stacked empty-board reference & auto-tune CV for current room lighting/shadows */
  startReferenceCapture(frames = 12): void {
    this.stacker.reset();
    this.refTargetFrames = Math.max(6, frames);
    this.state = 'CALIBRATING_REF';
    this.dartCountOnBoard = 0;
    this.calmFramesCount = 0;
    this.motionFramesCount = 0;
  }

  /** Directly install a pre-captured reference (used by simulator & tests) and auto-tune config */
  setReferenceDirectly(refRGB: Float32Array, metrics?: RoomLightingMetrics): void {
    this.emptyBoardRef = new Float32Array(refRGB);
    this.currentStepRef = new Float32Array(refRGB);
    this.prevLiveFrame = new Float32Array(refRGB);
    this.dartCountOnBoard = 0;
    this.state = 'IDLE_READY';
    if (metrics) {
      this.lighting = metrics;
      this.config = buildAutoCalibratedConfig(metrics);
    }
    this.callbacks.onReferenceCaptured(this.lighting, { ...this.config });
  }

  /** Reset turn state (e.g. player tapped Next Player / Undo / Clear) */
  resetForNextTurn(recaptureIfAvailable = false): void {
    this.dartCountOnBoard = 0;
    if (recaptureIfAvailable) {
      this.startReferenceCapture();
      return;
    }
    if (this.emptyBoardRef) {
      this.currentStepRef = new Float32Array(this.emptyBoardRef);
      this.state = 'IDLE_READY';
    } else {
      this.state = 'NEEDS_REFERENCE';
    }
  }

  getState(): TrackerState {
    return this.state;
  }

  getLastAnalysis(): ForegroundAnalysis | null {
    return this.lastAnalysis;
  }

  getLastDiagnosticRGBA(): Uint8ClampedArray {
    return this.lastDiagnosticRGBA;
  }

  getLightingMetrics(): RoomLightingMetrics {
    return this.lighting;
  }

  /**
   * Process one canonical 440x440 RGB frame from the live camera or simulator.
   */
  processCanonicalFrame(currRGB: Float32Array, nowMs = performance.now()): void {
    // 1. Reference capture phase: stack N frames and auto-calibrate CV for exact room conditions!
    if (this.state === 'CALIBRATING_REF') {
      this.stacker.addFrame(currRGB);
      if (this.stacker.frameCount >= this.refTargetFrames) {
        const { rgb, metrics } = this.stacker.finalize();
        this.emptyBoardRef = rgb;
        this.currentStepRef = new Float32Array(rgb);
        this.prevLiveFrame = new Float32Array(currRGB);
        this.lighting = metrics;
        this.config = buildAutoCalibratedConfig(metrics);
        this.state = 'IDLE_READY';
        this.callbacks.onReferenceCaptured(metrics, { ...this.config });
      }
      this.emitTelemetry(0, nowMs);
      return;
    }

    if (this.state === 'NEEDS_REFERENCE' || !this.emptyBoardRef || !this.currentStepRef) {
      this.prevLiveFrame = new Float32Array(currRGB);
      this.emitTelemetry(0, nowMs);
      return;
    }

    // 2. Measure frame-to-frame motion energy
    const motion = this.prevLiveFrame
      ? computeMotionEnergy(this.prevLiveFrame, currRGB)
      : { meanAbsDiff: 0, changedFraction: 0 };

    if (!this.prevLiveFrame) this.prevLiveFrame = new Float32Array(currRGB.length);
    this.prevLiveFrame.set(currRGB);

    const motionThresh = Math.max(3.2, this.lighting.noiseSigma * 0.85);
    const calmThresh = Math.max(2.2, this.lighting.noiseSigma * 0.60);
    const isMoving = motion.meanAbsDiff > motionThresh || motion.changedFraction > 0.022;

    // 3. State transitions (with anti-deadlock watchdog & continuous AWB drift tracking)
    if (this.state === 'IDLE_READY' || this.state === 'WAIT_PULLOUT') {
      if (isMoving) {
        this.state = 'MOTION';
        this.motionFramesCount = 1;
        this.calmFramesCount = 0;
        this.stacker.reset();
      } else {
        // Gentle EMA ambient adaptation when completely calm:
        // tracks iPhone AWB color shifts & slow room lighting changes without erasing stuck darts!
        const alpha = 0.012;
        const invAlpha = 1 - alpha;
        const len = this.currentStepRef.length;
        if (this.dartCountOnBoard === 0) {
          for (let i = 0; i < len; i++) {
            const v = this.emptyBoardRef[i] * invAlpha + currRGB[i] * alpha;
            this.emptyBoardRef[i] = v;
            this.currentStepRef[i] = v;
          }
        } else if (this.state === 'IDLE_READY') {
          for (let i = 0; i < len; i++) {
            this.currentStepRef[i] = this.currentStepRef[i] * invAlpha + currRGB[i] * alpha;
          }
        }
      }
    } else if (this.state === 'MOTION') {
      if (isMoving) {
        this.motionFramesCount++;
        this.calmFramesCount = 0;
        // Anti-deadlock watchdog: if subtle camera shimmer keeps firing for >25 frames (~1.8s)
        // without heavy occlusion (hand in front of board), force stabilization so we NEVER freeze!
        if (this.motionFramesCount > 25 && motion.changedFraction < 0.14) {
          this.state = 'STABILIZING';
          this.stacker.reset();
          this.stacker.addFrame(currRGB);
        }
      } else if (motion.meanAbsDiff <= calmThresh) {
        this.calmFramesCount++;
        if (this.calmFramesCount >= 4) {
          this.state = 'STABILIZING';
          this.stacker.reset();
          this.stacker.addFrame(currRGB);
        }
      }
    } else if (this.state === 'STABILIZING') {
      if (isMoving && motion.changedFraction > 0.04) {
        this.state = 'MOTION';
        this.motionFramesCount = 1;
        this.calmFramesCount = 0;
        this.stacker.reset();
      } else {
        this.stacker.addFrame(currRGB);
        const targetStack = this.config.stackedFrames ?? (this.lighting.isLowLight ? 10 : 6);
        if (this.stacker.frameCount >= targetStack) {
          const { rgb: settledRGB } = this.stacker.finalize();
          this.config.stackedFrames = targetStack;
          this.evaluateSettledFrame(settledRGB, nowMs);
        }
      }
    }

    this.emitTelemetry(motion.meanAbsDiff, nowMs);
  }

  /**
   * Direct one-shot evaluation on a clean/stacked frame (also used by simulator & manual trigger).
   */
  evaluateSettledFrame(settledRGB: Float32Array, nowMs = performance.now()): DartDetection | null {
    if (!this.emptyBoardRef || !this.currentStepRef) return null;

    // A. First check if darts were PULLED OUT (if there were darts on the board)
    if (this.dartCountOnBoard > 0 && this.autoPulloutEnabled) {
      const vsEmpty = analyzeDartDifference(settledRGB, this.emptyBoardRef, this.config);
      let activePixels = 0;
      for (let i = 0; i < vsEmpty.confidence.length; i++) {
        if (vsEmpty.confidence[i] >= 0.36) activePixels++;
      }
      const remainingDart =
        activePixels >= 50
          ? locateDartTip(vsEmpty, {
              ringScale: this.ringScale,
              parallaxDir: this.parallaxDir,
              perspectiveSkew: this.perspectiveSkew,
              confidenceThreshold: 0.38,
            })
          : null;
      if (activePixels < 320 && remainingDart === null) {
        this.dartCountOnBoard = 0;
        this.currentStepRef = new Float32Array(settledRGB);
        this.emptyBoardRef = new Float32Array(settledRGB);
        this.state = 'IDLE_READY';
        this.lastAnalysis = vsEmpty;
        this.lastShadowPixelsRejected = vsEmpty.shadowPixelsRejected;
        renderDiagnosticOverlay(settledRGB, vsEmpty, this.lastDiagnosticRGBA);
        this.emitTelemetry(0, nowMs);
        this.callbacks.onPulloutDetected();
        return null;
      }
    }

    if (this.dartCountOnBoard >= 3) {
      this.state = 'WAIT_PULLOUT';
      this.emitTelemetry(0, nowMs);
      return null;
    }

    if (nowMs - this.lastDartTimestamp < 420) {
      this.state = this.dartCountOnBoard >= 3 ? 'WAIT_PULLOUT' : 'IDLE_READY';
      this.emitTelemetry(0, nowMs);
      return null;
    }

    // B. Run 4-channel shadow-invariant analysis against currentStepRef (previous board state!)
    const analysis = analyzeDartDifference(settledRGB, this.currentStepRef, this.config);
    this.lastAnalysis = analysis;
    this.lastShadowPixelsRejected = analysis.shadowPixelsRejected;
    renderDiagnosticOverlay(settledRGB, analysis, this.lastDiagnosticRGBA);

    const recentAcoustic = this.acousticArmed && nowMs - this.lastAcousticImpactAt < 2200;
    const confThresh = recentAcoustic ? 0.34 : 0.38;

    const detection = locateDartTip(analysis, {
      ringScale: this.ringScale,
      parallaxDir: this.parallaxDir,
      perspectiveSkew: this.perspectiveSkew,
      confidenceThreshold: confThresh,
    });

    if (detection) {
      this.dartCountOnBoard++;
      this.lastDartTimestamp = nowMs;
      this.lastConfidence = detection.confidence;
      this.currentStepRef = new Float32Array(settledRGB);
      this.state = this.dartCountOnBoard >= 3 ? 'WAIT_PULLOUT' : 'IDLE_READY';
      this.emitTelemetry(0, nowMs);
      this.callbacks.onDartDetected(detection, this.lastDiagnosticRGBA);
      return detection;
    }

    // No valid dart found! If it was a room light change / shadow shift / AWB jump with no dart,
    // smoothly adapt currentStepRef so the camera immediately recovers for the next real throw!
    let changedPx = 0;
    for (let i = 0; i < analysis.confidence.length; i++) {
      if (analysis.confidence[i] >= 0.34) changedPx++;
    }
    if (changedPx < 240 || changedPx > 14000) {
      for (let i = 0; i < this.currentStepRef.length; i++) {
        this.currentStepRef[i] = this.currentStepRef[i] * 0.4 + settledRGB[i] * 0.6;
        if (this.dartCountOnBoard === 0) {
          this.emptyBoardRef[i] = this.currentStepRef[i];
        }
      }
    }

    this.state = this.dartCountOnBoard >= 3 ? 'WAIT_PULLOUT' : 'IDLE_READY';
    this.emitTelemetry(0, nowMs);
    return null;
  }

  private emitTelemetry(motionEnergy: number, nowMs: number): void {
    if (!this.callbacks.onTelemetry) return;
    this.callbacks.onTelemetry({
      state: this.state,
      motionEnergy,
      dartCountOnBoard: this.dartCountOnBoard,
      lighting: this.lighting,
      lastShadowPixelsRejected: this.lastShadowPixelsRejected,
      lastConfidence: this.lastConfidence,
      acousticArmed: this.acousticArmed,
      lastAcousticSpikeMs:
        this.lastAcousticImpactAt > 0 ? Math.round(nowMs - this.lastAcousticImpactAt) : -1,
      perspectiveSkew: this.perspectiveSkew,
    });
  }
}
