import { type Point2D, WARP_SIZE } from './boardGeometry';
import { computeMedianConsensus } from './multiFrameVoter';
import {
  DEFAULT_DETECTION_CONFIG,
  type DetectionConfig,
  type ForegroundAnalysis,
  FrameStacker,
  type RoomLightingMetrics,
  SCORING_ROI_MASK,
  alignFrameToRef,
  analyzeDartDifference,
  buildAutoCalibratedConfig,
  computeMotionEnergy,
  renderDiagnosticOverlay,
} from './shadowInvariant';
import { type DartDetection, locateDartsInFrame } from './tipLocator';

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
  lastWireDistanceMm?: number;
  wantsHighRes?: boolean;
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

export interface BeforeAfterSnapshot {
  beforeRGB: Float32Array;
  afterRGB: Float32Array;
  parallaxDir: Point2D | null;
  perspectiveSkew: number;
}

const N_PIXELS = WARP_SIZE * WARP_SIZE;

/**
 * Stateful real-time multi-dart tracker for a tripod-mounted phone camera.
 * Supports slow, normal, and rapid-fire throwing tempos (including 2-3 darts arriving
 * in the same settle window) and reliable automatic dart-pullout detection.
 */
export class DartVisionTracker {
  private state: TrackerState = 'NEEDS_REFERENCE';
  private emptyBoardRef: Float32Array | null = null;
  private currentStepRef: Float32Array | null = null;
  private prevLiveFrame: Float32Array | null = null;
  private prevLiveIsHighRes: boolean | null = null;
  private settleFrames: Float32Array[] = [];
  private stackAnchorFrame: Float32Array | null = null;
  private lastBeforeRef: Float32Array | null = null;
  private lastSettledRGB: Float32Array | null = null;
  private deferEval = false;
  private pendingEval: { frames: Float32Array[]; settledRGB: Float32Array; nowMs: number } | null = null;

  private stacker = new FrameStacker();
  private calmFramesCount = 0;
  private motionFramesCount = 0;
  private motionTriggerStreak = 0;
  private waitPulloutCalmTicks = 0;
  private midTurnCleanStreak = 0;
  private idleLightingTicks = 0;
  private hadLargeMotion = false;
  private dartCountOnBoard = 0;
  private knownTipsInTurn: Point2D[] = [];
  private turnLockedComplete = false;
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
    recommendedProfile: 'Dobre · stacking 3 kl.',
  };

  private lastShadowPixelsRejected = 0;
  private lastConfidence = 0;
  private lastWireDistanceMm: number | undefined = undefined;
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
    if (this.state === 'IDLE_READY' && !this.turnLockedComplete && this.dartCountOnBoard < 3) {
      this.state = 'MOTION';
      this.motionFramesCount = 1;
      this.calmFramesCount = 0;
      this.motionTriggerStreak = 0;
    }
  }

  /** Capture a fresh stacked empty-board reference & auto-tune CV for current room lighting/shadows */
  startReferenceCapture(frames = 10): void {
    this.stacker.reset();
    this.refTargetFrames = Math.max(5, frames);
    this.state = 'CALIBRATING_REF';
    this.dartCountOnBoard = 0;
    this.knownTipsInTurn = [];
    this.turnLockedComplete = false;
    this.hadLargeMotion = false;
    this.waitPulloutCalmTicks = 0;
    this.midTurnCleanStreak = 0;
    this.calmFramesCount = 0;
    this.motionFramesCount = 0;
    this.motionTriggerStreak = 0;
    this.prevLiveIsHighRes = null;
    this.stackAnchorFrame = null;
  }

  /** Directly install a pre-captured reference (used by simulator & tests) and auto-tune config */
  setReferenceDirectly(refRGB: Float32Array, metrics?: RoomLightingMetrics): void {
    this.emptyBoardRef = new Float32Array(refRGB);
    this.currentStepRef = new Float32Array(refRGB);
    this.prevLiveFrame = new Float32Array(refRGB);
    this.prevLiveIsHighRes = null;
    this.dartCountOnBoard = 0;
    this.knownTipsInTurn = [];
    this.turnLockedComplete = false;
    this.hadLargeMotion = false;
    this.waitPulloutCalmTicks = 0;
    this.midTurnCleanStreak = 0;
    this.motionTriggerStreak = 0;
    this.stackAnchorFrame = null;
    this.state = 'IDLE_READY';
    if (metrics) {
      this.lighting = metrics;
      this.config = buildAutoCalibratedConfig(metrics);
    }
    this.callbacks.onReferenceCaptured(this.lighting, { ...this.config });
  }

  /**
   * Synchronize tracker state with the match scoreboard (called on Undo, Manual Edit, Bust, Leg Won).
   * Prevents the tracker from ever getting stuck in WAIT_PULLOUT when darts were undone or cleared!
   */
  syncWithTurnState(
    dartsInTurn: number,
    turnComplete: boolean,
    adoptLiveAsRef = false
  ): void {
    this.dartCountOnBoard = Math.max(0, Math.min(3, dartsInTurn));
    this.knownTipsInTurn = this.knownTipsInTurn.slice(0, this.dartCountOnBoard);
    this.turnLockedComplete = turnComplete;
    this.calmFramesCount = 0;
    this.motionFramesCount = 0;
    this.motionTriggerStreak = 0;
    this.waitPulloutCalmTicks = 0;
    this.midTurnCleanStreak = 0;
    this.stackAnchorFrame = null;
    this.stacker.reset();

    if (this.state === 'NEEDS_REFERENCE' || this.state === 'CALIBRATING_REF') {
      return;
    }

    if (adoptLiveAsRef && this.prevLiveFrame) {
      this.currentStepRef = new Float32Array(this.prevLiveFrame);
      if (this.dartCountOnBoard === 0) {
        this.emptyBoardRef = new Float32Array(this.prevLiveFrame);
        this.hadLargeMotion = false;
      }
    } else if (this.dartCountOnBoard === 0 && this.emptyBoardRef) {
      this.currentStepRef = new Float32Array(this.emptyBoardRef);
      this.hadLargeMotion = false;
    }

    if (turnComplete || this.dartCountOnBoard >= 3) {
      this.state = 'WAIT_PULLOUT';
    } else if (this.emptyBoardRef) {
      this.state = 'IDLE_READY';
    } else {
      this.state = 'NEEDS_REFERENCE';
    }
    this.emitTelemetry(0, performance.now());
  }

  /** Reset turn state (e.g. player tapped Next Player / Clear) */
  resetForNextTurn(recaptureIfAvailable = false): void {
    this.dartCountOnBoard = 0;
    this.knownTipsInTurn = [];
    this.turnLockedComplete = false;
    this.hadLargeMotion = false;
    this.waitPulloutCalmTicks = 0;
    this.midTurnCleanStreak = 0;
    this.calmFramesCount = 0;
    this.motionFramesCount = 0;
    this.motionTriggerStreak = 0;
    this.stackAnchorFrame = null;
    this.stacker.reset();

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
    this.emitTelemetry(0, performance.now());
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

  wantsHighResFrame(): boolean {
    return (
      this.state === 'CALIBRATING_REF' ||
      this.state === 'STABILIZING' ||
      (this.state === 'WAIT_PULLOUT' && this.waitPulloutCalmTicks >= 16)
    );
  }

  getLastBeforeAfter(): BeforeAfterSnapshot | null {
    if (!this.lastBeforeRef || !this.lastSettledRGB) return null;
    return {
      beforeRGB: this.lastBeforeRef,
      afterRGB: this.lastSettledRGB,
      parallaxDir: this.parallaxDir,
      perspectiveSkew: this.perspectiveSkew,
    };
  }

  setDeferEvaluation(defer: boolean): void {
    this.deferEval = defer;
    if (!defer) this.pendingEval = null;
  }

  consumePendingEvaluation(): { frames: Float32Array[]; settledRGB: Float32Array; nowMs: number } | null {
    const p = this.pendingEval;
    this.pendingEval = null;
    return p;
  }

  /**
   * Process one canonical 440x440 RGB frame from the live camera or simulator.
   * Pass `isHighRes=false` for low-res 384px motion-watch frames so transitions between
   * low-res and 1080p ROI never trigger false "Wykryto ruch..." loops or blur the 1080p ref.
   */
  processCanonicalFrame(
    currRGB: Float32Array,
    nowMs = performance.now(),
    isHighRes = true
  ): void {
    // 1. Reference capture phase: stack N frames and auto-calibrate CV for exact room conditions!
    if (this.state === 'CALIBRATING_REF') {
      this.stacker.addFrame(currRGB);
      if (this.stacker.frameCount >= this.refTargetFrames) {
        const { rgb, metrics } = this.stacker.finalize();
        this.emptyBoardRef = rgb;
        this.currentStepRef = new Float32Array(rgb);
        this.prevLiveFrame = new Float32Array(currRGB);
        this.prevLiveIsHighRes = isHighRes;
        this.motionTriggerStreak = 0;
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
      this.prevLiveIsHighRes = isHighRes;
      this.emitTelemetry(0, nowMs);
      return;
    }

    // 1B. Resolution-switch guard (Dual-Resolution 384p <-> 1080p ROI):
    // NEVER compute motion energy between a blurry 384p frame and a sharp 1080p ROI crop!
    // Doing so lights up every wire/number ring and traps the tracker in an infinite MOTION blink loop.
    const resChanged = this.prevLiveIsHighRes !== null && this.prevLiveIsHighRes !== isHighRes;
    if (resChanged) {
      if (!this.prevLiveFrame) this.prevLiveFrame = new Float32Array(currRGB.length);
      this.prevLiveFrame.set(currRGB);
      this.prevLiveIsHighRes = isHighRes;
      this.motionTriggerStreak = 0;

      // When entering STABILIZING and the FIRST crisp 1080p frame arrives,
      // discard the previous low-res entry frame and start a pure 1080p stack!
      if (this.state === 'STABILIZING' && isHighRes) {
        this.stacker.reset();
        const { aligned } = alignFrameToRef(currRGB, this.currentStepRef);
        this.stackAnchorFrame = new Float32Array(aligned);
        this.settleFrames = [new Float32Array(aligned)];
        this.stacker.addFrame(aligned);
      }

      this.emitTelemetry(0, nowMs);
      return;
    }

    // 2. Measure frame-to-frame motion energy with adaptive noiseSigma threshold
    const motion = this.prevLiveFrame
      ? computeMotionEnergy(this.prevLiveFrame, currRGB, this.lighting.noiseSigma)
      : { meanAbsDiff: 0, changedFraction: 0 };

    if (!this.prevLiveFrame) this.prevLiveFrame = new Float32Array(currRGB.length);
    this.prevLiveFrame.set(currRGB);
    this.prevLiveIsHighRes = isHighRes;

    const motionThresh = Math.max(3.4, this.lighting.noiseSigma * 0.9);
    const calmThresh = Math.max(2.5, this.lighting.noiseSigma * 0.68);
    const isMoving = motion.meanAbsDiff > motionThresh || motion.changedFraction > 0.022;
    const immediateMotion =
      motion.changedFraction > 0.022 || motion.meanAbsDiff > motionThresh * 1.35;

    // Track large hand/arm occlusion when darts are on the board (strong signal of dart pullout)
    if ((this.dartCountOnBoard > 0 || this.turnLockedComplete) && motion.changedFraction > 0.085) {
      this.hadLargeMotion = true;
    }

    // 3. Multi-Tempo State Transitions (with impact settle & aligned stacking)
    const requiredCalmFrames = this.lighting.isLowLight ? 4 : 3;

    if (this.state === 'IDLE_READY' || this.state === 'WAIT_PULLOUT') {
      if (isMoving) {
        this.motionTriggerStreak++;
        // Real darts / hand motion trigger immediately; borderline meanAbsDiff shimmer requires 2 frames
        if (immediateMotion || this.motionTriggerStreak >= 2) {
          this.state = 'MOTION';
          this.motionFramesCount = this.motionTriggerStreak;
          this.motionTriggerStreak = 0;
          this.calmFramesCount = 0;
          this.waitPulloutCalmTicks = 0;
          this.stackAnchorFrame = null;
          this.stacker.reset();
          this.settleFrames = [];
        }
      } else {
        this.motionTriggerStreak = 0;
        // Periodic empty-board verification while waiting for pullout:
        // guarantees we NEVER remain stuck on "Wyjmij lotki" even if pullout motion was slow or missed!
        if (this.state === 'WAIT_PULLOUT' && this.autoPulloutEnabled) {
          this.waitPulloutCalmTicks++;
          if (this.waitPulloutCalmTicks >= 18 && isHighRes) {
            this.waitPulloutCalmTicks = 0;
            if (this.checkPulloutOnly(currRGB, nowMs)) {
              return;
            }
          }
        }

        // Periodically refresh live meanLuma / noiseSigma ONLY on full-res frames
        // (downscaled 384p frames artificially suppress noiseSigma, causing false triggers on 1080p!)
        if (this.state === 'IDLE_READY' && isHighRes && motion.meanAbsDiff < calmThresh) {
          this.idleLightingTicks++;
          if (this.idleLightingTicks >= 15) {
            this.idleLightingTicks = 0;
            let lSum = 0;
            let lCnt = 0;
            for (let y = 60; y < WARP_SIZE - 60; y += 16) {
              const row = y * WARP_SIZE;
              for (let x = 60; x < WARP_SIZE - 60; x += 16) {
                const i = (row + x) * 3;
                lSum += 0.299 * currRGB[i] + 0.587 * currRGB[i + 1] + 0.114 * currRGB[i + 2];
                lCnt++;
              }
            }
            const liveLuma = lCnt > 0 ? lSum / lCnt : this.lighting.meanLuma;
            const liveSigmaEst = Math.max(2.0, Math.min(18.0, motion.meanAbsDiff * 1.25));
            const nextLuma = this.lighting.meanLuma * 0.88 + liveLuma * 0.12;
            const nextSigma = this.lighting.noiseSigma * 0.90 + liveSigmaEst * 0.10;
            const isLowLight = nextLuma < 72 || nextSigma > 6.5;
            this.lighting = {
              ...this.lighting,
              meanLuma: nextLuma,
              noiseSigma: nextSigma,
              isLowLight,
            };
            this.config.noiseSigma = nextSigma;
            this.config.lowLightMode = isLowLight || nextLuma < 42;
          }
        }

        // Safe EMA ambient adaptation ONLY on sharp High-Res frames when very calm (< 0.75 * calmThresh)
        // and after sub-pixel vibration alignment so tripod jitter or 384p blur never degrades wires!
        if (isHighRes && motion.meanAbsDiff < calmThresh * 0.75) {
          const { aligned } = alignFrameToRef(currRGB, this.currentStepRef);
          const alpha = 0.012;
          const invAlpha = 1 - alpha;
          const len = this.currentStepRef.length;
          if (this.dartCountOnBoard === 0 && !this.turnLockedComplete) {
            for (let i = 0; i < len; i++) {
              const v = this.emptyBoardRef[i] * invAlpha + aligned[i] * alpha;
              this.emptyBoardRef[i] = v;
              this.currentStepRef[i] = v;
            }
          } else if (this.state === 'IDLE_READY') {
            for (let i = 0; i < len; i++) {
              this.currentStepRef[i] = this.currentStepRef[i] * invAlpha + aligned[i] * alpha;
            }
          }
        }
      }
    } else if (this.state === 'MOTION') {
      if (isMoving) {
        this.motionFramesCount++;
        this.calmFramesCount = 0;
        // Anti-deadlock watchdog: if subtle camera shimmer keeps firing for >18 frames (~0.6s)
        // without heavy occlusion (hand in front of board), force stabilization so fast throws never stall!
        if (this.motionFramesCount > 18 && motion.changedFraction < 0.14) {
          this.state = 'STABILIZING';
          this.stacker.reset();
          const { aligned } = alignFrameToRef(currRGB, this.currentStepRef);
          this.stackAnchorFrame = new Float32Array(aligned);
          this.settleFrames = [new Float32Array(aligned)];
          this.stacker.addFrame(aligned);
        }
      } else if (motion.meanAbsDiff <= calmThresh) {
        this.calmFramesCount++;
        // Wait 3 calm frames (4 in low light) so dart & OSB wall vibration fully settles
        if (this.calmFramesCount >= requiredCalmFrames) {
          this.state = 'STABILIZING';
          this.stacker.reset();
          const { aligned } = alignFrameToRef(currRGB, this.currentStepRef);
          this.stackAnchorFrame = new Float32Array(aligned);
          this.settleFrames = [new Float32Array(aligned)];
          this.stacker.addFrame(aligned);
        }
      }
    } else if (this.state === 'STABILIZING') {
      if (isMoving && motion.changedFraction > 0.042) {
        // Fast thrower launched the next dart mid-stacking! Re-enter MOTION cleanly;
        // once settled, locateDartsInFrame() will score BOTH darts simultaneously!
        this.state = 'MOTION';
        this.motionFramesCount = 1;
        this.calmFramesCount = 0;
        this.motionTriggerStreak = 0;
        this.stackAnchorFrame = null;
        this.stacker.reset();
        this.settleFrames = [];
      } else {
        // Align each stabilizing frame to currentStepRef / first stack frame before averaging
        const alignRef = this.currentStepRef ?? this.stackAnchorFrame ?? currRGB;
        const { aligned } = alignFrameToRef(currRGB, alignRef);
        this.stacker.addFrame(aligned);
        this.settleFrames.push(new Float32Array(aligned));
        if (this.settleFrames.length > 5) {
          this.settleFrames.shift();
        }
        const targetStack = this.config.stackedFrames ?? (this.lighting.isLowLight ? 5 : 3);
        if (this.stacker.frameCount >= targetStack) {
          const { rgb: settledRGB } = this.stacker.finalize();
          const framesCopy = this.settleFrames;
          this.settleFrames = [];
          this.stackAnchorFrame = null;
          this.config.stackedFrames = targetStack;
          if (this.deferEval) {
            this.pendingEval = { frames: framesCopy, settledRGB, nowMs };
          } else {
            this.evaluateMultiFrameSettled(framesCopy, settledRGB, nowMs);
          }
        }
      }
    }

    this.emitTelemetry(motion.meanAbsDiff, nowMs);
  }

  /**
   * Check whether all darts have been removed from the board using sub-pixel aligned,
   * locally normalized difference vs emptyBoardRef + zero dart-shaped blobs.
   */
  private checkPulloutOnly(settledRGB: Float32Array, nowMs: number): boolean {
    if (!this.emptyBoardRef) return false;
    const vsEmpty = analyzeDartDifference(settledRGB, this.emptyBoardRef, this.config);

    // Count active pixels strictly inside scoring circle (r <= 174mm) to ignore surround noise
    let scoringActivePx = 0;
    for (let i = 0; i < vsEmpty.confidence.length; i++) {
      if (SCORING_ROI_MASK[i] && vsEmpty.confidence[i] >= 0.38) {
        scoringActivePx++;
      }
    }

    const remainingDarts =
      scoringActivePx >= 48
        ? locateDartsInFrame(
            vsEmpty,
            {
              ringScale: this.ringScale,
              parallaxDir: this.parallaxDir,
              perspectiveSkew: this.perspectiveSkew,
              confidenceThreshold: 0.38,
              blackPointsMode: this.config.blackPointsMode !== false,
            },
            3
          )
        : [];

    // Mid-turn safety (1-2 darts on board, turn NOT complete):
    // prevent false player switches on sudden lighting shifts without hand motion!
    const isMidTurn =
      this.dartCountOnBoard > 0 && this.dartCountOnBoard < 3 && !this.turnLockedComplete;

    let boardIsClean = false;
    if (remainingDarts.length === 0) {
      if (isMidTurn) {
        const strongEmpty = vsEmpty.boardSimilarity >= 0.94 && scoringActivePx < 140;
        if (strongEmpty) {
          this.midTurnCleanStreak++;
        } else {
          this.midTurnCleanStreak = 0;
        }
        boardIsClean =
          (this.hadLargeMotion &&
            (scoringActivePx < 480 ||
              (vsEmpty.boardSimilarity >= 0.84 && scoringActivePx < 1500))) ||
          this.midTurnCleanStreak >= 2;
      } else {
        this.midTurnCleanStreak = 0;
        boardIsClean =
          scoringActivePx < 480 ||
          (this.hadLargeMotion && vsEmpty.boardSimilarity >= 0.84 && scoringActivePx < 1500) ||
          (vsEmpty.boardSimilarity >= 0.91 && scoringActivePx < 1100);
      }
    } else {
      this.midTurnCleanStreak = 0;
    }

    if (boardIsClean) {
      this.dartCountOnBoard = 0;
      this.knownTipsInTurn = [];
      this.turnLockedComplete = false;
      this.hadLargeMotion = false;
      this.waitPulloutCalmTicks = 0;
      this.midTurnCleanStreak = 0;
      this.currentStepRef = new Float32Array(settledRGB);
      this.emptyBoardRef = new Float32Array(settledRGB);
      this.state = 'IDLE_READY';
      this.lastAnalysis = vsEmpty;
      this.lastShadowPixelsRejected = vsEmpty.shadowPixelsRejected;
      this.lastWireDistanceMm = undefined;
      renderDiagnosticOverlay(settledRGB, vsEmpty, this.lastDiagnosticRGBA);
      this.emitTelemetry(0, nowMs);
      this.callbacks.onPulloutDetected();
      return true;
    }

    return false;
  }

  /**
   * Evaluate a settled throw using multi-frame median consensus across 3-5 individual frames
   * (plus the stacked frame) with MAD outlier rejection.
   */
  evaluateMultiFrameSettled(
    frames: readonly Float32Array[],
    settledRGB: Float32Array,
    nowMs = performance.now(),
    externalDetections?: readonly DartDetection[] | null
  ): DartDetection | null {
    if (!this.emptyBoardRef || !this.currentStepRef) return null;

    if (frames.length < 3 && !externalDetections) {
      return this.evaluateSettledFrame(settledRGB, nowMs);
    }

    if ((this.dartCountOnBoard > 0 || this.turnLockedComplete) && this.autoPulloutEnabled) {
      if (this.checkPulloutOnly(settledRGB, nowMs)) {
        return null;
      }
      // Frame already matched an empty board (awaiting 2nd confirmation):
      // do NOT fall through and score the removed dart's negative silhouette as a ghost dart!
      if (this.midTurnCleanStreak > 0) {
        this.state = 'IDLE_READY';
        this.emitTelemetry(0, nowMs);
        return null;
      }
    }

    if (this.turnLockedComplete || this.dartCountOnBoard >= 3) {
      this.state = 'WAIT_PULLOUT';
      this.waitPulloutCalmTicks = 0;
      this.emitTelemetry(0, nowMs);
      return null;
    }

    if (nowMs - this.lastDartTimestamp < 150) {
      this.state = this.dartCountOnBoard >= 3 ? 'WAIT_PULLOUT' : 'IDLE_READY';
      this.emitTelemetry(0, nowMs);
      return null;
    }

    const analysis = analyzeDartDifference(settledRGB, this.currentStepRef, this.config);
    this.lastAnalysis = analysis;
    this.lastShadowPixelsRejected = analysis.shadowPixelsRejected;
    renderDiagnosticOverlay(settledRGB, analysis, this.lastDiagnosticRGBA);

    const recentAcoustic = this.acousticArmed && nowMs - this.lastAcousticImpactAt < 1800;
    const confThresh = recentAcoustic ? 0.34 : 0.38;
    const slotsLeft = Math.max(1, 3 - this.dartCountOnBoard);

    let detections: DartDetection[];

    if (externalDetections && externalDetections.length > 0) {
      detections = [...externalDetections].slice(0, slotsLeft);
    } else {
      const locateOpts = {
        ringScale: this.ringScale,
        parallaxDir: this.parallaxDir,
        perspectiveSkew: this.perspectiveSkew,
        confidenceThreshold: confThresh,
        blackPointsMode: this.config.blackPointsMode !== false,
      };

      const perFrameDets: (readonly DartDetection[])[] = [];

      // Always include the clean stacked detection in the consensus pool
      perFrameDets.push(locateDartsInFrame(analysis, locateOpts, slotsLeft));

      // Pair frames 2-by-2 in low light to suppress ISO spikes while keeping samples independent
      if (this.lighting.isLowLight && frames.length >= 4) {
        for (let i = 0; i < frames.length - 1; i += 2) {
          const a = frames[i];
          const b = frames[i + 1];
          const pair = new Float32Array(a.length);
          for (let k = 0; k < a.length; k++) pair[k] = (a[k] + b[k]) * 0.5;
          const fa = analyzeDartDifference(pair, this.currentStepRef, this.config);
          perFrameDets.push(locateDartsInFrame(fa, locateOpts, slotsLeft));
        }
      } else {
        const step = frames.length > 4 ? frames.length / 4 : 1;
        for (let idx = 0; idx < frames.length && perFrameDets.length < 5; idx += step) {
          const fi = Math.min(frames.length - 1, Math.floor(idx));
          const fa = analyzeDartDifference(frames[fi], this.currentStepRef, this.config);
          perFrameDets.push(locateDartsInFrame(fa, locateOpts, slotsLeft));
        }
      }

      detections = computeMedianConsensus(perFrameDets, { ringScale: this.ringScale }).slice(
        0,
        slotsLeft
      );
    }

    return this.commitDetections(detections, settledRGB, analysis, nowMs);
  }

  /**
   * Direct one-shot evaluation on a clean/stacked frame (also used by simulator & tests).
   * Detects 1..3 darts simultaneously if a fast thrower landed multiple darts before settle!
   */
  evaluateSettledFrame(settledRGB: Float32Array, nowMs = performance.now()): DartDetection | null {
    if (!this.emptyBoardRef || !this.currentStepRef) return null;

    // A. First check if darts were PULLED OUT (whenever any darts are on the board or turn finished)
    if ((this.dartCountOnBoard > 0 || this.turnLockedComplete) && this.autoPulloutEnabled) {
      if (this.checkPulloutOnly(settledRGB, nowMs)) {
        return null;
      }
      // Frame already matched an empty board (awaiting 2nd confirmation):
      // do NOT fall through and score the removed dart's negative silhouette as a ghost dart!
      if (this.midTurnCleanStreak > 0) {
        this.state = 'IDLE_READY';
        this.emitTelemetry(0, nowMs);
        return null;
      }
    }

    if (this.turnLockedComplete || this.dartCountOnBoard >= 3) {
      this.state = 'WAIT_PULLOUT';
      this.waitPulloutCalmTicks = 0;
      this.emitTelemetry(0, nowMs);
      return null;
    }

    if (nowMs - this.lastDartTimestamp < 150) {
      this.state = this.dartCountOnBoard >= 3 ? 'WAIT_PULLOUT' : 'IDLE_READY';
      this.emitTelemetry(0, nowMs);
      return null;
    }

    // B. Run 5-layer aligned shadow-invariant analysis against currentStepRef (previous board state!)
    const analysis = analyzeDartDifference(settledRGB, this.currentStepRef, this.config);
    this.lastAnalysis = analysis;
    this.lastShadowPixelsRejected = analysis.shadowPixelsRejected;
    renderDiagnosticOverlay(settledRGB, analysis, this.lastDiagnosticRGBA);

    const recentAcoustic = this.acousticArmed && nowMs - this.lastAcousticImpactAt < 1800;
    const confThresh = recentAcoustic ? 0.34 : 0.38;
    const slotsLeft = Math.max(1, 3 - this.dartCountOnBoard);

    const detections = locateDartsInFrame(
      analysis,
      {
        ringScale: this.ringScale,
        parallaxDir: this.parallaxDir,
        perspectiveSkew: this.perspectiveSkew,
        confidenceThreshold: confThresh,
        blackPointsMode: this.config.blackPointsMode !== false,
      },
      slotsLeft
    );

    return this.commitDetections(detections, settledRGB, analysis, nowMs);
  }

  private commitDetections(
    detections: readonly DartDetection[],
    settledRGB: Float32Array,
    analysis: ForegroundAnalysis,
    nowMs: number
  ): DartDetection | null {
    if (!this.currentStepRef || !this.emptyBoardRef) return null;

    if (detections.length > 0) {
      // Save before/after pair for Active Learning dataset capture before advancing currentStepRef
      this.lastBeforeRef = new Float32Array(this.currentStepRef);
      this.lastSettledRGB = new Float32Array(settledRGB);

      this.lastDartTimestamp = nowMs;
      this.midTurnCleanStreak = 0;
      this.currentStepRef = new Float32Array(settledRGB);

      for (let i = 0; i < detections.length; i++) {
        if (this.turnLockedComplete || this.dartCountOnBoard >= 3) break;
        const det = detections[i];
        this.dartCountOnBoard++;
        this.knownTipsInTurn.push({ x: det.tip.x, y: det.tip.y });
        this.lastConfidence = det.confidence;
        this.lastWireDistanceMm = det.wireDistanceMm;
        this.state = this.dartCountOnBoard >= 3 ? 'WAIT_PULLOUT' : 'IDLE_READY';
        this.callbacks.onDartDetected(det, this.lastDiagnosticRGBA);
      }

      if (this.turnLockedComplete || this.dartCountOnBoard >= 3) {
        this.state = 'WAIT_PULLOUT';
        this.waitPulloutCalmTicks = 0;
      } else {
        this.state = 'IDLE_READY';
      }

      this.emitTelemetry(0, nowMs);
      return detections[0];
    }

    // No valid dart found! NEVER blend a localized/low-contrast dart (changedPx 45..16000)
    // into currentStepRef/emptyBoardRef! Only adapt on negligible flicker (< 45 px) OR
    // broad diffuse lighting/AWB jumps (> 16000 px).
    let changedPx = 0;
    for (let i = 0; i < analysis.confidence.length; i++) {
      if (SCORING_ROI_MASK[i] && analysis.confidence[i] >= 0.34) changedPx++;
    }
    if (changedPx < 45 || changedPx > 16000) {
      for (let i = 0; i < this.currentStepRef.length; i++) {
        this.currentStepRef[i] = this.currentStepRef[i] * 0.4 + settledRGB[i] * 0.6;
        if (this.dartCountOnBoard === 0) {
          this.emptyBoardRef[i] = this.currentStepRef[i];
        }
      }
    }

    this.state = this.turnLockedComplete || this.dartCountOnBoard >= 3 ? 'WAIT_PULLOUT' : 'IDLE_READY';
    this.emitTelemetry(0, nowMs);
    return null;
  }

  /** Helper used by visionWorker when integrating an external async backend (e.g. ONNX). */
  getDetectionContext(): {
    currentStepRef: Float32Array | null;
    emptyBoardRef: Float32Array | null;
    config: DetectionConfig;
    ringScale: number;
    parallaxDir: Point2D | null;
    perspectiveSkew: number;
    dartCountOnBoard: number;
    knownTipsInTurn: Point2D[];
    turnLockedComplete: boolean;
    recentAcoustic: boolean;
    lighting: RoomLightingMetrics;
    autoPulloutEnabled: boolean;
  } {
    return {
      currentStepRef: this.currentStepRef,
      emptyBoardRef: this.emptyBoardRef,
      config: { ...this.config },
      ringScale: this.ringScale,
      parallaxDir: this.parallaxDir,
      perspectiveSkew: this.perspectiveSkew,
      dartCountOnBoard: this.dartCountOnBoard,
      knownTipsInTurn: this.knownTipsInTurn.map((p) => ({ x: p.x, y: p.y })),
      turnLockedComplete: this.turnLockedComplete,
      recentAcoustic: this.acousticArmed && performance.now() - this.lastAcousticImpactAt < 1800,
      lighting: this.lighting,
      autoPulloutEnabled: this.autoPulloutEnabled,
    };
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
      lastWireDistanceMm: this.lastWireDistanceMm,
      wantsHighRes: this.wantsHighResFrame(),
      acousticArmed: this.acousticArmed,
      lastAcousticSpikeMs:
        this.lastAcousticImpactAt > 0 ? Math.round(nowMs - this.lastAcousticImpactAt) : -1,
      perspectiveSkew: this.perspectiveSkew,
    });
  }
}
