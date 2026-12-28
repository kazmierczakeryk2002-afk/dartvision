import fs from 'node:fs';
import sharp from 'sharp';
import { describe, expect, it } from 'vitest';
import { buildZipArchive } from '../utils/zipBuilder';
import { autoDetectDartboard } from './autoDetectBoard';
import {
  CALIBRATION_ANCHORS,
  ML_WARP_SIZE,
  WARP_CENTER,
  WARP_SIZE,
  computeWireProximity,
  polarToCanonical,
  scoreFromCanonicalPoint,
} from './boardGeometry';
import { DartVisionTracker } from './dartTracker';
import {
  applyHomography,
  buildHomographyBundle,
  computeBoardSourceRoi,
  offsetHomographyForRoi,
  warpFrameToCanonicalRGB,
  warpFrameToSizeRGB,
} from './homography';
import { MultiFrameVoter } from './multiFrameVoter';
import {
  DART_TIP_CLASS_ID,
  DEEPDARTS_INPUT_SIZE,
  decodeYoloOutput,
  fuseOnnxTipsWithDiffMask,
  mapBoxCenterToCanonical,
  nmsBoxes,
  preprocessRgbToNchw640,
} from './detectorBackend';
import {
  DEFAULT_DETECTION_CONFIG,
  type ForegroundAnalysis,
  FrameStacker,
  analyzeDartDifference,
} from './shadowInvariant';
import {
  DART_STYLE_PRESETS,
  build3DSideTripodCamera,
  generateSyntheticCanonicalBoard,
  makeSimulatedDart,
  renderSimulatedDartsOnBoard,
} from './simulator';
import { type DartDetection, locateDartTip } from './tipLocator';

const REAL_BOARD_PHOTO =
  '/home/antigravity/upload/66d019b8-b747-47c1-aef9-d79d0a6d4220/image.jpg';

describe('Board geometry & projective homography', () => {
  it('scores official tournament zones accurately', () => {
    expect(scoreFromCanonicalPoint(WARP_CENTER, WARP_CENTER).label).toBe('BULL');
    expect(scoreFromCanonicalPoint(WARP_CENTER, WARP_CENTER).points).toBe(50);

    const outerBull = polarToCanonical(45, 11);
    expect(scoreFromCanonicalPoint(outerBull.x, outerBull.y).label).toBe('25');

    const t20 = polarToCanonical(0, 103);
    expect(scoreFromCanonicalPoint(t20.x, t20.y).label).toBe('T20');
    expect(scoreFromCanonicalPoint(t20.x, t20.y).points).toBe(60);

    const d16 = polarToCanonical(234, 166); // sector index 13 = 16 -> 13*18 = 234°
    expect(scoreFromCanonicalPoint(d16.x, d16.y).label).toBe('D16');
    expect(scoreFromCanonicalPoint(d16.x, d16.y).points).toBe(32);

    const d6 = polarToCanonical(90, 166);
    expect(scoreFromCanonicalPoint(d6.x, d6.y).label).toBe('D6');

    const miss = polarToCanonical(0, 185);
    expect(scoreFromCanonicalPoint(miss.x, miss.y).label).toBe('MISS');
    expect(scoreFromCanonicalPoint(miss.x, miss.y).points).toBe(0);
  });

  it('recovers tilted tripod perspective via 4-point homography', () => {
    // Simulate a tripod tilted to the left and slightly below
    const tiltedNorm = [
      { x: 0.44, y: 0.14 },
      { x: 0.82, y: 0.43 },
      { x: 0.56, y: 0.84 },
      { x: 0.19, y: 0.55 },
    ] as const;

    const bundle = buildHomographyBundle(tiltedNorm, 1280, 720);
    expect(bundle).not.toBeNull();
    if (!bundle) return;

    for (let i = 0; i < 4; i++) {
      const srcPt = { x: tiltedNorm[i].x * 1280, y: tiltedNorm[i].y * 720 };
      const mapped = applyHomography(bundle.srcToCanonical, srcPt);
      const expected = CALIBRATION_ANCHORS[i].canonical;
      expect(Math.hypot(mapped.x - expected.x, mapped.y - expected.y)).toBeLessThan(0.05);
    }
  });
});

describe('Multi-system shadow-invariant & low-light dart detection', () => {
  it('detects exact dart tips under harsh side-lamp shadows, low light, ISO noise, and exposure drift', () => {
    const env = {
      lightLevel: 0.36, // dim evening room!
      isoNoise: 8.0, // heavy high-ISO sensor noise
      shadowAngleDeg: 22, // strong lamp on left casting long shadow right
      shadowStrength: 0.58, // 58% light cut inside cast shadow!
      shadowLengthScale: 1.25,
      exposureShift: 1.12, // phone auto-exposure jumped +12%
    };

    // Build stacked reference (8 noisy frames in dim light)
    const cleanBoard = generateSyntheticCanonicalBoard({ lightLevel: env.lightLevel }, 77);
    const refStacker = new FrameStacker();
    for (let f = 0; f < 8; f++) {
      refStacker.addFrame(
        renderSimulatedDartsOnBoard(cleanBoard, [], { ...env, exposureShift: 1.0 }, 100 + f)
      );
    }
    const { rgb: refRGB, metrics } = refStacker.finalize();
    expect(metrics.isLowLight).toBe(true);

    const targets = [
      { name: 'T20', pt: polarToCanonical(0, 103), expected: 'T20' },
      { name: 'D16', pt: polarToCanonical(234, 166), expected: 'D16' },
      { name: 'T19', pt: polarToCanonical(198, 103), expected: 'T19' },
      { name: 'BULL', pt: { x: WARP_CENTER + 1, y: WARP_CENTER - 1 }, expected: 'BULL' },
      { name: 'D20', pt: polarToCanonical(1, 166), expected: 'D20' },
      { name: 'Single 5', pt: polarToCanonical(342, 132), expected: '5' },
    ];

    for (let idx = 0; idx < targets.length; idx++) {
      const target = targets[idx];
      const dart = makeSimulatedDart(target.pt, -62, 64, [240, 195, 45]);

      // Stack 8 noisy frames after dart lands
      const throwStacker = new FrameStacker();
      for (let f = 0; f < 8; f++) {
        throwStacker.addFrame(
          renderSimulatedDartsOnBoard(cleanBoard, [dart], env, 500 + idx * 20 + f)
        );
      }
      const { rgb: currRGB } = throwStacker.finalize();

      const analysis = analyzeDartDifference(currRGB, refRGB, {
        ...DEFAULT_DETECTION_CONFIG,
        noiseSigma: metrics.noiseSigma,
        stackedFrames: 8,
        lowLightMode: true,
      });

      // Verify cast shadow from side lamp was actively rejected
      expect(analysis.shadowPixelsRejected).toBeGreaterThan(80);

      const det = locateDartTip(analysis);
      expect(det).not.toBeNull();
      if (!det) continue;

      const tipErrMm = Math.hypot(det.tip.x - target.pt.x, det.tip.y - target.pt.y);
      expect(tipErrMm).toBeLessThan(4.5);
      expect(det.score.label).toBe(target.expected);
    }
  });

  it('tracks a sequential 3-dart turn and detects automatic pullout', () => {
    const env = {
      lightLevel: 0.45,
      isoNoise: 5.5,
      shadowAngleDeg: 155, // lamp on right casting shadow to the left
      shadowStrength: 0.52,
      shadowLengthScale: 1.2,
      exposureShift: 0.94,
    };
    const cleanBoard = generateSyntheticCanonicalBoard({ lightLevel: env.lightLevel }, 2026);
    const detectedLabels: string[] = [];
    let pulloutFired = false;

    const tracker = new DartVisionTracker({
      onDartDetected: (det) => detectedLabels.push(det.score.label),
      onPulloutDetected: () => {
        pulloutFired = true;
      },
      onReferenceCaptured: () => undefined,
    });

    tracker.setReferenceDirectly(cleanBoard, {
      meanLuma: 62,
      noiseSigma: 4.0,
      isLowLight: true,
      sideGradientRatio: 1.25,
      qualityScore: 74,
      statusLabel: 'Słabe światło (tryb nocny)',
      recommendedProfile: 'Słabe światło (tryb nocny) · stacking 10 kl.',
    });

    const d1 = makeSimulatedDart(polarToCanonical(0, 103), -55, 62, [230, 52, 48]); // T20
    const d2 = makeSimulatedDart(polarToCanonical(18, 134), -48, 60, [52, 185, 235]); // 1
    const d3 = makeSimulatedDart(polarToCanonical(198, 103), -66, 65, [242, 200, 60]); // T19

    // Dart 1 lands
    const f1 = renderSimulatedDartsOnBoard(cleanBoard, [d1], { ...env, isoNoise: 2.0 }, 11);
    tracker.evaluateSettledFrame(f1, 1000);

    // Dart 2 lands (Dart 1 still on board!)
    const f2 = renderSimulatedDartsOnBoard(cleanBoard, [d1, d2], { ...env, isoNoise: 2.0 }, 22);
    tracker.evaluateSettledFrame(f2, 2000);

    // Dart 3 lands (Darts 1 & 2 still on board!)
    const f3 = renderSimulatedDartsOnBoard(cleanBoard, [d1, d2, d3], { ...env, isoNoise: 2.0 }, 33);
    tracker.evaluateSettledFrame(f3, 3000);

    expect(detectedLabels).toEqual(['T20', '1', 'T19']);
    expect(tracker.getState()).toBe('WAIT_PULLOUT');

    // Player pulls all 3 darts out -> board returns to empty
    const fEmpty = renderSimulatedDartsOnBoard(cleanBoard, [], { ...env, isoNoise: 2.0 }, 44);
    tracker.evaluateSettledFrame(fEmpty, 5000);

    expect(pulloutFired).toBe(true);
    expect(tracker.getState()).toBe('IDLE_READY');
  });

  it('auto-detects and accurately scores darts on the user real GOAT Everscore dartboard photo', async () => {
    if (!fs.existsSync(REAL_BOARD_PHOTO)) return;

    const { data, info } = await sharp(REAL_BOARD_PHOTO)
      .rotate() // apply EXIF orientation!
      .resize(720, undefined, { fit: 'inside' })
      .ensureAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });

    const auto = autoDetectDartboard(data, info.width, info.height);
    expect(auto.confidence).toBeGreaterThan(0.75);
    // Board is roughly centered horizontally (~0.50) and slightly below vertical center (~0.52)
    expect(auto.centerNorm.x).toBeGreaterThan(0.38);
    expect(auto.centerNorm.x).toBeLessThan(0.62);
    expect(auto.centerNorm.y).toBeGreaterThan(0.40);
    expect(auto.centerNorm.y).toBeLessThan(0.64);
    expect(auto.radiusNormX).toBeGreaterThan(0.18);

    // Warp the real GOAT Everscore photo to canonical 440x440
    const bundle = buildHomographyBundle(auto.pointsNorm, info.width, info.height);
    expect(bundle).not.toBeNull();
    if (!bundle) return;

    const realBoardRGB = warpFrameToCanonicalRGB(
      data,
      info.width,
      info.height,
      bundle.canonicalToSrc
    );

    // Simulate a dim evening version of the user's real board + strong side-lamp shadow
    const dimRealBoard = new Float32Array(realBoardRGB.length);
    for (let i = 0; i < realBoardRGB.length; i++) {
      dimRealBoard[i] = realBoardRGB[i] * 0.42;
    }

    const realEnv = {
      lightLevel: 0.42,
      isoNoise: 5.0,
      shadowAngleDeg: 35,
      shadowStrength: 0.55,
      shadowLengthScale: 1.25,
      exposureShift: 1.08,
    };

    const testCases = [
      { pt: polarToCanonical(0, 103), expected: 'T20' },
      { pt: polarToCanonical(90, 166), expected: 'D6' },
      { pt: { x: WARP_CENTER, y: WARP_CENTER }, expected: 'BULL' },
    ];

    for (let i = 0; i < testCases.length; i++) {
      const tc = testCases[i];
      const dart = makeSimulatedDart(tc.pt, -58, 64, [242, 188, 52]);
      const stack = new FrameStacker();
      for (let f = 0; f < 6; f++) {
        stack.addFrame(renderSimulatedDartsOnBoard(dimRealBoard, [dart], realEnv, 800 + i * 10 + f));
      }
      const { rgb: currRGB } = stack.finalize();
      const analysis = analyzeDartDifference(currRGB, dimRealBoard, {
        ...DEFAULT_DETECTION_CONFIG,
        noiseSigma: 4.5,
        lowLightMode: true,
      });

      expect(analysis.shadowPixelsRejected).toBeGreaterThan(60);
      const det = locateDartTip(analysis);
      expect(det).not.toBeNull();
      if (!det) continue;

      const err = Math.hypot(det.tip.x - tc.pt.x, det.tip.y - tc.pt.y);
      expect(err).toBeLessThan(6.5);
      expect(det.score.label).toBe(tc.expected);
    }
  });

  it('rejects false triggers from moving half-board shadows and iPhone AWB/AE color drift, then still detects the next real dart', () => {
    const cleanBoard = generateSyntheticCanonicalBoard({ lightLevel: 0.48 }, 909);
    const detected: string[] = [];

    const tracker = new DartVisionTracker({
      onDartDetected: (d) => detected.push(d.score.label),
      onPulloutDetected: () => undefined,
      onReferenceCaptured: () => undefined,
    });

    tracker.setReferenceDirectly(cleanBoard, {
      meanLuma: 58,
      noiseSigma: 6.5,
      isLowLight: true,
      sideGradientRatio: 1.25,
      qualityScore: 72,
      statusLabel: 'Słabe światło (tryb nocny)',
      recommendedProfile: 'Słabe światło (tryb nocny) · stacking 10 kl.',
    });

    // Simulate a person moving in the room: left half darkens by 35% (moving room shadow)
    // AND iPhone auto-white-balance shifts warmer (R*1.12, G*1.02, B*0.86) + AE brightens +12% — NO DART!
    const shiftedEmpty = new Float32Array(cleanBoard.length);
    for (let y = 0; y < 440; y++) {
      for (let x = 0; x < 440; x++) {
        const i = (y * 440 + x) * 3;
        const leftShadow = x < 240 ? 0.65 + (x / 240) * 0.35 : 1.08;
        shiftedEmpty[i] = Math.min(255, cleanBoard[i] * leftShadow * 1.12);
        shiftedEmpty[i + 1] = Math.min(255, cleanBoard[i + 1] * leftShadow * 1.02);
        shiftedEmpty[i + 2] = Math.min(255, cleanBoard[i + 2] * leftShadow * 0.86);
      }
    }

    const falseCheck = tracker.evaluateSettledFrame(shiftedEmpty, 1000);
    expect(falseCheck).toBeNull();
    expect(detected).toEqual([]);

    // Now throw a real dart into T20 under that SAME shifted lighting -> must detect cleanly!
    const dart = makeSimulatedDart(polarToCanonical(0, 103), -55, 68, [238, 195, 48]);
    const shiftedWithDart = renderSimulatedDartsOnBoard(
      shiftedEmpty,
      [dart],
      {
        lightLevel: 0.48,
        isoNoise: 2.5,
        shadowAngleDeg: 35,
        shadowStrength: 0.5,
        shadowLengthScale: 1.15,
        exposureShift: 1.0,
      },
      777
    );

    const realCheck = tracker.evaluateSettledFrame(shiftedWithDart, 2500);
    expect(realCheck).not.toBeNull();
    expect(detected).toEqual(['T20']);
  });

  it('eliminates false MISS triggers from 1.5px board impact vibration and white outer-surround logos (GOAT/EVERSCORE)', () => {
    const cleanBoard = generateSyntheticCanonicalBoard({ lightLevel: 0.6 }, 4242);

    // Paint bright white high-contrast surround lettering at top (y=18) and bottom (y=422) like GOAT/EVERSCORE
    const W = 440;
    for (let y = 14; y <= 24; y++) {
      for (let x = 165; x <= 275; x += 6) {
        for (let k = 0; k < 3; k++) {
          const i = (y * W + Math.min(W - 1, x + k)) * 3;
          cleanBoard[i] = 240;
          cleanBoard[i + 1] = 240;
          cleanBoard[i + 2] = 240;
        }
      }
    }
    for (let y = 414; y <= 424; y++) {
      for (let x = 145; x <= 295; x += 6) {
        for (let k = 0; k < 3; k++) {
          const i = (y * W + Math.min(W - 1, x + k)) * 3;
          cleanBoard[i] = 240;
          cleanBoard[i + 1] = 240;
          cleanBoard[i + 2] = 240;
        }
      }
    }

    // Shift entire frame by (+1.5, -1.2) px to simulate OSB wall / tripod impact vibration — NO DART!
    const vibrated = new Float32Array(cleanBoard.length);
    for (let y = 0; y < W; y++) {
      const sy = Math.max(0, Math.min(W - 1.001, y - 1.2));
      const y0 = Math.floor(sy);
      const y1 = Math.min(W - 1, y0 + 1);
      const wy = sy - y0;
      for (let x = 0; x < W; x++) {
        const sx = Math.max(0, Math.min(W - 1.001, x + 1.5));
        const x0 = Math.floor(sx);
        const x1 = Math.min(W - 1, x0 + 1);
        const wx = sx - x0;
        const dst = (y * W + x) * 3;
        const i00 = (y0 * W + x0) * 3;
        const i10 = (y0 * W + x1) * 3;
        const i01 = (y1 * W + x0) * 3;
        const i11 = (y1 * W + x1) * 3;
        for (let c = 0; c < 3; c++) {
          vibrated[dst + c] =
            cleanBoard[i00 + c] * (1 - wx) * (1 - wy) +
            cleanBoard[i10 + c] * wx * (1 - wy) +
            cleanBoard[i01 + c] * (1 - wx) * wy +
            cleanBoard[i11 + c] * wx * wy;
        }
      }
    }

    const analysis = analyzeDartDifference(vibrated, cleanBoard, {
      ...DEFAULT_DETECTION_CONFIG,
      noiseSigma: 3.0,
      stackedFrames: 4,
    });

    // Alignment should detect and compensate the micro-shift cleanly
    expect(Math.hypot(analysis.shiftApplied.dx, analysis.shiftApplied.dy)).toBeGreaterThan(1.0);
    const falseDet = locateDartTip(analysis);
    expect(falseDet).toBeNull();
  });

  it('detects BOTH darts simultaneously when a fast thrower lands 2 darts before stabilization finishes', () => {
    const cleanBoard = generateSyntheticCanonicalBoard({ lightLevel: 0.55 }, 5150);
    const detected: string[] = [];

    const tracker = new DartVisionTracker({
      onDartDetected: (d) => detected.push(d.score.label),
      onPulloutDetected: () => undefined,
      onReferenceCaptured: () => undefined,
    });
    tracker.setReferenceDirectly(cleanBoard, {
      meanLuma: 88,
      noiseSigma: 3.0,
      isLowLight: false,
      sideGradientRatio: 1.12,
      qualityScore: 88,
      statusLabel: 'Dobre',
      recommendedProfile: 'Dobre · stacking 3 kl.',
    });

    // Rapid-fire: T20 and D16 both land in the SAME settled frame!
    const d1 = makeSimulatedDart(polarToCanonical(0, 103), -55, 62, [235, 60, 50]); // T20
    const d2 = makeSimulatedDart(polarToCanonical(234, 166), -48, 60, [50, 185, 240]); // D16
    const twoDartFrame = renderSimulatedDartsOnBoard(
      cleanBoard,
      [d1, d2],
      {
        lightLevel: 0.55,
        isoNoise: 2.0,
        shadowAngleDeg: 30,
        shadowStrength: 0.48,
        shadowLengthScale: 1.15,
        exposureShift: 1.03,
      },
      71
    );

    tracker.evaluateSettledFrame(twoDartFrame, 1000);
    expect(detected.length).toBe(2);
    expect(new Set(detected)).toEqual(new Set(['T20', 'D16']));
    expect(tracker.getState()).toBe('IDLE_READY');
  });

  it('clears WAIT_PULLOUT immediately on Undo and reliably detects pullout under shifted lighting & 1px bump', () => {
    const cleanBoard = generateSyntheticCanonicalBoard({ lightLevel: 0.52 }, 8181);
    const detected: string[] = [];
    let pulloutCount = 0;

    const tracker = new DartVisionTracker({
      onDartDetected: (d) => detected.push(d.score.label),
      onPulloutDetected: () => {
        pulloutCount++;
      },
      onReferenceCaptured: () => undefined,
    });
    tracker.setReferenceDirectly(cleanBoard);

    const env = {
      lightLevel: 0.52,
      isoNoise: 2.0,
      shadowAngleDeg: 40,
      shadowStrength: 0.45,
      shadowLengthScale: 1.1,
      exposureShift: 1.0,
    };

    const d1 = makeSimulatedDart(polarToCanonical(0, 103), -55, 62, [230, 52, 48]); // T20
    const d2 = makeSimulatedDart(polarToCanonical(18, 134), -48, 60, [52, 185, 235]); // 1
    const d3 = makeSimulatedDart(polarToCanonical(198, 103), -66, 65, [242, 200, 60]); // T19

    tracker.evaluateSettledFrame(renderSimulatedDartsOnBoard(cleanBoard, [d1], env, 1), 1000);
    tracker.evaluateSettledFrame(renderSimulatedDartsOnBoard(cleanBoard, [d1, d2], env, 2), 1600);
    tracker.evaluateSettledFrame(renderSimulatedDartsOnBoard(cleanBoard, [d1, d2, d3], env, 3), 2200);
    expect(tracker.getState()).toBe('WAIT_PULLOUT');

    // Simulate Undo of Dart 3 -> tracker must immediately leave WAIT_PULLOUT!
    tracker.syncWithTurnState(2, false, false);
    expect(tracker.getState()).toBe('IDLE_READY');

    // Sync back to 3 darts (WAIT_PULLOUT), then pull darts out with a 1px board shift + warm lighting shift
    tracker.syncWithTurnState(3, true, false);
    expect(tracker.getState()).toBe('WAIT_PULLOUT');

    const W = 440;
    const bumpedEmpty = new Float32Array(cleanBoard.length);
    for (let y = 0; y < W; y++) {
      const sy = Math.min(W - 1, y + 1);
      for (let x = 0; x < W; x++) {
        const sx = Math.min(W - 1, x + 1);
        const src = (sy * W + sx) * 3;
        const dst = (y * W + x) * 3;
        bumpedEmpty[dst] = Math.min(255, cleanBoard[src] * 1.08);
        bumpedEmpty[dst + 1] = Math.min(255, cleanBoard[src + 1] * 1.02);
        bumpedEmpty[dst + 2] = Math.min(255, cleanBoard[src + 2] * 0.94);
      }
    }

    tracker.evaluateSettledFrame(bumpedEmpty, 3500);
    expect(pulloutCount).toBe(1);
    expect(tracker.getState()).toBe('IDLE_READY');
  });

  it('accurately detects matte-black coated steel points (czarne groty) on cream, red, green, AND matte-black sisal segments', () => {
    const blackPointStyle =
      DART_STYLE_PRESETS.find((p) => p.id === 'black-point-pro') ?? DART_STYLE_PRESETS[1];
    const cam = build3DSideTripodCamera({ yawDeg: -42, pitchDeg: -8, distanceMm: 830 });
    const bundle = buildHomographyBundle(cam.pointsNorm, cam.frameW, cam.frameH)!;

    const env = {
      lightLevel: 0.48,
      isoNoise: 4.5,
      shadowAngleDeg: 35,
      shadowStrength: 0.54,
      shadowLengthScale: 1.15,
      exposureShift: 1.05,
      sideLampGradient: 0.22,
    };

    const cleanBoard = generateSyntheticCanonicalBoard(
      { lightLevel: env.lightLevel, sideLampGradient: env.sideLampGradient },
      9090
    );
    const refStack = new FrameStacker();
    for (let f = 0; f < 6; f++) {
      refStack.addFrame(renderSimulatedDartsOnBoard(cleanBoard, [], { ...env, exposureShift: 1.0 }, 20 + f));
    }
    const { rgb: refRGB, metrics } = refStack.finalize();

    // Test every segment color including MATTE-BLACK Single 20 and Single 18!
    const targets = [
      { name: 'T20 (Red)', pt: polarToCanonical(0, 103), expected: 'T20', maxErr: 5.0 },
      { name: 'D16 (Green)', pt: polarToCanonical(234, 166), expected: 'D16', maxErr: 5.0 },
      { name: 'Single 5 (Cream)', pt: polarToCanonical(342, 132), expected: '5', maxErr: 6.0 },
      { name: 'Single 20 (Black sisal)', pt: polarToCanonical(0, 135), expected: '20', maxErr: 7.5 },
      { name: 'Single 18 (Black sisal)', pt: polarToCanonical(36, 135), expected: '18', maxErr: 7.5 },
    ];

    for (let idx = 0; idx < targets.length; idx++) {
      const target = targets[idx];
      const proj = cam.projectDartToCanonical(target.pt, 140);
      const dart = makeSimulatedDart(
        target.pt,
        proj.leanAngleDeg,
        proj.lengthMm,
        blackPointStyle.flightColor,
        blackPointStyle
      );

      const throwStack = new FrameStacker();
      for (let f = 0; f < 6; f++) {
        throwStack.addFrame(
          renderSimulatedDartsOnBoard(cleanBoard, [dart], env, 400 + idx * 20 + f)
        );
      }
      const { rgb: currRGB } = throwStack.finalize();

      const analysis = analyzeDartDifference(currRGB, refRGB, {
        ...DEFAULT_DETECTION_CONFIG,
        noiseSigma: metrics.noiseSigma,
        stackedFrames: 6,
        blackPointsMode: true,
      });

      const det = locateDartTip(analysis, {
        ringScale: 1.0,
        parallaxDir: bundle.parallaxDir,
        perspectiveSkew: bundle.perspectiveSkew,
        blackPointsMode: true,
      });

      expect(det).not.toBeNull();
      if (!det) continue;

      const err = Math.hypot(det.tip.x - target.pt.x, det.tip.y - target.pt.y);
      expect(det.score.label, `${target.name} (err=${err.toFixed(2)}mm)`).toBe(target.expected);
      expect(
        err,
        `${target.name} -> ${det.score.label} det=(${det.tip.x.toFixed(1)},${det.tip.y.toFixed(
          1
        )}) target=(${target.pt.x.toFixed(1)},${target.pt.y.toFixed(1)}) len=${det.dartLengthMm.toFixed(1)}`
      ).toBeLessThan(target.maxErr);
    }
  });
});

describe('Pro Accuracy v2 — Stage 1 (High-Res ROI, MultiFrameVoter, Wire Proximity)', () => {
  it('extracts a 1920x1080 board ROI with zero homography coordinate drift and scales cleanly to 640x640', () => {
    const srcW = 1920;
    const srcH = 1080;
    const tiltedNorm = [
      { x: 0.45, y: 0.14 },
      { x: 0.78, y: 0.45 },
      { x: 0.54, y: 0.86 },
      { x: 0.22, y: 0.54 },
    ] as const;

    const bundle = buildHomographyBundle(tiltedNorm, srcW, srcH);
    expect(bundle).not.toBeNull();
    if (!bundle) return;

    const roi = computeBoardSourceRoi(bundle.canonicalToSrc, srcW, srcH, 16);
    expect(roi.width).toBeLessThan(srcW);
    expect(roi.height).toBeLessThanOrEqual(srcH);

    const roiH = offsetHomographyForRoi(bundle.canonicalToSrc, roi.x, roi.y);

    // Every anchor + center must map identically (within < 0.001 px) after ROI offset
    const testCanonPts = [
      ...CALIBRATION_ANCHORS.map((a) => a.canonical),
      { x: WARP_CENTER, y: WARP_CENTER },
      polarToCanonical(0, 103),
    ];
    for (const cPt of testCanonPts) {
      const fullSrc = applyHomography(bundle.canonicalToSrc, cPt);
      const roiSrc = applyHomography(roiH, cPt);
      expect(Math.hypot(roiSrc.x + roi.x - fullSrc.x, roiSrc.y + roi.y - fullSrc.y)).toBeLessThan(1e-3);
    }

    // Build a synthetic 1920x1080 gradient RGBA frame and verify ROI warp matches full warp identically
    const fullRGBA = new Uint8ClampedArray(srcW * srcH * 4);
    for (let y = roi.y; y < roi.y + roi.height; y++) {
      for (let x = roi.x; x < roi.x + roi.width; x++) {
        const idx = (y * srcW + x) * 4;
        fullRGBA[idx] = (x * 255) / srcW;
        fullRGBA[idx + 1] = (y * 255) / srcH;
        fullRGBA[idx + 2] = ((x + y) * 127) / (srcW + srcH);
        fullRGBA[idx + 3] = 255;
      }
    }
    const roiRGBA = new Uint8ClampedArray(roi.width * roi.height * 4);
    for (let ry = 0; ry < roi.height; ry++) {
      const srcOff = ((roi.y + ry) * srcW + roi.x) * 4;
      const dstOff = ry * roi.width * 4;
      roiRGBA.set(fullRGBA.subarray(srcOff, srcOff + roi.width * 4), dstOff);
    }

    const fullWarp = warpFrameToCanonicalRGB(fullRGBA, srcW, srcH, bundle.canonicalToSrc);
    const roiWarp = warpFrameToCanonicalRGB(roiRGBA, roi.width, roi.height, roiH);
    let maxDiff = 0;
    for (let i = 0; i < fullWarp.length; i++) {
      const d = Math.abs(fullWarp[i] - roiWarp[i]);
      if (d > maxDiff) maxDiff = d;
    }
    expect(maxDiff).toBeLessThan(0.01);

    // 640x640 ML warp preserves center coordinates proportionally
    const warp640 = warpFrameToSizeRGB(roiRGBA, roi.width, roi.height, roiH, ML_WARP_SIZE);
    expect(warp640.length).toBe(ML_WARP_SIZE * ML_WARP_SIZE * 3);
    const c440Idx = (WARP_CENTER * WARP_SIZE + WARP_CENTER) * 3;
    const c640 = Math.round(ML_WARP_SIZE / 2);
    const c640Idx = (c640 * ML_WARP_SIZE + c640) * 3;
    expect(Math.abs(warp640[c640Idx] - roiWarp[c440Idx])).toBeLessThan(1.0);
    expect(Math.abs(warp640[c640Idx + 1] - roiWarp[c440Idx + 1])).toBeLessThan(1.0);
  });

  it('computes multi-frame median consensus while rejecting vibration/shadow outliers', () => {
    const makeDet = (x: number, y: number, conf = 0.85): DartDetection => {
      const score = scoreFromCanonicalPoint(x, y, 1.0);
      const prox = computeWireProximity(x, y, 1.0);
      return {
        tip: { x, y },
        flight: { x: x + 40, y: y - 10 },
        axisAngleRad: Math.atan2(10, -40),
        dartLengthMm: Math.hypot(40, 10),
        confidence: conf,
        areaPx: 420,
        shadowPixelsRejected: 120,
        score,
        tipDisambiguation: 'combined',
        wireDistanceMm: prox.wireDistanceMm,
        neighborCandidates: prox.neighborCandidates,
        backend: 'heuristic',
      };
    };

    const t20 = polarToCanonical(0, 103);
    const d16 = polarToCanonical(234, 166);
    const voter = new MultiFrameVoter();

    // 4 tight samples around T20 + 1 huge 11mm outlier spike
    voter.addFrameDetections([makeDet(t20.x + 0.4, t20.y - 0.3), makeDet(d16.x + 0.2, d16.y + 0.1)]);
    voter.addFrameDetections([makeDet(t20.x - 0.5, t20.y + 0.4), makeDet(d16.x - 0.3, d16.y - 0.2)]);
    voter.addFrameDetections([makeDet(t20.x + 9.5, t20.y - 6.0, 0.58), makeDet(d16.x + 0.1, d16.y + 0.3)]);
    voter.addFrameDetections([makeDet(t20.x + 0.2, t20.y + 0.2), makeDet(d16.x - 0.2, d16.y + 0.2)]);
    voter.addFrameDetections([makeDet(t20.x - 0.1, t20.y - 0.2)]);

    const results = voter.finalize({ ringScale: 1.0 });
    expect(results.length).toBe(2);

    const t20Res = results.find((d) => d.score.label === 'T20');
    const d16Res = results.find((d) => d.score.label === 'D16');
    expect(t20Res).toBeDefined();
    expect(d16Res).toBeDefined();
    if (t20Res) {
      expect(Math.hypot(t20Res.tip.x - t20.x, t20Res.tip.y - t20.y)).toBeLessThan(0.8);
      expect(t20Res.frameVotes).toBe(4);
    }
    if (d16Res) {
      expect(Math.hypot(d16Res.tip.x - d16.x, d16Res.tip.y - d16.y)).toBeLessThan(0.8);
      expect(d16Res.frameVotes).toBe(4);
    }
  });

  it('computes accurate wireDistanceMm and top-2 neighbor candidates on key wire boundaries', () => {
    // 1. T20 / S20 outer treble circular wire (r = 107.0 mm)
    const t20Outer = polarToCanonical(0, 106.5);
    const p1 = computeWireProximity(t20Outer.x, t20Outer.y);
    expect(p1.wireDistanceMm).toBeCloseTo(0.5, 1);
    expect(p1.nearestWire).toBe('treble_outer');
    expect(p1.neighborCandidates.map((c) => c.label)).toContain('20');

    // 2. T20 / T5 radial wire (angle = -9° = 351°)
    const t20NearT5 = polarToCanonical(351.8, 103);
    const p2 = computeWireProximity(t20NearT5.x, t20NearT5.y);
    expect(p2.wireDistanceMm).toBeLessThan(2.0);
    expect(p2.nearestWire).toBe('radial');
    expect(p2.neighborCandidates.map((c) => c.label)).toContain('T5');

    // 3. Inner BULL / Outer Bull (25) circular wire (r = 6.35 mm)
    const bullEdge = polarToCanonical(45, 5.9);
    const p3 = computeWireProximity(bullEdge.x, bullEdge.y);
    expect(p3.wireDistanceMm).toBeCloseTo(0.45, 1);
    expect(p3.nearestWire).toBe('inner_bull');
    expect(p3.neighborCandidates[0]?.label).toBe('25');

    // 4. Center of Single 20 outer bed (far from all wires)
    const s20Center = polarToCanonical(0, 134.5);
    const p4 = computeWireProximity(s20Center.x, s20Center.y);
    expect(p4.wireDistanceMm).toBeGreaterThan(15);
  });
});

describe('Pro Accuracy v2 — Stage 2 (ONNX DeepDarts/YOLO Pre/Post-Processing & Hybrid Fusion)', () => {
  it('preprocesses RGB to NCHW 640x640 with exact letterbox inverse mapping', () => {
    const srcW = 440;
    const srcH = 440;
    const rgb = new Float32Array(srcW * srcH * 3);
    // Solid bright pixel at T20 in canonical 440x440
    const t20 = polarToCanonical(0, 103);
    const tx = Math.round(t20.x);
    const ty = Math.round(t20.y);
    rgb[(ty * srcW + tx) * 3] = 255;
    rgb[(ty * srcW + tx) * 3 + 1] = 128;
    rgb[(ty * srcW + tx) * 3 + 2] = 0;

    const { tensor, meta } = preprocessRgbToNchw640(rgb, srcW, srcH);
    expect(tensor.length).toBe(3 * DEEPDARTS_INPUT_SIZE * DEEPDARTS_INPUT_SIZE);
    expect(meta.scale).toBeCloseTo(DEEPDARTS_INPUT_SIZE / WARP_SIZE, 5);

    // Check normalized range [0..1]
    for (let i = 0; i < 1000; i++) {
      expect(tensor[i]).toBeGreaterThanOrEqual(0);
      expect(tensor[i]).toBeLessThanOrEqual(1);
    }

    // Check inverse mapping recovers original canonical coordinate within < 0.01 px
    const box = {
      cx: tx * meta.scale + meta.padX,
      cy: ty * meta.scale + meta.padY,
      w: 16,
      h: 16,
      confidence: 0.9,
      classId: DART_TIP_CLASS_ID,
    };
    const recovered = mapBoxCenterToCanonical(box, meta);
    expect(Math.hypot(recovered.x - tx, recovered.y - ty)).toBeLessThan(0.01);

    // Also test non-square letterboxing (e.g., 640x480)
    const rectRgb = new Float32Array(640 * 480 * 3);
    const rectRes = preprocessRgbToNchw640(rectRgb, 640, 480);
    expect(rectRes.meta.padY).toBe(80);
    expect(rectRes.meta.padX).toBe(0);
  });

  it('decodes YOLOv8/11 [1, 9, N] and transposed [1, N, 9] tensors and applies class-aware NMS', () => {
    const N = 4;
    const C = 5;
    const data = new Float32Array((4 + C) * N);
    // Anchor 0: strong dart_tip at (320, 170)
    data[0 * N + 0] = 320;
    data[1 * N + 0] = 170;
    data[2 * N + 0] = 20;
    data[3 * N + 0] = 20;
    data[(4 + DART_TIP_CLASS_ID) * N + 0] = 0.91;

    // Anchor 1: overlapping duplicate dart_tip at (322, 171) -> should be suppressed by NMS
    data[0 * N + 1] = 322;
    data[1 * N + 1] = 171;
    data[2 * N + 1] = 20;
    data[3 * N + 1] = 20;
    data[(4 + DART_TIP_CLASS_ID) * N + 1] = 0.72;

    // Anchor 2: distinct dart_tip at (200, 300) -> should be kept
    data[0 * N + 2] = 200;
    data[1 * N + 2] = 300;
    data[2 * N + 2] = 18;
    data[3 * N + 2] = 18;
    data[(4 + DART_TIP_CLASS_ID) * N + 2] = 0.84;

    // Anchor 3: calibration corner class 0 at same spot as anchor 0 -> kept because different class
    data[0 * N + 3] = 320;
    data[1 * N + 3] = 170;
    data[2 * N + 3] = 20;
    data[3 * N + 3] = 20;
    data[(4 + 0) * N + 3] = 0.88;

    const decoded = decodeYoloOutput(data, [1, 4 + C, N], 0.25, C);
    expect(decoded.length).toBe(4);
    const afterNms = nmsBoxes(decoded, 0.45);
    expect(afterNms.length).toBe(3);
    expect(afterNms.filter((b) => b.classId === DART_TIP_CLASS_ID).length).toBe(2);

    // Transposed layout [1, N, 4+C]
    const transposed = new Float32Array(N * (4 + C));
    for (let i = 0; i < N; i++) {
      for (let k = 0; k < 4 + C; k++) {
        transposed[i * (4 + C) + k] = data[k * N + i];
      }
    }
    const decodedT = decodeYoloOutput(transposed, [1, N, 4 + C], 0.25, C);
    expect(decodedT.length).toBe(4);
  });

  it('fuses ONNX dart_tip predictions with diff mask to reject already-scored old darts', () => {
    const t20 = polarToCanonical(0, 103);
    const d16 = polarToCanonical(234, 166);
    const scale = DEEPDARTS_INPUT_SIZE / WARP_SIZE;
    const meta = { scale, padX: 0, padY: 0, srcW: WARP_SIZE, srcH: WARP_SIZE };

    const conf = new Float32Array(WARP_SIZE * WARP_SIZE);
    // Only T20 has active diff-mask pixels (NEW dart); D16 has 0 (OLD dart already in currentStepRef)
    for (let dy = -6; dy <= 6; dy++) {
      for (let dx = -3; dx <= 3; dx++) {
        const x = Math.round(t20.x) + dx;
        const y = Math.round(t20.y) + dy;
        conf[y * WARP_SIZE + x] = 0.85;
      }
    }

    const fakeAnalysis: ForegroundAnalysis = {
      confidence: conf,
      shadowMask: new Uint8Array(WARP_SIZE * WARP_SIZE),
      gradInnovation: new Float32Array(WARP_SIZE * WARP_SIZE),
      nccDissimilarity: new Float32Array(WARP_SIZE * WARP_SIZE),
      refLuma: new Float32Array(WARP_SIZE * WARP_SIZE),
      lumaDiff: new Float32Array(WARP_SIZE * WARP_SIZE),
      alphaMap: new Float32Array(WARP_SIZE * WARP_SIZE),
      shadowPixelsRejected: 42,
      exposureGain: [1, 1, 1],
      meanLuma: 110,
      boardSimilarity: 0.96,
      shiftApplied: { dx: 0, dy: 0 },
    };

    const boxes = [
      { cx: t20.x * scale, cy: t20.y * scale, w: 14, h: 14, confidence: 0.92, classId: DART_TIP_CLASS_ID },
      { cx: d16.x * scale, cy: d16.y * scale, w: 14, h: 14, confidence: 0.95, classId: DART_TIP_CLASS_ID },
      { cx: 320, cy: 100, w: 20, h: 20, confidence: 0.99, classId: 0 }, // cal_top, ignored
    ];

    const fused = fuseOnnxTipsWithDiffMask(boxes, meta, fakeAnalysis, {
      ringScale: 1.0,
      maxDarts: 3,
    });
    expect(fused.length).toBe(1);
    expect(fused[0].score.label).toBe('T20');
    expect(fused[0].backend).toBe('onnx');
    expect(fused[0].wireDistanceMm).toBeCloseTo(4.0, 1);
  });

  it('accepts confident ONNX black-tip via barrel corridor (+parallaxDir) and filters knownTipsInTurn', () => {
    const blackTip = polarToCanonical(0, 135); // Single 20 (matte-black sisal)
    const oldTip = polarToCanonical(234, 166); // D16 already scored in current turn
    const scale = DEEPDARTS_INPUT_SIZE / WARP_SIZE;
    const meta = { scale, padX: 0, padY: 0, srcW: WARP_SIZE, srcH: WARP_SIZE };
    const parallaxDir = { x: 1, y: 0 }; // tripod on left -> barrel leans +X

    const conf = new Float32Array(WARP_SIZE * WARP_SIZE);
    // ZERO confidence around blackTip itself (black point on black sisal)!
    // Put barrel diff signal ~25 mm along +parallaxDir (outside 15 mm tip radius, inside 10..45 mm corridor)
    for (let dy = -3; dy <= 3; dy++) {
      for (let dx = 22; dx <= 29; dx++) {
        const x = Math.round(blackTip.x) + dx;
        const y = Math.round(blackTip.y) + dy;
        conf[y * WARP_SIZE + x] = 0.72;
      }
    }
    // Strong diff signal right on oldTip (should STILL be rejected by knownTipsInTurn!)
    for (let dy = -4; dy <= 4; dy++) {
      for (let dx = -4; dx <= 4; dx++) {
        const x = Math.round(oldTip.x) + dx;
        const y = Math.round(oldTip.y) + dy;
        conf[y * WARP_SIZE + x] = 0.9;
      }
    }

    const fakeAnalysis: ForegroundAnalysis = {
      confidence: conf,
      shadowMask: new Uint8Array(WARP_SIZE * WARP_SIZE),
      gradInnovation: new Float32Array(WARP_SIZE * WARP_SIZE),
      nccDissimilarity: new Float32Array(WARP_SIZE * WARP_SIZE),
      refLuma: new Float32Array(WARP_SIZE * WARP_SIZE),
      lumaDiff: new Float32Array(WARP_SIZE * WARP_SIZE),
      alphaMap: new Float32Array(WARP_SIZE * WARP_SIZE),
      shadowPixelsRejected: 12,
      exposureGain: [1, 1, 1],
      meanLuma: 65,
      boardSimilarity: 0.95,
      shiftApplied: { dx: 0, dy: 0 },
    };

    const boxes = [
      { cx: blackTip.x * scale, cy: blackTip.y * scale, w: 16, h: 16, confidence: 0.62, classId: DART_TIP_CLASS_ID },
      { cx: (oldTip.x + 3) * scale, cy: (oldTip.y - 2) * scale, w: 16, h: 16, confidence: 0.94, classId: DART_TIP_CLASS_ID },
    ];

    const fused = fuseOnnxTipsWithDiffMask(boxes, meta, fakeAnalysis, {
      ringScale: 1.0,
      maxDarts: 3,
      parallaxDir,
      knownTipsInTurn: [oldTip],
    });
    expect(fused.length).toBe(1);
    expect(fused[0].score.label).toBe('20');
    expect(Math.hypot(fused[0].tip.x - blackTip.x, fused[0].tip.y - blackTip.y)).toBeLessThan(0.5);

    // Low-confidence box (< 0.45) with zero tip signal must NOT be rescued by barrel corridor
    const lowConfFused = fuseOnnxTipsWithDiffMask(
      [{ cx: blackTip.x * scale, cy: blackTip.y * scale, w: 16, h: 16, confidence: 0.35, classId: DART_TIP_CLASS_ID }],
      meta,
      fakeAnalysis,
      { ringScale: 1.0, maxDarts: 3, parallaxDir, knownTipsInTurn: [oldTip] }
    );
    expect(lowConfFused.length).toBe(0);
  });
});

describe('Pro Accuracy v2 — Stage 3 (Active Learning ZIP Exporter)', () => {
  it('produces a valid STORE ZIP archive with PK local header and EOCD record', async () => {
    const manifest = new TextEncoder().encode(JSON.stringify({ schema: 'dartvision-active-learning-v1', sampleCount: 1 }));
    const fakeJpg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0xff, 0xd9]);

    const blob = buildZipArchive([
      { path: 'annotations.json', data: manifest },
      { path: 'images/s_1_after.jpg', data: fakeJpg },
    ]);
    const bytes = new Uint8Array(await blob.arrayBuffer());
    const dv = new DataView(bytes.buffer);

    // Local file header signature PK\x03\x04
    expect(dv.getUint32(0, true)).toBe(0x04034b50);
    // EOCD signature PK\x05\x06 at tail (22 bytes before end)
    expect(dv.getUint32(bytes.byteLength - 22, true)).toBe(0x06054b50);
    // Total entries in EOCD = 2
    expect(dv.getUint16(bytes.byteLength - 12, true)).toBe(2);
    expect(dv.getUint16(bytes.byteLength - 14, true)).toBe(2);
  });
});

describe('CV stability & low-light regression fixes', () => {
  it('detects darts cleanly in very dim high-ISO light (meanLuma ~40, noiseSigma ~9) with active NCC channel', () => {
    const env = {
      lightLevel: 0.28,
      isoNoise: 9.0,
      shadowAngleDeg: 35,
      shadowStrength: 0.55,
      shadowLengthScale: 1.2,
      exposureShift: 1.08,
      sideLampGradient: 0.25,
    };
    const board = generateSyntheticCanonicalBoard(
      { lightLevel: env.lightLevel, sideLampGradient: env.sideLampGradient },
      31415
    );
    const refStack = new FrameStacker();
    for (let f = 0; f < 6; f++) {
      refStack.addFrame(renderSimulatedDartsOnBoard(board, [], { ...env, exposureShift: 1.0 }, 10 + f));
    }
    const { rgb: refRGB, metrics } = refStack.finalize();
    expect(metrics.meanLuma).toBeLessThan(55);

    const target = polarToCanonical(0, 103); // T20
    const dart = makeSimulatedDart(target, -55, 65, [242, 195, 50]);
    const throwStack = new FrameStacker();
    for (let f = 0; f < 6; f++) {
      throwStack.addFrame(renderSimulatedDartsOnBoard(board, [dart], env, 100 + f));
    }
    const { rgb: currRGB } = throwStack.finalize();

    const analysis = analyzeDartDifference(currRGB, refRGB, {
      ...DEFAULT_DETECTION_CONFIG,
      noiseSigma: 9.0,
      stackedFrames: 6,
      lowLightMode: true,
    });

    // NCC channel must remain active (not silenced by inflated nccVarFloor!)
    let activeNccPx = 0;
    for (let i = 0; i < analysis.nccDissimilarity.length; i++) {
      if (analysis.nccDissimilarity[i] > 0.25) activeNccPx++;
    }
    expect(activeNccPx).toBeGreaterThan(20);

    const det = locateDartTip(analysis, { ringScale: 1.0, blackPointsMode: true });
    expect(det).not.toBeNull();
    if (det) {
      expect(det.score.label).toBe('T20');
      expect(Math.hypot(det.tip.x - target.x, det.tip.y - target.y)).toBeLessThan(5.5);
    }
  });

  it('does not falsely push a thin/silver steel tip over matte-black sisal via Stage 5B in dim light', () => {
    const silverStyle = DART_STYLE_PRESETS[0]; // silver steel point
    const env = {
      lightLevel: 0.36,
      isoNoise: 5.5,
      shadowAngleDeg: 35,
      shadowStrength: 0.5,
      shadowLengthScale: 1.15,
      exposureShift: 1.0,
      sideLampGradient: 0.15,
    };
    const board = generateSyntheticCanonicalBoard(
      { lightLevel: env.lightLevel, sideLampGradient: env.sideLampGradient },
      27182
    );
    const cam = build3DSideTripodCamera({ yawDeg: -42, pitchDeg: -8, distanceMm: 830 });
    const bundle = buildHomographyBundle(cam.pointsNorm, cam.frameW, cam.frameH)!;

    // Aim at center of Single 20 (matte-black sisal)
    const target = polarToCanonical(0, 135);
    const proj = cam.projectDartToCanonical(target, 140);
    const dart = makeSimulatedDart(
      target,
      proj.leanAngleDeg,
      proj.lengthMm,
      silverStyle.flightColor,
      silverStyle
    );

    const throwStack = new FrameStacker();
    for (let f = 0; f < 6; f++) {
      throwStack.addFrame(renderSimulatedDartsOnBoard(board, [dart], env, 200 + f));
    }
    const { rgb: currRGB, metrics } = throwStack.finalize();

    const analysis = analyzeDartDifference(currRGB, board, {
      ...DEFAULT_DETECTION_CONFIG,
      noiseSigma: metrics.noiseSigma,
      stackedFrames: 6,
      lowLightMode: true,
      blackPointsMode: true,
    });

    const detBlackOn = locateDartTip(analysis, {
      ringScale: 1.0,
      parallaxDir: bundle.parallaxDir,
      perspectiveSkew: bundle.perspectiveSkew,
      blackPointsMode: true,
    });
    const detBlackOff = locateDartTip(analysis, {
      ringScale: 1.0,
      parallaxDir: bundle.parallaxDir,
      perspectiveSkew: bundle.perspectiveSkew,
      blackPointsMode: false,
    });

    expect(detBlackOn).not.toBeNull();
    expect(detBlackOff).not.toBeNull();
    if (detBlackOn && detBlackOff) {
      expect(detBlackOn.score.label).toBe('20');
      // Stage 5B must NOT shift the thin silver point significantly ahead
      const shift = Math.hypot(detBlackOn.tip.x - detBlackOff.tip.x, detBlackOn.tip.y - detBlackOff.tip.y);
      expect(shift).toBeLessThan(3.0);
    }
  });

  it('does not blend an undetected localized dart (changedPx 45..16000) into currentStepRef or emptyBoardRef', () => {
    const cleanBoard = generateSyntheticCanonicalBoard({ lightLevel: 0.55 }, 6060);
    const tracker = new DartVisionTracker({
      onDartDetected: () => undefined,
      onPulloutDetected: () => undefined,
      onReferenceCaptured: () => undefined,
    });
    tracker.setReferenceDirectly(cleanBoard, {
      meanLuma: 88,
      noiseSigma: 3.0,
      isLowLight: false,
      sideGradientRatio: 1.1,
      qualityScore: 88,
      statusLabel: 'Dobre',
      recommendedProfile: 'Dobre · stacking 3 kl.',
    });

    // Paint a compact 8x8 high-contrast patch (64 px > 45 px, < 16000 px) that fails dart length guard (< 11 mm)
    const patchFrame = new Float32Array(cleanBoard);
    const W = 440;
    for (let y = 113; y < 121; y++) {
      for (let x = 216; x < 224; x++) {
        const i = (y * W + x) * 3;
        patchFrame[i] = 250;
        patchFrame[i + 1] = 250;
        patchFrame[i + 2] = 250;
      }
    }

    const res = tracker.evaluateSettledFrame(patchFrame, 1000);
    expect(res).toBeNull();

    // Reference inside the patch area must remain UNCHANGED (not blended with 60% of patchFrame!)
    const ctx = tracker.getDetectionContext();
    expect(ctx.currentStepRef).not.toBeNull();
    expect(ctx.emptyBoardRef).not.toBeNull();
    const checkIdx = (117 * W + 220) * 3;
    expect(Math.abs((ctx.currentStepRef?.[checkIdx] ?? 0) - cleanBoard[checkIdx])).toBeLessThan(0.01);
    expect(Math.abs((ctx.emptyBoardRef?.[checkIdx] ?? 0) - cleanBoard[checkIdx])).toBeLessThan(0.01);
  });

  it('prevents false mid-turn pullout after dart 1 when there was no hand motion', () => {
    const cleanBoard = generateSyntheticCanonicalBoard({ lightLevel: 0.52 }, 7070);
    let pulloutFired = false;
    const detected: string[] = [];

    const tracker = new DartVisionTracker({
      onDartDetected: (d) => detected.push(d.score.label),
      onPulloutDetected: () => {
        pulloutFired = true;
      },
      onReferenceCaptured: () => undefined,
    });
    tracker.setReferenceDirectly(cleanBoard);

    const env = {
      lightLevel: 0.52,
      isoNoise: 2.0,
      shadowAngleDeg: 35,
      shadowStrength: 0.48,
      shadowLengthScale: 1.15,
      exposureShift: 1.0,
    };

    const d1 = makeSimulatedDart(polarToCanonical(0, 103), -55, 62, [235, 60, 50]); // T20
    tracker.evaluateSettledFrame(renderSimulatedDartsOnBoard(cleanBoard, [d1], env, 1), 1000);
    expect(detected).toEqual(['T20']);
    expect(tracker.getState()).toBe('IDLE_READY');

    // Single sudden empty-looking frame with NO prior hand motion must NOT immediately fire pullout
    tracker.evaluateSettledFrame(cleanBoard, 2000);
    expect(pulloutFired).toBe(false);
    expect(tracker.getDetectionContext().dartCountOnBoard).toBe(1);

    // Only a SECOND consecutive very clean confirmation (boardSimilarity >= 0.94 && scoringActivePx < 140) fires pullout
    tracker.evaluateSettledFrame(cleanBoard, 3000);
    expect(pulloutFired).toBe(true);
    expect(tracker.getDetectionContext().dartCountOnBoard).toBe(0);
  });

  it('never blinks into MOTION on Dual-Resolution switches (384p low-res <-> 1080p ROI)', () => {
    const sharpBoard = generateSyntheticCanonicalBoard({ lightLevel: 0.65 }, 9090);
    // Simulate a 384p blurry / slightly shifted frame compared to crisp 1080p ROI
    const W = 440;
    const blurryLowRes = new Float32Array(sharpBoard.length);
    for (let y = 0; y < W; y++) {
      const sy = Math.min(W - 1, Math.max(0, y + 1));
      for (let x = 0; x < W; x++) {
        const sx = Math.min(W - 1, Math.max(0, x + 1));
        const sx2 = Math.min(W - 1, x + 2);
        const i = (y * W + x) * 3;
        const a = (sy * W + sx) * 3;
        const b = (sy * W + sx2) * 3;
        blurryLowRes[i] = (sharpBoard[a] + sharpBoard[b]) * 0.5;
        blurryLowRes[i + 1] = (sharpBoard[a + 1] + sharpBoard[b + 1]) * 0.5;
        blurryLowRes[i + 2] = (sharpBoard[a + 2] + sharpBoard[b + 2]) * 0.5;
      }
    }

    const detected: string[] = [];
    const tracker = new DartVisionTracker({
      onDartDetected: (d) => detected.push(d.score.label),
      onPulloutDetected: () => undefined,
      onReferenceCaptured: () => undefined,
    });
    tracker.setReferenceDirectly(sharpBoard);

    // 1. Alternating high-res & blurry low-res frames must NEVER blink into MOTION!
    let t = 1000;
    for (let k = 0; k < 10; k++) {
      tracker.processCanonicalFrame(k % 2 === 0 ? sharpBoard : blurryLowRes, t, k % 2 === 0);
      expect(tracker.getState()).toBe('IDLE_READY');
      t += 33;
    }

    // 2. Sharp emptyBoardRef must stay uncorrupted by blurry low-res frames
    const ctx = tracker.getDetectionContext();
    const checkIdx = (117 * W + 220) * 3;
    expect(Math.abs((ctx.emptyBoardRef?.[checkIdx] ?? 0) - sharpBoard[checkIdx])).toBeLessThan(0.01);

    // 3. Real dart thrown while in low-res watch mode -> transitions cleanly to STABILIZING (high-res) & scores T20!
    const env = {
      lightLevel: 0.65,
      isoNoise: 2.0,
      shadowAngleDeg: 35,
      shadowStrength: 0.45,
      shadowLengthScale: 1.1,
      exposureShift: 1.0,
    };
    const d1 = makeSimulatedDart(polarToCanonical(0, 103), -55, 62, [240, 200, 50]);
    const sharpWithDart = renderSimulatedDartsOnBoard(sharpBoard, [d1], env, 1);
    const blurryWithDart = new Float32Array(sharpWithDart.length);
    for (let y = 0; y < W; y++) {
      const sy = Math.min(W - 1, y + 1);
      for (let x = 0; x < W; x++) {
        const sx = Math.min(W - 1, x + 1);
        const sx2 = Math.min(W - 1, x + 2);
        const i = (y * W + x) * 3;
        const a = (sy * W + sx) * 3;
        const b = (sy * W + sx2) * 3;
        blurryWithDart[i] = (sharpWithDart[a] + sharpWithDart[b]) * 0.5;
        blurryWithDart[i + 1] = (sharpWithDart[a + 1] + sharpWithDart[b + 1]) * 0.5;
        blurryWithDart[i + 2] = (sharpWithDart[a + 2] + sharpWithDart[b + 2]) * 0.5;
      }
    }

    // Simulate realistic throw: low-res watch mode -> brief dart/hand motion frame -> dart stuck on T20
    const blurryFlight = new Float32Array(blurryLowRes);
    for (let y = 70; y < 180; y++) {
      for (let x = 180; x < 260; x++) {
        const i = (y * W + x) * 3;
        blurryFlight[i] = 220;
        blurryFlight[i + 1] = 170;
        blurryFlight[i + 2] = 120;
      }
    }
    tracker.processCanonicalFrame(blurryLowRes, (t += 33), false);
    tracker.processCanonicalFrame(blurryFlight, (t += 33), false);
    expect(tracker.getState()).toBe('MOTION');

    // Dart lands and stays still for 4 low-res frames -> enters STABILIZING (wants high-res!)
    tracker.processCanonicalFrame(blurryWithDart, (t += 33), false); // settles vs flight (still moving)
    tracker.processCanonicalFrame(blurryWithDart, (t += 33), false); // calm #1
    tracker.processCanonicalFrame(blurryWithDart, (t += 33), false); // calm #2
    tracker.processCanonicalFrame(blurryWithDart, (t += 33), false); // calm #3 -> STABILIZING
    expect(tracker.getState()).toBe('STABILIZING');
    expect(tracker.wantsHighResFrame()).toBe(true);

    // Feed crisp high-res frames during STABILIZING: must NOT kick back to MOTION and must detect T20!
    for (let f = 0; f < 6 && detected.length === 0; f++) {
      tracker.processCanonicalFrame(sharpWithDart, (t += 33), true);
      expect(tracker.getState()).not.toBe('MOTION');
    }
    expect(detected).toEqual(['T20']);
  });
});
