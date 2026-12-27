import fs from 'node:fs';
import sharp from 'sharp';
import { describe, expect, it } from 'vitest';
import { autoDetectDartboard } from './autoDetectBoard';
import {
  CALIBRATION_ANCHORS,
  WARP_CENTER,
  polarToCanonical,
  scoreFromCanonicalPoint,
} from './boardGeometry';
import { DartVisionTracker } from './dartTracker';
import {
  applyHomography,
  buildHomographyBundle,
  warpFrameToCanonicalRGB,
} from './homography';
import {
  DEFAULT_DETECTION_CONFIG,
  FrameStacker,
  analyzeDartDifference,
} from './shadowInvariant';
import {
  generateSyntheticCanonicalBoard,
  makeSimulatedDart,
  renderSimulatedDartsOnBoard,
} from './simulator';
import { locateDartTip } from './tipLocator';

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
});
