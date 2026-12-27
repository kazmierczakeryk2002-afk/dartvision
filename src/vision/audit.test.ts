import fs from 'node:fs';
import sharp from 'sharp';
import { describe, expect, it } from 'vitest';
import { autoDetectDartboard } from './autoDetectBoard';
import {
  WARP_CENTER,
  polarToCanonical,
} from './boardGeometry';
import {
  buildHomographyBundle,
  warpFrameToCanonicalRGB,
} from './homography';
import {
  FrameStacker,
  analyzeDartDifference,
  buildAutoCalibratedConfig,
} from './shadowInvariant';
import {
  DART_STYLE_PRESETS,
  type DartStylePreset,
  type SimulationEnvironment,
  build3DSideTripodCamera,
  generateSyntheticCanonicalBoard,
  makeSimulatedDart,
  renderSimulatedDartsOnBoard,
} from './simulator';
import { locateDartTip } from './tipLocator';

const REAL_BOARD_PHOTO =
  '/home/antigravity/upload/66d019b8-b747-47c1-aef9-d79d0a6d4220/image.jpg';

const STANDARD_TARGETS = [
  { name: 'T20', pt: polarToCanonical(0, 103), expected: 'T20' },
  { name: 'BULL', pt: { x: WARP_CENTER + 0.5, y: WARP_CENTER - 0.5 }, expected: 'BULL' },
  { name: 'D16', pt: polarToCanonical(234, 166), expected: 'D16' },
  { name: 'T19', pt: polarToCanonical(198, 103), expected: 'T19' },
] as const;

interface AuditRow {
  group: string;
  scenario: string;
  hits: number;
  total: number;
  meanErrMm: number;
  maxErrMm: number;
  avgShadowRej: number;
  notes: string;
}

function runScenario(params: {
  baseBoard: Float32Array;
  env: SimulationEnvironment;
  yawDeg: number;
  pitchDeg: number;
  distanceMm?: number;
  style?: DartStylePreset;
  usePerspectiveWarp?: boolean;
  seedOffset?: number;
}): {
  hits: number;
  total: number;
  meanErrMm: number;
  maxErrMm: number;
  avgShadowRej: number;
  misses: string[];
} {
  const cam = build3DSideTripodCamera({
    yawDeg: params.yawDeg,
    pitchDeg: params.pitchDeg,
    distanceMm: params.distanceMm ?? 830,
  });
  const bundle = buildHomographyBundle(cam.pointsNorm, cam.frameW, cam.frameH)!;
  const style = params.style ?? DART_STYLE_PRESETS[0];
  const seedBase = params.seedOffset ?? 100;

  // 1. Capture stacked reference & auto-calibrate conditions!
  // For perspective-warped scenarios, ray-cast the clean skewed camera frame and warp it through
  // our 4-point homography (testing true 3D perspective distortion & bilinear resampling), then
  // stack frames with realistic per-frame sensor noise!
  const warpedBase = params.usePerspectiveWarp
    ? warpFrameToCanonicalRGB(
        cam.renderPerspectiveRGBA(params.baseBoard),
        cam.frameW,
        cam.frameH,
        bundle.canonicalToSrc
      )
    : params.baseBoard;

  const refStack = new FrameStacker();
  for (let f = 0; f < 6; f++) {
    refStack.addFrame(
      renderSimulatedDartsOnBoard(
        warpedBase,
        [],
        { ...params.env, exposureShift: 1.0 },
        seedBase + f
      )
    );
  }
  const { rgb: refRGB, metrics } = refStack.finalize();
  const autoCfg = buildAutoCalibratedConfig(metrics);
  const stackCount = Math.min(8, autoCfg.stackedFrames ?? 6);
  const effectiveCfg = { ...autoCfg, stackedFrames: stackCount };

  let hits = 0;
  let errSum = 0;
  let maxErr = 0;
  let shSum = 0;
  const misses: string[] = [];

  for (let idx = 0; idx < STANDARD_TARGETS.length; idx++) {
    const target = STANDARD_TARGETS[idx];
    const proj = cam.projectDartToCanonical(target.pt, 140);
    const dart = makeSimulatedDart(
      target.pt,
      proj.leanAngleDeg,
      proj.lengthMm,
      style.flightColor,
      style
    );

    // Render clean dart + side-lamp shadow (and perspective-warp through skewed side camera when enabled!)
    const dartNoNoise = renderSimulatedDartsOnBoard(
      params.baseBoard,
      [dart],
      { ...params.env, isoNoise: 0, exposureShift: 1.0 },
      seedBase + 500 + idx
    );
    const warpedDartClean = params.usePerspectiveWarp
      ? warpFrameToCanonicalRGB(
          cam.renderPerspectiveRGBA(dartNoNoise),
          cam.frameW,
          cam.frameH,
          bundle.canonicalToSrc
        )
      : dartNoNoise;

    const throwStack = new FrameStacker();
    for (let f = 0; f < stackCount; f++) {
      throwStack.addFrame(
        renderSimulatedDartsOnBoard(
          warpedDartClean,
          [],
          params.env,
          seedBase + 500 + idx * 30 + f
        )
      );
    }
    const { rgb: currRGB } = throwStack.finalize();

    const analysis = analyzeDartDifference(currRGB, refRGB, effectiveCfg);
    shSum += analysis.shadowPixelsRejected;

    const det = locateDartTip(analysis, {
      ringScale: 1.0,
      parallaxDir: bundle.parallaxDir,
      perspectiveSkew: bundle.perspectiveSkew,
    });

    if (!det) {
      misses.push(`${target.name}:NULL`);
      maxErr = Math.max(maxErr, 99);
      errSum += 99;
      continue;
    }

    const err = Math.hypot(det.tip.x - target.pt.x, det.tip.y - target.pt.y);
    errSum += err;
    if (err > maxErr) maxErr = err;
    if (det.score.label === target.expected && err < 6.0) {
      hits++;
    } else {
      misses.push(`${target.name}->${det.score.label}(${err.toFixed(1)}mm)`);
    }
  }

  return {
    hits,
    total: STANDARD_TARGETS.length,
    meanErrMm: errSum / STANDARD_TARGETS.length,
    maxErrMm: maxErr,
    avgShadowRej: Math.round(shSum / STANDARD_TARGETS.length),
    misses,
  };
}

describe('Comprehensive Multi-Condition DartVision CV Audit', () => {
  it('audits camera angles, lighting levels, side-lamp shadow angles, dart colors/shapes, and real GOAT photo', async () => {
    const rows: AuditRow[] = [];

    // 1. CAMERA ANGLES AUDIT (Full 3D perspective projection -> Homography warp -> CV!)
    const angleCases = [
      { label: 'Na wprost (0°, -10°)', yaw: 0, pitch: -10 },
      { label: 'Z boku z lewej (32°, -8°)', yaw: -32, pitch: -8 },
      { label: 'Ostro z boku z lewej (48°, -6°)', yaw: -48, pitch: -6 },
      { label: 'Ostro z boku z prawej (+46°, -8°)', yaw: 46, pitch: -8 },
      { label: 'Z boku z dołu (-38°, -22°)', yaw: -38, pitch: -22 },
      { label: 'Z boku z góry (+36°, +20°)', yaw: 36, pitch: 20 },
    ];
    const stdDimEnv: SimulationEnvironment = {
      lightLevel: 0.5,
      isoNoise: 5.5,
      shadowAngleDeg: 35,
      shadowStrength: 0.52,
      shadowLengthScale: 1.15,
      exposureShift: 1.05,
      sideLampGradient: 0.25,
    };
    const stdDimBoard = generateSyntheticCanonicalBoard({ lightLevel: stdDimEnv.lightLevel, sideLampGradient: stdDimEnv.sideLampGradient }, 101);

    for (let i = 0; i < angleCases.length; i++) {
      const ac = angleCases[i];
      const res = runScenario({
        baseBoard: stdDimBoard,
        env: stdDimEnv,
        yawDeg: ac.yaw,
        pitchDeg: ac.pitch,
        usePerspectiveWarp: true,
        seedOffset: 1000 + i * 100,
      });
      rows.push({
        group: 'Kąt statywu (3D Warp)',
        scenario: ac.label,
        ...res,
        notes: res.misses.length ? res.misses.join(', ') : 'OK',
      });
    }

    // 2. LIGHTING CONDITIONS AUDIT (with side tripod -40°)
    const lightCases: { label: string; env: SimulationEnvironment }[] = [
      { label: 'Światło dzienne (100%, σ=1.5)', env: { ...stdDimEnv, lightLevel: 1.0, isoNoise: 1.5, sideLampGradient: 0.1 } },
      { label: 'Normalny pokój (70%, σ=3.0)', env: { ...stdDimEnv, lightLevel: 0.7, isoNoise: 3.0 } },
      { label: 'Słaba lampka wieczorna (42%, σ=6.5)', env: { ...stdDimEnv, lightLevel: 0.42, isoNoise: 6.5 } },
      { label: 'Bardzo ciemny pokój (28%, σ=9.0)', env: { ...stdDimEnv, lightLevel: 0.28, isoNoise: 9.0 } },
      { label: 'Silny gradient bocznej lampy (50%, grad 42%)', env: { ...stdDimEnv, lightLevel: 0.5, isoNoise: 5.0, sideLampGradient: 0.42 } },
      { label: 'Skok auto-ekspozycji (+18%)', env: { ...stdDimEnv, lightLevel: 0.46, isoNoise: 6.0, exposureShift: 1.18 } },
    ];
    for (let i = 0; i < lightCases.length; i++) {
      const lc = lightCases[i];
      const board = generateSyntheticCanonicalBoard(
        { lightLevel: lc.env.lightLevel, sideLampGradient: lc.env.sideLampGradient },
        200 + i
      );
      const res = runScenario({
        baseBoard: board,
        env: lc.env,
        yawDeg: -40,
        pitchDeg: -8,
        usePerspectiveWarp: false,
        seedOffset: 2000 + i * 100,
      });
      rows.push({
        group: 'Oświetlenie',
        scenario: lc.label,
        ...res,
        notes: res.misses.length ? res.misses.join(', ') : 'OK',
      });
    }

    // 3. SIDE-LAMP SHADOW ANGLES & STRENGTHS AUDIT (from side tripod -42°)
    const shadowCases = [
      { label: 'Cień w prawo (0°, 55%)', ang: 0, str: 0.55 },
      { label: 'Cień prawo-dół (45°, 58%)', ang: 45, str: 0.58 },
      { label: 'Cień w dół (90°, 55%)', ang: 90, str: 0.55 },
      { label: 'Cień w lewo (180°, 58%)', ang: 180, str: 0.58 },
      { label: 'Cień lewo-góra (225°, 55%)', ang: 225, str: 0.55 },
      { label: 'Ekstremalny cień (35°, 62%)', ang: 35, str: 0.62 },
    ];
    for (let i = 0; i < shadowCases.length; i++) {
      const sc = shadowCases[i];
      const res = runScenario({
        baseBoard: stdDimBoard,
        env: { ...stdDimEnv, shadowAngleDeg: sc.ang, shadowStrength: sc.str },
        yawDeg: -42,
        pitchDeg: -8,
        usePerspectiveWarp: false,
        seedOffset: 3000 + i * 100,
      });
      rows.push({
        group: 'Kąt i siła cienia',
        scenario: sc.label,
        ...res,
        notes: res.misses.length ? res.misses.join(', ') : 'OK',
      });
    }

    // 4. DART COLORS & SHAPES AUDIT (all 6 presets from side tripod -42° in dim light + shadow!)
    for (let i = 0; i < DART_STYLE_PRESETS.length; i++) {
      const style = DART_STYLE_PRESETS[i];
      const res = runScenario({
        baseBoard: stdDimBoard,
        env: { ...stdDimEnv, lightLevel: 0.45, shadowStrength: 0.54 },
        yawDeg: -42,
        pitchDeg: -8,
        style,
        usePerspectiveWarp: false,
        seedOffset: 4000 + i * 100,
      });
      rows.push({
        group: 'Kolor / kształt lotki',
        scenario: style.label,
        ...res,
        notes: res.misses.length ? res.misses.join(', ') : 'OK',
      });
    }

    // 5. USER REAL GOAT EVERSCORE BOARD PHOTO + 42° SIDE CAMERA + DIM LIGHT + SHADOW
    if (fs.existsSync(REAL_BOARD_PHOTO)) {
      const { data, info } = await sharp(REAL_BOARD_PHOTO)
        .rotate()
        .resize(720, undefined, { fit: 'inside' })
        .ensureAlpha()
        .raw()
        .toBuffer({ resolveWithObject: true });

      const auto = autoDetectDartboard(data, info.width, info.height);
      const photoBundle = buildHomographyBundle(auto.pointsNorm, info.width, info.height)!;
      const realCanonical = warpFrameToCanonicalRGB(
        data,
        info.width,
        info.height,
        photoBundle.canonicalToSrc
      );
      const dimReal = new Float32Array(realCanonical.length);
      for (let k = 0; k < realCanonical.length; k++) dimReal[k] = realCanonical[k] * 0.42;

      const res = runScenario({
        baseBoard: dimReal,
        env: { ...stdDimEnv, lightLevel: 0.42, isoNoise: 6.0, shadowStrength: 0.55 },
        yawDeg: -42,
        pitchDeg: -8,
        usePerspectiveWarp: true,
        seedOffset: 5000,
      });
      rows.push({
        group: 'Prawdziwe zdjęcie GOAT',
        scenario: 'GOAT Everscore (bok 42°, ciemno 42%, cień 55%)',
        ...res,
        notes: res.misses.length ? res.misses.join(', ') : 'OK',
      });
    }

    // Print crisp audit table
    let totalHits = 0;
    let totalThrows = 0;
    console.log('\n=== DARTVISION MULTI-CONDITION CV AUDIT ===');
    for (const r of rows) {
      totalHits += r.hits;
      totalThrows += r.total;
      console.log(
        `[${r.group}] ${r.scenario} => ${r.hits}/${r.total} | meanErr=${r.meanErrMm.toFixed(
          2
        )}mm maxErr=${r.maxErrMm.toFixed(2)}mm | shRej=${r.avgShadowRej}px | ${r.notes}`
      );
    }
    const overallPct = (totalHits / Math.max(1, totalThrows)) * 100;
    console.log(
      `OVERALL AUDIT SCORE: ${totalHits}/${totalThrows} (${overallPct.toFixed(1)}%)\n`
    );

    expect(overallPct).toBeGreaterThanOrEqual(94);
  }, 60000);
});
