import {
  BOARD_MM,
  CALIBRATION_ANCHORS,
  type Point2D,
  WARP_CENTER,
  WARP_SIZE,
} from './boardGeometry';

export type DartFlightShape = 'standard' | 'slim' | 'pear' | 'kite';
export type DartBarrelShape = 'straight' | 'torpedo' | 'slim';

export interface DartStylePreset {
  id: string;
  label: string;
  barrelShape: DartBarrelShape;
  flightShape: DartFlightShape;
  pointColor: [number, number, number];
  barrelColor: [number, number, number];
  shaftColor: [number, number, number];
  flightColor: [number, number, number];
}

export const DART_STYLE_PRESETS: readonly DartStylePreset[] = [
  {
    id: 'classic-gold',
    label: 'Klasyczne (Srebro + Żółte Standard)',
    barrelShape: 'straight',
    flightShape: 'standard',
    pointColor: [188, 194, 202],
    barrelColor: [172, 178, 186],
    shaftColor: [42, 44, 50],
    flightColor: [238, 196, 48],
  },
  {
    id: 'black-point-pro',
    label: 'Czarne groty (Matowy czarny grot + Czarny wolfram)',
    barrelShape: 'straight',
    flightShape: 'standard',
    pointColor: [18, 20, 24],
    barrelColor: [44, 48, 54],
    shaftColor: [24, 26, 30],
    flightColor: [38, 42, 50],
  },
  {
    id: 'stealth-black',
    label: 'Czarne Stealth (Matowa czerń + Szare)',
    barrelShape: 'slim',
    flightShape: 'standard',
    pointColor: [22, 24, 28],
    barrelColor: [32, 34, 38],
    shaftColor: [26, 28, 32],
    flightColor: [46, 50, 58],
  },
  {
    id: 'white-slim',
    label: 'Białe Slim (Wąskie piórko + Chrom)',
    barrelShape: 'slim',
    flightShape: 'slim',
    pointColor: [204, 208, 214],
    barrelColor: [198, 202, 208],
    shaftColor: [228, 230, 234],
    flightColor: [242, 240, 235],
  },
  {
    id: 'torpedo-red',
    label: 'Torpedo Złote + Czerwone (kolor T20)',
    barrelShape: 'torpedo',
    flightShape: 'kite',
    pointColor: [184, 188, 194],
    barrelColor: [208, 166, 74],
    shaftColor: [38, 38, 42],
    flightColor: [206, 42, 38],
  },
  {
    id: 'chrome-green',
    label: 'Chrom + Zielone Pear (kolor D16/Bull)',
    barrelShape: 'straight',
    flightShape: 'pear',
    pointColor: [190, 195, 202],
    barrelColor: [178, 184, 192],
    shaftColor: [44, 52, 48],
    flightColor: [32, 154, 78],
  },
  {
    id: 'neon-blue',
    label: 'Ciemny wolfram + Błękitne K-Flex',
    barrelShape: 'straight',
    flightShape: 'standard',
    pointColor: [185, 190, 198],
    barrelColor: [74, 78, 86],
    shaftColor: [56, 178, 232],
    flightColor: [58, 188, 242],
  },
] as const;

export interface SimulatedDartSpec {
  tipX: number; // canonical 0..440
  tipY: number;
  /** Direction vector in which the dart body extends from tip to flight (angle in deg) */
  leanAngleDeg: number;
  /** Projected length from tip to flight end in mm (typical 45..135 mm depending on tripod angle) */
  lengthMm: number;
  flightColor: [number, number, number];
  barrelColor?: [number, number, number];
  shaftColor?: [number, number, number];
  pointColor?: [number, number, number];
  barrelShape?: DartBarrelShape;
  flightShape?: DartFlightShape;
}

export interface SimulationEnvironment {
  /** Ambient lighting scale: 1.0 = normal room, 0.38 = dim evening lamp, 0.25 = very dark room */
  lightLevel: number;
  /** Sensor ISO noise std-dev (in 0..255 units): 1.5 bright, 7..14 dim high-ISO */
  isoNoise: number;
  /** Direction vector of cast shadow from side lamp (angle in deg: 0=right, 180=left, 45=down-right) */
  shadowAngleDeg: number;
  /** Cast shadow darkness factor (e.g. 0.45 = lamp shadow cuts light by 45%) */
  shadowStrength: number;
  /** Cast shadow length multiplier relative to dart length */
  shadowLengthScale: number;
  /** Optional simulated global auto-exposure shift between ref and throw */
  exposureShift?: number;
  /** Optional uneven left-to-right side-lamp light falloff (0 = even, 0.45 = strong lamp on one side) */
  sideLampGradient?: number;
}

export const DEFAULT_SIM_ENV: SimulationEnvironment = {
  lightLevel: 0.48,
  isoNoise: 6.5,
  shadowAngleDeg: 30,
  shadowStrength: 0.45,
  shadowLengthScale: 1.15,
  exposureShift: 1.0,
  sideLampGradient: 0.22,
};

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rng: () => number): number {
  const u1 = Math.max(1e-6, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Generate a realistic canonical 440x440 sisal bristle dartboard RGB buffer.
 */
export function generateSyntheticCanonicalBoard(
  env: Partial<SimulationEnvironment> = {},
  seed = 1337
): Float32Array {
  const light = env.lightLevel ?? 1.0;
  const sideGradStrength = env.sideLampGradient ?? 0.22;
  const rng = mulberry32(seed);
  const rgb = new Float32Array(WARP_SIZE * WARP_SIZE * 3);

  for (let y = 0; y < WARP_SIZE; y++) {
    const dy = y - WARP_CENTER;
    for (let x = 0; x < WARP_SIZE; x++) {
      const dx = x - WARP_CENTER;
      const r = Math.hypot(dx, dy);
      let ang = (Math.atan2(dy, dx) * 180) / Math.PI + 90;
      if (ang < 0) ang += 360;
      const sectorIdx = Math.floor(((ang + 9) % 360) / 18) % 20;
      const isEvenSector = sectorIdx % 2 === 0;

      let cr = 20, cg = 22, cb = 22;

      if (r <= BOARD_MM.INNER_BULL_R) {
        cr = 198; cg = 36; cb = 34;
      } else if (r <= BOARD_MM.OUTER_BULL_R) {
        cr = 26; cg = 134; cb = 66;
      } else if (r <= BOARD_MM.DOUBLE_OUTER_R) {
        const isRing =
          (r >= BOARD_MM.TREBLE_INNER_R && r <= BOARD_MM.TREBLE_OUTER_R) ||
          (r >= BOARD_MM.DOUBLE_INNER_R && r <= BOARD_MM.DOUBLE_OUTER_R);
        if (isRing) {
          if (isEvenSector) {
            cr = 198; cg = 36; cb = 34;
          } else {
            cr = 26; cg = 134; cb = 66;
          }
        } else {
          if (isEvenSector) {
            cr = 24; cg = 25; cb = 27;
          } else {
            cr = 228; cg = 218; cb = 196;
          }
        }

        const sectorBoundaryDist = Math.abs((((ang + 9) % 18) - 9) * (Math.PI / 180) * r);
        const onWire =
          sectorBoundaryDist < 0.7 ||
          Math.abs(r - BOARD_MM.DOUBLE_OUTER_R) < 0.8 ||
          Math.abs(r - BOARD_MM.DOUBLE_INNER_R) < 0.7 ||
          Math.abs(r - BOARD_MM.TREBLE_OUTER_R) < 0.7 ||
          Math.abs(r - BOARD_MM.TREBLE_INNER_R) < 0.7 ||
          Math.abs(r - BOARD_MM.OUTER_BULL_R) < 0.7 ||
          Math.abs(r - BOARD_MM.INNER_BULL_R) < 0.65;
        if (onWire) {
          cr = 150; cg = 154; cb = 158;
        }
      } else {
        cr = 18; cg = 19; cb = 21;
      }

      const fiber = (rng() - 0.5) * 14;
      const sideGrad = 1.0 + ((x - WARP_CENTER) / WARP_SIZE) * sideGradStrength * 2;
      const scale = Math.max(0.12, light * sideGrad);

      const idx = (y * WARP_SIZE + x) * 3;
      rgb[idx] = Math.max(0, Math.min(255, (cr + fiber) * scale));
      rgb[idx + 1] = Math.max(0, Math.min(255, (cg + fiber) * scale));
      rgb[idx + 2] = Math.max(0, Math.min(255, (cb + fiber) * scale));
    }
  }

  return rgb;
}

/**
 * Render one or more physically realistic steel-tip darts of ANY shape & color
 * + HARSH SIDE-LAMP CAST SHADOWS + auto-exposure shift + low-light ISO noise.
 */
export function renderSimulatedDartsOnBoard(
  baseBoardRGB: Float32Array,
  darts: SimulatedDartSpec[],
  env: SimulationEnvironment,
  noiseSeed = 42
): Float32Array {
  const out = new Float32Array(baseBoardRGB);
  const W = WARP_SIZE;

  const shRad = (env.shadowAngleDeg * Math.PI) / 180;
  const shUx = Math.cos(shRad);
  const shUy = Math.sin(shRad);
  const shVx = -shUy;
  const shVy = shUx;

  // PASS 1: Cast directional side-lamp shadows onto the sisal plane
  for (const dart of darts) {
    const shLen = dart.lengthMm * env.shadowLengthScale;
    const minX = Math.max(0, Math.floor(Math.min(dart.tipX, dart.tipX + shUx * shLen) - 34));
    const maxX = Math.min(W - 1, Math.ceil(Math.max(dart.tipX, dart.tipX + shUx * shLen) + 34));
    const minY = Math.max(0, Math.floor(Math.min(dart.tipY, dart.tipY + shUy * shLen) - 34));
    const maxY = Math.min(W - 1, Math.ceil(Math.max(dart.tipY, dart.tipY + shUy * shLen) + 34));

    const flightShadowW =
      dart.flightShape === 'slim' ? 7.5 : dart.flightShape === 'pear' ? 10.5 : 13.5;

    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const dx = x - dart.tipX;
        const dy = y - dart.tipY;
        const t = dx * shUx + dy * shUy;
        if (t < 0 || t > shLen + 6) continue;
        const frac = t / Math.max(1, shLen);
        const perp = Math.abs(dx * shVx + dy * shVy);

        let halfWidth = 2.0;
        if (frac < 0.16) halfWidth = 1.6 + frac * 10;
        else if (frac < 0.65) halfWidth = 4.2;
        else halfWidth = 4.2 + Math.sin(((frac - 0.65) / 0.35) * Math.PI) * flightShadowW;

        const penumbra = 4.5 + frac * 4.5;
        if (perp <= halfWidth + penumbra) {
          const edgeFactor =
            perp <= halfWidth ? 1.0 : Math.max(0, 1 - (perp - halfWidth) / penumbra);
          const endFade = t > shLen ? Math.max(0, 1 - (t - shLen) / 6) : 1.0;
          const atten = 1 - env.shadowStrength * edgeFactor * endFade;
          const idx = (y * W + x) * 3;
          out[idx] = out[idx] * atten + 2.5 * (1 - atten);
          out[idx + 1] = out[idx + 1] * atten + 2.8 * (1 - atten);
          out[idx + 2] = out[idx + 2] * atten + 3.4 * (1 - atten);
        }
      }
    }
  }

  // PASS 2: Draw physical 3D-projected darts (supports all barrel & flight shapes & colors)
  for (const dart of darts) {
    const rad = (dart.leanAngleDeg * Math.PI) / 180;
    const ux = Math.cos(rad);
    const uy = Math.sin(rad);
    const vx = -uy;
    const vy = ux;
    const len = dart.lengthMm;
    const pointCol = dart.pointColor ?? [185, 190, 198];
    const barrelCol = dart.barrelColor ?? [168, 174, 182];
    const shaftCol = dart.shaftColor ?? [46, 48, 54];
    const [fr, fg, fb] = dart.flightColor;
    const barrelShape = dart.barrelShape ?? 'straight';
    const flightShape = dart.flightShape ?? 'standard';
    const light = env.lightLevel;

    const minX = Math.max(0, Math.floor(Math.min(dart.tipX, dart.tipX + ux * len) - 30));
    const maxX = Math.min(W - 1, Math.ceil(Math.max(dart.tipX, dart.tipX + ux * len) + 30));
    const minY = Math.max(0, Math.floor(Math.min(dart.tipY, dart.tipY + uy * len) - 30));
    const maxY = Math.min(W - 1, Math.ceil(Math.max(dart.tipY, dart.tipY + uy * len) + 30));

    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const dx = x - dart.tipX;
        const dy = y - dart.tipY;
        const t = dx * ux + dy * uy;
        if (t < 0 || t > len) continue;
        const frac = t / len;
        const perp = dx * vx + dy * vy;
        const absP = Math.abs(perp);

        let halfW = 0;
        let r = 0, g = 0, b = 0;

        if (frac < 0.15) {
          halfW = 0.95 + (frac / 0.15) * 0.95;
          r = pointCol[0]; g = pointCol[1]; b = pointCol[2];
        } else if (frac < 0.48) {
          const bFrac = (frac - 0.15) / 0.33;
          if (barrelShape === 'torpedo') {
            halfW = 2.6 + Math.sin(Math.pow(bFrac, 0.72) * Math.PI) * 2.5;
          } else if (barrelShape === 'slim') {
            halfW = 2.4 + Math.sin(bFrac * Math.PI) * 0.45;
          } else {
            halfW = 3.2 + Math.sin(bFrac * Math.PI) * 0.65;
          }
          const grip = Math.sin(t * 2.1) > 0.25 ? 0.74 : 1.08;
          r = barrelCol[0] * grip;
          g = barrelCol[1] * grip;
          b = barrelCol[2] * grip;
        } else if (frac < 0.70) {
          halfW = 2.15;
          r = shaftCol[0]; g = shaftCol[1]; b = shaftCol[2];
        } else {
          const fFrac = (frac - 0.70) / 0.30;
          if (flightShape === 'slim') {
            halfW = 2.1 + Math.sin(Math.min(1, fFrac * 1.1) * Math.PI * 0.88) * 6.8;
          } else if (flightShape === 'pear') {
            halfW = 2.2 + Math.sin(Math.pow(fFrac, 0.78) * Math.PI * 0.92) * 10.5;
          } else if (flightShape === 'kite') {
            halfW = fFrac < 0.45 ? 2.2 + (fFrac / 0.45) * 11.5 : 13.7 - ((fFrac - 0.45) / 0.55) * 7.0;
          } else {
            halfW = 2.2 + Math.sin(Math.min(1, fFrac * 1.15) * Math.PI * 0.85) * 14.5;
          }
          const wingShade = perp >= 0 ? 1.1 : 0.76;
          // Add subtle metallic/print trim stripe on dark flights (realistic branding/specular)
          const logoBoost = fr < 70 && fg < 70 && fb < 70 && Math.abs(fFrac - 0.52) < 0.14 && absP < halfW * 0.65 ? 55 : 0;
          r = fr * wingShade + logoBoost;
          g = fg * wingShade + logoBoost;
          b = fb * wingShade + logoBoost;
        }

        if (absP <= halfW) {
          const cylShade =
            frac < 0.70
              ? 0.65 + 0.48 * Math.cos((perp / (halfW + 0.1)) * Math.PI * 0.5)
              : 1.0;
          const idx = (y * W + x) * 3;
          out[idx] = Math.max(0, Math.min(255, r * cylShade * light));
          out[idx + 1] = Math.max(0, Math.min(255, g * cylShade * light));
          out[idx + 2] = Math.max(0, Math.min(255, b * cylShade * light));
        }
      }
    }
  }

  // PASS 3: Exposure shift + high-ISO sensor noise
  const exp = env.exposureShift ?? 1.0;
  const noise = env.isoNoise;
  if (exp !== 1.0 || noise > 0) {
    const rng = mulberry32(noiseSeed);
    for (let i = 0; i < out.length; i++) {
      const n = noise > 0 ? gaussianNoise(rng) * noise : 0;
      out[i] = Math.max(0, Math.min(255, out[i] * exp + n));
    }
  }

  return out;
}

export function makeSimulatedDart(
  tip: Point2D,
  leanAngleDeg = -58,
  lengthMm = 64,
  flightColor: [number, number, number] = [235, 198, 52],
  style?: Partial<DartStylePreset>
): SimulatedDartSpec {
  return {
    tipX: tip.x,
    tipY: tip.y,
    leanAngleDeg,
    lengthMm,
    flightColor: style?.flightColor ?? flightColor,
    barrelColor: style?.barrelColor,
    shaftColor: style?.shaftColor,
    pointColor: style?.pointColor,
    barrelShape: style?.barrelShape,
    flightShape: style?.flightShape,
  };
}

/**
 * TRUE 3D Side-Tripod Pinhole Camera Model!
 * Places a virtual phone camera at (yawDeg, pitchDeg, distMm) looking at the dartboard center:
 *   - yawDeg = -45 => camera mounted 45° to the LEFT of the board
 *   - yawDeg = +45 => camera mounted 45° to the RIGHT of the board
 *   - pitchDeg = -20 => camera mounted 20° BELOW board center
 *
 * Computes:
 *   1. Exact 4 normalized calibration points [5|20, 13|6, 17|3, 8|11] in the skewed camera image
 *   2. Exact 3D-projected canonical lean angle & projected length of a 145mm dart protruding
 *      perpendicular (+Z) out of the board from `(tipX, tipY)`!
 *   3. Full perspective-warped RGBA camera frame (srcW x srcH) so our audit can test the
 *      COMPLETE real-world pipeline (skewed camera frame -> 4-pt homography warp -> CV detector)!
 */
export interface SideTripodCameraConfig {
  yawDeg: number; // horizontal angle off perpendicular (-55 .. +55)
  pitchDeg: number; // vertical angle off perpendicular (-35 .. +35)
  distanceMm: number; // camera distance from board center (typical 650..1100 mm)
  frameW?: number;
  frameH?: number;
}

export interface ProjectedSideCameraGeometry {
  pointsNorm: [Point2D, Point2D, Point2D, Point2D];
  projectDartToCanonical: (tip: Point2D, dartPhysicalLenMm?: number) => {
    leanAngleDeg: number;
    lengthMm: number;
  };
  renderPerspectiveRGBA: (canonicalRGB: Float32Array) => Uint8ClampedArray;
  frameW: number;
  frameH: number;
}

export function build3DSideTripodCamera(
  cfg: SideTripodCameraConfig
): ProjectedSideCameraGeometry {
  const frameW = cfg.frameW ?? 640;
  const frameH = cfg.frameH ?? 480;
  const yaw = (cfg.yawDeg * Math.PI) / 180;
  const pitch = (cfg.pitchDeg * Math.PI) / 180;
  const dist = cfg.distanceMm;

  // Camera 3D position in board coordinates (board lies on Z=0, center=(0,0,0), +X=right, +Y=down, +Z=out toward room)
  const camX = dist * Math.sin(yaw) * Math.cos(pitch);
  const camY = dist * Math.sin(pitch);
  const camZ = dist * Math.cos(yaw) * Math.cos(pitch);

  // Look-at basis (camera looks from C toward origin O)
  const fLen = Math.hypot(-camX, -camY, -camZ);
  const fx = -camX / fLen, fy = -camY / fLen, fz = -camZ / fLen;
  // World up is (0, -1, 0) since +Y is down
  // Right vector = cross(forward, (0,1,0)) = (-fz, 0, fx) -> (0,0,-1)x(0,1,0) = (1,0,0)
  const rx0 = -fz;
  const ry0 = 0;
  const rz0 = fx;
  const rLen = Math.hypot(rx0, ry0, rz0) || 1;
  const rx = rx0 / rLen, ry = ry0 / rLen, rz = rz0 / rLen;
  // Down vector in camera space = cross(right, forward) -> (1,0,0)x(0,0,-1) = (0,1,0)! Exact!
  const dx = ry * fz - rz * fy;
  const dy = rz * fx - rx * fz;
  const dz = rx * fy - ry * fx;

  const focalPx = frameH * 0.92;
  const cxPx = frameW * 0.5;
  const cyPx = frameH * 0.5;

  const project3D = (wx: number, wy: number, wz: number): Point2D => {
    const vx = wx - camX;
    const vy = wy - camY;
    const vz = wz - camZ;
    const zCam = vx * fx + vy * fy + vz * fz;
    const xCam = vx * rx + vy * ry + vz * rz;
    const yCam = vx * dx + vy * dy + vz * dz;
    const invZ = 1 / Math.max(50, zCam);
    return {
      x: cxPx + focalPx * xCam * invZ,
      y: cyPx + focalPx * yCam * invZ,
    };
  };

  // Project the 4 exact outer-double calibration anchors
  const pointsNorm = CALIBRATION_ANCHORS.map((a) => {
    const p = project3D(a.canonical.x - WARP_CENTER, a.canonical.y - WARP_CENTER, 0);
    return { x: p.x / frameW, y: p.y / frameH };
  }) as [Point2D, Point2D, Point2D, Point2D];

  // Exact 3D similar-triangles projection of a perpendicular dart (length L along +Z) onto board plane Z=0
  const projectDartToCanonical = (tip: Point2D, dartPhysicalLenMm = 142) => {
    const tx = tip.x - WARP_CENTER;
    const ty = tip.y - WARP_CENTER;
    // Ray from camera (camX, camY, camZ) through flight (tx, ty, L) hits Z=0 at:
    const ratio = dartPhysicalLenMm / Math.max(80, camZ - dartPhysicalLenMm);
    const fxBoard = tip.x + (tx - camX) * ratio;
    const fyBoard = tip.y + (ty - camY) * ratio;
    const vxB = fxBoard - tip.x;
    const vyB = fyBoard - tip.y;
    return {
      leanAngleDeg: (Math.atan2(vyB, vxB) * 180) / Math.PI,
      lengthMm: Math.max(28, Math.min(148, Math.hypot(vxB, vyB))),
    };
  };

  // Render a full skewed camera frame (frameW x frameH RGBA) by ray-casting each camera pixel onto Z=0!
  const renderPerspectiveRGBA = (canonicalRGB: Float32Array): Uint8ClampedArray => {
    const rgba = new Uint8ClampedArray(frameW * frameH * 4);
    for (let py = 0; py < frameH; py++) {
      const ny = (py - cyPx) / focalPx;
      for (let px = 0; px < frameW; px++) {
        const nx = (px - cxPx) / focalPx;
        // Ray direction in world coords
        const rayX = fx + nx * rx + ny * dx;
        const rayY = fy + nx * ry + ny * dy;
        const rayZ = fz + nx * rz + ny * dz;

        const outIdx = (py * frameW + px) * 4;
        if (rayZ >= -1e-4) {
          rgba[outIdx] = 16;
          rgba[outIdx + 1] = 18;
          rgba[outIdx + 2] = 17;
          rgba[outIdx + 3] = 255;
          continue;
        }
        const t = -camZ / rayZ;
        const bx = camX + rayX * t + WARP_CENTER;
        const by = camY + rayY * t + WARP_CENTER;

        if (bx < 0 || by < 0 || bx >= WARP_SIZE - 1 || by >= WARP_SIZE - 1) {
          // Wall background outside board
          rgba[outIdx] = 28;
          rgba[outIdx + 1] = 24;
          rgba[outIdx + 2] = 20;
          rgba[outIdx + 3] = 255;
          continue;
        }

        const x0 = bx | 0;
        const y0 = by | 0;
        const fx0 = bx - x0;
        const fy0 = by - y0;
        const i00 = (y0 * WARP_SIZE + x0) * 3;
        const i10 = i00 + 3;
        const i01 = i00 + WARP_SIZE * 3;
        const i11 = i01 + 3;
        const w00 = (1 - fx0) * (1 - fy0);
        const w10 = fx0 * (1 - fy0);
        const w01 = (1 - fx0) * fy0;
        const w11 = fx0 * fy0;

        rgba[outIdx] = canonicalRGB[i00] * w00 + canonicalRGB[i10] * w10 + canonicalRGB[i01] * w01 + canonicalRGB[i11] * w11;
        rgba[outIdx + 1] = canonicalRGB[i00 + 1] * w00 + canonicalRGB[i10 + 1] * w10 + canonicalRGB[i01 + 1] * w01 + canonicalRGB[i11 + 1] * w11;
        rgba[outIdx + 2] = canonicalRGB[i00 + 2] * w00 + canonicalRGB[i10 + 2] * w10 + canonicalRGB[i01 + 2] * w01 + canonicalRGB[i11 + 2] * w11;
        rgba[outIdx + 3] = 255;
      }
    }
    return rgba;
  };

  return {
    pointsNorm,
    projectDartToCanonical,
    renderPerspectiveRGBA,
    frameW,
    frameH,
  };
}
