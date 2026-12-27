// Official BDO / WDF / PDC tournament steel-tip dartboard dimensions (in mm)
// Canonical warped board uses 1 px = 1.0 mm with center at (220, 220).

export const WARP_SIZE = 440;
export const WARP_CENTER = WARP_SIZE / 2; // 220
export const ML_WARP_SIZE = 640;

export const BOARD_MM = {
  INNER_BULL_R: 6.35,
  OUTER_BULL_R: 15.9,
  TREBLE_INNER_R: 99.0,
  TREBLE_OUTER_R: 107.0,
  DOUBLE_INNER_R: 162.0,
  DOUBLE_OUTER_R: 170.0,
  SURROUND_R: 215.0,
} as const;

// Standard clockwise sector order starting at 12 o'clock (0 deg)
export const SECTOR_ORDER = [
  20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5,
] as const;

export interface Point2D {
  x: number;
  y: number;
}

export type RingType =
  | 'INNER_BULL'
  | 'OUTER_BULL'
  | 'SINGLE_INNER'
  | 'TREBLE'
  | 'SINGLE_OUTER'
  | 'DOUBLE'
  | 'MISS';

export interface DartScoreResult {
  points: number;
  sector: number; // 1..20, 25 for bull, 0 for miss
  multiplier: 0 | 1 | 2 | 3;
  ring: RingType;
  label: string; // e.g. 'T20', 'D16', '20', 'BULL', '25', 'MISS'
  distanceMm: number;
  angleDeg: number; // clockwise from 12 o'clock [0, 360)
  boardX: number; // canonical warp X (0..440)
  boardY: number; // canonical warp Y (0..440)
}

export interface CalibrationAnchorDef {
  id: 'top' | 'right' | 'bottom' | 'left';
  label: string;
  shortLabel: string;
  wireName: string;
  angleDeg: number; // clockwise from 12 o'clock
  canonical: Point2D;
}

/**
 * Convert clockwise angle from 12 o'clock (in degrees) + radius (mm)
 * to canonical 440x440 image coordinates.
 */
export function polarToCanonical(angleDeg: number, radiusMm: number): Point2D {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return {
    x: WARP_CENTER + Math.cos(rad) * radiusMm,
    y: WARP_CENTER + Math.sin(rad) * radiusMm,
  };
}

/**
 * Four exact outer-double wire intersections, spaced exactly 90° apart:
 *  - 5 | 20  at -9°  (351°)
 *  - 13 | 6  at 81°
 *  - 17 | 3  at 171°
 *  - 8 | 11  at 261°
 * Because they form a perfect square on the outer double ring (r = 170 mm),
 * projective homography estimation is maximally well-conditioned.
 */
export const CALIBRATION_ANCHORS: readonly CalibrationAnchorDef[] = [
  {
    id: 'top',
    label: 'Góra: drut 5 | 20 (zewn. podwójna)',
    shortLabel: '5 | 20',
    wireName: '5 | 20',
    angleDeg: -9,
    canonical: polarToCanonical(-9, BOARD_MM.DOUBLE_OUTER_R),
  },
  {
    id: 'right',
    label: 'Prawo: drut 13 | 6 (zewn. podwójna)',
    shortLabel: '13 | 6',
    wireName: '13 | 6',
    angleDeg: 81,
    canonical: polarToCanonical(81, BOARD_MM.DOUBLE_OUTER_R),
  },
  {
    id: 'bottom',
    label: 'Dół: drut 17 | 3 (zewn. podwójna)',
    shortLabel: '17 | 3',
    wireName: '17 | 3',
    angleDeg: 171,
    canonical: polarToCanonical(171, BOARD_MM.DOUBLE_OUTER_R),
  },
  {
    id: 'left',
    label: 'Lewo: drut 8 | 11 (zewn. podwójna)',
    shortLabel: '8 | 11',
    wireName: '8 | 11',
    angleDeg: 261,
    canonical: polarToCanonical(261, BOARD_MM.DOUBLE_OUTER_R),
  },
] as const;

/**
 * Compute official dart score from canonical board pixel coordinates (0..440).
 */
export function scoreFromCanonicalPoint(
  boardX: number,
  boardY: number,
  ringScale = 1.0
): DartScoreResult {
  const dx = boardX - WARP_CENTER;
  const dy = boardY - WARP_CENTER;
  const distanceMm = Math.hypot(dx, dy) / ringScale;

  // Clockwise angle from 12 o'clock in [0, 360)
  let angleDeg = (Math.atan2(dy, dx) * 180) / Math.PI + 90;
  if (angleDeg < 0) angleDeg += 360;
  if (angleDeg >= 360) angleDeg -= 360;

  // Sector index: sector 20 spans [-9°, +9°), i.e., [351°, 360°) U [0°, 9°)
  const shifted = (angleDeg + 9) % 360;
  const sectorIdx = Math.floor(shifted / 18) % 20;
  const sector = SECTOR_ORDER[sectorIdx];

  if (distanceMm <= BOARD_MM.INNER_BULL_R) {
    return {
      points: 50,
      sector: 25,
      multiplier: 2,
      ring: 'INNER_BULL',
      label: 'BULL',
      distanceMm,
      angleDeg,
      boardX,
      boardY,
    };
  }

  if (distanceMm <= BOARD_MM.OUTER_BULL_R) {
    return {
      points: 25,
      sector: 25,
      multiplier: 1,
      ring: 'OUTER_BULL',
      label: '25',
      distanceMm,
      angleDeg,
      boardX,
      boardY,
    };
  }

  if (distanceMm > BOARD_MM.DOUBLE_OUTER_R) {
    return {
      points: 0,
      sector: 0,
      multiplier: 0,
      ring: 'MISS',
      label: 'MISS',
      distanceMm,
      angleDeg,
      boardX,
      boardY,
    };
  }

  if (distanceMm >= BOARD_MM.DOUBLE_INNER_R) {
    return {
      points: sector * 2,
      sector,
      multiplier: 2,
      ring: 'DOUBLE',
      label: `D${sector}`,
      distanceMm,
      angleDeg,
      boardX,
      boardY,
    };
  }

  if (distanceMm >= BOARD_MM.TREBLE_INNER_R && distanceMm <= BOARD_MM.TREBLE_OUTER_R) {
    return {
      points: sector * 3,
      sector,
      multiplier: 3,
      ring: 'TREBLE',
      label: `T${sector}`,
      distanceMm,
      angleDeg,
      boardX,
      boardY,
    };
  }

  const ring: RingType =
    distanceMm < BOARD_MM.TREBLE_INNER_R ? 'SINGLE_INNER' : 'SINGLE_OUTER';

  return {
    points: sector,
    sector,
    multiplier: 1,
    ring,
    label: `${sector}`,
    distanceMm,
    angleDeg,
    boardX,
    boardY,
  };
}

/**
 * Helper to create a manual DartScoreResult from ring + sector (for manual edits/overrides).
 */
export function createManualScore(
  sector: number,
  multiplier: 0 | 1 | 2 | 3
): DartScoreResult {
  if (multiplier === 0 || sector === 0) {
    return {
      points: 0,
      sector: 0,
      multiplier: 0,
      ring: 'MISS',
      label: 'MISS',
      distanceMm: 195,
      angleDeg: 0,
      boardX: WARP_CENTER,
      boardY: WARP_CENTER - 195,
    };
  }

  if (sector === 25) {
    const isInner = multiplier === 2;
    return {
      points: isInner ? 50 : 25,
      sector: 25,
      multiplier: isInner ? 2 : 1,
      ring: isInner ? 'INNER_BULL' : 'OUTER_BULL',
      label: isInner ? 'BULL' : '25',
      distanceMm: isInner ? 2 : 11,
      angleDeg: 0,
      boardX: WARP_CENTER,
      boardY: WARP_CENTER - (isInner ? 2 : 11),
    };
  }

  const idx = SECTOR_ORDER.indexOf(sector as (typeof SECTOR_ORDER)[number]);
  const angleDeg = idx >= 0 ? idx * 18 : 0;
  const radius =
    multiplier === 3 ? 103 : multiplier === 2 ? 166 : 134;
  const pt = polarToCanonical(angleDeg, radius);
  const ring: RingType =
    multiplier === 3 ? 'TREBLE' : multiplier === 2 ? 'DOUBLE' : 'SINGLE_OUTER';
  const label =
    multiplier === 3 ? `T${sector}` : multiplier === 2 ? `D${sector}` : `${sector}`;

  return {
    points: sector * multiplier,
    sector,
    multiplier,
    ring,
    label,
    distanceMm: radius,
    angleDeg,
    boardX: pt.x,
    boardY: pt.y,
  };
}

export type WireBoundaryType =
  | 'inner_bull'
  | 'outer_bull'
  | 'treble_inner'
  | 'treble_outer'
  | 'double_inner'
  | 'double_outer'
  | 'radial';

export interface WireProximityResult {
  wireDistanceMm: number;
  nearestWire: WireBoundaryType;
  neighborCandidates: DartScoreResult[];
}

/**
 * Compute exact Euclidean distance from a canonical board coordinate to the nearest
 * tournament circular or radial wire, plus the 2 most likely adjacent scoring fields
 * for one-tap correction on close/ambiguous darts.
 */
export function computeWireProximity(
  boardX: number,
  boardY: number,
  ringScale = 1.0
): WireProximityResult {
  const safeScale = ringScale > 0.05 ? ringScale : 1.0;
  const px = (boardX - WARP_CENTER) / safeScale;
  const py = (boardY - WARP_CENTER) / safeScale;
  const r = Math.hypot(px, py);

  let angleDeg = (Math.atan2(py, px) * 180) / Math.PI + 90;
  if (angleDeg < 0) angleDeg += 360;
  if (angleDeg >= 360) angleDeg -= 360;

  const primary = scoreFromCanonicalPoint(boardX, boardY, safeScale);

  const circularWires: readonly { id: WireBoundaryType; radius: number }[] = [
    { id: 'inner_bull', radius: BOARD_MM.INNER_BULL_R },
    { id: 'outer_bull', radius: BOARD_MM.OUTER_BULL_R },
    { id: 'treble_inner', radius: BOARD_MM.TREBLE_INNER_R },
    { id: 'treble_outer', radius: BOARD_MM.TREBLE_OUTER_R },
    { id: 'double_inner', radius: BOARD_MM.DOUBLE_INNER_R },
    { id: 'double_outer', radius: BOARD_MM.DOUBLE_OUTER_R },
  ];

  let wireDistanceMm = Infinity;
  let nearestWire: WireBoundaryType = 'double_outer';

  const rankedCandidates: { dist: number; score: DartScoreResult }[] = [];

  for (const w of circularWires) {
    const dist = Math.abs(r - w.radius);
    if (dist < wireDistanceMm) {
      wireDistanceMm = dist;
      nearestWire = w.id;
    }

    // Nudge across the circular wire to get the adjacent ring's score
    const targetR = r <= w.radius ? w.radius + 1.5 : Math.max(0.5, w.radius - 1.5);
    const nudgePt = polarToCanonical(angleDeg, targetR * safeScale);
    const cand = scoreFromCanonicalPoint(nudgePt.x, nudgePt.y, safeScale);
    if (cand.label !== primary.label) {
      rankedCandidates.push({ dist, score: cand });
    }
  }

  // Exact distance to nearest of the 20 radial wire segments (OUTER_BULL_R .. DOUBLE_OUTER_R)
  // Wires lie at angles k*18 - 9 degrees clockwise from 12 o'clock.
  let bestRadialDist = Infinity;
  let bestWireAngleDeg = -9;

  for (let k = 0; k < 20; k++) {
    const wireAngleDeg = k * 18 - 9;
    let deltaDeg = angleDeg - wireAngleDeg;
    while (deltaDeg > 180) deltaDeg -= 360;
    while (deltaDeg < -180) deltaDeg += 360;
    if (Math.abs(deltaDeg) > 45) continue;

    const deltaRad = (deltaDeg * Math.PI) / 180;
    const tRaw = r * Math.cos(deltaRad);
    const t = Math.max(BOARD_MM.OUTER_BULL_R, Math.min(BOARD_MM.DOUBLE_OUTER_R, tRaw));
    const wireRad = ((wireAngleDeg - 90) * Math.PI) / 180;
    const wx = Math.cos(wireRad) * t;
    const wy = Math.sin(wireRad) * t;
    const d = Math.hypot(px - wx, py - wy);
    if (d < bestRadialDist) {
      bestRadialDist = d;
      bestWireAngleDeg = wireAngleDeg;
    }
  }

  if (bestRadialDist < wireDistanceMm) {
    wireDistanceMm = bestRadialDist;
    nearestWire = 'radial';
  }

  // Add adjacent sector candidates across the nearest radial wire (when outside outer bull)
  if (Number.isFinite(bestRadialDist) && r >= BOARD_MM.OUTER_BULL_R - 3) {
    const clampR = Math.max(BOARD_MM.OUTER_BULL_R + 2, Math.min(BOARD_MM.DOUBLE_OUTER_R - 1, r));
    for (const side of [-2.2, 2.2]) {
      const nudgePt = polarToCanonical(bestWireAngleDeg + side, clampR * safeScale);
      const cand = scoreFromCanonicalPoint(nudgePt.x, nudgePt.y, safeScale);
      if (cand.label !== primary.label) {
        rankedCandidates.push({ dist: bestRadialDist, score: cand });
      }
    }
  }

  rankedCandidates.sort((a, b) => a.dist - b.dist);
  const seen = new Set<string>([primary.label]);
  const neighborCandidates: DartScoreResult[] = [];
  for (const item of rankedCandidates) {
    if (seen.has(item.score.label)) continue;
    seen.add(item.score.label);
    neighborCandidates.push(item.score);
    if (neighborCandidates.length >= 2) break;
  }

  return {
    wireDistanceMm,
    nearestWire,
    neighborCandidates,
  };
}
