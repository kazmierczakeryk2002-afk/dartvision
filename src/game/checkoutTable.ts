/**
 * Official Double-Out checkout suggestion calculator for 1, 2, or 3 darts remaining.
 * Uses curated pro routes first and falls back to exact algorithmic double-out search.
 */

const PRO_CHECKOUTS_3: Record<number, string[]> = {
  170: ['T20', 'T20', 'BULL'],
  167: ['T20', 'T19', 'BULL'],
  164: ['T20', 'T18', 'BULL'],
  161: ['T20', 'T17', 'BULL'],
  160: ['T20', 'T20', 'D20'],
  158: ['T20', 'T20', 'D19'],
  157: ['T20', 'T19', 'D20'],
  156: ['T20', 'T20', 'D18'],
  155: ['T20', 'T19', 'D19'],
  154: ['T20', 'T18', 'D20'],
  153: ['T20', 'T19', 'D18'],
  152: ['T20', 'T20', 'D16'],
  151: ['T20', 'T17', 'D20'],
  150: ['T20', 'T18', 'D18'],
  149: ['T20', 'T19', 'D16'],
  148: ['T20', 'T16', 'D20'],
  147: ['T20', 'T17', 'D18'],
  146: ['T20', 'T18', 'D16'],
  145: ['T20', 'T15', 'D20'],
  144: ['T20', 'T20', 'D12'],
  143: ['T20', 'T17', 'D16'],
  142: ['T20', 'T14', 'D20'],
  141: ['T20', 'T19', 'D12'],
  140: ['T20', 'T20', 'D10'],
  139: ['T19', 'T14', 'D20'],
  138: ['T20', 'T18', 'D12'],
  137: ['T19', 'T16', 'D16'],
  136: ['T20', 'T20', 'D8'],
  135: ['BULL', 'T15', 'D20'],
  134: ['T20', 'T14', 'D16'],
  133: ['T20', 'T19', 'D8'],
  132: ['BULL', 'BULL', 'D16'],
  131: ['T20', 'T13', 'D16'],
  130: ['T20', 'T20', 'D5'],
  129: ['T19', 'T16', 'D12'],
  128: ['T18', 'T14', 'D16'],
  127: ['T20', 'T17', 'D8'],
  126: ['T19', 'T19', 'D6'],
  125: ['25', 'T20', 'D20'],
  124: ['T20', 'T16', 'D8'],
  123: ['T19', 'T16', 'D9'],
  122: ['T18', 'T20', 'D4'],
  121: ['T20', 'T11', 'D14'],
  120: ['T20', '20', 'D20'],
  110: ['T20', '18', 'D16'],
  107: ['T19', '18', 'D16'],
  104: ['T18', '18', 'D16'],
  101: ['T20', '9', 'D16'],
  100: ['T20', 'D20'],
  99: ['T19', '10', 'D16'],
  98: ['T20', 'D19'],
  97: ['T19', 'D20'],
  96: ['T20', 'D18'],
  95: ['T19', 'D19'],
  94: ['T18', 'D20'],
  93: ['T19', 'D18'],
  92: ['T20', 'D16'],
  91: ['T17', 'D20'],
  90: ['T20', 'D15'],
  89: ['T19', 'D16'],
  88: ['T16', 'D20'],
  87: ['T17', 'D18'],
  86: ['T18', 'D16'],
  85: ['T15', 'D20'],
  84: ['T20', 'D12'],
  83: ['T17', 'D16'],
  82: ['BULL', 'D16'],
  81: ['T19', 'D12'],
  80: ['T20', 'D10'],
  79: ['T19', 'D11'],
  78: ['T18', 'D12'],
  77: ['T19', 'D10'],
  76: ['T20', 'D8'],
  75: ['T17', 'D12'],
  74: ['T14', 'D16'],
  73: ['T19', 'D8'],
  72: ['T16', 'D12'],
  71: ['T13', 'D16'],
  70: ['T18', 'D8'],
  69: ['T19', 'D6'],
  68: ['T20', 'D4'],
  67: ['T17', 'D8'],
  66: ['T10', 'D18'],
  65: ['25', 'D20'],
  64: ['T16', 'D8'],
  63: ['T13', 'D12'],
  62: ['T10', 'D16'],
  61: ['25', 'D18'],
  60: ['20', 'D20'],
  56: ['16', 'D20'],
  52: ['20', 'D16'],
  50: ['BULL'],
  40: ['D20'],
  36: ['D18'],
  32: ['D16'],
  24: ['D12'],
  20: ['D10'],
  16: ['D8'],
  12: ['D6'],
  8: ['D4'],
  4: ['D2'],
  2: ['D1'],
};

interface ThrowOption {
  label: string;
  points: number;
  isDouble: boolean;
}

// Preferred finishing doubles in order of player comfort
const DOUBLES: ThrowOption[] = [
  { label: 'D20', points: 40, isDouble: true },
  { label: 'D16', points: 32, isDouble: true },
  { label: 'D18', points: 36, isDouble: true },
  { label: 'D12', points: 24, isDouble: true },
  { label: 'D10', points: 20, isDouble: true },
  { label: 'D8', points: 16, isDouble: true },
  { label: 'BULL', points: 50, isDouble: true },
  ...Array.from({ length: 20 }, (_, i) => 20 - i)
    .filter((n) => ![20, 16, 18, 12, 10, 8].includes(n))
    .map((n) => ({ label: `D${n}`, points: n * 2, isDouble: true })),
];

const ALL_THROWS: ThrowOption[] = [
  ...Array.from({ length: 20 }, (_, i) => ({
    label: `T${20 - i}`,
    points: (20 - i) * 3,
    isDouble: false,
  })),
  { label: 'BULL', points: 50, isDouble: true },
  { label: '25', points: 25, isDouble: false },
  ...Array.from({ length: 20 }, (_, i) => ({
    label: `${20 - i}`,
    points: 20 - i,
    isDouble: false,
  })),
  ...DOUBLES.filter((d) => d.label !== 'BULL'),
];

/**
 * Returns recommended checkout dart sequence (e.g. ['T20', 'T19', 'D12']) or null if impossible.
 */
export function getCheckoutSuggestion(
  remaining: number,
  dartsLeft: number,
  outRule: 'double_out' | 'straight_out'
): string[] | null {
  if (remaining <= 0 || dartsLeft <= 0) return null;

  if (outRule === 'straight_out') {
    if (remaining > dartsLeft * 60) return null;
    // 1 dart
    const one = ALL_THROWS.find((t) => t.points === remaining);
    if (one) return [one.label];
    if (dartsLeft === 1) return null;
    // 2 darts
    for (const a of ALL_THROWS) {
      if (a.points >= remaining) continue;
      const b = ALL_THROWS.find((t) => t.points === remaining - a.points);
      if (b) return [a.label, b.label];
    }
    if (dartsLeft === 2) return null;
    // 3 darts
    for (const a of ALL_THROWS) {
      if (a.points >= remaining) continue;
      for (const b of ALL_THROWS) {
        if (a.points + b.points >= remaining) continue;
        const c = ALL_THROWS.find((t) => t.points === remaining - a.points - b.points);
        if (c) return [a.label, b.label, c.label];
      }
    }
    return null;
  }

  // Double Out
  if (remaining < 2 || remaining > 170) return null;

  // 1-dart finish
  const d1 = DOUBLES.find((d) => d.points === remaining);
  if (d1) return [d1.label];
  if (dartsLeft === 1) return null;

  // Curated pro route if it fits within dartsLeft
  const curated = PRO_CHECKOUTS_3[remaining];
  if (curated && curated.length <= dartsLeft) return curated;

  // 2-dart finish: prefer single + favorite double, then treble + favorite double
  for (const fin of DOUBLES) {
    const need = remaining - fin.points;
    if (need <= 0) continue;
    // Prefer single setup first (e.g., 58 -> 18, D20)
    if (need <= 20) return [`${need}`, fin.label];
    if (need === 25) return ['25', fin.label];
  }
  for (const fin of DOUBLES) {
    const need = remaining - fin.points;
    if (need <= 0) continue;
    const setup = ALL_THROWS.find((t) => t.points === need);
    if (setup) return [setup.label, fin.label];
  }
  if (dartsLeft === 2) return null;

  // 3-dart finish
  for (const fin of DOUBLES) {
    const rem2 = remaining - fin.points;
    if (rem2 <= 0 || rem2 > 120) continue;
    for (const a of ALL_THROWS) {
      if (a.points >= rem2) continue;
      const b = ALL_THROWS.find((t) => t.points === rem2 - a.points);
      if (b) return [a.label, b.label, fin.label];
    }
  }

  return null;
}
