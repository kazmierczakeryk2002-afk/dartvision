import React from 'react';
import {
  BOARD_MM,
  type DartScoreResult,
  SECTOR_ORDER,
  WARP_CENTER,
  WARP_SIZE,
  scoreFromCanonicalPoint,
} from '../vision/boardGeometry';

export interface BoardMarker {
  id: string;
  x: number; // canonical 0..440
  y: number;
  label: string;
  index: number;
}

interface InteractiveDartboardProps {
  markers: BoardMarker[];
  onPickScore?: (score: DartScoreResult) => void;
  interactive?: boolean;
  caption?: string;
}

function describeAnnularSector(
  cx: number,
  cy: number,
  rInner: number,
  rOuter: number,
  startDeg: number,
  endDeg: number
): string {
  const toRad = (deg: number) => ((deg - 90) * Math.PI) / 180;
  const a1 = toRad(startDeg);
  const a2 = toRad(endDeg);
  const x1 = cx + Math.cos(a1) * rOuter;
  const y1 = cy + Math.sin(a1) * rOuter;
  const x2 = cx + Math.cos(a2) * rOuter;
  const y2 = cy + Math.sin(a2) * rOuter;
  const x3 = cx + Math.cos(a2) * rInner;
  const y3 = cy + Math.sin(a2) * rInner;
  const x4 = cx + Math.cos(a1) * rInner;
  const y4 = cy + Math.sin(a1) * rInner;
  return `M ${x1} ${y1} A ${rOuter} ${rOuter} 0 0 1 ${x2} ${y2} L ${x3} ${y3} A ${rInner} ${rInner} 0 0 0 ${x4} ${y4} Z`;
}

export const InteractiveDartboard: React.FC<InteractiveDartboardProps> = ({
  markers,
  onPickScore,
  interactive = true,
  caption,
}) => {
  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!interactive || !onPickScore) return;
    const svg = e.currentTarget;
    const rect = svg.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * WARP_SIZE;
    const y = ((e.clientY - rect.top) / rect.height) * WARP_SIZE;
    const score = scoreFromCanonicalPoint(x, y);
    onPickScore(score);
  };

  return (
    <div className="svg-board-wrap">
      <svg
        viewBox={`0 0 ${WARP_SIZE} ${WARP_SIZE}`}
        className="svg-board"
        onClick={handleSvgClick}
        role="img"
        aria-label="Interaktywna tarcza do darta"
      >
        {/* Outer black surround */}
        <circle cx={WARP_CENTER} cy={WARP_CENTER} r={216} fill="#0c0e0e" stroke="#2c3330" strokeWidth="2" />

        {/* 20 Sectors */}
        {SECTOR_ORDER.map((num, idx) => {
          const start = idx * 18 - 9;
          const end = idx * 18 + 9;
          const isEven = idx % 2 === 0;
          const singleFill = isEven ? '#151718' : '#e5dcc8';
          const ringFill = isEven ? '#c8342d' : '#1b854f';

          const midRad = ((idx * 18 - 90) * Math.PI) / 180;
          const labelR = 194;
          const lx = WARP_CENTER + Math.cos(midRad) * labelR;
          const ly = WARP_CENTER + Math.sin(midRad) * labelR;

          return (
            <g key={num}>
              {/* Inner Single */}
              <path
                d={describeAnnularSector(
                  WARP_CENTER,
                  WARP_CENTER,
                  BOARD_MM.OUTER_BULL_R,
                  BOARD_MM.TREBLE_INNER_R,
                  start,
                  end
                )}
                fill={singleFill}
                stroke="#6b706e"
                strokeWidth="0.7"
              />
              {/* Treble Ring */}
              <path
                d={describeAnnularSector(
                  WARP_CENTER,
                  WARP_CENTER,
                  BOARD_MM.TREBLE_INNER_R,
                  BOARD_MM.TREBLE_OUTER_R,
                  start,
                  end
                )}
                fill={ringFill}
                stroke="#858c89"
                strokeWidth="0.8"
              />
              {/* Outer Single */}
              <path
                d={describeAnnularSector(
                  WARP_CENTER,
                  WARP_CENTER,
                  BOARD_MM.TREBLE_OUTER_R,
                  BOARD_MM.DOUBLE_INNER_R,
                  start,
                  end
                )}
                fill={singleFill}
                stroke="#6b706e"
                strokeWidth="0.7"
              />
              {/* Double Ring */}
              <path
                d={describeAnnularSector(
                  WARP_CENTER,
                  WARP_CENTER,
                  BOARD_MM.DOUBLE_INNER_R,
                  BOARD_MM.DOUBLE_OUTER_R,
                  start,
                  end
                )}
                fill={ringFill}
                stroke="#858c89"
                strokeWidth="0.8"
              />
              {/* Sector Number */}
              <text
                x={lx}
                y={ly}
                textAnchor="middle"
                dominantBaseline="central"
                fill="#ece6d8"
                fontSize="16"
                fontWeight="700"
                fontFamily="Space Grotesk, sans-serif"
                style={{ pointerEvents: 'none', userSelect: 'none' }}
              >
                {num}
              </text>
            </g>
          );
        })}

        {/* Outer & Inner Bull */}
        <circle
          cx={WARP_CENTER}
          cy={WARP_CENTER}
          r={BOARD_MM.OUTER_BULL_R}
          fill="#1b854f"
          stroke="#9aa09d"
          strokeWidth="1"
        />
        <circle
          cx={WARP_CENTER}
          cy={WARP_CENTER}
          r={BOARD_MM.INNER_BULL_R}
          fill="#c8342d"
          stroke="#9aa09d"
          strokeWidth="1"
        />

        {/* Detected / Recorded Dart Markers */}
        {markers.map((m) => (
          <g key={m.id} style={{ pointerEvents: 'none' }}>
            <circle
              cx={m.x}
              cy={m.y}
              r={10}
              fill="rgba(214, 165, 92, 0.25)"
              stroke="#d6a55c"
              strokeWidth="2"
            />
            <circle cx={m.x} cy={m.y} r={3.5} fill="#ffffff" stroke="#0d100f" strokeWidth="1.2" />
            <rect
              x={m.x + 8}
              y={m.y - 20}
              width={Math.max(30, m.label.length * 8 + 10)}
              height={18}
              rx={5}
              fill="rgba(13, 16, 15, 0.9)"
              stroke="#d6a55c"
              strokeWidth="1"
            />
            <text
              x={m.x + 8 + Math.max(30, m.label.length * 8 + 10) / 2}
              y={m.y - 10.5}
              textAnchor="middle"
              dominantBaseline="central"
              fill="#f2ede2"
              fontSize="10.5"
              fontWeight="700"
              fontFamily="JetBrains Mono, monospace"
            >
              {m.index}.{m.label}
            </text>
          </g>
        ))}
      </svg>
      {caption && (
        <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)', textAlign: 'center' }}>
          {caption}
        </div>
      )}
    </div>
  );
};
