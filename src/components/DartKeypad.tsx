import React, { useState } from 'react';
import { type DartScoreResult, createManualScore } from '../vision/boardGeometry';

interface DartKeypadProps {
  onPickScore: (score: DartScoreResult) => void;
  caption?: string;
}

const NUMBERS = Array.from({ length: 20 }, (_, i) => i + 1);

/**
 * DartCounter-style quick keypad (Single / Double / Treble multiplier + 1..20 + 25 / BULL / MISS).
 * Useful for 1-tap corrections of a wire hit or manual play.
 */
export const DartKeypad: React.FC<DartKeypadProps> = ({ onPickScore, caption }) => {
  const [mult, setMult] = useState<1 | 2 | 3>(1);

  const pickNumber = (num: number) => {
    onPickScore(createManualScore(num, mult));
    setMult(1);
  };

  return (
    <div className="keypad-wrap">
      {caption && <div className="keypad-caption">{caption}</div>}

      <div className="keypad-mult-row">
        <button
          type="button"
          className={`keypad-mult-btn ${mult === 1 ? 'active' : ''}`}
          onClick={() => setMult(1)}
        >
          Single (1×)
        </button>
        <button
          type="button"
          className={`keypad-mult-btn double ${mult === 2 ? 'active' : ''}`}
          onClick={() => setMult(2)}
        >
          Double (2×)
        </button>
        <button
          type="button"
          className={`keypad-mult-btn treble ${mult === 3 ? 'active' : ''}`}
          onClick={() => setMult(3)}
        >
          Treble (3×)
        </button>
      </div>

      <div className="keypad-grid">
        {NUMBERS.map((n) => (
          <button
            key={n}
            type="button"
            className={`keypad-num-btn tabular ${
              mult === 2 ? 'double' : mult === 3 ? 'treble' : ''
            }`}
            onClick={() => pickNumber(n)}
          >
            {mult === 2 ? `D${n}` : mult === 3 ? `T${n}` : n}
          </button>
        ))}
      </div>

      <div className="keypad-bottom-row">
        <button
          type="button"
          className="keypad-special-btn miss"
          onClick={() => onPickScore(createManualScore(0, 0))}
        >
          Pudło (0)
        </button>
        <button
          type="button"
          className="keypad-special-btn outer-bull"
          onClick={() => onPickScore(createManualScore(25, 1))}
        >
          25 (Outer)
        </button>
        <button
          type="button"
          className="keypad-special-btn inner-bull"
          onClick={() => onPickScore(createManualScore(25, 2))}
        >
          BULL (50)
        </button>
      </div>
    </div>
  );
};
