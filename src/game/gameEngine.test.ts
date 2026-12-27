import { describe, expect, it } from 'vitest';
import { createManualScore } from '../vision/boardGeometry';
import { getCheckoutSuggestion } from './checkoutTable';
import {
  DEFAULT_MATCH_SETTINGS,
  advanceToNextPlayer,
  computeThreeDartAverage,
  createMatchState,
  recordDartThrow,
  replaceCurrentTurnDart,
  undoLastAction,
} from './gameEngine';

describe('501 / 301 Game Engine & Checkout Rules', () => {
  const players = [
    { id: 'p1', name: 'Eryk', color: '#D4A359' },
    { id: 'p2', name: 'Kuba', color: '#2FA36B' },
  ];

  it('tracks 501 Double Out scoring, turn rotation, and 3-dart averages', () => {
    let state = createMatchState(players, {
      ...DEFAULT_MATCH_SETTINGS,
      startScore: 501,
      outRule: 'double_out',
      legsToWin: 2,
    });

    // Eryk throws T20, T20, T20 = 180!
    state = recordDartThrow(state, createManualScore(20, 3), { source: 'camera' }).nextState;
    state = recordDartThrow(state, createManualScore(20, 3), { source: 'camera' }).nextState;
    state = recordDartThrow(state, createManualScore(20, 3), { source: 'camera' }).nextState;

    expect(state.players[0].remaining).toBe(321);
    expect(state.currentTurnDarts).toHaveLength(3);

    state = advanceToNextPlayer(state);
    expect(state.currentPlayerIndex).toBe(1);
    expect(state.players[0].ton80s).toBe(1);
    expect(state.players[0].highestVisit).toBe(180);
    expect(computeThreeDartAverage(state.players[0])).toBeCloseTo(180, 1);
  });

  it('enforces Double Out bust on remaining 1 and non-double 0, and supports full Undo', () => {
    let state = createMatchState(players, {
      ...DEFAULT_MATCH_SETTINGS,
      startScore: 301,
      outRule: 'double_out',
      legsToWin: 1,
    });
    // Manually drop player 1 to 21 remaining
    state.players[0].remaining = 21;
    state.turnStartRemaining = 21;

    // Throw Single 20 -> leaves 1 -> BUST!
    const bust1 = recordDartThrow(state, createManualScore(20, 1), { source: 'camera' });
    expect(bust1.event).toBe('bust');
    expect(bust1.nextState.turnBust).toBe(true);
    expect(bust1.nextState.players[0].remaining).toBe(21);

    // Undo restores cleanly!
    const undone = undoLastAction(bust1.nextState);
    expect(undone.turnBust).toBe(false);
    expect(undone.players[0].remaining).toBe(21);
    expect(undone.currentTurnDarts).toHaveLength(0);

    // Single 1 (20 left) then Single 20 (0 left, NOT double) -> BUST!
    let s2 = recordDartThrow(undone, createManualScore(1, 1), { source: 'camera' }).nextState;
    expect(s2.players[0].remaining).toBe(20);
    const bust2 = recordDartThrow(s2, createManualScore(20, 1), { source: 'camera' });
    expect(bust2.event).toBe('bust');
    expect(bust2.nextState.players[0].remaining).toBe(21);

    // Replace dart #2 with D10 -> CHECKOUT & MATCH WIN!
    const fixed = replaceCurrentTurnDart(bust2.nextState, 1, createManualScore(10, 2));
    expect(fixed.turnBust).toBe(false);
    expect(fixed.players[0].remaining).toBe(0);
    expect(fixed.matchWinnerId).toBe('p1');
  });

  it('allows Straight Out finishing on single/treble', () => {
    const state = createMatchState(players, {
      ...DEFAULT_MATCH_SETTINGS,
      startScore: 301,
      outRule: 'straight_out',
      legsToWin: 1,
    });
    state.players[0].remaining = 20;
    state.turnStartRemaining = 20;

    const res = recordDartThrow(state, createManualScore(20, 1), { source: 'camera' });
    expect(res.event).toBe('match_won');
    expect(res.nextState.matchWinnerId).toBe('p1');
  });

  it('computes accurate Double Out checkout routes', () => {
    expect(getCheckoutSuggestion(170, 3, 'double_out')).toEqual(['T20', 'T20', 'BULL']);
    expect(getCheckoutSuggestion(169, 3, 'double_out')).toBeNull();
    expect(getCheckoutSuggestion(40, 1, 'double_out')).toEqual(['D20']);
    expect(getCheckoutSuggestion(50, 1, 'double_out')).toEqual(['BULL']);
    expect(getCheckoutSuggestion(72, 2, 'double_out')).toEqual(['T16', 'D12']);
  });
});
