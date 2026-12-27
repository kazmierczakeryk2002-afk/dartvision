import type { DartScoreResult } from '../vision/boardGeometry';

export type StartScore = 501 | 301;
export type OutRule = 'double_out' | 'straight_out';

export interface PlayerProfile {
  id: string;
  name: string;
  color: string;
}

export interface PlayerMatchState extends PlayerProfile {
  remaining: number;
  legsWon: number;
  dartsThrown: number;
  pointsScored: number;
  highestVisit: number;
  ton80s: number;
  ton40s: number;
  tons: number;
  checkoutAttempts: number;
  checkoutsHit: number;
}

export interface MatchSettings {
  startScore: StartScore;
  outRule: OutRule;
  legsToWin: number; // First to N legs
  autoNextOnPullout: boolean;
  voiceCaller: boolean;
}

export interface RecordedDart {
  id: string;
  score: DartScoreResult;
  source: 'camera' | 'manual' | 'simulator';
  confidence?: number;
  shadowPixelsRejected?: number;
  timestamp: number;
}

export interface VisitRecord {
  id: string;
  legNumber: number;
  playerId: string;
  playerName: string;
  darts: RecordedDart[];
  visitPoints: number;
  wasBust: boolean;
  wasCheckout: boolean;
  remainingAfter: number;
}

export interface MatchSnapshot {
  players: PlayerMatchState[];
  currentPlayerIndex: number;
  legNumber: number;
  legStarterIndex: number;
  currentTurnDarts: RecordedDart[];
  turnStartRemaining: number;
  turnBust: boolean;
  legWinnerId: string | null;
  matchWinnerId: string | null;
  history: VisitRecord[];
}

export interface MatchState extends MatchSnapshot {
  settings: MatchSettings;
  undoStack: MatchSnapshot[];
}

export const PLAYER_PALETTE = [
  '#D4A359', // Warm Brass
  '#2FA36B', // Bristle Emerald
  '#D9534F', // Tournament Crimson
  '#4EA8DE', // Steel Blue
  '#E08E45', // Copper Amber
  '#56B8A6', // Sage Teal
  '#C97A9A', // Rose Chalk
  '#9FB36C', // Olive Gold
] as const;

export const DEFAULT_MATCH_SETTINGS: MatchSettings = {
  startScore: 501,
  outRule: 'double_out',
  legsToWin: 3,
  autoNextOnPullout: true,
  voiceCaller: true,
};

export function createMatchState(
  profiles: PlayerProfile[],
  settings: MatchSettings
): MatchState {
  const safeProfiles =
    profiles.length > 0
      ? profiles
      : [{ id: 'p1', name: 'Gracz 1', color: PLAYER_PALETTE[0] }];

  const players: PlayerMatchState[] = safeProfiles.map((p) => ({
    ...p,
    remaining: settings.startScore,
    legsWon: 0,
    dartsThrown: 0,
    pointsScored: 0,
    highestVisit: 0,
    ton80s: 0,
    ton40s: 0,
    tons: 0,
    checkoutAttempts: 0,
    checkoutsHit: 0,
  }));

  return {
    settings,
    players,
    currentPlayerIndex: 0,
    legNumber: 1,
    legStarterIndex: 0,
    currentTurnDarts: [],
    turnStartRemaining: settings.startScore,
    turnBust: false,
    legWinnerId: null,
    matchWinnerId: null,
    history: [],
    undoStack: [],
  };
}

function cloneSnapshot(state: MatchState): MatchSnapshot {
  return {
    players: state.players.map((p) => ({ ...p })),
    currentPlayerIndex: state.currentPlayerIndex,
    legNumber: state.legNumber,
    legStarterIndex: state.legStarterIndex,
    currentTurnDarts: state.currentTurnDarts.map((d) => ({ ...d, score: { ...d.score } })),
    turnStartRemaining: state.turnStartRemaining,
    turnBust: state.turnBust,
    legWinnerId: state.legWinnerId,
    matchWinnerId: state.matchWinnerId,
    history: [...state.history],
  };
}

function isFinishingDouble(score: DartScoreResult): boolean {
  return score.multiplier === 2 && (score.ring === 'DOUBLE' || score.ring === 'INNER_BULL');
}

function isCheckoutPossible(remaining: number, outRule: OutRule): boolean {
  if (outRule === 'straight_out') return remaining > 0 && remaining <= 60;
  return remaining === 50 || (remaining >= 2 && remaining <= 40 && remaining % 2 === 0);
}

/**
 * Evaluate a dart thrown in the current turn (up to 3 darts).
 * Handles Double-Out / Straight-Out bust detection and instant leg/match win.
 */
export function recordDartThrow(
  state: MatchState,
  score: DartScoreResult,
  meta: {
    source: RecordedDart['source'];
    confidence?: number;
    shadowPixelsRejected?: number;
  }
): { nextState: MatchState; event: 'scored' | 'bust' | 'leg_won' | 'match_won' | 'ignored' } {
  if (state.matchWinnerId || state.legWinnerId || state.turnBust || state.currentTurnDarts.length >= 3) {
    return { nextState: state, event: 'ignored' };
  }

  const prevSnap = cloneSnapshot(state);
  const players = state.players.map((p) => ({ ...p }));
  const active = players[state.currentPlayerIndex];

  const dart: RecordedDart = {
    id: `d-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    score,
    source: meta.source,
    confidence: meta.confidence,
    shadowPixelsRejected: meta.shadowPixelsRejected,
    timestamp: Date.now(),
  };

  const beforeRem = active.remaining;
  const attemptedCheckout = isCheckoutPossible(beforeRem, state.settings.outRule);
  if (attemptedCheckout) {
    active.checkoutAttempts += 1;
  }

  const afterRem = beforeRem - score.points;
  const darts = [...state.currentTurnDarts, dart];
  active.dartsThrown += 1;

  // Check BUST conditions
  let isBust = false;
  if (afterRem < 0) {
    isBust = true;
  } else if (state.settings.outRule === 'double_out') {
    if (afterRem === 1) {
      isBust = true;
    } else if (afterRem === 0 && !isFinishingDouble(score)) {
      isBust = true;
    }
  }

  if (isBust) {
    // Restore score to start of turn!
    active.remaining = state.turnStartRemaining;
    const visitRecord: VisitRecord = {
      id: `v-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      legNumber: state.legNumber,
      playerId: active.id,
      playerName: active.name,
      darts,
      visitPoints: 0,
      wasBust: true,
      wasCheckout: false,
      remainingAfter: state.turnStartRemaining,
    };
    return {
      nextState: {
        ...state,
        players,
        currentTurnDarts: darts,
        turnBust: true,
        history: [visitRecord, ...state.history].slice(0, 120),
        undoStack: [...state.undoStack.slice(-40), prevSnap],
      },
      event: 'bust',
    };
  }

  // Valid hit!
  active.remaining = afterRem;

  // Check CHECKOUT / LEG WIN
  if (afterRem === 0) {
    const visitPoints = state.turnStartRemaining;
    active.pointsScored += visitPoints;
    active.checkoutsHit += 1;
    active.legsWon += 1;
    if (visitPoints > active.highestVisit) active.highestVisit = visitPoints;
    if (visitPoints === 180) active.ton80s += 1;
    else if (visitPoints >= 140) active.ton40s += 1;
    else if (visitPoints >= 100) active.tons += 1;

    const visitRecord: VisitRecord = {
      id: `v-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      legNumber: state.legNumber,
      playerId: active.id,
      playerName: active.name,
      darts,
      visitPoints,
      wasBust: false,
      wasCheckout: true,
      remainingAfter: 0,
    };

    const wonMatch = active.legsWon >= state.settings.legsToWin;

    return {
      nextState: {
        ...state,
        players,
        currentTurnDarts: darts,
        legWinnerId: active.id,
        matchWinnerId: wonMatch ? active.id : null,
        history: [visitRecord, ...state.history].slice(0, 120),
        undoStack: [...state.undoStack.slice(-40), prevSnap],
      },
      event: wonMatch ? 'match_won' : 'leg_won',
    };
  }

  return {
    nextState: {
      ...state,
      players,
      currentTurnDarts: darts,
      undoStack: [...state.undoStack.slice(-40), prevSnap],
    },
    event: 'scored',
  };
}

/**
 * Commit the current player's visit (even if <3 darts or bust) and rotate to the next player.
 */
export function advanceToNextPlayer(state: MatchState): MatchState {
  if (state.matchWinnerId) return state;

  // If a leg was just won, start the next leg!
  if (state.legWinnerId) {
    return startNextLeg(state);
  }

  const prevSnap = cloneSnapshot(state);
  const players = state.players.map((p) => ({ ...p }));
  const active = players[state.currentPlayerIndex];
  const history = [...state.history];

  // Record non-bust visit stats when committing turn
  if (!state.turnBust && state.currentTurnDarts.length > 0) {
    const visitPoints = state.currentTurnDarts.reduce((sum, d) => sum + d.score.points, 0);
    active.pointsScored += visitPoints;
    if (visitPoints > active.highestVisit) active.highestVisit = visitPoints;
    if (visitPoints === 180) active.ton80s += 1;
    else if (visitPoints >= 140) active.ton40s += 1;
    else if (visitPoints >= 100) active.tons += 1;

    history.unshift({
      id: `v-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      legNumber: state.legNumber,
      playerId: active.id,
      playerName: active.name,
      darts: state.currentTurnDarts,
      visitPoints,
      wasBust: false,
      wasCheckout: false,
      remainingAfter: active.remaining,
    });
  }

  const nextIdx = (state.currentPlayerIndex + 1) % players.length;

  return {
    ...state,
    players,
    currentPlayerIndex: nextIdx,
    currentTurnDarts: [],
    turnStartRemaining: players[nextIdx].remaining,
    turnBust: false,
    history: history.slice(0, 120),
    undoStack: [...state.undoStack.slice(-40), prevSnap],
  };
}

/**
 * Start the next leg in a multi-leg match, alternating the starting player.
 */
export function startNextLeg(state: MatchState): MatchState {
  if (state.matchWinnerId) return state;
  const prevSnap = cloneSnapshot(state);
  const nextStarter = (state.legStarterIndex + 1) % state.players.length;
  const players = state.players.map((p) => ({
    ...p,
    remaining: state.settings.startScore,
  }));

  return {
    ...state,
    players,
    legNumber: state.legNumber + 1,
    legStarterIndex: nextStarter,
    currentPlayerIndex: nextStarter,
    currentTurnDarts: [],
    turnStartRemaining: state.settings.startScore,
    turnBust: false,
    legWinnerId: null,
    undoStack: [...state.undoStack.slice(-40), prevSnap],
  };
}

/**
 * Edit a specific dart in the current turn (e.g. user manually corrects a misread wire hit)
 * by cleanly replaying the current turn from its starting snapshot!
 */
export function replaceCurrentTurnDart(
  state: MatchState,
  slotIndex: number,
  newScore: DartScoreResult
): MatchState {
  if (slotIndex < 0 || slotIndex >= state.currentTurnDarts.length) return state;

  // Build updated dart list for this turn
  const updatedScores = state.currentTurnDarts.map((d, i) =>
    i === slotIndex
      ? { score: newScore, source: 'manual' as const }
      : { score: d.score, source: d.source }
  );

  // Rewind to before the first dart of this turn
  let base = state;
  for (let i = 0; i < state.currentTurnDarts.length; i++) {
    if (base.undoStack.length === 0) break;
    base = undoLastAction(base);
  }

  // Replay each dart cleanly through official rules
  let replayed = base;
  for (const item of updatedScores) {
    const res = recordDartThrow(replayed, item.score, { source: item.source });
    replayed = res.nextState;
    if (res.event === 'bust' || res.event === 'leg_won' || res.event === 'match_won') {
      break;
    }
  }
  return replayed;
}

export function undoLastAction(state: MatchState): MatchState {
  if (state.undoStack.length === 0) return state;
  const prev = state.undoStack[state.undoStack.length - 1];
  return {
    ...state,
    ...prev,
    undoStack: state.undoStack.slice(0, -1),
  };
}

export function computeThreeDartAverage(player: PlayerMatchState, currentTurnPoints = 0): number {
  if (player.dartsThrown === 0) return 0;
  const totalPts = player.pointsScored + currentTurnPoints;
  return (totalPts / player.dartsThrown) * 3;
}
