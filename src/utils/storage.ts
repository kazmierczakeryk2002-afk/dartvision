import { type MatchSettings, PLAYER_PALETTE, type PlayerProfile } from '../game/gameEngine';
import type { BoardCalibration } from '../vision/homography';

const PLAYERS_KEY = 'dartvision.players.v1';
const SAVED_ROSTER_KEY = 'dartvision.roster.v1';
const CALIBRATION_KEY = 'dartvision.calibration.v1';
const SETTINGS_KEY = 'dartvision.settings.v1';

export function loadActivePlayers(): PlayerProfile[] {
  try {
    const raw = localStorage.getItem(PLAYERS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch {
    // ignore storage errors
  }
  return [
    { id: 'p-1', name: 'Gracz 1', color: PLAYER_PALETTE[0] },
    { id: 'p-2', name: 'Gracz 2', color: PLAYER_PALETTE[1] },
  ];
}

export function saveActivePlayers(players: PlayerProfile[]): void {
  try {
    localStorage.setItem(PLAYERS_KEY, JSON.stringify(players));
  } catch {
    // ignore
  }
}

export function loadSavedRoster(): PlayerProfile[] {
  try {
    const raw = localStorage.getItem(SAVED_ROSTER_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) return parsed;
    }
  } catch {
    // ignore
  }
  return [];
}

export function saveSavedRoster(roster: PlayerProfile[]): void {
  try {
    localStorage.setItem(SAVED_ROSTER_KEY, JSON.stringify(roster.slice(0, 24)));
  } catch {
    // ignore
  }
}

export function loadSavedCalibration(): BoardCalibration | null {
  try {
    const raw = localStorage.getItem(CALIBRATION_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as BoardCalibration;
    if (parsed && Array.isArray(parsed.pointsNorm) && parsed.pointsNorm.length === 4) {
      return parsed;
    }
  } catch {
    // ignore
  }
  return null;
}

export function saveCalibration(cal: BoardCalibration): void {
  try {
    localStorage.setItem(CALIBRATION_KEY, JSON.stringify(cal));
  } catch {
    // ignore
  }
}

export function loadMatchSettings(fallback: MatchSettings): MatchSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return fallback;
    return { ...fallback, ...JSON.parse(raw) };
  } catch {
    return fallback;
  }
}

export function saveMatchSettings(settings: MatchSettings): void {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // ignore
  }
}
