import React, { useEffect, useState } from 'react';
import { Crosshair, Home } from 'lucide-react';
import { CalibrationView } from './components/CalibrationView';
import { LiveMatchView } from './components/LiveMatchView';
import { SetupLobby } from './components/SetupLobby';
import {
  DEFAULT_MATCH_SETTINGS,
  type MatchSettings,
  type MatchState,
  type PlayerProfile,
  createMatchState,
} from './game/gameEngine';
import {
  loadActivePlayers,
  loadMatchSettings,
  loadSavedCalibration,
  loadSavedRoster,
  saveActivePlayers,
  saveCalibration,
  saveMatchSettings,
  saveSavedRoster,
} from './utils/storage';
import type { BoardCalibration } from './vision/homography';

type Screen = 'lobby' | 'calibrate' | 'match';

export const App: React.FC = () => {
  const [screen, setScreen] = useState<Screen>('lobby');
  const [mode, setMode] = useState<'camera' | 'simulator'>('camera');

  const [players, setPlayers] = useState<PlayerProfile[]>(() => loadActivePlayers());
  const [savedRoster, setSavedRoster] = useState<PlayerProfile[]>(() => loadSavedRoster());
  const [settings, setSettings] = useState<MatchSettings>(() =>
    loadMatchSettings(DEFAULT_MATCH_SETTINGS)
  );
  const [calibration, setCalibration] = useState<BoardCalibration | null>(() =>
    loadSavedCalibration()
  );
  const [preferredDeviceId, setPreferredDeviceId] = useState<string | undefined>(undefined);
  const [match, setMatch] = useState<MatchState>(() => createMatchState(players, settings));

  useEffect(() => {
    saveActivePlayers(players);
  }, [players]);

  useEffect(() => {
    saveMatchSettings(settings);
  }, [settings]);

  useEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: 'instant' as ScrollBehavior });
  }, [screen]);

  const handleAddToRoster = (profile: PlayerProfile) => {
    setSavedRoster((prev) => {
      if (prev.some((p) => p.name.toLowerCase() === profile.name.toLowerCase())) return prev;
      const next = [profile, ...prev].slice(0, 24);
      saveSavedRoster(next);
      return next;
    });
  };

  const launchMatch = (targetMode: 'camera' | 'simulator', cal?: BoardCalibration | null) => {
    const cleanPlayers = players.map((p, idx) => ({
      ...p,
      name: p.name.trim() || `Gracz ${idx + 1}`,
    }));
    setPlayers(cleanPlayers);
    cleanPlayers.forEach(handleAddToRoster);
    if (cal) {
      setCalibration(cal);
      saveCalibration(cal);
    }
    setMode(targetMode);
    setMatch(createMatchState(cleanPlayers, settings));
    setScreen('match');
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <img src="./icons/icon-192.png" alt="DartVision" />
          </div>
          <div>
            <div className="brand-title">DartVision</div>
            <div className="brand-sub">
              {screen === 'lobby'
                ? 'Kamera AI · Statyw · iOS & Android'
                : screen === 'calibrate'
                ? 'Kalibracja perspektywy 4-pkt'
                : mode === 'camera'
                ? 'Tryb kamery na żywo'
                : 'Symulator CV (Cień & Słabe światło)'}
            </div>
          </div>
        </div>

        <div className="topbar-actions">
          {screen === 'match' && mode === 'camera' && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => setScreen('calibrate')}
            >
              <Crosshair size={14} /> Kalibracja
            </button>
          )}
          {screen !== 'lobby' && (
            <button
              type="button"
              id="btn-back-lobby"
              className="btn btn-ghost btn-sm"
              onClick={() => setScreen('lobby')}
            >
              <Home size={15} /> Lobby
            </button>
          )}
        </div>
      </header>

      {screen === 'lobby' && (
        <SetupLobby
          players={players}
          savedRoster={savedRoster}
          settings={settings}
          hasSavedCalibration={Boolean(calibration)}
          onPlayersChange={setPlayers}
          onAddToRoster={handleAddToRoster}
          onSettingsChange={setSettings}
          onStartCameraCalibration={() => setScreen('calibrate')}
          onStartCameraQuick={() => launchMatch('camera', calibration)}
          onStartSimulator={() => launchMatch('simulator', null)}
        />
      )}

      {screen === 'calibrate' && (
        <CalibrationView
          initialCalibration={calibration}
          onCancel={() => setScreen('lobby')}
          onSwitchToSimulator={() => launchMatch('simulator', null)}
          onComplete={(cal, deviceId) => {
            setPreferredDeviceId(deviceId);
            launchMatch('camera', cal);
          }}
        />
      )}

      {screen === 'match' && (
        <LiveMatchView
          mode={mode}
          match={match}
          calibration={calibration}
          preferredDeviceId={preferredDeviceId}
          onMatchChange={setMatch}
          onRecalibrate={() => setScreen('calibrate')}
          onRematch={() => setMatch(createMatchState(players, settings))}
          onExitToLobby={() => setScreen('lobby')}
        />
      )}
    </div>
  );
};

export default App;
