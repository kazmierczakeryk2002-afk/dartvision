import React, { useCallback, useEffect, useRef, useState } from 'react';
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
  type CameraSession,
  formatCameraErrorPolish,
  startRearCamera,
  stopCameraSession,
} from './utils/camera';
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
  const [match, setMatch] = useState<MatchState>(() => createMatchState(players, settings));

  // Shared live CameraSession acquired directly from user tap gestures (Android & iOS safe!)
  const [cameraSession, setCameraSession] = useState<CameraSession | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraOpening, setCameraOpening] = useState(false);
  const sessionRef = useRef<CameraSession | null>(null);

  useEffect(() => {
    saveActivePlayers(players);
  }, [players]);

  useEffect(() => {
    saveMatchSettings(settings);
  }, [settings]);

  useEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: 'instant' as ScrollBehavior });
  }, [screen]);

  const releaseCamera = useCallback(() => {
    if (sessionRef.current) {
      stopCameraSession(sessionRef.current);
      sessionRef.current = null;
      setCameraSession(null);
    }
  }, []);

  useEffect(() => {
    return () => releaseCamera();
  }, [releaseCamera]);

  /**
   * Must be invoked directly from an onClick / tap handler so Android Chrome & iOS Safari
   * preserve the user gesture and ALWAYS display the native camera permission dialog.
   */
  const requestCameraFromGesture = useCallback(
    async (deviceId?: string): Promise<CameraSession | null> => {
      setCameraError(null);
      setCameraOpening(true);
      // Reuse existing live stream if no lens change requested and track is still live
      if (!deviceId && sessionRef.current && sessionRef.current.track.readyState === 'live') {
        setCameraOpening(false);
        return sessionRef.current;
      }
      if (sessionRef.current) {
        stopCameraSession(sessionRef.current);
        sessionRef.current = null;
        setCameraSession(null);
      }
      try {
        const session = await startRearCamera(deviceId);
        sessionRef.current = session;
        setCameraSession(session);
        setCameraOpening(false);
        return session;
      } catch (err) {
        setCameraError(formatCameraErrorPolish(err));
        setCameraOpening(false);
        return null;
      }
    },
    []
  );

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
    if (targetMode === 'simulator') {
      releaseCamera();
    }
    setMode(targetMode);
    setMatch(createMatchState(cleanPlayers, settings));
    setScreen('match');
  };

  const handleOpenCalibrationFromGesture = () => {
    // Call getUserMedia synchronously inside click event before switching views!
    void requestCameraFromGesture();
    setScreen('calibrate');
  };

  const handleQuickCameraMatchFromGesture = () => {
    void requestCameraFromGesture();
    launchMatch('camera', calibration);
  };

  const handleGoLobby = () => {
    releaseCamera();
    setCameraError(null);
    setScreen('lobby');
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <img src="./icons/icon-192.png" alt="DartVision" />
          </div>
          <div style={{ minWidth: 0 }}>
            <div className="brand-title">DartVision</div>
            <div className="brand-sub">
              {screen === 'lobby'
                ? 'Licznik darta'
                : screen === 'calibrate'
                ? 'Ustawienie tarczy'
                : mode === 'camera'
                ? 'Mecz na żywo'
                : 'Tryb testowy'}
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
              onClick={handleGoLobby}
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
          onStartCameraCalibration={handleOpenCalibrationFromGesture}
          onStartCameraQuick={handleQuickCameraMatchFromGesture}
          onStartSimulator={() => launchMatch('simulator', null)}
        />
      )}

      {screen === 'calibrate' && (
        <CalibrationView
          initialCalibration={calibration}
          cameraSession={cameraSession}
          cameraError={cameraError}
          cameraOpening={cameraOpening}
          onRequestCamera={requestCameraFromGesture}
          onCancel={handleGoLobby}
          onSwitchToSimulator={() => launchMatch('simulator', null)}
          onComplete={(cal) => {
            launchMatch('camera', cal);
          }}
        />
      )}

      {screen === 'match' && (
        <LiveMatchView
          mode={mode}
          match={match}
          calibration={calibration}
          cameraSession={cameraSession}
          cameraError={cameraError}
          onRequestCamera={requestCameraFromGesture}
          onMatchChange={setMatch}
          onRecalibrate={() => setScreen('calibrate')}
          onRematch={() => setMatch(createMatchState(players, settings))}
          onExitToLobby={handleGoLobby}
        />
      )}
    </div>
  );
};

export default App;
