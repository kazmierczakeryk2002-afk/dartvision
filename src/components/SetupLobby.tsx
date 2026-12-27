import React, { useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Camera,
  Cpu,
  Plus,
  Shuffle,
  Trash2,
  Users,
  Volume2,
  Zap,
} from 'lucide-react';
import {
  type MatchSettings,
  PLAYER_PALETTE,
  type PlayerProfile,
} from '../game/gameEngine';
import { unlockAudioOnGesture } from '../game/voiceCaller';

interface SetupLobbyProps {
  players: PlayerProfile[];
  savedRoster: PlayerProfile[];
  settings: MatchSettings;
  hasSavedCalibration: boolean;
  onPlayersChange: (players: PlayerProfile[]) => void;
  onAddToRoster: (player: PlayerProfile) => void;
  onSettingsChange: (settings: MatchSettings) => void;
  onStartCameraCalibration: () => void;
  onStartCameraQuick: () => void;
  onStartSimulator: () => void;
}

export const SetupLobby: React.FC<SetupLobbyProps> = ({
  players,
  savedRoster,
  settings,
  hasSavedCalibration,
  onPlayersChange,
  onAddToRoster,
  onSettingsChange,
  onStartCameraCalibration,
  onStartCameraQuick,
  onStartSimulator,
}) => {
  const [newName, setNewName] = useState('');

  const handleAddPlayer = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const trimmed = newName.trim();
    if (!trimmed || players.length >= 8) return;
    const usedColors = new Set(players.map((p) => p.color));
    const nextColor =
      PLAYER_PALETTE.find((c) => !usedColors.has(c)) ??
      PLAYER_PALETTE[players.length % PLAYER_PALETTE.length];
    const created: PlayerProfile = {
      id: `p-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: trimmed,
      color: nextColor,
    };
    onPlayersChange([...players, created]);
    onAddToRoster(created);
    setNewName('');
  };

  const handleQuickAddRoster = (profile: PlayerProfile) => {
    if (players.length >= 8) return;
    if (players.some((p) => p.name.toLowerCase() === profile.name.toLowerCase())) return;
    onPlayersChange([
      ...players,
      { ...profile, id: `p-${Date.now()}-${Math.random().toString(36).slice(2, 6)}` },
    ]);
  };

  const handleRename = (id: string, name: string) => {
    onPlayersChange(players.map((p) => (p.id === id ? { ...p, name } : p)));
  };

  const handleCycleColor = (id: string) => {
    onPlayersChange(
      players.map((p) => {
        if (p.id !== id) return p;
        const idx = PLAYER_PALETTE.indexOf(p.color as (typeof PLAYER_PALETTE)[number]);
        const next = PLAYER_PALETTE[(idx + 1) % PLAYER_PALETTE.length];
        return { ...p, color: next };
      })
    );
  };

  const handleMove = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= players.length) return;
    const copy = [...players];
    const tmp = copy[index];
    copy[index] = copy[target];
    copy[target] = tmp;
    onPlayersChange(copy);
  };

  const handleRemove = (id: string) => {
    if (players.length <= 1) return;
    onPlayersChange(players.filter((p) => p.id !== id));
  };

  const handleShuffle = () => {
    const copy = [...players];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    onPlayersChange(copy);
  };

  const availableRoster = savedRoster.filter(
    (r) => !players.some((p) => p.name.toLowerCase() === r.name.toLowerCase())
  );

  return (
    <main className="lobby-container">
      <section className="lobby-hero">
        <h1>Licznik darta z kamery na statywie</h1>
        <p>
          Wielosystemowa detekcja grotu lotki odporna na cienie bocznej lampki i słabe oświetlenie
          (stacking klatek + odrzucanie cienia Horprasert/NCC + normalizacja ekspozycji).
        </p>
        <div className="system-pills">
          <span className="sys-pill">
            <Cpu size={13} /> 4-kanałowy filtr cienia
          </span>
          <span className="sys-pill">
            <Zap size={13} /> Stacking klatek (tryb nocny)
          </span>
          <span className="sys-pill">
            <Volume2 size={13} /> Lektor PL & auto-wyjmowanie lotek
          </span>
        </div>
      </section>

      <div className="lobby-grid">
        {/* Players Card */}
        <section className="surface-card" aria-label="Gracze">
          <div className="section-label">
            <span>
              <Users size={13} style={{ verticalAlign: '-2px', marginRight: 6 }} />
              Gracze ({players.length}/8)
            </span>
            {players.length > 1 && (
              <button
                type="button"
                id="btn-shuffle-players"
                className="btn btn-ghost btn-sm"
                onClick={handleShuffle}
              >
                <Shuffle size={13} /> Losuj kolejność
              </button>
            )}
          </div>

          <form className="player-add-row" onSubmit={handleAddPlayer}>
            <input
              id="input-new-player"
              type="text"
              className="text-input"
              placeholder="Wpisz imię gracza (np. Eryk, Kuba)..."
              value={newName}
              maxLength={24}
              onChange={(e) => setNewName(e.target.value)}
            />
            <button
              id="btn-add-player"
              type="submit"
              className="btn btn-brass"
              disabled={!newName.trim() || players.length >= 8}
            >
              <Plus size={16} /> Dodaj
            </button>
          </form>

          <div className="player-list">
            {players.map((p, idx) => (
              <div key={p.id} className="player-row">
                <span className="player-order-num">{idx + 1}</span>
                <button
                  type="button"
                  className="color-dot-btn"
                  style={{ backgroundColor: p.color }}
                  title="Zmień kolor gracza"
                  aria-label={`Zmień kolor dla ${p.name}`}
                  onClick={() => handleCycleColor(p.id)}
                />
                <input
                  type="text"
                  className="player-name-input"
                  value={p.name}
                  maxLength={24}
                  aria-label={`Nazwa gracza ${idx + 1}`}
                  onChange={(e) => handleRename(p.id, e.target.value)}
                />
                <div className="player-row-actions">
                  <button
                    type="button"
                    className="btn-ghost"
                    disabled={idx === 0}
                    onClick={() => handleMove(idx, -1)}
                    aria-label="Przesuń w górę"
                  >
                    <ArrowUp size={15} />
                  </button>
                  <button
                    type="button"
                    className="btn-ghost"
                    disabled={idx === players.length - 1}
                    onClick={() => handleMove(idx, 1)}
                    aria-label="Przesuń w dół"
                  >
                    <ArrowDown size={15} />
                  </button>
                  <button
                    type="button"
                    className="btn-ghost"
                    disabled={players.length <= 1}
                    onClick={() => handleRemove(p.id)}
                    aria-label={`Usuń gracza ${p.name}`}
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              </div>
            ))}
          </div>

          {availableRoster.length > 0 && (
            <div className="saved-roster">
              <div className="section-label" style={{ marginBottom: 4 }}>
                <span>Ostatni gracze (kliknij, aby dodać)</span>
              </div>
              <div className="roster-chips">
                {availableRoster.map((r) => (
                  <button
                    key={r.id}
                    type="button"
                    className="roster-chip"
                    onClick={() => handleQuickAddRoster(r)}
                  >
                    <span className="chip-dot" style={{ backgroundColor: r.color }} />
                    {r.name}
                  </button>
                ))}
              </div>
            </div>
          )}
        </section>

        {/* Match Rules Card */}
        <section className="surface-card" aria-label="Zasady gry">
          <div className="section-label">
            <span>Zasady meczu</span>
          </div>

          <div className="setting-group">
            <span style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>Tryb gry</span>
            <div className="segmented">
              <button
                type="button"
                id="seg-mode-501"
                className={`seg-btn ${settings.startScore === 501 ? 'active' : ''}`}
                onClick={() => onSettingsChange({ ...settings, startScore: 501 })}
              >
                501
              </button>
              <button
                type="button"
                id="seg-mode-301"
                className={`seg-btn ${settings.startScore === 301 ? 'active' : ''}`}
                onClick={() => onSettingsChange({ ...settings, startScore: 301 })}
              >
                301
              </button>
            </div>
          </div>

          <div className="setting-group">
            <span style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>Zakończenie lega</span>
            <div className="segmented">
              <button
                type="button"
                id="seg-out-double"
                className={`seg-btn ${settings.outRule === 'double_out' ? 'active' : ''}`}
                onClick={() => onSettingsChange({ ...settings, outRule: 'double_out' })}
              >
                Double Out
              </button>
              <button
                type="button"
                id="seg-out-straight"
                className={`seg-btn ${settings.outRule === 'straight_out' ? 'active' : ''}`}
                onClick={() => onSettingsChange({ ...settings, outRule: 'straight_out' })}
              >
                Straight Out
              </button>
            </div>
          </div>

          <div className="setting-group">
            <span style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              Do ilu wygranych legów
            </span>
            <div className="segmented">
              {[1, 2, 3, 5].map((legs) => (
                <button
                  key={legs}
                  type="button"
                  className={`seg-btn ${settings.legsToWin === legs ? 'active' : ''}`}
                  onClick={() => onSettingsChange({ ...settings, legsToWin: legs })}
                >
                  {legs === 1 ? '1 leg' : `Do ${legs}`}
                </button>
              ))}
            </div>
          </div>

          <div className="toggle-row">
            <div className="toggle-info">
              <span className="toggle-title">Auto-zmiana tury po wyjęciu lotek</span>
              <span className="toggle-desc">
                Gdy kamera zobaczy pustą tarczę po 3 lotkach, automatycznie przejdzie do kolejnego gracza
              </span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={settings.autoNextOnPullout}
              className={`switch ${settings.autoNextOnPullout ? 'on' : ''}`}
              onClick={() =>
                onSettingsChange({ ...settings, autoNextOnPullout: !settings.autoNextOnPullout })
              }
            />
          </div>

          <div className="toggle-row">
            <div className="toggle-info">
              <span className="toggle-title">Lektor głosowy (PL) i dźwięki</span>
              <span className="toggle-desc">
                Odczytuje zdobyte punkty, 180, furę i wskazówki checkoutu
              </span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={settings.voiceCaller}
              className={`switch ${settings.voiceCaller ? 'on' : ''}`}
              onClick={() =>
                onSettingsChange({ ...settings, voiceCaller: !settings.voiceCaller })
              }
            />
          </div>
        </section>
      </div>

      {/* Start Match CTAs */}
      <section className="surface-card">
        <div className="launch-actions">
          <button
            type="button"
            id="btn-start-camera"
            className="btn btn-primary btn-lg"
            onClick={() => {
              unlockAudioOnGesture();
              onStartCameraCalibration();
            }}
          >
            <Camera size={19} /> Ustaw kamerę na statywie i graj
          </button>

          <button
            type="button"
            id="btn-start-simulator"
            className="btn btn-secondary btn-lg"
            onClick={() => {
              unlockAudioOnGesture();
              onStartSimulator();
            }}
          >
            <Cpu size={18} /> Tryb testowy / Symulator CV
          </button>
        </div>

        {hasSavedCalibration && (
          <div style={{ marginTop: 10, display: 'flex', justifyContent: 'flex-start' }}>
            <button
              type="button"
              id="btn-quick-resume-cal"
              className="btn btn-ghost btn-sm"
              onClick={() => {
                unlockAudioOnGesture();
                onStartCameraQuick();
              }}
            >
              Statyw stoi w tym samym miejscu? Użyj zapisanej kalibracji i przejdź od razu do gry →
            </button>
          </div>
        )}
      </section>
    </main>
  );
};
