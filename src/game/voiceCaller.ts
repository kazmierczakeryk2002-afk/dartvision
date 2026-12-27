/**
 * DartCounter-style Polish Voice Caller (Web Speech API) + Subtle Web Audio Chimes.
 * Designed for tripod play where players stand at the oche and cannot easily read the screen:
 *  - 'full': announces each dart + full 3-dart sum + remaining score + next player
 *  - 'visit_only': tournament Master Caller style — announces 3-dart sum + remaining score + next player
 *  - 'off': silent
 */

export type VoiceMode = 'full' | 'visit_only' | 'off';

let audioCtx: AudioContext | null = null;

function getAudioContext(): AudioContext | null {
  if (typeof window === 'undefined') return null;
  if (!audioCtx) {
    const Ctx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (Ctx) audioCtx = new Ctx();
  }
  if (audioCtx && audioCtx.state === 'suspended') {
    audioCtx.resume().catch(() => undefined);
  }
  return audioCtx;
}

export function unlockAudioOnGesture(): void {
  getAudioContext();
}

export function playTone(
  type: 'hit' | 'treble' | 'bull' | 'bust' | 'win' | 'pullout' | 'calibrate'
): void {
  const ctx = getAudioContext();
  if (!ctx) return;

  const now = ctx.currentTime;
  const playNote = (
    freq: number,
    start: number,
    dur: number,
    gainPeak = 0.12,
    wave: OscillatorType = 'triangle'
  ) => {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = wave;
    osc.frequency.setValueAtTime(freq, start);
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(gainPeak, start + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + dur);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(start);
    osc.stop(start + dur + 0.02);
  };

  if (type === 'hit') {
    playNote(520, now, 0.09, 0.09, 'sine');
  } else if (type === 'treble') {
    playNote(660, now, 0.1, 0.11, 'triangle');
    playNote(880, now + 0.07, 0.14, 0.11, 'triangle');
  } else if (type === 'bull') {
    playNote(587, now, 0.1, 0.12, 'triangle');
    playNote(880, now + 0.08, 0.12, 0.12, 'triangle');
    playNote(1174, now + 0.16, 0.22, 0.14, 'triangle');
  } else if (type === 'bust') {
    playNote(240, now, 0.18, 0.13, 'sawtooth');
    playNote(175, now + 0.15, 0.28, 0.12, 'sawtooth');
  } else if (type === 'pullout') {
    playNote(440, now, 0.08, 0.07, 'sine');
    playNote(554, now + 0.06, 0.1, 0.07, 'sine');
  } else if (type === 'calibrate') {
    playNote(480, now, 0.08, 0.08, 'sine');
    playNote(720, now + 0.08, 0.12, 0.09, 'sine');
  } else if (type === 'win') {
    playNote(523, now, 0.12, 0.12, 'triangle');
    playNote(659, now + 0.1, 0.12, 0.12, 'triangle');
    playNote(784, now + 0.2, 0.14, 0.13, 'triangle');
    playNote(1046, now + 0.32, 0.35, 0.15, 'triangle');
  }
}

export function speakPolish(text: string, enabled: boolean): void {
  if (!enabled || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = 'pl-PL';
    utter.rate = 1.03;
    utter.pitch = 1.0;
    const voices = window.speechSynthesis.getVoices();
    const plVoice = voices.find((v) => v.lang.toLowerCase().startsWith('pl'));
    if (plVoice) utter.voice = plVoice;
    window.speechSynthesis.speak(utter);
  } catch {
    // Ignore restricted speech synthesis contexts
  }
}

function formatCheckoutSpoken(step: string): string {
  if (step === 'BULL') return 'Bull';
  if (step === '25') return 'dwadzieścia pięć';
  if (step.startsWith('T')) return `potrójna ${step.slice(1)}`;
  if (step.startsWith('D')) return `podwójna ${step.slice(1)}`;
  return step;
}

export function announceSingleDart(
  label: string,
  points: number,
  mode: VoiceMode
): void {
  if (mode !== 'full') return;
  if (label === 'BULL') speakPolish('Bull, pięćdziesiąt', true);
  else if (label === '25') speakPolish('Dwadzieścia pięć', true);
  else if (label === 'MISS') speakPolish('Pudło', true);
  else if (label.startsWith('T')) speakPolish(`Potrójna ${label.slice(1)}, ${points}`, true);
  else if (label.startsWith('D')) speakPolish(`Podwójna ${label.slice(1)}, ${points}`, true);
  else speakPolish(`${points}`, true);
}

/**
 * Announces the full 3-dart visit total + remaining score (and checkout target if <= 170)
 * so players throwing from the oche never need to look at the phone on the tripod!
 */
export function announceVisitSummary(
  playerName: string,
  visitTotal: number,
  remaining: number,
  checkoutRoute: string[] | null,
  mode: VoiceMode
): void {
  if (mode === 'off') return;
  const lead =
    visitTotal === 180
      ? 'Sto osiemdziesiąt!'
      : visitTotal === 0
      ? 'Zero punktów.'
      : `Razem ${visitTotal}.`;

  let tail = `${playerName}, zostało ${remaining}.`;
  if (checkoutRoute && checkoutRoute.length === 1) {
    tail += ` Do zejścia ${formatCheckoutSpoken(checkoutRoute[0])}.`;
  }
  speakPolish(`${lead} ${tail}`, true);
}

export function announceNextPlayerTurn(
  playerName: string,
  remaining: number,
  mode: VoiceMode
): void {
  if (mode === 'off') return;
  speakPolish(`Kolej na ${playerName}. Zostało ${remaining}.`, true);
}
