/**
 * Cross-platform Android (Chrome / Samsung Internet) & iPhone (Safari) Camera + WakeLock controller.
 *
 * Key mobile reliability guarantees:
 *  - Must be called directly from a user click/tap gesture so Android & iOS always show the camera prompt.
 *  - Uses progressive constraint fallbacks (no strict `min` width or `max` frameRate that break portrait Android cameras).
 *  - Detects in-app WebViews (Messenger/Instagram/WhatsApp) and denied permissions with clear Polish instructions.
 */

export interface CameraCapabilities {
  hasTorch: boolean;
  zoomRange: { min: number; max: number; step: number } | null;
  exposureRange: { min: number; max: number; step: number } | null;
  focusModes: string[];
  exposureModes: string[];
  whiteBalanceModes: string[];
}

export interface CameraLockStatus {
  focusLocked: boolean;
  exposureLocked: boolean;
  whiteBalanceLocked: boolean;
  details: string;
}

export interface CameraSession {
  stream: MediaStream;
  track: MediaStreamTrack;
  capabilities: CameraCapabilities;
  width: number;
  height: number;
}

interface ExtendedCapabilities extends MediaTrackCapabilities {
  torch?: boolean;
  zoom?: { min: number; max: number; step: number };
  exposureCompensation?: { min: number; max: number; step: number };
  focusMode?: string[];
  exposureMode?: string[];
  whiteBalanceMode?: string[];
}

export function isLikelyInAppBrowser(): boolean {
  if (typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent || '';
  return /FBAN|FBAV|Instagram|Line\/|MicroMessenger|Snapchat|TikTok|wv\)/i.test(ua);
}

export function formatCameraErrorPolish(err: unknown): string {
  const name = err instanceof DOMException ? err.name : err instanceof Error ? err.name : '';
  const msg = err instanceof Error ? err.message : String(err ?? '');

  if (isLikelyInAppBrowser()) {
    return 'Przeglądarka wewnątrz aplikacji (np. Messenger / Instagram) blokuje kamerę. Otwórz ten link bezpośrednio w Chrome (Android) lub Safari (iPhone).';
  }

  if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || /not allowed|denied|permission/i.test(msg)) {
    return 'Brak zgody na aparat. Kliknij ikonę ustawień/kłódki obok paska adresu → Uprawnienia / Aparat → Zezwól, albo kliknij „Włącz kamerę” poniżej.';
  }

  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'Nie wykryto kamery w tym urządzeniu.';
  }

  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Kamera jest zajęta przez inną aplikację. Zamknij inne aplikacje użyające aparatu i spróbuj ponownie.';
  }

  return msg || 'Nie udało się uruchomić kamery. Sprawdź uprawnienia w przeglądarce.';
}

async function requestStreamWithFallbacks(preferredDeviceId?: string): Promise<MediaStream> {
  // Progressive fallbacks (NO strict `min` width or `max` frameRate that break portrait Android!)
  const attempts: MediaStreamConstraints[] = preferredDeviceId
    ? [
        {
          video: {
            deviceId: { exact: preferredDeviceId },
            width: { ideal: 1920 },
            height: { ideal: 1080 },
          },
          audio: false,
        },
        {
          video: {
            deviceId: { exact: preferredDeviceId },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        },
        {
          video: { deviceId: { exact: preferredDeviceId } },
          audio: false,
        },
        { video: { facingMode: { ideal: 'environment' } }, audio: false },
        { video: true, audio: false },
      ]
    : [
        // Attempt 1: Preferred 1080p rear camera for thin ~2mm steel points
        {
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1920 },
            height: { ideal: 1080 },
          },
          audio: false,
        },
        // Attempt 2: Crisp 720p rear camera fallback
        {
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        },
        // Attempt 3: Plain rear camera without resolution hints
        {
          video: { facingMode: 'environment' },
          audio: false,
        },
        // Attempt 4: Universal fallback (any available camera)
        {
          video: true,
          audio: false,
        },
      ];

  let lastErr: unknown = null;
  for (const constraints of attempts) {
    try {
      return await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
      lastErr = err;
      const errName = err instanceof DOMException ? err.name : '';
      // If user explicitly denied permission, don't keep retrying other constraints
      if (errName === 'NotAllowedError' || errName === 'PermissionDeniedError') {
        throw err;
      }
    }
  }
  throw lastErr ?? new Error('Nie udało się otworzyć strumienia kamery.');
}

export async function startRearCamera(
  preferredDeviceId?: string
): Promise<CameraSession> {
  if (typeof window !== 'undefined' && !window.isSecureContext) {
    throw new Error(
      'Kamera wymaga bezpiecznego połączenia HTTPS. Otwórz stronę przez adres https://.'
    );
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(
      'Twoja przeglądarka nie udostępnia kamery. Otwórz link bezpośrednio w Chrome (Android) lub Safari (iPhone).'
    );
  }

  const stream = await requestStreamWithFallbacks(preferredDeviceId);
  const track = stream.getVideoTracks()[0];
  if (!track) {
    stream.getTracks().forEach((t) => t.stop());
    throw new Error('Nie znaleziono strumienia wideo kamery.');
  }

  const settings = track.getSettings();
  let caps: ExtendedCapabilities = {};
  try {
    if (typeof track.getCapabilities === 'function') {
      caps = track.getCapabilities() as ExtendedCapabilities;
    }
  } catch {
    caps = {};
  }

  const capabilities: CameraCapabilities = {
    hasTorch: Boolean(caps.torch),
    zoomRange: caps.zoom
      ? {
          min: caps.zoom.min ?? 1,
          max: caps.zoom.max ?? 4,
          step: caps.zoom.step ?? 0.1,
        }
      : null,
    exposureRange: caps.exposureCompensation
      ? {
          min: caps.exposureCompensation.min ?? -2,
          max: caps.exposureCompensation.max ?? 2,
          step: caps.exposureCompensation.step ?? 0.25,
        }
      : null,
    focusModes: Array.isArray(caps.focusMode) ? caps.focusMode : [],
    exposureModes: Array.isArray(caps.exposureMode) ? caps.exposureMode : [],
    whiteBalanceModes: Array.isArray(caps.whiteBalanceMode) ? caps.whiteBalanceMode : [],
  };

  return {
    stream,
    track,
    capabilities,
    width: settings.width ?? 1280,
    height: settings.height ?? 720,
  };
}

export function stopCameraSession(session: CameraSession | null): void {
  if (!session) return;
  try {
    session.stream.getTracks().forEach((t) => t.stop());
  } catch {
    // ignore
  }
}

/**
 * Safely attach a MediaStream to an HTMLVideoElement across iOS Safari & Android Chrome
 * without throwing a false camera permission error if play() needs muted/inline setup.
 */
export async function attachStreamToVideo(
  video: HTMLVideoElement,
  stream: MediaStream
): Promise<void> {
  video.muted = true;
  video.playsInline = true;
  video.setAttribute('muted', '');
  video.setAttribute('playsinline', '');
  video.setAttribute('webkit-playsinline', '');
  if (video.srcObject !== stream) {
    video.srcObject = stream;
  }
  try {
    await video.play();
  } catch {
    // Some strict Android/iOS builds require waiting for loadedmetadata before play()
    await new Promise<void>((resolve) => {
      const onMeta = () => {
        video.removeEventListener('loadedmetadata', onMeta);
        video.play().catch(() => undefined).finally(() => resolve());
      };
      video.addEventListener('loadedmetadata', onMeta, { once: true });
      window.setTimeout(resolve, 600);
    });
  }
}

export async function listVideoDevices(): Promise<MediaDeviceInfo[]> {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter((d) => d.kind === 'videoinput');
  } catch {
    return [];
  }
}

export async function applyCameraTrackConstraint(
  track: MediaStreamTrack,
  constraint: Record<string, unknown>
): Promise<boolean> {
  try {
    await track.applyConstraints({
      advanced: [constraint as MediaTrackConstraintSet],
    });
    return true;
  } catch {
    return false;
  }
}

/**
 * Lock focus, exposure, and white balance after board calibration (only when supported by capabilities).
 * Never throws on Safari / iOS WebKit builds that omit these capabilities.
 */
export async function lockCameraSettings(track: MediaStreamTrack): Promise<CameraLockStatus> {
  let caps: ExtendedCapabilities = {};
  try {
    if (typeof track.getCapabilities === 'function') {
      caps = track.getCapabilities() as ExtendedCapabilities;
    }
  } catch {
    caps = {};
  }

  let focusLocked = false;
  let exposureLocked = false;
  let whiteBalanceLocked = false;

  const focusModes = Array.isArray(caps.focusMode) ? caps.focusMode : [];
  if (focusModes.includes('manual')) {
    focusLocked = await applyCameraTrackConstraint(track, { focusMode: 'manual' });
  } else if (focusModes.includes('single-shot')) {
    focusLocked = await applyCameraTrackConstraint(track, { focusMode: 'single-shot' });
  }

  const exposureModes = Array.isArray(caps.exposureMode) ? caps.exposureMode : [];
  if (exposureModes.includes('manual')) {
    exposureLocked = await applyCameraTrackConstraint(track, { exposureMode: 'manual' });
  }

  const wbModes = Array.isArray(caps.whiteBalanceMode) ? caps.whiteBalanceMode : [];
  if (wbModes.includes('manual')) {
    whiteBalanceLocked = await applyCameraTrackConstraint(track, { whiteBalanceMode: 'manual' });
  }

  const locked: string[] = [];
  if (focusLocked) locked.push('AF');
  if (exposureLocked) locked.push('AE');
  if (whiteBalanceLocked) locked.push('AWB');

  return {
    focusLocked,
    exposureLocked,
    whiteBalanceLocked,
    details:
      locked.length > 0
        ? `${locked.join('/')} zablokowane`
        : 'Auto (brak wsparcia blokady w przeglądarce)',
  };
}

/**
 * Restore continuous AF/AE/AWB modes (if supported) before recalibration.
 */
export async function unlockCameraSettings(track: MediaStreamTrack): Promise<void> {
  let caps: ExtendedCapabilities = {};
  try {
    if (typeof track.getCapabilities === 'function') {
      caps = track.getCapabilities() as ExtendedCapabilities;
    }
  } catch {
    return;
  }

  if (Array.isArray(caps.focusMode) && caps.focusMode.includes('continuous')) {
    await applyCameraTrackConstraint(track, { focusMode: 'continuous' });
  }
  if (Array.isArray(caps.exposureMode) && caps.exposureMode.includes('continuous')) {
    await applyCameraTrackConstraint(track, { exposureMode: 'continuous' });
  }
  if (Array.isArray(caps.whiteBalanceMode) && caps.whiteBalanceMode.includes('continuous')) {
    await applyCameraTrackConstraint(track, { whiteBalanceMode: 'continuous' });
  }
}

export interface WakeLockController {
  acquire: () => Promise<void>;
  release: () => Promise<void>;
}

export function createWakeLockController(): WakeLockController {
  let sentinel: { release: () => Promise<void> } | null = null;

  const acquire = async () => {
    try {
      const nav = navigator as unknown as {
        wakeLock?: { request: (type: 'screen') => Promise<{ release: () => Promise<void> }> };
      };
      if (nav.wakeLock && !sentinel) {
        sentinel = await nav.wakeLock.request('screen');
      }
    } catch {
      // ignore unsupported wake lock
    }
  };

  const release = async () => {
    if (sentinel) {
      try {
        await sentinel.release();
      } catch {
        // ignore
      }
      sentinel = null;
    }
  };

  return { acquire, release };
}
