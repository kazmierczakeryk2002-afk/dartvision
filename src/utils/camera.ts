/**
 * Cross-platform iPhone (Safari) & Android (Chrome) Camera + WakeLock controller.
 * Safely exposes rear-camera stream, optical/digital zoom, torch (flashlight),
 * exposure compensation, and Screen Wake Lock so the phone stays awake on a tripod.
 */

export interface CameraCapabilities {
  hasTorch: boolean;
  zoomRange: { min: number; max: number; step: number } | null;
  exposureRange: { min: number; max: number; step: number } | null;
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
}

export async function startRearCamera(
  preferredDeviceId?: string
): Promise<CameraSession> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(
      'Twoja przeglądarka nie udostępnia kamery (wymagane HTTPS lub localhost).'
    );
  }

  const videoConstraints: MediaTrackConstraints = preferredDeviceId
    ? {
        deviceId: { exact: preferredDeviceId },
        width: { ideal: 1280, min: 640 },
        height: { ideal: 720, min: 480 },
        frameRate: { ideal: 30, max: 30 },
      }
    : {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1280, min: 640 },
        height: { ideal: 720, min: 480 },
        frameRate: { ideal: 30, max: 30 },
      };

  const stream = await navigator.mediaDevices.getUserMedia({
    video: videoConstraints,
    audio: false,
  });

  const track = stream.getVideoTracks()[0];
  if (!track) {
    stream.getTracks().forEach((t) => t.stop());
    throw new Error('Nie znaleziono strumienia wideo kamery.');
  }

  const settings = track.getSettings();
  const caps = (typeof track.getCapabilities === 'function'
    ? track.getCapabilities()
    : {}) as ExtendedCapabilities;

  // Prefer continuous focus & exposure initially; user can adjust exposure compensation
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
  };

  return {
    stream,
    track,
    capabilities,
    width: settings.width ?? 1280,
    height: settings.height ?? 720,
  };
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
      // iOS < 16.4 or background tab may reject Wake Lock safely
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
