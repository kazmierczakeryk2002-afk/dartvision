import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  CheckCircle2,
  Flashlight,
  Moon,
  Move,
  RefreshCw,
  Scan,
  SwitchCamera,
} from 'lucide-react';
import {
  applyCameraTrackConstraint,
  listVideoDevices,
  startRearCamera,
  type CameraSession,
} from '../utils/camera';
import { autoDetectDartboard } from '../vision/autoDetectBoard';
import {
  BOARD_MM,
  CALIBRATION_ANCHORS,
  type Point2D,
  WARP_CENTER,
  polarToCanonical,
} from '../vision/boardGeometry';
import {
  type BoardCalibration,
  applyHomography,
  buildHomographyBundle,
} from '../vision/homography';

interface CalibrationViewProps {
  initialCalibration: BoardCalibration | null;
  onCancel: () => void;
  onSwitchToSimulator: () => void;
  onComplete: (calibration: BoardCalibration, deviceId?: string) => void;
}

const DEFAULT_ANCHORS_NORM: [Point2D, Point2D, Point2D, Point2D] = [
  { x: 0.45, y: 0.22 },
  { x: 0.78, y: 0.47 },
  { x: 0.55, y: 0.78 },
  { x: 0.22, y: 0.53 },
];

function getContainedVideoRect(
  containerW: number,
  containerH: number,
  videoW: number,
  videoH: number
): { left: number; top: number; width: number; height: number } {
  if (videoW <= 0 || videoH <= 0) {
    return { left: 0, top: 0, width: containerW, height: containerH };
  }
  const containerRatio = containerW / containerH;
  const videoRatio = videoW / videoH;
  if (videoRatio > containerRatio) {
    const w = containerW;
    const h = containerW / videoRatio;
    return { left: 0, top: (containerH - h) * 0.5, width: w, height: h };
  }
  const h = containerH;
  const w = containerH * videoRatio;
  return { left: (containerW - w) * 0.5, top: 0, width: w, height: h };
}

export const CalibrationView: React.FC<CalibrationViewProps> = ({
  initialCalibration,
  onCancel,
  onSwitchToSimulator,
  onComplete,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const loupeRef = useRef<HTMLCanvasElement | null>(null);
  const sampleCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sessionRef = useRef<CameraSession | null>(null);

  const [pointsNorm, setPointsNorm] = useState<[Point2D, Point2D, Point2D, Point2D]>(
    initialCalibration?.pointsNorm ?? DEFAULT_ANCHORS_NORM
  );
  const [ringScale, setRingScale] = useState<number>(initialCalibration?.ringScale ?? 1.0);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const [manualFineTune, setManualFineTune] = useState(false);

  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraCaps, setCameraCaps] = useState<CameraSession['capabilities'] | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string | undefined>(undefined);

  const [torchOn, setTorchOn] = useState(false);
  const [nightBoost, setNightBoost] = useState(false);
  const [zoomVal, setZoomVal] = useState(1);
  const [exposureVal, setExposureVal] = useState(0);
  const [autoStatus, setAutoStatus] = useState<'scanning' | 'locked' | 'manual_needed'>('scanning');
  const [autoMsg, setAutoMsg] = useState<string>('Szukam tarczy automatycznie...');

  const runAutoDetect = useCallback((): boolean => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || video.videoWidth < 100) return false;

    const w = 640;
    const h = Math.max(240, Math.round((video.videoHeight / Math.max(1, video.videoWidth)) * w));
    if (!sampleCanvasRef.current) sampleCanvasRef.current = document.createElement('canvas');
    const c = sampleCanvasRef.current;
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) return false;

    ctx.drawImage(video, 0, 0, w, h);
    const img = ctx.getImageData(0, 0, w, h);
    const res = autoDetectDartboard(img.data, w, h);
    setPointsNorm(res.pointsNorm);

    if (res.autoLocked) {
      setAutoStatus('locked');
      setAutoMsg('Tarcza wykryta automatycznie — sprawdź czy siatka leży na drutach i kliknij Zacznij grę.');
      return true;
    }

    if (res.confidence >= 0.55) {
      setAutoStatus('locked');
      setAutoMsg('Tarcza wykryta. Jeśli siatka wymaga korekty, kliknij „Popraw ręcznie”.');
      return true;
    }

    setAutoStatus('manual_needed');
    setManualFineTune(true);
    setAutoMsg('Słaba widoczność tarczy — zbliż statyw lub popraw 4 punkty ręcznie.');
    return false;
  }, []);

  const stopCamera = useCallback(() => {
    if (sessionRef.current) {
      sessionRef.current.stream.getTracks().forEach((t) => t.stop());
      sessionRef.current = null;
    }
  }, []);

  const initCamera = useCallback(
    async (deviceId?: string) => {
      stopCamera();
      setCameraError(null);
      setCameraReady(false);
      setCameraCaps(null);
      setAutoStatus('scanning');
      setAutoMsg('Uruchamiam kamerę i wykrywam tarczę...');
      try {
        const session = await startRearCamera(deviceId);
        sessionRef.current = session;
        setCameraCaps(session.capabilities);
        if (videoRef.current) {
          videoRef.current.srcObject = session.stream;
          await videoRef.current.play();
        }
        setCameraReady(true);
        if (session.capabilities.zoomRange) {
          setZoomVal(session.capabilities.zoomRange.min);
        }
        const devs = await listVideoDevices();
        setDevices(devs);
      } catch (err) {
        const msg =
          err instanceof Error
            ? err.message
            : 'Nie udało się uruchomić kamery. Sprawdź uprawnienia w przeglądarce.';
        setCameraError(msg);
      }
    },
    [stopCamera]
  );

  useEffect(() => {
    initCamera(selectedDeviceId);
    return () => stopCamera();
  }, [initCamera, selectedDeviceId, stopCamera]);

  // Automatically detect the dartboard as soon as camera exposure warms up!
  useEffect(() => {
    if (!cameraReady) return;
    const t1 = window.setTimeout(() => {
      const ok = runAutoDetect();
      if (!ok) {
        window.setTimeout(() => runAutoDetect(), 800);
      }
    }, 550);
    return () => window.clearTimeout(t1);
  }, [cameraReady, runAutoDetect]);

  // Draw crisp wire overlay (and optional 4 fine-tune handles + 4x loupe)
  useEffect(() => {
    let rafId = 0;

    const renderOverlay = () => {
      const canvas = overlayRef.current;
      const video = videoRef.current;
      if (!canvas) {
        rafId = requestAnimationFrame(renderOverlay);
        return;
      }

      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const cw = Math.max(1, Math.round(rect.width * dpr));
      const ch = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) {
        rafId = requestAnimationFrame(renderOverlay);
        return;
      }
      ctx.clearRect(0, 0, cw, ch);
      ctx.save();
      ctx.scale(dpr, dpr);

      const vw = video?.videoWidth || 1280;
      const vh = video?.videoHeight || 720;
      const vRect = getContainedVideoRect(rect.width, rect.height, vw, vh);

      const bundle = buildHomographyBundle(pointsNorm, vRect.width, vRect.height);
      if (bundle) {
        const mapPt = (canon: Point2D): Point2D => {
          const p = applyHomography(bundle.canonicalToSrc, canon);
          return { x: vRect.left + p.x, y: vRect.top + p.y };
        };

        const drawRing = (radiusMm: number, stroke: string, lineWidth: number) => {
          const steps = 80;
          ctx.beginPath();
          for (let i = 0; i <= steps; i++) {
            const ang = (i / steps) * 360;
            const pt = mapPt(polarToCanonical(ang, radiusMm * ringScale));
            if (i === 0) ctx.moveTo(pt.x, pt.y);
            else ctx.lineTo(pt.x, pt.y);
          }
          ctx.strokeStyle = stroke;
          ctx.lineWidth = lineWidth;
          ctx.stroke();
        };

        // Clean high-visibility green/white alignment spider
        drawRing(BOARD_MM.DOUBLE_OUTER_R, 'rgba(30, 168, 97, 0.95)', 2);
        drawRing(BOARD_MM.DOUBLE_INNER_R, 'rgba(30, 168, 97, 0.5)', 1.1);
        drawRing(BOARD_MM.TREBLE_OUTER_R, 'rgba(30, 168, 97, 0.85)', 1.4);
        drawRing(BOARD_MM.TREBLE_INNER_R, 'rgba(30, 168, 97, 0.55)', 1.1);
        drawRing(BOARD_MM.OUTER_BULL_R, 'rgba(255, 255, 255, 0.85)', 1.2);
        drawRing(BOARD_MM.INNER_BULL_R, 'rgba(224, 69, 61, 0.95)', 1.5);

        ctx.strokeStyle = 'rgba(255, 255, 255, 0.38)';
        ctx.lineWidth = 1;
        for (let s = 0; s < 20; s++) {
          const wireAngle = s * 18 - 9;
          const pIn = mapPt(polarToCanonical(wireAngle, BOARD_MM.OUTER_BULL_R * ringScale));
          const pOut = mapPt(polarToCanonical(wireAngle, BOARD_MM.DOUBLE_OUTER_R * ringScale));
          ctx.beginPath();
          ctx.moveTo(pIn.x, pIn.y);
          ctx.lineTo(pOut.x, pOut.y);
          ctx.stroke();
        }

        // Cardinal numbers (20, 6, 3, 11) so user confirms orientation at a glance
        const cardinal = [
          { label: '20', deg: 0 },
          { label: '6', deg: 90 },
          { label: '3', deg: 180 },
          { label: '11', deg: 270 },
        ];
        ctx.font = '700 12px "Plus Jakarta Sans", -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        for (const c of cardinal) {
          const pt = mapPt(polarToCanonical(c.deg, 192 * ringScale));
          ctx.fillStyle = 'rgba(15, 17, 20, 0.82)';
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 11, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#ffffff';
          ctx.fillText(c.label, pt.x, pt.y);
        }

        const centerPt = mapPt({ x: WARP_CENTER, y: WARP_CENTER });
        ctx.fillStyle = '#e0453d';
        ctx.beginPath();
        ctx.arc(centerPt.x, centerPt.y, 3, 0, Math.PI * 2);
        ctx.fill();
      }

      // Show sleek draggable handles ONLY when manual fine-tune is enabled (no visual clutter!)
      if (manualFineTune) {
        pointsNorm.forEach((p, idx) => {
          const hx = vRect.left + p.x * vRect.width;
          const hy = vRect.top + p.y * vRect.height;
          const isDrag = draggingIdx === idx;
          const anchor = CALIBRATION_ANCHORS[idx];

          ctx.beginPath();
          ctx.arc(hx, hy, isDrag ? 18 : 13, 0, Math.PI * 2);
          ctx.fillStyle = isDrag ? 'rgba(30, 168, 97, 0.35)' : 'rgba(15, 17, 20, 0.65)';
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = isDrag ? '#ffffff' : '#1ea861';
          ctx.stroke();

          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(hx - 5, hy);
          ctx.lineTo(hx + 5, hy);
          ctx.moveTo(hx, hy - 5);
          ctx.lineTo(hx, hy + 5);
          ctx.stroke();

          ctx.font = '700 10px "Plus Jakarta Sans", -apple-system, sans-serif';
          const txt = anchor.shortLabel;
          const tw = ctx.measureText(txt).width + 10;
          const lx = hx - tw * 0.5;
          const ly = hy - 28;
          ctx.fillStyle = 'rgba(15, 17, 20, 0.88)';
          ctx.beginPath();
          ctx.roundRect(lx, ly, tw, 16, 5);
          ctx.fill();
          ctx.fillStyle = '#f5f7fa';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(txt, hx, ly + 8.5);
        });
      }

      ctx.restore();

      // 4x Magnifying Loupe while dragging a handle
      if (manualFineTune && draggingIdx !== null && loupeRef.current && video && video.readyState >= 2) {
        const lCanvas = loupeRef.current;
        const lCtx = lCanvas.getContext('2d');
        if (lCtx) {
          const pt = pointsNorm[draggingIdx];
          const srcX = pt.x * video.videoWidth;
          const srcY = pt.y * video.videoHeight;
          const cropSize = Math.min(video.videoWidth, video.videoHeight) * 0.14;
          lCtx.clearRect(0, 0, lCanvas.width, lCanvas.height);
          lCtx.drawImage(
            video,
            srcX - cropSize * 0.5,
            srcY - cropSize * 0.5,
            cropSize,
            cropSize,
            0,
            0,
            lCanvas.width,
            lCanvas.height
          );
          const mid = lCanvas.width * 0.5;
          lCtx.strokeStyle = '#1ea861';
          lCtx.lineWidth = 1.5;
          lCtx.beginPath();
          lCtx.moveTo(mid - 18, mid);
          lCtx.lineTo(mid + 18, mid);
          lCtx.moveTo(mid, mid - 18);
          lCtx.lineTo(mid, mid + 18);
          lCtx.stroke();
        }
      }

      rafId = requestAnimationFrame(renderOverlay);
    };

    rafId = requestAnimationFrame(renderOverlay);
    return () => cancelAnimationFrame(rafId);
  }, [pointsNorm, ringScale, draggingIdx, manualFineTune]);

  const pointerToNorm = (clientX: number, clientY: number): Point2D | null => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const vw = video?.videoWidth || 1280;
    const vh = video?.videoHeight || 720;
    const vRect = getContainedVideoRect(rect.width, rect.height, vw, vh);
    const nx = (clientX - rect.left - vRect.left) / vRect.width;
    const ny = (clientY - rect.top - vRect.top) / vRect.height;
    return {
      x: Math.max(0.01, Math.min(0.99, nx)),
      y: Math.max(0.01, Math.min(0.99, ny)),
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!manualFineTune) return;
    const pt = pointerToNorm(e.clientX, e.clientY);
    if (!pt) return;
    let bestIdx = -1;
    let bestDist = 0.095;
    pointsNorm.forEach((p, idx) => {
      const d = Math.hypot(p.x - pt.x, p.y - pt.y);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = idx;
      }
    });
    if (bestIdx >= 0) {
      e.currentTarget.setPointerCapture(e.pointerId);
      setDraggingIdx(bestIdx);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingIdx === null) return;
    const pt = pointerToNorm(e.clientX, e.clientY);
    if (!pt) return;
    setPointsNorm((prev) => {
      const next = [...prev] as [Point2D, Point2D, Point2D, Point2D];
      next[draggingIdx] = pt;
      return next;
    });
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingIdx !== null) {
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      setDraggingIdx(null);
    }
  };

  const handleToggleTorch = async () => {
    const track = sessionRef.current?.track;
    if (!track) return;
    const next = !torchOn;
    const ok = await applyCameraTrackConstraint(track, { torch: next });
    if (ok) setTorchOn(next);
  };

  const handleZoomChange = async (val: number) => {
    setZoomVal(val);
    const track = sessionRef.current?.track;
    if (track) await applyCameraTrackConstraint(track, { zoom: val });
  };

  const handleExposureChange = async (val: number) => {
    setExposureVal(val);
    const track = sessionRef.current?.track;
    if (track) await applyCameraTrackConstraint(track, { exposureCompensation: val });
  };

  const handleSwitchLens = () => {
    if (devices.length < 2) return;
    const curIdx = devices.findIndex((d) => d.deviceId === selectedDeviceId);
    const next = devices[(curIdx + 1) % devices.length];
    setSelectedDeviceId(next.deviceId);
  };

  const caps = cameraCaps;

  return (
    <main className="cal-container" style={{ paddingBottom: 'calc(64px + env(safe-area-inset-bottom, 0px))' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
        <div>
          <h1 style={{ fontSize: '1.15rem' }}>Ustawienie kamery</h1>
          <p style={{ margin: '2px 0 0', fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
            Skieruj aparat na tarczę — siatka dopasuje się automatycznie.
          </p>
        </div>
        <button type="button" className="btn btn-secondary btn-sm" onClick={onCancel}>
          <ArrowLeft size={15} /> Wróć
        </button>
      </div>

      {cameraError ? (
        <div className="surface-card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="alert-box" style={{ display: 'flex', gap: 10, alignItems: 'flex-start' }}>
            <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>Brak dostępu do kamery:</strong> {cameraError}
            </div>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            <button type="button" className="btn btn-primary" onClick={() => initCamera(selectedDeviceId)}>
              <RefreshCw size={16} /> Spróbuj ponownie
            </button>
            <button type="button" className="btn btn-secondary" onClick={onSwitchToSimulator}>
              Tryb testowy
            </button>
          </div>
        </div>
      ) : (
        <>
          <div className="cal-stage-wrap">
            <video
              ref={videoRef}
              className={`cal-video ${nightBoost ? 'night-boost' : ''}`}
              playsInline
              muted
              autoPlay
            />
            <canvas
              ref={overlayRef}
              className="cal-overlay-canvas"
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerUp}
            />
            {manualFineTune && draggingIdx !== null && (
              <div className="cal-loupe" style={{ borderColor: 'var(--accent-emerald)' }}>
                <canvas ref={loupeRef} width={132} height={132} style={{ width: '100%', height: '100%' }} />
                <span className="cal-loupe-label" style={{ color: '#fff' }}>
                  4× {CALIBRATION_ANCHORS[draggingIdx].shortLabel}
                </span>
              </div>
            )}
          </div>

          {/* Primary CTA directly under camera stage — never hidden behind Safari bar! */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              padding: '10px 12px',
              borderRadius: 'var(--radius-md)',
              background:
                autoStatus === 'locked'
                  ? 'var(--accent-emerald-dim)'
                  : 'var(--bg-surface)',
              border: `1px solid ${
                autoStatus === 'locked' ? 'rgba(30, 168, 97, 0.4)' : 'var(--border-subtle)'
              }`,
              fontSize: '0.82rem',
            }}
          >
            {autoStatus === 'locked' ? (
              <CheckCircle2 size={17} color="#1ea861" style={{ flexShrink: 0 }} />
            ) : (
              <Scan size={17} color="#9ba3af" style={{ flexShrink: 0 }} />
            )}
            <span>{autoMsg}</span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr auto', gap: 8 }}>
            <button
              type="button"
              id="btn-confirm-calibration"
              className="btn btn-primary btn-lg"
              disabled={!cameraReady}
              onClick={() => {
                stopCamera();
                onComplete(
                  {
                    pointsNorm,
                    ringScale,
                    timestamp: Date.now(),
                  },
                  selectedDeviceId
                );
              }}
            >
              <Check size={19} /> Zacznij grę
            </button>

            <button
              type="button"
              id="btn-auto-detect-board"
              className="btn btn-secondary btn-lg"
              disabled={!cameraReady}
              title="Wykryj tarczę ponownie"
              onClick={() => runAutoDetect()}
            >
              <Scan size={18} /> Auto
            </button>
          </div>

          <div className="cal-toolbar">
            <button
              type="button"
              className={`btn btn-sm ${manualFineTune ? 'btn-brass' : 'btn-secondary'}`}
              onClick={() => setManualFineTune((v) => !v)}
            >
              <Move size={14} /> {manualFineTune ? 'Ukryj 4 punkty' : 'Popraw ręcznie (opcjonalnie)'}
            </button>

            {devices.length > 1 && (
              <button type="button" className="btn btn-secondary btn-sm" onClick={handleSwitchLens}>
                <SwitchCamera size={14} /> Obiektyw
              </button>
            )}

            {caps?.hasTorch && (
              <button
                type="button"
                className={`btn btn-sm ${torchOn ? 'btn-brass' : 'btn-secondary'}`}
                onClick={handleToggleTorch}
              >
                <Flashlight size={14} /> Latarka
              </button>
            )}

            <button
              type="button"
              className={`btn btn-sm ${nightBoost ? 'btn-brass' : 'btn-secondary'}`}
              onClick={() => setNightBoost((v) => !v)}
            >
              <Moon size={14} /> Jaśniejszy podgląd
            </button>
          </div>

          {(manualFineTune || caps?.zoomRange || caps?.exposureRange) && (
            <div className="cal-sliders">
              {caps?.zoomRange && (
                <label className="slider-field">
                  <div className="slider-head">
                    <span>Zoom</span>
                    <span className="tabular">{zoomVal.toFixed(1)}×</span>
                  </div>
                  <input
                    type="range"
                    min={caps.zoomRange.min}
                    max={Math.min(4, caps.zoomRange.max)}
                    step={caps.zoomRange.step || 0.1}
                    value={zoomVal}
                    onChange={(e) => handleZoomChange(parseFloat(e.target.value))}
                  />
                </label>
              )}

              {caps?.exposureRange && (
                <label className="slider-field">
                  <div className="slider-head">
                    <span>Ekspozycja</span>
                    <span className="tabular">
                      {exposureVal > 0 ? `+${exposureVal.toFixed(1)}` : exposureVal.toFixed(1)} EV
                    </span>
                  </div>
                  <input
                    type="range"
                    min={caps.exposureRange.min}
                    max={caps.exposureRange.max}
                    step={caps.exposureRange.step || 0.25}
                    value={exposureVal}
                    onChange={(e) => handleExposureChange(parseFloat(e.target.value))}
                  />
                </label>
              )}

              {manualFineTune && (
                <label className="slider-field">
                  <div className="slider-head">
                    <span>Rozmiar siatki</span>
                    <span className="tabular">{Math.round(ringScale * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0.94}
                    max={1.06}
                    step={0.005}
                    value={ringScale}
                    onChange={(e) => setRingScale(parseFloat(e.target.value))}
                  />
                </label>
              )}
            </div>
          )}
        </>
      )}
    </main>
  );
};
