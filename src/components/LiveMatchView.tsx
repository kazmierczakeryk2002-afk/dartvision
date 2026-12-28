import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart3,
  Camera,
  CheckCircle2,
  Cpu,
  Crosshair,
  Download,
  Eye,
  Film,
  Flashlight,
  Grid3X3,
  Mic,
  MicOff,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  Settings2,
  SkipForward,
  SlidersHorizontal,
  StepForward,
  Target,
  Trash2,
  Trophy,
  Undo2,
  Upload,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { getCheckoutSuggestion } from '../game/checkoutTable';
import {
  type MatchState,
  advanceToNextPlayer,
  computeThreeDartAverage,
  recordDartThrow,
  replaceCurrentTurnDart,
  startNextLeg,
  undoLastAction,
} from '../game/gameEngine';
import {
  type VoiceMode,
  announceNextPlayerTurn,
  announceSingleDart,
  announceVisitSummary,
  playTone,
  speakPolish,
  unlockAudioOnGesture,
} from '../game/voiceCaller';
import {
  type CameraLockStatus,
  applyCameraTrackConstraint,
  attachStreamToVideo,
  createWakeLockController,
  lockCameraSettings,
  unlockCameraSettings,
  type CameraSession,
} from '../utils/camera';
import {
  type TipAccuracy,
  clearTrainingSamples,
  exportSamplesAsZip,
  getTrainingSampleCount,
  rgbFloatToJpegBlob,
  saveTrainingSample,
  triggerBlobDownload,
} from '../utils/datasetStore';
import {
  deleteUserOnnxModel,
  fetchBundledOnnxModel,
  loadUserOnnxModel,
  saveUserOnnxModel,
} from '../utils/modelStore';
import { AcousticImpactAssist } from '../vision/acousticAssist';
import { autoDetectDartboard } from '../vision/autoDetectBoard';
import {
  BOARD_MM,
  type DartScoreResult,
  WARP_CENTER,
  WARP_SIZE,
  createManualScore,
  polarToCanonical,
  scoreFromCanonicalPoint,
} from '../vision/boardGeometry';
import {
  type BeforeAfterSnapshot,
  DartVisionTracker,
  type TrackerTelemetry,
} from '../vision/dartTracker';
import type { BackendPreference, BackendStatus } from '../vision/detectorBackend';
import {
  type BoardCalibration,
  type HomographyBundle,
  type SourceRoiRect,
  buildHomographyBundle,
  computeBoardSourceRoi,
  offsetHomographyForRoi,
} from '../vision/homography';
import { VisionWorkerClient } from '../vision/visionWorkerClient';
import {
  DEFAULT_DETECTION_CONFIG,
  type DetectionConfig,
  FrameStacker,
} from '../vision/shadowInvariant';
import {
  DART_STYLE_PRESETS,
  DEFAULT_SIM_ENV,
  type SimulatedDartSpec,
  type SimulationEnvironment,
  build3DSideTripodCamera,
  generateSyntheticCanonicalBoard,
  makeSimulatedDart,
  renderSimulatedDartsOnBoard,
} from '../vision/simulator';
import type { DartDetection } from '../vision/tipLocator';
import { DartKeypad } from './DartKeypad';
import { type BoardMarker, InteractiveDartboard } from './InteractiveDartboard';

type VisionTab = 'live' | 'diagnostic' | 'board' | 'keypad';

interface TripodAnglePreset {
  id: string;
  label: string;
  yawDeg: number;
  pitchDeg: number;
  distanceMm: number;
}

const SIM_TRIPOD_PRESETS: readonly TripodAnglePreset[] = [
  { id: 'side-left-45', label: 'Statyw z boku z lewej (45°)', yawDeg: -45, pitchDeg: -8, distanceMm: 820 },
  { id: 'side-right-45', label: 'Statyw z boku z prawej (45°)', yawDeg: 45, pitchDeg: -8, distanceMm: 820 },
  { id: 'low-left-38', label: 'Statyw z boku z dołu (38° / -20°)', yawDeg: -38, pitchDeg: -20, distanceMm: 840 },
  { id: 'front-0', label: 'Statyw na wprost (0°)', yawDeg: 0, pitchDeg: -10, distanceMm: 850 },
] as const;

interface LiveMatchViewProps {
  mode: 'camera' | 'simulator';
  match: MatchState;
  calibration: BoardCalibration | null;
  cameraSession: CameraSession | null;
  cameraError: string | null;
  onRequestCamera: (deviceId?: string) => Promise<CameraSession | null>;
  onMatchChange: React.Dispatch<React.SetStateAction<MatchState>>;
  onRecalibrate: () => void;
  onRematch: () => void;
  onExitToLobby: () => void;
}

const DEFAULT_TELEMETRY: TrackerTelemetry = {
  state: 'NEEDS_REFERENCE',
  motionEnergy: 0,
  dartCountOnBoard: 0,
  lighting: {
    meanLuma: 100,
    noiseSigma: 3.0,
    isLowLight: false,
    sideGradientRatio: 1.05,
    qualityScore: 86,
    statusLabel: 'Dobre',
    recommendedProfile: 'Dobre · stacking 6 kl.',
  },
  lastShadowPixelsRejected: 0,
  lastConfidence: 0,
  acousticArmed: false,
  lastAcousticSpikeMs: -1,
  perspectiveSkew: 0,
};

function drawCanonicalBoardOverlay(
  ctx: CanvasRenderingContext2D,
  ringScale: number,
  detections: DartDetection[]
): void {
  const drawCircle = (r: number, color: string, width: number) => {
    ctx.beginPath();
    ctx.arc(WARP_CENTER, WARP_CENTER, r * ringScale, 0, Math.PI * 2);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  };

  drawCircle(BOARD_MM.DOUBLE_OUTER_R, 'rgba(214, 165, 92, 0.55)', 1.2);
  drawCircle(BOARD_MM.DOUBLE_INNER_R, 'rgba(214, 165, 92, 0.35)', 0.9);
  drawCircle(BOARD_MM.TREBLE_OUTER_R, 'rgba(34, 153, 94, 0.55)', 1.1);
  drawCircle(BOARD_MM.TREBLE_INNER_R, 'rgba(34, 153, 94, 0.4)', 0.9);
  drawCircle(BOARD_MM.OUTER_BULL_R, 'rgba(242, 237, 226, 0.5)', 0.9);
  drawCircle(BOARD_MM.INNER_BULL_R, 'rgba(204, 63, 53, 0.7)', 1.1);

  ctx.strokeStyle = 'rgba(242, 237, 226, 0.2)';
  ctx.lineWidth = 0.8;
  for (let s = 0; s < 20; s++) {
    const rad = ((s * 18 - 9 - 90) * Math.PI) / 180;
    ctx.beginPath();
    ctx.moveTo(
      WARP_CENTER + Math.cos(rad) * BOARD_MM.OUTER_BULL_R * ringScale,
      WARP_CENTER + Math.sin(rad) * BOARD_MM.OUTER_BULL_R * ringScale
    );
    ctx.lineTo(
      WARP_CENTER + Math.cos(rad) * BOARD_MM.DOUBLE_OUTER_R * ringScale,
      WARP_CENTER + Math.sin(rad) * BOARD_MM.DOUBLE_OUTER_R * ringScale
    );
    ctx.stroke();
  }

  detections.forEach((det, idx) => {
    ctx.beginPath();
    ctx.moveTo(det.flight.x, det.flight.y);
    ctx.lineTo(det.tip.x, det.tip.y);
    ctx.strokeStyle = 'rgba(214, 165, 92, 0.92)';
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.beginPath();
    ctx.arc(det.tip.x, det.tip.y, 8, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(204, 63, 53, 0.28)';
    ctx.fill();
    ctx.strokeStyle = '#ff6b61';
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(det.tip.x, det.tip.y, 2.5, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();

    const text = `${idx + 1}. ${det.score.label}`;
    ctx.font = '700 12px "JetBrains Mono", monospace';
    const tw = ctx.measureText(text).width + 12;
    const bx = Math.min(WARP_SIZE - tw - 4, Math.max(4, det.tip.x + 10));
    const by = Math.max(4, det.tip.y - 22);
    ctx.fillStyle = 'rgba(13, 16, 15, 0.9)';
    ctx.beginPath();
    ctx.roundRect(bx, by, tw, 20, 5);
    ctx.fill();
    ctx.strokeStyle = '#d6a55c';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = '#f2ede2';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, bx + 6, by + 10.5);
  });
}

function rgbFloatToImageData(rgb: Float32Array, out: ImageData): void {
  const data = out.data;
  const n = WARP_SIZE * WARP_SIZE;
  for (let p = 0; p < n; p++) {
    const s = p * 3;
    const d = p * 4;
    data[d] = rgb[s];
    data[d + 1] = rgb[s + 1];
    data[d + 2] = rgb[s + 2];
    data[d + 3] = 255;
  }
}

export const LiveMatchView: React.FC<LiveMatchViewProps> = ({
  mode,
  match,
  calibration,
  cameraSession,
  cameraError,
  onRequestCamera,
  onMatchChange,
  onRecalibrate,
  onRematch,
  onExitToLobby,
}) => {
  const [activeTab, setActiveTab] = useState<VisionTab>('live');
  const [editingSlot, setEditingSlot] = useState<number | null>(null);
  const [pickTipSlot, setPickTipSlot] = useState<number | null>(null);
  const [showCvDrawer, setShowCvDrawer] = useState(false);
  const [showStatsModal, setShowStatsModal] = useState(false);
  const [voiceMode, setVoiceMode] = useState<VoiceMode>(
    match.settings.voiceCaller ? 'full' : 'off'
  );
  const [torchOn, setTorchOn] = useState(false);
  const [acousticOn, setAcousticOn] = useState(false);
  const hasTorch = Boolean(cameraSession?.capabilities.hasTorch);

  const [cvConfig, setCvConfig] = useState<DetectionConfig>({ ...DEFAULT_DETECTION_CONFIG });
  const [telemetry, setTelemetry] = useState<TrackerTelemetry>(DEFAULT_TELEMETRY);
  const [turnDetections, setTurnDetections] = useState<DartDetection[]>([]);
  const [correctedSlots, setCorrectedSlots] = useState<Record<number, boolean>>({});
  const [cameraLockStatus, setCameraLockStatus] = useState<CameraLockStatus | null>(null);
  const [actualCamRes, setActualCamRes] = useState<string>('');
  const [backendPref, setBackendPref] = useState<BackendPreference>('auto');
  const [backendStatus, setBackendStatus] = useState<BackendStatus>({
    preference: 'auto',
    activeBackend: 'heuristic',
    onnxReady: false,
    provider: null,
    modelName: null,
    statusText: 'ONNX: brak pliku modelu — aktywna Heurystyka High-Res',
  });
  const [customModelSaved, setCustomModelSaved] = useState(false);
  const onnxInputRef = useRef<HTMLInputElement | null>(null);
  const [videoTestUrl, setVideoTestUrl] = useState<string | null>(null);
  const [videoTestName, setVideoTestName] = useState<string>('');
  const [videoPaused, setVideoPaused] = useState(true);
  const [videoTime, setVideoTime] = useState(0);
  const [videoDuration, setVideoDuration] = useState(0);
  const [videoCalibration, setVideoCalibration] = useState<BoardCalibration | null>(null);
  const [collectSamples, setCollectSamples] = useState<boolean>(() => {
    try {
      return localStorage.getItem('dartvision_collect_samples') === '1';
    } catch {
      return false;
    }
  });
  const [sampleCount, setSampleCount] = useState(0);
  const testVideoRef = useRef<HTMLVideoElement | null>(null);
  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const videoWorkerRef = useRef<VisionWorkerClient | null>(null);
  const turnSnapshotsRef = useRef<Record<number, BeforeAfterSnapshot>>({});
  const collectSamplesRef = useRef(collectSamples);
  const [lastBanner, setLastBanner] = useState<string | null>(null);

  useEffect(() => {
    collectSamplesRef.current = collectSamples;
    try {
      localStorage.setItem('dartvision_collect_samples', collectSamples ? '1' : '0');
    } catch {
      // ignore storage errors
    }
  }, [collectSamples]);

  useEffect(() => {
    void getTrainingSampleCount().then((c) => setSampleCount(c));
  }, []);

  useEffect(() => {
    return () => {
      if (videoTestUrl) URL.revokeObjectURL(videoTestUrl);
    };
  }, [videoTestUrl]);

  // Simulator state (supports true 3D side-tripod angles & all 7 dart colors/shapes!)
  const [simEnv, setSimEnv] = useState<SimulationEnvironment>({ ...DEFAULT_SIM_ENV });
  const [simTripodId, setSimTripodId] = useState<string>(SIM_TRIPOD_PRESETS[0].id);
  const [simDartStyleId, setSimDartStyleId] = useState<string>(DART_STYLE_PRESETS[0].id);
  const simBaseBoardRef = useRef<Float32Array | null>(null);
  const simCurrentRGBRef = useRef<Float32Array | null>(null);
  const simDartsRef = useRef<SimulatedDartSpec[]>([]);

  const simTripod = useMemo(
    () => SIM_TRIPOD_PRESETS.find((t) => t.id === simTripodId) ?? SIM_TRIPOD_PRESETS[0],
    [simTripodId]
  );
  const simDartStyle = useMemo(
    () => DART_STYLE_PRESETS.find((d) => d.id === simDartStyleId) ?? DART_STYLE_PRESETS[0],
    [simDartStyleId]
  );

  // Camera & canvas refs
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const liveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const diagCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const grabCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const liveImgDataRef = useRef<ImageData | null>(null);
  const diagImgDataRef = useRef<ImageData | null>(null);
  const trackerRef = useRef<DartVisionTracker | null>(null);
  const workerClientRef = useRef<VisionWorkerClient | null>(null);
  const roiCacheRef = useRef<{
    key: string;
    fullBundle: HomographyBundle;
    roi: SourceRoiRect;
    roiCanonicalToSrc: HomographyBundle['canonicalToSrc'];
    lowW: number;
    lowH: number;
    lowBundle: HomographyBundle;
  } | null>(null);
  const acousticRef = useRef<AcousticImpactAssist | null>(null);
  const turnDetectionsRef = useRef<DartDetection[]>([]);
  const matchRef = useRef<MatchState>(match);
  const voiceModeRef = useRef<VoiceMode>(voiceMode);
  const cameraSessionRef = useRef<CameraSession | null>(cameraSession);

  useEffect(() => {
    matchRef.current = match;
  }, [match]);

  useEffect(() => {
    voiceModeRef.current = voiceMode;
  }, [voiceMode]);

  useEffect(() => {
    turnDetectionsRef.current = turnDetections;
  }, [turnDetections]);

  useEffect(() => {
    cameraSessionRef.current = cameraSession;
    if (cameraSession) {
      setActualCamRes(`${cameraSession.width}×${cameraSession.height}`);
    }
  }, [cameraSession]);

  const activePlayer = match.players[match.currentPlayerIndex];
  const currentVisitPts = match.turnBust
    ? 0
    : match.currentTurnDarts.reduce((s, d) => s + d.score.points, 0);
  const dartsLeft = Math.max(0, 3 - match.currentTurnDarts.length);

  const checkoutRoute = useMemo(() => {
    if (match.turnBust || match.legWinnerId || match.matchWinnerId) return null;
    return getCheckoutSuggestion(activePlayer.remaining, dartsLeft, match.settings.outRule);
  }, [
    activePlayer.remaining,
    dartsLeft,
    match.settings.outRule,
    match.turnBust,
    match.legWinnerId,
    match.matchWinnerId,
  ]);

  const getPlayerLastVisit = (playerId: string): string => {
    const found = match.history.find((h) => h.playerId === playerId);
    if (!found) return '—';
    return found.wasBust ? 'FURA' : `${found.visitPoints}`;
  };

  // Apply score through game engine + trigger DartCounter-style Polish Voice Caller
  const handleScoredHit = useCallback(
    (
      score: DartScoreResult,
      source: 'camera' | 'manual' | 'simulator',
      meta?: { confidence?: number; shadowPixelsRejected?: number }
    ) => {
      const res = recordDartThrow(matchRef.current, score, {
        source,
        confidence: meta?.confidence,
        shadowPixelsRejected: meta?.shadowPixelsRejected,
      });

      if (res.event === 'ignored') return;

      matchRef.current = res.nextState;
      onMatchChange(() => res.nextState);

      const nextActive = res.nextState.players[res.nextState.currentPlayerIndex];
      const dartsInTurn = res.nextState.currentTurnDarts.length;
      const visitSum = res.nextState.currentTurnDarts.reduce((s, d) => s + d.score.points, 0);
      const winnerName = res.nextState.legWinnerId
        ? res.nextState.players.find((p) => p.id === res.nextState.legWinnerId)?.name ?? ''
        : '';

      if (res.event === 'match_won') {
        trackerRef.current?.syncWithTurnState(res.nextState.currentTurnDarts.length, true, false);
        workerClientRef.current?.syncTurnState(res.nextState.currentTurnDarts.length, true, false);
        playTone('win');
        speakPolish(`Koniec meczu! Wygrywa ${winnerName}!`, voiceModeRef.current !== 'off');
        setLastBanner(`Mecz wygrany przez ${winnerName}!`);
      } else if (res.event === 'leg_won') {
        trackerRef.current?.syncWithTurnState(res.nextState.currentTurnDarts.length, true, false);
        workerClientRef.current?.syncTurnState(res.nextState.currentTurnDarts.length, true, false);
        playTone('win');
        speakPolish(`Checkout! Leg dla ${winnerName}!`, voiceModeRef.current !== 'off');
        setLastBanner(`Leg wygrany przez ${winnerName}!`);
      } else if (res.event === 'bust') {
        trackerRef.current?.syncWithTurnState(res.nextState.currentTurnDarts.length, true, false);
        workerClientRef.current?.syncTurnState(res.nextState.currentTurnDarts.length, true, false);
        playTone('bust');
        speakPolish(
          `Fura! ${nextActive.name}, nadal zostało ${nextActive.remaining}.`,
          voiceModeRef.current !== 'off'
        );
        setLastBanner(`FURA! Wynik przywrócony do ${nextActive.remaining}.`);
      } else {
        if (source === 'manual') {
          trackerRef.current?.syncWithTurnState(
            res.nextState.currentTurnDarts.length,
            dartsInTurn >= 3,
            false
          );
          workerClientRef.current?.syncTurnState(
            res.nextState.currentTurnDarts.length,
            dartsInTurn >= 3,
            false
          );
        }
        if (score.ring === 'INNER_BULL' || score.ring === 'OUTER_BULL') playTone('bull');
        else if (score.multiplier === 3) playTone('treble');
        else playTone('hit');

        if (dartsInTurn === 3) {
          const nextCheckout = getCheckoutSuggestion(
            nextActive.remaining,
            3,
            res.nextState.settings.outRule
          );
          announceVisitSummary(
            nextActive.name,
            visitSum,
            nextActive.remaining,
            nextCheckout,
            voiceModeRef.current
          );
          setLastBanner(
            visitSum === 180
              ? `180! Maksymalna tura · Zostało ${nextActive.remaining}`
              : `Wykryto ${score.label} · Suma tury: ${visitSum} (zostało ${nextActive.remaining})`
          );
        } else {
          announceSingleDart(score.label, score.points, voiceModeRef.current);
          setLastBanner(`Wykryto ${score.label} (${score.points} pkt)`);
        }
      }
    },
    [onMatchChange]
  );

  const paintCanonicalLive = useCallback(
    (rgb: Float32Array, detections: DartDetection[]) => {
      const canvas = liveCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      if (!liveImgDataRef.current) {
        liveImgDataRef.current = ctx.createImageData(WARP_SIZE, WARP_SIZE);
      }
      rgbFloatToImageData(rgb, liveImgDataRef.current);
      ctx.putImageData(liveImgDataRef.current, 0, 0);
      drawCanonicalBoardOverlay(ctx, calibration?.ringScale ?? 1.0, detections);
    },
    [calibration?.ringScale]
  );

  const paintCanonicalLiveRGBA = useCallback(
    (rgba: Uint8ClampedArray, detections: DartDetection[]) => {
      const canvas = liveCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      if (!liveImgDataRef.current) {
        liveImgDataRef.current = ctx.createImageData(WARP_SIZE, WARP_SIZE);
      }
      liveImgDataRef.current.data.set(rgba);
      ctx.putImageData(liveImgDataRef.current, 0, 0);
      drawCanonicalBoardOverlay(ctx, calibration?.ringScale ?? 1.0, detections);
    },
    [calibration?.ringScale]
  );

  const paintDiagnosticCanvas = useCallback(
    (diagRGBA: Uint8ClampedArray, detections: DartDetection[]) => {
      const canvas = diagCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      if (!diagImgDataRef.current) {
        diagImgDataRef.current = ctx.createImageData(WARP_SIZE, WARP_SIZE);
      }
      diagImgDataRef.current.data.set(diagRGBA);
      ctx.putImageData(diagImgDataRef.current, 0, 0);
      drawCanonicalBoardOverlay(ctx, calibration?.ringScale ?? 1.0, detections);
    },
    [calibration?.ringScale]
  );

  const onMatchChangeRef = useRef(onMatchChange);
  const handleScoredHitRef = useRef(handleScoredHit);
  const paintDiagnosticRef = useRef(paintDiagnosticCanvas);
  const paintCanonicalLiveRGBARef = useRef(paintCanonicalLiveRGBA);

  useEffect(() => {
    onMatchChangeRef.current = onMatchChange;
  }, [onMatchChange]);

  useEffect(() => {
    handleScoredHitRef.current = handleScoredHit;
  }, [handleScoredHit]);

  useEffect(() => {
    paintDiagnosticRef.current = paintDiagnosticCanvas;
  }, [paintDiagnosticCanvas]);

  useEffect(() => {
    paintCanonicalLiveRGBARef.current = paintCanonicalLiveRGBA;
  }, [paintCanonicalLiveRGBA]);

  // Initialize Vision engine strictly once per mode mount (callbacks via refs)
  useEffect(() => {
    const handleDart = (detection: DartDetection, diagRGBA: Uint8ClampedArray) => {
      const slotIdx = turnDetectionsRef.current.length;
      const nextDets = [...turnDetectionsRef.current, detection];
      turnDetectionsRef.current = nextDets;
      setTurnDetections(nextDets);
      paintDiagnosticRef.current(diagRGBA, nextDets);

      // Buffer before/after snapshot for Active Learning sample capture
      if (trackerRef.current) {
        const snap = trackerRef.current.getLastBeforeAfter();
        if (snap) {
          turnSnapshotsRef.current[slotIdx] = {
            beforeRGB: new Float32Array(snap.beforeRGB),
            afterRGB: new Float32Array(snap.afterRGB),
            parallaxDir: snap.parallaxDir,
            perspectiveSkew: snap.perspectiveSkew,
          };
        }
      } else if (workerClientRef.current) {
        void workerClientRef.current.requestBeforeAfter().then((snap) => {
          if (snap) turnSnapshotsRef.current[slotIdx] = snap;
        });
      }

      handleScoredHitRef.current(detection.score, mode === 'camera' ? 'camera' : 'simulator', {
        confidence: detection.confidence,
        shadowPixelsRejected: detection.shadowPixelsRejected,
      });
    };

    const handlePullout = () => {
      playTone('pullout');
      turnDetectionsRef.current = [];
      turnSnapshotsRef.current = {};
      setTurnDetections([]);
      setCorrectedSlots({});
      setPickTipSlot(null);
      if (matchRef.current.settings.autoNextOnPullout && !matchRef.current.matchWinnerId) {
        const prev = matchRef.current;
        if (prev.currentTurnDarts.length > 0 || prev.turnBust || prev.legWinnerId) {
          const next = prev.legWinnerId ? startNextLeg(prev) : advanceToNextPlayer(prev);
          matchRef.current = next;
          onMatchChangeRef.current(() => next);
          const nextP = next.players[next.currentPlayerIndex];
          if (nextP) {
            announceNextPlayerTurn(nextP.name, nextP.remaining, voiceModeRef.current);
            setLastBanner(`Wyjęto lotki — teraz rzuca ${nextP.name} (${nextP.remaining})`);
          } else {
            setLastBanner('Wyjęto lotki — zmiana gracza!');
          }
        } else {
          setLastBanner('Tarcza czysta — gotowy na rzut.');
        }
      } else {
        setLastBanner('Wykryto wyjęcie lotek — tarcza czysta.');
      }
    };

    const handleRefCaptured = (metrics: TrackerTelemetry['lighting'], tunedConfig: DetectionConfig) => {
      setCvConfig(tunedConfig);
      playTone('calibrate');
      setLastBanner(`Skalibrowano warunki: ${metrics.recommendedProfile} (σ=${metrics.noiseSigma.toFixed(1)})`);
      if (mode === 'camera' && cameraSessionRef.current?.track) {
        void lockCameraSettings(cameraSessionRef.current.track).then((status) => {
          setCameraLockStatus(status);
        });
      }
    };

    if (mode === 'camera') {
      const client = new VisionWorkerClient({
        onDartDetected: handleDart,
        onPulloutDetected: handlePullout,
        onReferenceCaptured: handleRefCaptured,
        onTelemetry: (tel) => setTelemetry(tel),
        onPreviewFrame: (previewRGBA) => {
          paintCanonicalLiveRGBARef.current(previewRGBA, turnDetectionsRef.current);
        },
        onDiagnosticRGBA: (diagRGBA) => {
          paintDiagnosticRef.current(diagRGBA, turnDetectionsRef.current);
        },
        onBackendStatus: (st) => {
          setBackendStatus(st);
        },
      });
      client.configure({ autoPullout: matchRef.current.settings.autoNextOnPullout });
      workerClientRef.current = client;

      // Auto-load user-uploaded ONNX model from IndexedDB, or optional bundled ./models/deepdarts.onnx
      void (async () => {
        const stored = await loadUserOnnxModel();
        if (stored && workerClientRef.current === client) {
          setCustomModelSaved(true);
          client.loadOnnxModel(stored.name, stored.buffer);
          return;
        }
        const bundled = await fetchBundledOnnxModel('./models/deepdarts.onnx');
        if (bundled && workerClientRef.current === client) {
          client.loadOnnxModel(bundled.name, bundled.buffer);
        }
      })();

      return () => {
        client.dispose();
        workerClientRef.current = null;
      };
    }

    const tracker = new DartVisionTracker({
      onDartDetected: handleDart,
      onPulloutDetected: handlePullout,
      onReferenceCaptured: handleRefCaptured,
      onTelemetry: (tel) => setTelemetry(tel),
    });

    tracker.setAutoPullout(matchRef.current.settings.autoNextOnPullout);
    trackerRef.current = tracker;
    return () => {
      trackerRef.current = null;
    };
  }, [mode]);

  useEffect(() => {
    trackerRef.current?.updateConfig(cvConfig);
    workerClientRef.current?.configure({ config: cvConfig });
    videoWorkerRef.current?.configure({ config: cvConfig });
  }, [cvConfig]);

  useEffect(() => {
    if (activeTab === 'diagnostic') {
      if (videoWorkerRef.current) {
        videoWorkerRef.current.requestDiagnostic();
      } else if (trackerRef.current) {
        paintDiagnosticCanvas(trackerRef.current.getLastDiagnosticRGBA(), turnDetections);
      } else {
        workerClientRef.current?.requestDiagnostic();
      }
    } else if (activeTab === 'live' && mode === 'simulator' && simCurrentRGBRef.current) {
      paintCanonicalLive(simCurrentRGBRef.current, turnDetections);
    }
  }, [activeTab, mode, paintCanonicalLive, paintDiagnosticCanvas, turnDetections]);

  // MODE A: Dual-Resolution 1080p ROI Camera Loop -> Web Worker (drop-oldest) + Wake Lock
  useEffect(() => {
    if (mode !== 'camera' || !cameraSession || videoTestUrl) return;
    const wakeLock = createWakeLockController();
    wakeLock.acquire();

    let cancelled = false;
    let loopTimer: number | null = null;
    let frameCounter = 0;

    const getRoiCache = (srcW: number, srcH: number, cal: BoardCalibration) => {
      const key = `${srcW}x${srcH}:${cal.timestamp}:${cal.ringScale}:${cal.pointsNorm.map((p) => `${p.x.toFixed(4)},${p.y.toFixed(4)}`).join('|')}`;
      if (roiCacheRef.current && roiCacheRef.current.key === key) {
        return roiCacheRef.current;
      }
      const fullBundle = buildHomographyBundle(cal.pointsNorm, srcW, srcH);
      if (!fullBundle) return null;
      const roi = computeBoardSourceRoi(fullBundle.canonicalToSrc, srcW, srcH, 16);
      const roiCanonicalToSrc = offsetHomographyForRoi(fullBundle.canonicalToSrc, roi.x, roi.y);
      const lowW = 384;
      const lowH = Math.max(180, Math.round((srcH / Math.max(1, srcW)) * lowW));
      const lowBundle = buildHomographyBundle(cal.pointsNorm, lowW, lowH);
      if (!lowBundle) return null;
      const entry = { key, fullBundle, roi, roiCanonicalToSrc, lowW, lowH, lowBundle };
      roiCacheRef.current = entry;
      workerClientRef.current?.configure({
        ringScale: cal.ringScale,
        parallaxDir: fullBundle.parallaxDir,
        perspectiveSkew: fullBundle.perspectiveSkew,
      });
      return entry;
    };

    const start = async () => {
      if (videoRef.current) {
        await attachStreamToVideo(videoRef.current, cameraSession.stream);
      }
      if (cancelled) return;
      workerClientRef.current?.startReferenceCapture(10);

      const processFrame = () => {
        if (cancelled) return;
        const t0 = performance.now();
        const video = videoRef.current;
        const client = workerClientRef.current;
        if (video && video.readyState >= 2 && video.videoWidth > 0 && client && calibration) {
          const vW = video.videoWidth;
          const vH = video.videoHeight;
          const cache = getRoiCache(vW, vH, calibration);
          if (cache) {
            setActualCamRes((prev) => (prev === `${vW}×${vH}` ? prev : `${vW}×${vH}`));
            const useHighRes = client.wantsHighRes();
            if (!grabCanvasRef.current) grabCanvasRef.current = document.createElement('canvas');
            const gCanvas = grabCanvasRef.current;
            const targetW = useHighRes ? cache.roi.width : cache.lowW;
            const targetH = useHighRes ? cache.roi.height : cache.lowH;
            if (gCanvas.width !== targetW || gCanvas.height !== targetH) {
              gCanvas.width = targetW;
              gCanvas.height = targetH;
            }
            const gCtx = gCanvas.getContext('2d', { willReadFrequently: true });
            if (gCtx) {
              if (useHighRes) {
                gCtx.drawImage(
                  video,
                  cache.roi.x,
                  cache.roi.y,
                  cache.roi.width,
                  cache.roi.height,
                  0,
                  0,
                  cache.roi.width,
                  cache.roi.height
                );
              } else {
                gCtx.drawImage(video, 0, 0, cache.lowW, cache.lowH);
              }
              const imgData = gCtx.getImageData(0, 0, targetW, targetH);
              const wantPreview = frameCounter % 2 === 0 || useHighRes;
              frameCounter++;
              client.submitFrame({
                rgbaBuffer: imgData.data.buffer,
                srcW: targetW,
                srcH: targetH,
                roiCanonicalToSrc: useHighRes
                  ? cache.roiCanonicalToSrc
                  : cache.lowBundle.canonicalToSrc,
                nowMs: t0,
                isHighRes: useHighRes,
                wantPreview,
              });
            }
          }
        }
        // Adaptive ~30fps capture pacing (worker uses drop-oldest policy)
        const elapsed = performance.now() - t0;
        loopTimer = window.setTimeout(processFrame, Math.max(16, 33 - elapsed));
      };

      loopTimer = window.setTimeout(processFrame, 80);
    };

    void start();

    return () => {
      cancelled = true;
      if (loopTimer !== null) clearTimeout(loopTimer);
      wakeLock.release();
    };
  }, [mode, cameraSession, calibration, videoTestUrl]);

  // MODE B: Physically Realistic 3D Side-Tripod CV Simulator Initialization
  const rebuildSimulatorBoard = useCallback(
    (env: SimulationEnvironment, tripod: TripodAnglePreset) => {
      const clean = generateSyntheticCanonicalBoard({ lightLevel: env.lightLevel }, 2026);
      simBaseBoardRef.current = clean;
      simDartsRef.current = [];
      turnDetectionsRef.current = [];
      setTurnDetections([]);

      // Build real 3D side-tripod camera & compute its exact projective homography parallax!
      const cam3D = build3DSideTripodCamera({
        yawDeg: tripod.yawDeg,
        pitchDeg: tripod.pitchDeg,
        distanceMm: tripod.distanceMm,
      });
      const bundle = buildHomographyBundle(cam3D.pointsNorm, cam3D.frameW, cam3D.frameH);
      if (bundle) {
        trackerRef.current?.setGeometryContext(1.0, bundle.parallaxDir, bundle.perspectiveSkew);
      }

      const stack = new FrameStacker();
      for (let f = 0; f < 10; f++) {
        stack.addFrame(renderSimulatedDartsOnBoard(clean, [], { ...env, exposureShift: 1.0 }, 10 + f));
      }
      const { rgb: refRGB, metrics } = stack.finalize();
      simCurrentRGBRef.current = refRGB;
      trackerRef.current?.setReferenceDirectly(refRGB, metrics);
      paintCanonicalLive(refRGB, []);
    },
    [paintCanonicalLive]
  );

  useEffect(() => {
    if (mode !== 'simulator') return;
    rebuildSimulatorBoard(simEnv, simTripod);
  }, [mode, simEnv.lightLevel, simEnv.isoNoise, simTripod, rebuildSimulatorBoard]);

  // Throw a physically projected 3D dart (from selected side-tripod angle & dart style) into live CV!
  const handleSimulatorThrowAt = (boardX: number, boardY: number) => {
    if (mode !== 'simulator' || !simBaseBoardRef.current || !trackerRef.current) return;
    if (match.currentTurnDarts.length >= 3 || match.turnBust || match.legWinnerId) return;
    unlockAudioOnGesture();

    const cam3D = build3DSideTripodCamera({
      yawDeg: simTripod.yawDeg,
      pitchDeg: simTripod.pitchDeg,
      distanceMm: simTripod.distanceMm,
    });
    const proj = cam3D.projectDartToCanonical({ x: boardX, y: boardY }, 142);

    const newDart = makeSimulatedDart(
      { x: boardX, y: boardY },
      proj.leanAngleDeg,
      proj.lengthMm,
      simDartStyle.flightColor,
      simDartStyle
    );

    const allDarts = [...simDartsRef.current, newDart];
    simDartsRef.current = allDarts;

    const stackCount = cvConfig.stackedFrames ?? 8;
    const stack = new FrameStacker();
    const expShift = 0.94 + Math.random() * 0.14;
    for (let f = 0; f < stackCount; f++) {
      stack.addFrame(
        renderSimulatedDartsOnBoard(
          simBaseBoardRef.current,
          allDarts,
          { ...simEnv, exposureShift: expShift },
          Math.floor(Math.random() * 10000) + f
        )
      );
    }
    const { rgb: settledRGB } = stack.finalize();
    simCurrentRGBRef.current = settledRGB;

    trackerRef.current.updateConfig({ ...cvConfig, stackedFrames: stackCount });
    const det = trackerRef.current.evaluateSettledFrame(settledRGB, performance.now());

    paintCanonicalLive(settledRGB, turnDetectionsRef.current);
    paintDiagnosticCanvas(trackerRef.current.getLastDiagnosticRGBA(), turnDetectionsRef.current);

    if (!det) {
      setLastBanner('Silnik CV nie wykrył lotki — kliknij „Kalibruj warunki” lub zwiększ czułość.');
    }
  };

  const handleSimulatorPullout = () => {
    if (mode !== 'simulator' || !simBaseBoardRef.current || !trackerRef.current) return;
    simDartsRef.current = [];
    const stackCount = cvConfig.stackedFrames ?? 8;
    const stack = new FrameStacker();
    for (let f = 0; f < stackCount; f++) {
      stack.addFrame(
        renderSimulatedDartsOnBoard(simBaseBoardRef.current, [], { ...simEnv, exposureShift: 1.0 }, 900 + f)
      );
    }
    const { rgb } = stack.finalize();
    simCurrentRGBRef.current = rgb;
    trackerRef.current.updateConfig({ ...cvConfig, stackedFrames: stackCount });
    trackerRef.current.evaluateSettledFrame(rgb, performance.now());
    paintCanonicalLive(rgb, []);
    paintDiagnosticCanvas(trackerRef.current.getLastDiagnosticRGBA(), []);
  };

  const handleExactTipCanvasPick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (pickTipSlot === null) return false;
    const canvas = e.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(WARP_SIZE - 1, ((e.clientX - rect.left) / rect.width) * WARP_SIZE));
    const y = Math.max(0, Math.min(WARP_SIZE - 1, ((e.clientY - rect.top) / rect.height) * WARP_SIZE));
    const slotIdx = pickTipSlot;
    const exactScore = scoreFromCanonicalPoint(x, y, calibration?.ringScale ?? 1.0);
    setPickTipSlot(null);
    setEditingSlot(null);
    applyCorrectionToSlot(slotIdx, exactScore, 'exact_verified', true);
    return true;
  };

  const handleLiveCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (handleExactTipCanvasPick(e)) return;
    if (mode !== 'simulator') return;
    const canvas = e.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * WARP_SIZE;
    const y = ((e.clientY - rect.top) / rect.height) * WARP_SIZE;
    handleSimulatorThrowAt(x, y);
  };

  const handleDiagCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    handleExactTipCanvasPick(e);
  };

  // One-Tap "Kalibruj warunki (Światło / Cień)" button
  const handleCalibrateConditions = () => {
    unlockAudioOnGesture();
    turnDetectionsRef.current = [];
    setTurnDetections([]);
    setCorrectedSlots({});
    setPickTipSlot(null);
    if (mode === 'simulator') {
      rebuildSimulatorBoard(simEnv, simTripod);
    } else {
      if (cameraSessionRef.current?.track) {
        void unlockCameraSettings(cameraSessionRef.current.track).then(() => {
          setCameraLockStatus(null);
        });
      }
      workerClientRef.current?.startReferenceCapture(12);
      setLastBanner('Kalibrowanie pod bieżące światło i cienie (nie rzucaj przez 1 s)...');
    }
  };

  const handleToggleAcoustic = async () => {
    if (acousticOn) {
      acousticRef.current?.stop();
      acousticRef.current = null;
      setAcousticOn(false);
      trackerRef.current?.setAcousticArmed(false);
      workerClientRef.current?.configure({ acousticArmed: false });
      return;
    }
    const assist = new AcousticImpactAssist(() => {
      trackerRef.current?.notifyAcousticImpact();
      workerClientRef.current?.notifyAcousticImpact();
    });
    const ok = await assist.start();
    if (ok) {
      acousticRef.current = assist;
      setAcousticOn(true);
      trackerRef.current?.setAcousticArmed(true);
      workerClientRef.current?.configure({ acousticArmed: true });
      setLastBanner('Asysta mikrofonu aktywna — nasłuch uderzenia lotki w sizal.');
    } else {
      setLastBanner('Brak dostępu do mikrofonu — detekcja wizyjna działa niezależnie.');
    }
  };

  useEffect(() => {
    return () => {
      acousticRef.current?.stop();
    };
  }, []);

  const handleToggleTorch = async () => {
    const track = cameraSession?.track;
    if (!track) return;
    const next = !torchOn;
    const ok = await applyCameraTrackConstraint(track, { torch: next });
    if (ok) setTorchOn(next);
  };

  const handleCycleVoiceMode = () => {
    unlockAudioOnGesture();
    const order: VoiceMode[] = ['full', 'visit_only', 'off'];
    const next = order[(order.indexOf(voiceMode) + 1) % order.length];
    setVoiceMode(next);
    if (next === 'full') {
      setLastBanner('Lektor: pełny (czyta każdą lotkę + sumę 3 lotek i ile zostało).');
      speakPolish('Lektor pełny włączony.', true);
    } else if (next === 'visit_only') {
      setLastBanner('Lektor: tryb DartCounter (czyta sumę 3 lotek i ile zostało).');
      speakPolish('Lektor: tylko suma tury.', true);
    } else {
      setLastBanner('Lektor wyciszony.');
    }
  };

  const handleNextPlayer = () => {
    unlockAudioOnGesture();
    setEditingSlot(null);
    setPickTipSlot(null);
    turnDetectionsRef.current = [];
    setTurnDetections([]);
    setCorrectedSlots({});
    if (mode === 'simulator' && simBaseBoardRef.current) {
      simDartsRef.current = [];
      simCurrentRGBRef.current = new Float32Array(simBaseBoardRef.current);
      trackerRef.current?.resetForNextTurn(false);
      paintCanonicalLive(simCurrentRGBRef.current, []);
    } else {
      trackerRef.current?.resetForNextTurn(false);
      workerClientRef.current?.resetTurn(false);
    }
    const prev = matchRef.current;
    const next = prev.legWinnerId ? startNextLeg(prev) : advanceToNextPlayer(prev);
    matchRef.current = next;
    onMatchChange(() => next);
    const nextPlayer = next.players[next.currentPlayerIndex];
    if (nextPlayer && !next.matchWinnerId) {
      announceNextPlayerTurn(nextPlayer.name, nextPlayer.remaining, voiceModeRef.current);
    }
    setLastBanner(null);
  };

  const handleUndo = () => {
    setEditingSlot(null);
    setPickTipSlot(null);
    const next = undoLastAction(matchRef.current);
    matchRef.current = next;
    onMatchChange(() => next);
    if (turnDetectionsRef.current.length > next.currentTurnDarts.length) {
      const trimmed = turnDetectionsRef.current.slice(0, next.currentTurnDarts.length);
      turnDetectionsRef.current = trimmed;
      setTurnDetections(trimmed);
    }
    setCorrectedSlots((prev) => {
      const cleaned: Record<number, boolean> = {};
      for (const k of Object.keys(prev)) {
        const idx = Number(k);
        if (idx < next.currentTurnDarts.length) cleaned[idx] = prev[idx];
      }
      return cleaned;
    });
    trackerRef.current?.syncWithTurnState(
      next.currentTurnDarts.length,
      next.turnBust || Boolean(next.legWinnerId),
      mode === 'camera'
    );
    workerClientRef.current?.syncTurnState(
      next.currentTurnDarts.length,
      next.turnBust || Boolean(next.legWinnerId),
      mode === 'camera'
    );
    setLastBanner('Cofnięto ostatni rzut — gotowy do dalszej gry.');
  };

  const formatVideoTime = (sec: number): string => {
    const safe = Math.max(0, Number.isFinite(sec) ? sec : 0);
    const mins = Math.floor(safe / 60);
    const rem = safe - mins * 60;
    return `${String(mins).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`;
  };

  const pushSingleVideoFrame = useCallback(
    (
      video: HTMLVideoElement,
      cal: BoardCalibration,
      client: VisionWorkerClient,
      forceHighRes = false
    ) => {
      if (video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) return;
      const vW = video.videoWidth;
      const vH = video.videoHeight;
      const fullBundle = buildHomographyBundle(cal.pointsNorm, vW, vH);
      if (!fullBundle) return;
      const roi = computeBoardSourceRoi(fullBundle.canonicalToSrc, vW, vH, 16);
      const roiCanonicalToSrc = offsetHomographyForRoi(fullBundle.canonicalToSrc, roi.x, roi.y);
      const lowW = 384;
      const lowH = Math.max(180, Math.round((vH / Math.max(1, vW)) * lowW));
      const lowBundle = buildHomographyBundle(cal.pointsNorm, lowW, lowH);
      if (!lowBundle) return;

      client.configure({
        ringScale: cal.ringScale,
        parallaxDir: fullBundle.parallaxDir,
        perspectiveSkew: fullBundle.perspectiveSkew,
      });

      const useHighRes = forceHighRes || client.wantsHighRes();
      if (!grabCanvasRef.current) grabCanvasRef.current = document.createElement('canvas');
      const gCanvas = grabCanvasRef.current;
      const targetW = useHighRes ? roi.width : lowW;
      const targetH = useHighRes ? roi.height : lowH;
      if (gCanvas.width !== targetW || gCanvas.height !== targetH) {
        gCanvas.width = targetW;
        gCanvas.height = targetH;
      }
      const gCtx = gCanvas.getContext('2d', { willReadFrequently: true });
      if (!gCtx) return;

      if (useHighRes) {
        gCtx.drawImage(video, roi.x, roi.y, roi.width, roi.height, 0, 0, roi.width, roi.height);
      } else {
        gCtx.drawImage(video, 0, 0, lowW, lowH);
      }
      const imgData = gCtx.getImageData(0, 0, targetW, targetH);
      client.submitFrame({
        rgbaBuffer: imgData.data.buffer,
        srcW: targetW,
        srcH: targetH,
        roiCanonicalToSrc: useHighRes ? roiCanonicalToSrc : lowBundle.canonicalToSrc,
        nowMs: performance.now(),
        isHighRes: useHighRes,
        wantPreview: true,
      });
    },
    []
  );

  const runVideoAutoDetect = useCallback((video: HTMLVideoElement): BoardCalibration | null => {
    if (video.readyState < 2 || video.videoWidth <= 0) return null;
    const w = 640;
    const h = Math.max(240, Math.round((video.videoHeight / Math.max(1, video.videoWidth)) * w));
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, w, h);
    const img = ctx.getImageData(0, 0, w, h);
    const res = autoDetectDartboard(img.data, w, h);
    return {
      pointsNorm: res.pointsNorm,
      ringScale: 1.0,
      timestamp: Date.now(),
    };
  }, []);

  // Dedicated VisionWorkerClient for local video test mode (reuses exact same Dual-Res pipeline)
  useEffect(() => {
    if (!videoTestUrl) {
      if (videoWorkerRef.current) {
        videoWorkerRef.current.dispose();
        videoWorkerRef.current = null;
      }
      return;
    }

    const client = new VisionWorkerClient({
      onDartDetected: (detection, diagRGBA) => {
        const slotIdx = turnDetectionsRef.current.length;
        const nextDets = [...turnDetectionsRef.current, detection];
        turnDetectionsRef.current = nextDets;
        setTurnDetections(nextDets);
        paintDiagnosticRef.current(diagRGBA, nextDets);
        void client.requestBeforeAfter().then((snap) => {
          if (snap) turnSnapshotsRef.current[slotIdx] = snap;
        });
        setLastBanner(
          `[Wideo] Wykryto ${detection.score.label} (${Math.round(detection.confidence * 100)}% · drut ${detection.wireDistanceMm.toFixed(1)} mm)`
        );
      },
      onPulloutDetected: () => {
        turnDetectionsRef.current = [];
        turnSnapshotsRef.current = {};
        setTurnDetections([]);
        setCorrectedSlots({});
        setLastBanner('[Wideo] Wykryto wyjęcie lotek — tarcza czysta.');
      },
      onReferenceCaptured: (metrics, tunedConfig) => {
        setCvConfig(tunedConfig);
        setLastBanner(`[Wideo] Referencja ustawiona: ${metrics.recommendedProfile}`);
      },
      onTelemetry: (tel) => setTelemetry(tel),
      onPreviewFrame: (previewRGBA) => {
        paintCanonicalLiveRGBARef.current(previewRGBA, turnDetectionsRef.current);
      },
      onDiagnosticRGBA: (diagRGBA) => {
        paintDiagnosticRef.current(diagRGBA, turnDetectionsRef.current);
      },
      onBackendStatus: (st) => setBackendStatus(st),
    });
    client.configure({ autoPullout: true, config: cvConfig });
    client.setBackendPreference(backendPref);
    videoWorkerRef.current = client;

    void (async () => {
      const stored = await loadUserOnnxModel();
      if (stored && videoWorkerRef.current === client) {
        client.loadOnnxModel(stored.name, stored.buffer);
        return;
      }
      const bundled = await fetchBundledOnnxModel('./models/deepdarts.onnx');
      if (bundled && videoWorkerRef.current === client) {
        client.loadOnnxModel(bundled.name, bundled.buffer);
      }
    })();

    return () => {
      client.dispose();
      videoWorkerRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [videoTestUrl]);

  // Playback frame feeder for local video test mode
  useEffect(() => {
    if (!videoTestUrl || videoPaused) return;
    let cancelled = false;
    let timer: number | null = null;

    const tick = () => {
      if (cancelled) return;
      const video = testVideoRef.current;
      const client = videoWorkerRef.current;
      const cal = videoCalibration ?? calibration;
      if (video && client && cal && !video.paused && !video.ended) {
        setVideoTime(video.currentTime);
        pushSingleVideoFrame(video, cal, client, false);
      }
      if (video?.ended) {
        setVideoPaused(true);
        return;
      }
      timer = window.setTimeout(tick, 33);
    };

    timer = window.setTimeout(tick, 33);
    return () => {
      cancelled = true;
      if (timer !== null) clearTimeout(timer);
    };
  }, [videoTestUrl, videoPaused, videoCalibration, calibration, pushSingleVideoFrame]);

  const handleLoadVideoFile = (file: File) => {
    if (videoTestUrl) URL.revokeObjectURL(videoTestUrl);
    const url = URL.createObjectURL(file);
    turnDetectionsRef.current = [];
    turnSnapshotsRef.current = {};
    setTurnDetections([]);
    setCorrectedSlots({});
    setVideoTestName(file.name);
    setVideoTestUrl(url);
    setVideoPaused(true);
    setVideoTime(0);
    setVideoDuration(0);
    setVideoCalibration(calibration);
    setActiveTab('diagnostic');
    setLastBanner(`Załadowano nagranie testowe: ${file.name}`);
  };

  const handleVideoLoadedData = () => {
    const video = testVideoRef.current;
    const client = videoWorkerRef.current;
    if (!video || !client) return;
    setVideoDuration(Number.isFinite(video.duration) ? video.duration : 0);
    let activeCal = videoCalibration ?? calibration;
    if (!activeCal) {
      activeCal = runVideoAutoDetect(video);
      if (activeCal) setVideoCalibration(activeCal);
    }
    if (activeCal) {
      client.startReferenceCapture(5);
      for (let i = 0; i < 5; i++) {
        pushSingleVideoFrame(video, activeCal, client, true);
      }
    }
  };

  const waitForVideoSeek = (video: HTMLVideoElement): Promise<void> =>
    new Promise((resolve) => {
      const done = () => {
        video.removeEventListener('seeked', done);
        window.clearTimeout(timer);
        resolve();
      };
      const timer = window.setTimeout(done, 250);
      video.addEventListener('seeked', done, { once: true });
    });

  const handleVideoTogglePlay = async () => {
    const video = testVideoRef.current;
    if (!video) return;
    if (video.paused || video.ended) {
      if (video.ended) video.currentTime = 0;
      await video.play().catch(() => undefined);
      setVideoPaused(false);
    } else {
      video.pause();
      setVideoPaused(true);
    }
  };

  const handleVideoStepFrame = async () => {
    const video = testVideoRef.current;
    const client = videoWorkerRef.current;
    const cal = videoCalibration ?? calibration;
    if (!video || !client || !cal) return;
    video.pause();
    setVideoPaused(true);
    const nextT = Math.min(video.duration || Infinity, video.currentTime + 1 / 30);
    video.currentTime = nextT;
    await waitForVideoSeek(video);
    setVideoTime(video.currentTime);
    pushSingleVideoFrame(video, cal, client, true);
  };

  const handleVideoSeek = async (t: number) => {
    const video = testVideoRef.current;
    const client = videoWorkerRef.current;
    const cal = videoCalibration ?? calibration;
    if (!video) return;
    video.currentTime = t;
    setVideoTime(t);
    await waitForVideoSeek(video);
    if (client && cal) {
      pushSingleVideoFrame(video, cal, client, true);
    }
  };

  const handleVideoAutoCalibrate = () => {
    const video = testVideoRef.current;
    const client = videoWorkerRef.current;
    if (!video) return;
    const nextCal = runVideoAutoDetect(video);
    if (!nextCal) {
      setLastBanner('[Wideo] Nie udało się odczytać klatki do auto-kalibracji.');
      return;
    }
    setVideoCalibration(nextCal);
    if (client) {
      pushSingleVideoFrame(video, nextCal, client, true);
    }
    setLastBanner('[Wideo] Przeliczono auto-kalibrację tarczy z bieżącej klatki.');
  };

  const handleVideoSetEmptyRef = () => {
    const video = testVideoRef.current;
    const client = videoWorkerRef.current;
    const cal = videoCalibration ?? calibration;
    if (!video || !client || !cal) return;
    turnDetectionsRef.current = [];
    turnSnapshotsRef.current = {};
    setTurnDetections([]);
    setCorrectedSlots({});
    client.startReferenceCapture(5);
    for (let i = 0; i < 5; i++) {
      pushSingleVideoFrame(video, cal, client, true);
    }
  };

  const handleExitVideoTest = () => {
    if (testVideoRef.current) testVideoRef.current.pause();
    if (videoTestUrl) URL.revokeObjectURL(videoTestUrl);
    setVideoTestUrl(null);
    setVideoTestName('');
    setVideoPaused(true);
    setVideoTime(0);
    setVideoDuration(0);
    setVideoCalibration(null);
    turnDetectionsRef.current = [];
    turnSnapshotsRef.current = {};
    setTurnDetections([]);
    setCorrectedSlots({});
    setPickTipSlot(null);
    setLastBanner('Zakończono test na nagraniu wideo.');
  };

  const saveSampleFromSlot = async (
    slotIdx: number,
    correctedScore: DartScoreResult,
    tipAccuracy: TipAccuracy = 'predicted_accepted',
    silent = false
  ): Promise<boolean> => {
    let snap: BeforeAfterSnapshot | null = turnSnapshotsRef.current[slotIdx] ?? null;
    if (!snap) {
      if (videoWorkerRef.current) {
        snap = await videoWorkerRef.current.requestBeforeAfter();
      } else if (workerClientRef.current) {
        snap = await workerClientRef.current.requestBeforeAfter();
      } else if (trackerRef.current) {
        snap = trackerRef.current.getLastBeforeAfter();
      }
    }
    if (!snap) {
      if (!silent) {
        setLastBanner('Brak pary klatek before/after do zapisu — wykryj najpierw rzut.');
      }
      return false;
    }

    const det = turnDetectionsRef.current[slotIdx];
    const currentTip = { x: correctedScore.boardX, y: correctedScore.boardY };

    // Collect EVERY dart physically visible on after.jpg (previous darts in this turn + current dart)
    const allTipsOnBoard: { x: number; y: number }[] = [];
    for (let i = 0; i <= slotIdx; i++) {
      if (i === slotIdx) {
        allTipsOnBoard.push(currentTip);
        continue;
      }
      const prevDet = turnDetectionsRef.current[i];
      const prevDart = matchRef.current.currentTurnDarts[i];
      if (prevDart) {
        allTipsOnBoard.push({ x: prevDart.score.boardX, y: prevDart.score.boardY });
      } else if (prevDet) {
        allTipsOnBoard.push({ x: prevDet.tip.x, y: prevDet.tip.y });
      }
    }

    const [beforeJpeg, afterJpeg] = await Promise.all([
      rgbFloatToJpegBlob(snap.beforeRGB, WARP_SIZE, 0.92),
      rgbFloatToJpegBlob(snap.afterRGB, WARP_SIZE, 0.92),
    ]);

    const ok = await saveTrainingSample({
      id: `s_${Date.now()}_${slotIdx}`,
      timestamp: Date.now(),
      predictedTip: det?.tip ?? currentTip,
      predictedLabel: det?.score.label ?? correctedScore.label,
      correctedTip: currentTip,
      correctedLabel: correctedScore.label,
      correctedScore,
      allTipsOnBoard,
      tipAccuracy,
      wireDistanceMm: det?.wireDistanceMm ?? 0,
      confidence: det?.confidence ?? 0,
      parallaxDir: snap.parallaxDir,
      perspectiveSkew: snap.perspectiveSkew,
      backend: det?.backend ?? backendStatus.activeBackend,
      beforeJpeg,
      afterJpeg,
    });

    if (ok) {
      const count = await getTrainingSampleCount();
      setSampleCount(count);
      const accLabel =
        tipAccuracy === 'exact_verified'
          ? 'dokładny grot'
          : tipAccuracy === 'predicted_accepted'
          ? 'poprawny rzut'
          : 'klawiatura';
      setLastBanner(
        silent
          ? `Poprawiono #${slotIdx + 1} na ${correctedScore.label} · zapisano próbkę (${accLabel}, #${count})`
          : `Zapisano próbkę (${correctedScore.label} · ${accLabel}, ${allTipsOnBoard.length} lot. na tarczy) · łącznie: ${count}`
      );
    }
    return ok;
  };

  const handleSaveCurrentSample = () => {
    const idx = Math.max(0, turnDetectionsRef.current.length - 1);
    const det = turnDetectionsRef.current[idx];
    const dart = matchRef.current.currentTurnDarts[idx];
    const score = dart?.score ?? det?.score;
    if (!score) {
      setLastBanner('Brak wykrytej lotki do zapisania próbki.');
      return;
    }
    const accuracy: TipAccuracy = correctedSlots[idx] ? 'exact_verified' : 'predicted_accepted';
    void saveSampleFromSlot(idx, score, accuracy, false);
  };

  const handleStartPickExactTip = () => {
    const idx = editingSlot ?? Math.max(0, turnDetectionsRef.current.length - 1);
    const hasSlot =
      idx >= 0 &&
      (Boolean(matchRef.current.currentTurnDarts[idx]) || Boolean(turnDetectionsRef.current[idx]));
    if (!hasSlot) {
      setLastBanner('Brak lotki do poprawy — najpierw rzuć lub wykryj lotkę.');
      return;
    }
    setEditingSlot(idx);
    setPickTipSlot(idx);
    setActiveTab('diagnostic');
    setLastBanner(`Stuknij dokładny grot lotki #${idx + 1} na podglądzie 440×440.`);
  };

  const handleExportSamplesZip = async () => {
    const res = await exportSamplesAsZip();
    if (res.count === 0) {
      setLastBanner('Brak zapisanych próbek treningowych do eksportu.');
      return;
    }
    triggerBlobDownload(res.blob, res.filename);
    setLastBanner(`Wyeksportowano ${res.count} próbek do ${res.filename}`);
  };

  const handleClearSamples = async () => {
    await clearTrainingSamples();
    setSampleCount(0);
    setLastBanner('Wyczyszczono zapisane próbki treningowe.');
  };

  const applyCorrectionToSlot = (
    slotIdx: number,
    score: DartScoreResult,
    tipAccuracy: TipAccuracy = 'keypad_approx',
    forceSaveSample = false
  ) => {
    const next = replaceCurrentTurnDart(matchRef.current, slotIdx, score);
    matchRef.current = next;
    onMatchChange(() => next);
    setCorrectedSlots((prev) => ({ ...prev, [slotIdx]: true }));
    setLastBanner(`Poprawiono lotkę #${slotIdx + 1} na ${score.label}`);
    if (forceSaveSample || collectSamplesRef.current) {
      void saveSampleFromSlot(slotIdx, score, tipAccuracy, !forceSaveSample);
    }
  };

  const handlePickManualScore = (score: DartScoreResult) => {
    unlockAudioOnGesture();
    if (editingSlot !== null) {
      applyCorrectionToSlot(editingSlot, score, 'keypad_approx', false);
      setEditingSlot(null);
      return;
    }
    handleScoredHit(score, 'manual');
  };

  const boardMarkers: BoardMarker[] = match.currentTurnDarts.map((d, i) => ({
    id: d.id,
    x: d.score.boardX,
    y: d.score.boardY,
    label: d.score.label,
    index: i + 1,
  }));

  const stateBadgeText: Record<TrackerTelemetry['state'], string> = {
    NEEDS_REFERENCE: 'Oczekiwanie na kalibrację',
    CALIBRATING_REF: 'Kalibracja tarczy...',
    IDLE_READY: 'Gotowy na rzut',
    MOTION: 'Wykryto ruch...',
    STABILIZING: 'Analiza rzutu...',
    WAIT_PULLOUT: 'Wyjmij lotki z tarczy',
  };

  const voiceBadgeLabel =
    voiceMode === 'full' ? 'Lektor: Pełny' : voiceMode === 'visit_only' ? 'Lektor: Suma 3' : 'Cisza';

  return (
    <main className="match-layout">
      {mode === 'camera' && (
        <video
          ref={videoRef}
          playsInline
          muted
          autoPlay
          style={{ position: 'fixed', width: 1, height: 1, opacity: 0, pointerEvents: 'none' }}
        />
      )}
      {videoTestUrl && (
        <video
          ref={testVideoRef}
          src={videoTestUrl}
          playsInline
          muted
          onLoadedData={handleVideoLoadedData}
          style={{ position: 'fixed', width: 1, height: 1, opacity: 0, pointerEvents: 'none' }}
        />
      )}

      {/* LEFT COLUMN: DARTCOUNTER-STYLE BROADCAST SCOREBOARD + PLAYERS */}
      <section style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div className="active-score-card">
          <div className="active-score-top">
            <div className="active-player-id">
              <span
                className="player-accent-bar"
                style={{ backgroundColor: activePlayer.color }}
              />
              <div>
                <div className="active-player-name">{activePlayer.name}</div>
                <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>
                  {match.settings.startScore} ·{' '}
                  {match.settings.outRule === 'double_out' ? 'Double Out' : 'Straight Out'} · Lotki:{' '}
                  {activePlayer.dartsThrown}
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <span className="leg-badge">
                Leg {match.legNumber} · Do {match.settings.legsToWin}
              </span>
              <button
                type="button"
                id="btn-voice-mode"
                className={`btn btn-sm ${voiceMode !== 'off' ? 'btn-secondary' : 'btn-ghost'}`}
                title="Tryb lektora głosowego (kliknij aby przełączyć: Pełny / Tylko suma 3 lotek / Cisza)"
                onClick={handleCycleVoiceMode}
              >
                {voiceMode !== 'off' ? <Volume2 size={14} /> : <VolumeX size={14} />}
                <span>{voiceBadgeLabel}</span>
              </button>
            </div>
          </div>

          <div className="big-score-row">
            <div id="active-remaining-score" className="big-score-value tabular">
              {activePlayer.remaining}
            </div>
            <div className="big-score-meta">
              <div className="visit-total-badge tabular">
                Tura: {match.turnBust ? 'FURA' : `+${currentVisitPts}`}
              </div>
              <div className="avg-label tabular">
                Śr. 3-lot:{' '}
                {computeThreeDartAverage(
                  activePlayer,
                  match.turnBust ? 0 : currentVisitPts
                ).toFixed(1)}
              </div>
              <div className="avg-label tabular">
                Ost. tura: {getPlayerLastVisit(activePlayer.id)} · Legi: {activePlayer.legsWon}/
                {match.settings.legsToWin}
              </div>
            </div>
          </div>

          {checkoutRoute && (
            <div className="checkout-strip" aria-label="Podpowiedź checkoutu">
              <span className="checkout-title">Checkout</span>
              <div className="checkout-darts">
                {checkoutRoute.map((step, i) => (
                  <span key={`${step}-${i}`} className="checkout-step">
                    {step}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* 3 Dart Slots */}
          <div className="dart-slots">
            {[0, 1, 2].map((idx) => {
              const dart = match.currentTurnDarts[idx];
              const det = turnDetections[idx];
              const isEditing = editingSlot === idx;
              const isAmbiguous = Boolean(
                dart &&
                  det &&
                  !correctedSlots[idx] &&
                  (det.wireDistanceMm < 2.5 || det.confidence < 0.72)
              );
              return (
                <button
                  key={idx}
                  type="button"
                  id={`dart-slot-${idx + 1}`}
                  className={`dart-slot ${dart ? 'filled' : ''} ${
                    isEditing ? 'editing' : ''
                  } ${isAmbiguous ? 'ambiguous' : ''} ${match.turnBust && dart ? 'bust' : ''}`}
                  disabled={!dart}
                  onClick={() => {
                    if (!dart) return;
                    if (isEditing) {
                      setEditingSlot(null);
                    } else {
                      setEditingSlot(idx);
                      setActiveTab('keypad');
                    }
                  }}
                >
                  <span className="dart-slot-num">
                    {isEditing ? 'Popraw...' : `Lotka ${idx + 1}`}
                  </span>
                  <span className="dart-slot-label tabular">
                    {dart ? dart.score.label : '—'}
                  </span>
                  <span className="dart-slot-pts tabular">
                    {dart
                      ? `${dart.score.points} pkt${
                          dart.source === 'camera' || dart.source === 'simulator'
                            ? ' · CV'
                            : ' · Ręcz.'
                        }`
                      : 'Czeka'}
                  </span>
                  {isAmbiguous && det && (
                    <span className="dart-slot-warn tabular">
                      {det.wireDistanceMm < 2.5
                        ? `Drut ${det.wireDistanceMm.toFixed(1)}mm`
                        : `Pewn. ${Math.round(det.confidence * 100)}%`}
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {/* One-tap quick correction bar for close-to-wire / low-confidence darts */}
          {(() => {
            let targetIdx = -1;
            for (let i = match.currentTurnDarts.length - 1; i >= 0; i--) {
              const det = turnDetections[i];
              if (
                det &&
                !correctedSlots[i] &&
                det.neighborCandidates.length > 0 &&
                (det.wireDistanceMm < 2.5 || det.confidence < 0.72)
              ) {
                targetIdx = i;
                break;
              }
            }
            if (targetIdx < 0) return null;
            const det = turnDetections[targetIdx];
            const cands = det.neighborCandidates.slice(0, 2);
            return (
              <div className="wire-suggest-bar" id="wire-suggest-bar">
                <span>
                  Lotka #{targetIdx + 1}{' '}
                  {det.wireDistanceMm < 2.5
                    ? `blisko drutu (${det.wireDistanceMm.toFixed(1)} mm)`
                    : `niska pewność (${Math.round(det.confidence * 100)}%)`}
                  {' '}— popraw:
                </span>
                <div className="wire-suggest-actions">
                  {cands.map((cand) => (
                    <button
                      key={cand.label}
                      type="button"
                      className="wire-chip-btn"
                      onClick={() => applyCorrectionToSlot(targetIdx, cand)}
                    >
                      {cand.label}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="btn-ghost btn-sm"
                    style={{ padding: '4px 6px', fontSize: '0.72rem' }}
                    onClick={() => setCorrectedSlots((prev) => ({ ...prev, [targetIdx]: true }))}
                    aria-label="Zostaw wynik"
                  >
                    OK
                  </button>
                </div>
              </div>
            );
          })()}

          {match.turnBust && (
            <div className="bust-banner">
              <span>FURA! Wynik przywrócony do {match.turnStartRemaining}.</span>
              <button type="button" className="btn btn-secondary btn-sm" onClick={handleNextPlayer}>
                Następny gracz
              </button>
            </div>
          )}

          {match.legWinnerId && !match.matchWinnerId && (
            <div
              className="bust-banner"
              style={{
                background: 'var(--accent-emerald-dim)',
                borderColor: 'rgba(34, 153, 94, 0.45)',
                color: '#bff1d4',
              }}
            >
              <span>
                <CheckCircle2 size={15} style={{ verticalAlign: '-2px', marginRight: 6 }} />
                Leg {match.legNumber} wygrany!
              </span>
              <button type="button" className="btn btn-primary btn-sm" onClick={handleNextPlayer}>
                Następny leg →
              </button>
            </div>
          )}
        </div>

        {/* Turn Quick Actions */}
        <div className="match-actions">
          <button
            type="button"
            id="btn-undo-dart"
            className="btn btn-secondary"
            disabled={match.undoStack.length === 0}
            onClick={handleUndo}
          >
            <Undo2 size={16} /> Cofnij
          </button>

          <button
            type="button"
            id="btn-log-miss"
            className="btn btn-secondary"
            disabled={match.currentTurnDarts.length >= 3 || match.turnBust || Boolean(match.legWinnerId)}
            onClick={() => handlePickManualScore(createManualScore(0, 0))}
          >
            <X size={16} /> Pudło (0)
          </button>

          <button
            type="button"
            id="btn-next-player"
            className="btn btn-brass"
            onClick={handleNextPlayer}
          >
            <SkipForward size={16} /> {match.legWinnerId ? 'Nowy leg' : 'Następny'}
          </button>
        </div>

        {/* DartCounter-Style Players Strip */}
        <div className="players-strip">
          {match.players.map((p, idx) => {
            const isActive = idx === match.currentPlayerIndex;
            const liveTurnPts = isActive && !match.turnBust ? currentVisitPts : 0;
            return (
              <div
                key={p.id}
                className={`mini-player-card ${isActive ? 'active' : ''}`}
              >
                <div className="mini-player-left">
                  <div className="mini-player-name">
                    <span className="chip-dot" style={{ backgroundColor: p.color }} />
                    {p.name}
                  </div>
                  <div className="mini-player-meta tabular">
                    L:{p.legsWon} · Śr:{computeThreeDartAverage(p, liveTurnPts).toFixed(1)} · Ost:
                    {getPlayerLastVisit(p.id)}
                  </div>
                </div>
                <div className="mini-player-score tabular">{p.remaining}</div>
              </div>
            );
          })}
        </div>

        {/* Recent Visits + Utility Links */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: 4 }}>
          <span className="section-label" style={{ margin: 0 }}>
            Ostatnie tury
          </span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              id="btn-open-stats"
              className="btn btn-ghost btn-sm"
              onClick={() => setShowStatsModal(true)}
            >
              <BarChart3 size={14} /> Statystyki
            </button>
            <button type="button" className="btn btn-ghost btn-sm" onClick={onExitToLobby}>
              Zmień graczy
            </button>
          </div>
        </div>

        {match.history.length > 0 && (
          <div className="history-list" style={{ marginTop: 0 }}>
            {match.history.slice(0, 4).map((v) => (
              <div key={v.id} className="history-item">
                <div>
                  <strong>{v.playerName}</strong>
                  <div className="history-darts">
                    {v.darts.map((d) => (
                      <span key={d.id}>{d.score.label}</span>
                    ))}
                  </div>
                </div>
                <div style={{ textAlign: 'right' }} className="mono">
                  <strong style={{ color: v.wasBust ? '#f4877f' : 'var(--accent-brass)' }}>
                    {v.wasBust ? 'FURA' : `+${v.visitPoints}`}
                  </strong>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>
                    zostało {v.remainingAfter}
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* RIGHT COLUMN: LIVE VISION + ONE-TAP CONDITION CALIBRATOR + KEYPAD/BOARD */}
      <section className="vision-panel" aria-label="Podgląd kamery i tarcza">
        <div className="calibrate-bar">
          <span className="status-badge">
            <span
              className={`status-dot ${
                telemetry.state === 'MOTION' || telemetry.state === 'STABILIZING'
                  ? 'motion'
                  : telemetry.state === 'WAIT_PULLOUT'
                  ? 'pullout'
                  : telemetry.lighting.isLowLight
                  ? 'lowlight'
                  : ''
              }`}
            />
            {stateBadgeText[telemetry.state]}
          </span>
          <button
            type="button"
            id="btn-calibrate-conditions"
            className="btn btn-primary btn-sm"
            onClick={handleCalibrateConditions}
          >
            <RefreshCw size={13} /> Kalibruj światło
          </button>
        </div>

        <div className="vision-tabs">
          <div className="vision-tab-group">
            <button
              type="button"
              id="tab-vision-live"
              className={`vision-tab ${activeTab === 'live' ? 'active' : ''}`}
              onClick={() => {
                setActiveTab('live');
                setEditingSlot(null);
              }}
            >
              <Camera size={13} style={{ verticalAlign: '-2px', marginRight: 4 }} />
              {mode === 'camera' ? 'Kamera' : 'Symulator'}
            </button>
            <button
              type="button"
              id="tab-vision-diag"
              className={`vision-tab ${activeTab === 'diagnostic' ? 'active' : ''}`}
              onClick={() => {
                setActiveTab('diagnostic');
                setEditingSlot(null);
              }}
            >
              <Eye size={13} style={{ verticalAlign: '-2px', marginRight: 4 }} />
              Diagnostyka
            </button>
            <button
              type="button"
              id="tab-vision-board"
              className={`vision-tab ${activeTab === 'board' ? 'active' : ''}`}
              onClick={() => setActiveTab('board')}
            >
              <Target size={13} style={{ verticalAlign: '-2px', marginRight: 4 }} />
              Tarcza
            </button>
            <button
              type="button"
              id="tab-vision-keypad"
              className={`vision-tab ${activeTab === 'keypad' ? 'active' : ''}`}
              onClick={() => setActiveTab('keypad')}
            >
              <Grid3X3 size={13} style={{ verticalAlign: '-2px', marginRight: 4 }} />
              Klawiatura
            </button>
          </div>

          <div style={{ display: 'flex', gap: 5 }}>
            {mode === 'camera' && (
              <button
                type="button"
                className={`btn-icon ${acousticOn ? 'active' : ''}`}
                title="Asysta mikrofonu (stuknięcie w tarczę)"
                aria-label="Przełącz asystę mikrofonu"
                onClick={handleToggleAcoustic}
              >
                {acousticOn ? <Mic size={15} /> : <MicOff size={15} />}
              </button>
            )}
            {mode === 'camera' && hasTorch && (
              <button
                type="button"
                className={`btn-icon ${torchOn ? 'active' : ''}`}
                title="Latarka telefonu"
                aria-label="Przełącz latarkę"
                onClick={handleToggleTorch}
              >
                <Flashlight size={15} />
              </button>
            )}
            <button
              type="button"
              id="btn-toggle-cv-drawer"
              className={`btn-icon ${showCvDrawer ? 'active' : ''}`}
              title="Ustawienia detekcji"
              aria-label="Otwórz ustawienia detekcji"
              onClick={() => setShowCvDrawer((v) => !v)}
            >
              <Settings2 size={15} />
            </button>
          </div>
        </div>

        {!videoTestUrl && mode === 'camera' && (cameraError || !cameraSession) ? (
          <div style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>
            {cameraError && <div className="alert-box">{cameraError}</div>}
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void onRequestCamera()}
            >
              <RefreshCw size={16} /> Włącz kamerę
            </button>
          </div>
        ) : (
          <div className="vision-stage">
            <canvas
              ref={liveCanvasRef}
              width={WARP_SIZE}
              height={WARP_SIZE}
              className="vision-canvas"
              onClick={handleLiveCanvasClick}
              style={{
                display: activeTab === 'live' ? 'block' : 'none',
                cursor: mode === 'simulator' || pickTipSlot !== null ? 'crosshair' : 'default',
              }}
            />

            <canvas
              ref={diagCanvasRef}
              width={WARP_SIZE}
              height={WARP_SIZE}
              className="vision-canvas"
              onClick={handleDiagCanvasClick}
              style={{
                display: activeTab === 'diagnostic' ? 'block' : 'none',
                cursor: pickTipSlot !== null ? 'crosshair' : 'default',
              }}
            />

            {activeTab === 'board' && (
              <InteractiveDartboard
                markers={boardMarkers}
                onPickScore={handlePickManualScore}
                caption={
                  editingSlot !== null
                    ? `Dotknij pole, aby poprawić Lotkę #${editingSlot + 1}`
                    : 'Dotknij pole na tarczy, aby dodać lub poprawić rzut'
                }
              />
            )}

            {activeTab === 'keypad' && (
              <DartKeypad
                onPickScore={handlePickManualScore}
                caption={
                  editingSlot !== null
                    ? `Wybierz wynik dla Lotki #${editingSlot + 1}`
                    : 'Szybka klawiatura — kliknij wynik'
                }
              />
            )}
          </div>
        )}

        {/* Technical shadow & confidence telemetry only shown when inspecting Diagnostyka, Simulator, or Video Test */}
        {(activeTab === 'diagnostic' || mode === 'simulator' || Boolean(videoTestUrl)) && (
          <div className="vision-status-bar">
            <div className="telemetry-row">
              <span className="telemetry-chip">
                Światło: <strong>{telemetry.lighting.statusLabel}</strong>
              </span>
              {mode === 'camera' && !videoTestUrl && actualCamRes && (
                <span className="telemetry-chip">
                  Kamera: <strong>{actualCamRes}</strong>
                </span>
              )}
              {mode === 'camera' && !videoTestUrl && cameraLockStatus && (
                <span className="telemetry-chip">
                  Blokada: <strong>{cameraLockStatus.details}</strong>
                </span>
              )}
              <span className="telemetry-chip shadow">
                Odrzucony cień: <strong>{telemetry.lastShadowPixelsRejected} px</strong>
              </span>
              {telemetry.perspectiveSkew > 0.03 && (
                <span className="telemetry-chip">
                  Kąt 3D: <strong>Aktywny</strong>
                </span>
              )}
              {telemetry.lastConfidence > 0 && (
                <span className="telemetry-chip">
                  Pewność: <strong>{Math.round(telemetry.lastConfidence * 100)}%</strong>
                </span>
              )}
              {typeof telemetry.lastWireDistanceMm === 'number' && (
                <span className="telemetry-chip">
                  Do drutu: <strong>{telemetry.lastWireDistanceMm.toFixed(1)} mm</strong>
                </span>
              )}
              <span className="telemetry-chip">
                Silnik:{' '}
                <strong>
                  {backendStatus.onnxReady
                    ? `ONNX (${backendStatus.provider === 'webgpu' ? 'WebGPU' : 'WASM'})`
                    : 'Heurystyka'}
                </strong>
              </span>
            </div>
          </div>
        )}

        {/* Stage 3: Video Test Harness & Active Learning Dataset Tools */}
        <input
          ref={videoInputRef}
          type="file"
          accept="video/mp4,video/quicktime,video/webm,video/*"
          style={{ display: 'none' }}
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = '';
            if (file) handleLoadVideoFile(file);
          }}
        />
        {(activeTab === 'diagnostic' || Boolean(videoTestUrl)) && (
          <div className="diag-tools-card">
            {videoTestUrl && (
              <div className="video-test-bar" id="video-test-bar">
                <div className="video-test-head">
                  <span className="video-test-name" title={videoTestName}>
                    <Film size={13} style={{ verticalAlign: '-2px', marginRight: 5 }} />
                    {videoTestName}
                  </span>
                  <span className="mono" style={{ fontSize: '0.72rem' }}>
                    {formatVideoTime(videoTime)} / {formatVideoTime(videoDuration)}
                  </span>
                </div>
                <input
                  type="range"
                  className="video-scrubber"
                  min={0}
                  max={Math.max(0.1, videoDuration)}
                  step={0.033}
                  value={Math.min(videoTime, Math.max(0.1, videoDuration))}
                  onChange={(e) => void handleVideoSeek(parseFloat(e.target.value))}
                />
                <div className="video-test-controls">
                  <button
                    type="button"
                    id="btn-video-play"
                    className="btn btn-primary btn-sm"
                    onClick={() => void handleVideoTogglePlay()}
                  >
                    {videoPaused ? <Play size={13} /> : <Pause size={13} />}
                    {videoPaused ? 'Odtwórz' : 'Pauza'}
                  </button>
                  <button
                    type="button"
                    id="btn-video-step"
                    className="btn btn-secondary btn-sm"
                    onClick={() => void handleVideoStepFrame()}
                  >
                    <StepForward size={13} /> +1 kl.
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleVideoSetEmptyRef}
                  >
                    Ustaw Ref
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={handleVideoAutoCalibrate}
                  >
                    Auto-kalibruj
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={handleExitVideoTest}
                  >
                    <X size={13} /> Zamknij wideo
                  </button>
                </div>
              </div>
            )}

            <div className="diag-tools-row">
              <button
                type="button"
                id="btn-test-video"
                className="btn btn-secondary btn-sm"
                onClick={() => videoInputRef.current?.click()}
              >
                <Film size={13} /> Testuj na nagraniu wideo (MP4/MOV/WebM)
              </button>
              <button
                type="button"
                id="btn-save-sample"
                className="btn btn-secondary btn-sm"
                onClick={handleSaveCurrentSample}
              >
                <Save size={13} /> Zapisz poprawny rzut
              </button>
              <button
                type="button"
                id="btn-pick-exact-tip"
                className={`btn btn-sm ${pickTipSlot !== null ? 'btn-primary' : 'btn-secondary'}`}
                onClick={() => {
                  if (pickTipSlot !== null) {
                    setPickTipSlot(null);
                    setEditingSlot(null);
                  } else {
                    handleStartPickExactTip();
                  }
                }}
              >
                <Crosshair size={13} />{' '}
                {pickTipSlot !== null
                  ? `Anuluj wskazanie (#${pickTipSlot + 1})`
                  : 'Wskaż dokładny grot'}
              </button>
              {sampleCount > 0 && (
                <>
                  <button
                    type="button"
                    id="btn-export-samples"
                    className="btn btn-brass btn-sm"
                    onClick={() => void handleExportSamplesZip()}
                  >
                    <Download size={13} /> Eksportuj próbki (.zip · {sampleCount})
                  </button>
                  <button
                    type="button"
                    id="btn-clear-samples"
                    className="btn btn-ghost btn-sm"
                    onClick={() => void handleClearSamples()}
                  >
                    <Trash2 size={13} /> Wyczyść
                  </button>
                </>
              )}
            </div>
            {pickTipSlot !== null && (
              <div style={{ fontSize: '0.75rem', color: 'var(--accent-brass)', marginTop: 6 }}>
                Kliknij dokładnie miejsce wbicia grotu lotki #{pickTipSlot + 1} na podglądzie 440×440 — próbka zapisze się jako <code>exact_verified</code>.
              </div>
            )}
          </div>
        )}

        {/* Simulator Interactive Controls (with Side-Tripod Angle & Dart Variety!) */}
        {mode === 'simulator' && (
          <div className="sim-controls">
            <div className="sim-hint">
              <span>
                <Crosshair size={14} style={{ verticalAlign: '-2px', marginRight: 6 }} />
                Kliknij dowolne pole tarczy, aby rzucić lotkę 3D z boku + cień lampki!
              </span>
              <button
                type="button"
                id="btn-sim-pullout"
                className="btn btn-brass btn-sm"
                onClick={handleSimulatorPullout}
              >
                Wyjmij lotki
              </button>
            </div>

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              {[
                { label: 'Rzuć T20', pt: polarToCanonical(0, 103) },
                { label: 'Rzuć BULL', pt: { x: WARP_CENTER, y: WARP_CENTER } },
                { label: 'Rzuć D16', pt: polarToCanonical(234, 166) },
                { label: 'Rzuć T19', pt: polarToCanonical(198, 103) },
              ].map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={
                    match.currentTurnDarts.length >= 3 ||
                    match.turnBust ||
                    Boolean(match.legWinnerId)
                  }
                  onClick={() => handleSimulatorThrowAt(preset.pt.x, preset.pt.y)}
                >
                  {preset.label}
                </button>
              ))}
            </div>

            <div className="cal-sliders" style={{ padding: '10px 12px' }}>
              <label className="slider-field">
                <div className="slider-head">
                  <span>Ustawienie statywu (kąt kamery)</span>
                </div>
                <select
                  id="select-sim-tripod"
                  className="select-input"
                  value={simTripodId}
                  onChange={(e) => setSimTripodId(e.target.value)}
                >
                  {SIM_TRIPOD_PRESETS.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="slider-field">
                <div className="slider-head">
                  <span>Typ i kolor lotek</span>
                </div>
                <select
                  id="select-sim-dart-style"
                  className="select-input"
                  value={simDartStyleId}
                  onChange={(e) => setSimDartStyleId(e.target.value)}
                >
                  {DART_STYLE_PRESETS.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="slider-field">
                <div className="slider-head">
                  <span>Kąt bocznej lampki (cień)</span>
                  <span className="mono">{simEnv.shadowAngleDeg}°</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={355}
                  step={5}
                  value={simEnv.shadowAngleDeg}
                  onChange={(e) =>
                    setSimEnv((s) => ({ ...s, shadowAngleDeg: parseInt(e.target.value, 10) }))
                  }
                />
              </label>

              <label className="slider-field">
                <div className="slider-head">
                  <span>Siła cienia lampki</span>
                  <span className="mono">{Math.round(simEnv.shadowStrength * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.65}
                  step={0.05}
                  value={simEnv.shadowStrength}
                  onChange={(e) =>
                    setSimEnv((s) => ({ ...s, shadowStrength: parseFloat(e.target.value) }))
                  }
                />
              </label>

              <label className="slider-field">
                <div className="slider-head">
                  <span>Jasność pokoju (słabe światło)</span>
                  <span className="mono">{Math.round(simEnv.lightLevel * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0.30}
                  max={1.0}
                  step={0.04}
                  value={simEnv.lightLevel}
                  onChange={(e) =>
                    setSimEnv((s) => ({ ...s, lightLevel: parseFloat(e.target.value) }))
                  }
                />
              </label>

              <label className="slider-field">
                <div className="slider-head">
                  <span>Szum ISO kamery</span>
                  <span className="mono">σ {simEnv.isoNoise.toFixed(1)}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={10}
                  step={0.5}
                  value={simEnv.isoNoise}
                  onChange={(e) =>
                    setSimEnv((s) => ({ ...s, isoNoise: parseFloat(e.target.value) }))
                  }
                />
              </label>
            </div>
          </div>
        )}

        {/* Live CV Tuning Drawer */}
        {showCvDrawer && (
          <div className="cv-drawer">
            <div className="section-label" style={{ marginBottom: 2 }}>
              <span>
                <SlidersHorizontal size={12} style={{ verticalAlign: '-1px', marginRight: 6 }} />
                Strojenie ręczne CV (Cień & Słabe światło)
              </span>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setShowCvDrawer(false)}
              >
                Zamknij
              </button>
            </div>
            <div className="cal-sliders" style={{ padding: '10px 12px' }}>
              <label className="slider-field">
                <div className="slider-head">
                  <span>Siła odrzucania cienia</span>
                  <span className="mono">{Math.round(cvConfig.shadowSuppression * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0.6}
                  max={1.5}
                  step={0.05}
                  value={cvConfig.shadowSuppression}
                  onChange={(e) =>
                    setCvConfig((c) => ({
                      ...c,
                      shadowSuppression: parseFloat(e.target.value),
                    }))
                  }
                />
              </label>
              <label className="slider-field">
                <div className="slider-head">
                  <span>Czułość detekcji grotu</span>
                  <span className="mono">{Math.round(cvConfig.sensitivity * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0.7}
                  max={1.35}
                  step={0.05}
                  value={cvConfig.sensitivity}
                  onChange={(e) =>
                    setCvConfig((c) => ({ ...c, sensitivity: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 10,
                  fontSize: '0.82rem',
                  color: 'var(--text-primary)',
                  cursor: 'pointer',
                  paddingTop: 2,
                }}
              >
                <span>Tryb czarnych grotów (śledzenie na ciemnym sizalu)</span>
                <input
                  id="toggle-black-points"
                  type="checkbox"
                  checked={cvConfig.blackPointsMode !== false}
                  onChange={(e) =>
                    setCvConfig((c) => ({ ...c, blackPointsMode: e.target.checked }))
                  }
                />
              </label>

              {/* Hybrid AI Backend Selector + Offline ONNX Upload */}
              <div className="slider-field" style={{ paddingTop: 6, borderTop: '1px solid var(--border-subtle)' }}>
                <div className="slider-head">
                  <span>
                    <Cpu size={12} style={{ verticalAlign: '-1px', marginRight: 5 }} />
                    Silnik detekcji grotu
                  </span>
                  <span className="mono" style={{ fontSize: '0.72rem', color: backendStatus.onnxReady ? '#5be095' : 'var(--text-secondary)' }}>
                    {backendStatus.onnxReady ? (backendStatus.provider === 'webgpu' ? 'WebGPU' : 'WASM') : 'Heurystyka'}
                  </span>
                </div>
                <select
                  id="select-cv-backend"
                  className="select-input"
                  value={backendPref}
                  onChange={(e) => {
                    const next = e.target.value as BackendPreference;
                    setBackendPref(next);
                    workerClientRef.current?.setBackendPreference(next);
                    videoWorkerRef.current?.setBackendPreference(next);
                  }}
                >
                  <option value="auto">Auto (ONNX + Heurystyka High-Res)</option>
                  <option value="heuristic">Heurystyka High-Res (1080p)</option>
                  <option value="onnx">ONNX DeepDarts / YOLO</option>
                </select>
                <div style={{ fontSize: '0.73rem', color: 'var(--text-secondary)', marginTop: 3 }}>
                  {backendStatus.statusText}
                </div>
                <input
                  ref={onnxInputRef}
                  type="file"
                  accept=".onnx"
                  style={{ display: 'none' }}
                  onChange={async (e) => {
                    const file = e.target.files?.[0];
                    e.target.value = '';
                    if (!file) return;
                    const buffer = await file.arrayBuffer();
                    if (buffer.byteLength <= 1024) {
                      setLastBanner('Plik .onnx jest pusty lub uszkodzony.');
                      return;
                    }
                    await saveUserOnnxModel(file.name, buffer);
                    setCustomModelSaved(true);
                    workerClientRef.current?.loadOnnxModel(file.name, buffer);
                    videoWorkerRef.current?.loadOnnxModel(file.name, buffer);
                    setLastBanner(`Wgrano model ${file.name} (zapisany offline w IndexedDB).`);
                  }}
                />
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 6 }}>
                  <button
                    type="button"
                    id="btn-upload-onnx"
                    className="btn btn-secondary btn-sm"
                    onClick={() => onnxInputRef.current?.click()}
                  >
                    <Upload size={13} /> Wgraj model .onnx
                  </button>
                  {customModelSaved && (
                    <button
                      type="button"
                      id="btn-delete-onnx"
                      className="btn btn-ghost btn-sm"
                      onClick={async () => {
                        await deleteUserOnnxModel();
                        setCustomModelSaved(false);
                        workerClientRef.current?.unloadOnnxModel();
                        videoWorkerRef.current?.unloadOnnxModel();
                        setLastBanner('Usunięto własny model ONNX — przywrócono Heurystykę High-Res.');
                      }}
                    >
                      <Trash2 size={13} /> Usuń model
                    </button>
                  )}
                </div>
              </div>

              {/* Active Learning Collector Toggle */}
              <div className="slider-field" style={{ paddingTop: 6, borderTop: '1px solid var(--border-subtle)' }}>
                <label
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 10,
                    fontSize: '0.82rem',
                    color: 'var(--text-primary)',
                    cursor: 'pointer',
                  }}
                >
                  <span>Zbieraj próbki treningowe przy ręcznej poprawce</span>
                  <input
                    id="toggle-collect-samples"
                    type="checkbox"
                    checked={collectSamples}
                    onChange={(e) => setCollectSamples(e.target.checked)}
                  />
                </label>
                <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 6, marginTop: 6 }}>
                  <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-secondary)' }}>
                    Zebrane próbki: {sampleCount}
                  </span>
                  {sampleCount > 0 && (
                    <button
                      type="button"
                      className="btn btn-brass btn-sm"
                      onClick={() => void handleExportSamplesZip()}
                    >
                      <Download size={13} /> Eksportuj (.zip)
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => videoInputRef.current?.click()}
                  >
                    <Film size={13} /> Testuj wideo
                  </button>
                </div>
              </div>
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
              <button type="button" className="btn btn-primary btn-sm" onClick={handleCalibrateConditions}>
                <RefreshCw size={14} /> Auto-kalibracja warunków
              </button>
              {mode === 'camera' && (
                <button type="button" className="btn btn-secondary btn-sm" onClick={onRecalibrate}>
                  <Crosshair size={14} /> Kalibracja 4 punktów tarczy
                </button>
              )}
            </div>
          </div>
        )}

        {lastBanner && (
          <div
            style={{
              padding: '8px 12px',
              borderTop: '1px solid var(--border-subtle)',
              fontSize: '0.79rem',
              color: 'var(--text-primary)',
              background: 'rgba(214, 165, 92, 0.08)',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 8,
            }}
          >
            <span>{lastBanner}</span>
            <button
              type="button"
              className="btn-ghost"
              style={{ padding: 2 }}
              onClick={() => setLastBanner(null)}
              aria-label="Zamknij komunikat"
            >
              <X size={14} />
            </button>
          </div>
        )}
      </section>

      {/* Match Stats / Winner Modal */}
      {(showStatsModal || Boolean(match.matchWinnerId)) && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Statystyki meczu"
        >
          <div className="modal-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Trophy size={22} color="#d6a55c" />
                <div>
                  <h2 style={{ fontSize: '1.2rem' }}>
                    {match.matchWinnerId
                      ? `Wygrywa ${
                          match.players.find((p) => p.id === match.matchWinnerId)?.name ?? ''
                        }!`
                      : 'Statystyki meczu'}
                  </h2>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                    {match.settings.startScore} ·{' '}
                    {match.settings.outRule === 'double_out' ? 'Double Out' : 'Straight Out'} · Leg{' '}
                    {match.legNumber}
                  </div>
                </div>
              </div>
              {!match.matchWinnerId && (
                <button
                  type="button"
                  className="btn-icon"
                  onClick={() => setShowStatsModal(false)}
                  aria-label="Zamknij"
                >
                  <X size={16} />
                </button>
              )}
            </div>

            <table className="stats-table tabular">
              <thead>
                <tr>
                  <th>Gracz</th>
                  <th>Legi</th>
                  <th>Zostało</th>
                  <th>Śr. 3-lot</th>
                  <th>Max</th>
                  <th>100+</th>
                  <th>180</th>
                </tr>
              </thead>
              <tbody>
                {match.players.map((p) => (
                  <tr key={p.id}>
                    <td>
                      <span
                        className="chip-dot"
                        style={{
                          backgroundColor: p.color,
                          display: 'inline-block',
                          marginRight: 6,
                        }}
                      />
                      <strong>{p.name}</strong>
                    </td>
                    <td>{p.legsWon}</td>
                    <td>{p.remaining}</td>
                    <td className="mono">{computeThreeDartAverage(p).toFixed(1)}</td>
                    <td className="mono">{p.highestVisit}</td>
                    <td>{p.tons + p.ton40s + p.ton80s}</td>
                    <td>{p.ton80s}</td>
                  </tr>
                ))}
              </tbody>
            </table>

            <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end', marginTop: 4 }}>
              {!match.matchWinnerId && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setShowStatsModal(false)}
                >
                  Wróć do gry
                </button>
              )}
              <button
                type="button"
                className="btn btn-brass"
                onClick={() => {
                  setShowStatsModal(false);
                  onRematch();
                }}
              >
                <RotateCcw size={15} /> Rewanż
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => {
                  setShowStatsModal(false);
                  onExitToLobby();
                }}
              >
                Nowy mecz
              </button>
            </div>
          </div>
        </div>
      )}
    </main>
  );
};
