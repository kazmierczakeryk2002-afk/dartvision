import { computeWireProximity, scoreFromCanonicalPoint } from './boardGeometry';
import type { DartDetection } from './tipLocator';

export interface MultiFrameVoteOptions {
  ringScale?: number;
  clusterRadiusMm?: number;
  outlierMadFactor?: number;
  minOutlierThresholdMm?: number;
}

interface TrackSample {
  frameIdx: number;
  det: DartDetection;
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid];
  return (sorted[mid - 1] + sorted[mid]) * 0.5;
}

/**
 * Multi-frame median consensus voter with MAD outlier rejection.
 * Clusters per-frame detections by tip proximity (at most one sample per frame per cluster),
 * rejects jitter/vibration outliers via MAD distance from the preliminary median,
 * and returns merged detections with refreshed score, wireDistanceMm, and neighborCandidates.
 */
export function computeMedianConsensus(
  frameDetections: readonly (readonly DartDetection[])[],
  options: MultiFrameVoteOptions = {}
): DartDetection[] {
  const ringScale = options.ringScale ?? 1.0;
  const clusterRadiusMm = options.clusterRadiusMm ?? 14.0;
  const outlierMadFactor = options.outlierMadFactor ?? 2.5;
  const minOutlierThresholdMm = options.minOutlierThresholdMm ?? 3.5;

  const nonEmptyFrames = frameDetections.filter((f) => f.length > 0);
  if (nonEmptyFrames.length === 0) return [];
  if (nonEmptyFrames.length === 1) {
    return nonEmptyFrames[0].map((det) => ({
      ...det,
      frameVotes: 1,
    }));
  }

  // Greedy proximity clustering across frames (1 sample per frame per track max)
  const tracks: TrackSample[][] = [];

  for (let frameIdx = 0; frameIdx < nonEmptyFrames.length; frameIdx++) {
    const frame = nonEmptyFrames[frameIdx];
    for (const det of frame) {
      let bestTrackIdx = -1;
      let bestDist = clusterRadiusMm;

      for (let t = 0; t < tracks.length; t++) {
        const track = tracks[t];
        if (track.some((s) => s.frameIdx === frameIdx)) continue;
        const cx = medianOf(track.map((s) => s.det.tip.x));
        const cy = medianOf(track.map((s) => s.det.tip.y));
        const d = Math.hypot(det.tip.x - cx, det.tip.y - cy);
        if (d <= bestDist) {
          bestDist = d;
          bestTrackIdx = t;
        }
      }

      if (bestTrackIdx >= 0) {
        tracks[bestTrackIdx].push({ frameIdx, det });
      } else {
        tracks.push([{ frameIdx, det }]);
      }
    }
  }

  const totalFrames = nonEmptyFrames.length;
  const minSupport = totalFrames < 3 ? 1 : Math.max(2, Math.ceil(totalFrames * 0.5));

  const merged: DartDetection[] = [];

  for (const track of tracks) {
    if (track.length < minSupport) continue;

    // 1. Preliminary median tip coordinate
    const rawMedX = medianOf(track.map((s) => s.det.tip.x));
    const rawMedY = medianOf(track.map((s) => s.det.tip.y));

    // 2. Compute radial residuals & MAD (Median Absolute Deviation)
    const withDist = track.map((s) => ({
      sample: s,
      dist: Math.hypot(s.det.tip.x - rawMedX, s.det.tip.y - rawMedY),
    }));
    const mad = medianOf(withDist.map((w) => w.dist));
    const cutoff = Math.max(minOutlierThresholdMm, outlierMadFactor * mad);

    let inliers = withDist.filter((w) => w.dist <= cutoff);
    if (inliers.length < Math.min(2, withDist.length)) {
      // Keep closest 2 samples if spread was unusually wide
      inliers = [...withDist]
        .sort((a, b) => a.dist - b.dist)
        .slice(0, Math.min(2, withDist.length));
    }

    const inlierDets = inliers.map((w) => w.sample.det);
    const tipX = medianOf(inlierDets.map((d) => d.tip.x));
    const tipY = medianOf(inlierDets.map((d) => d.tip.y));
    const flightX = medianOf(inlierDets.map((d) => d.flight.x));
    const flightY = medianOf(inlierDets.map((d) => d.flight.y));

    const meanConf = inlierDets.reduce((acc, d) => acc + d.confidence, 0) / inlierDets.length;
    const spreadMm = medianOf(inlierDets.map((d) => Math.hypot(d.tip.x - tipX, d.tip.y - tipY)));
    let confAdjust = 0;
    if (inlierDets.length >= 2) {
      if (spreadMm < 1.5) confAdjust = 0.04;
      else if (spreadMm > 3.5) confAdjust = -Math.min(0.16, (spreadMm - 3.5) * 0.03);
    }

    const confidence = Math.max(0.35, Math.min(0.99, meanConf + confAdjust));
    const score = scoreFromCanonicalPoint(tipX, tipY, ringScale);
    const prox = computeWireProximity(tipX, tipY, ringScale);
    const primary = inlierDets.reduce((best, cur) => (cur.confidence > best.confidence ? cur : best), inlierDets[0]);

    merged.push({
      tip: { x: tipX, y: tipY },
      flight: { x: flightX, y: flightY },
      axisAngleRad: Math.atan2(tipY - flightY, tipX - flightX),
      dartLengthMm: Math.hypot(tipX - flightX, tipY - flightY),
      confidence,
      areaPx: Math.round(medianOf(inlierDets.map((d) => d.areaPx))),
      shadowPixelsRejected: Math.round(medianOf(inlierDets.map((d) => d.shadowPixelsRejected))),
      score,
      tipDisambiguation: primary.tipDisambiguation,
      wireDistanceMm: prox.wireDistanceMm,
      neighborCandidates: prox.neighborCandidates,
      frameVotes: inlierDets.length,
      backend: primary.backend ?? 'heuristic',
    });
  }

  // Sort by confidence descending and deduplicate tips within 7 mm
  merged.sort((a, b) => b.confidence - a.confidence);
  const deduped: DartDetection[] = [];
  for (const det of merged) {
    const isDup = deduped.some((p) => Math.hypot(p.tip.x - det.tip.x, p.tip.y - det.tip.y) < 7);
    if (!isDup) deduped.push(det);
  }
  return deduped;
}

/**
 * Stateful accumulator collecting detections across 3-5 settle frames.
 */
export class MultiFrameVoter {
  private frames: (readonly DartDetection[])[] = [];

  reset(): void {
    this.frames = [];
  }

  addFrameDetections(detections: readonly DartDetection[]): void {
    this.frames.push(detections);
  }

  getFrameCount(): number {
    return this.frames.length;
  }

  finalize(options: MultiFrameVoteOptions = {}): DartDetection[] {
    return computeMedianConsensus(this.frames, options);
  }
}
