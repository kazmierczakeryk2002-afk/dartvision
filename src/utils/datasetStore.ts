import { type DartScoreResult, type Point2D, WARP_SIZE } from '../vision/boardGeometry';
import { buildZipArchive, type ZipFileEntry } from './zipBuilder';

/**
 * Offline Active Learning dataset collector stored in IndexedDB.
 * Saves rectified `before.jpg` / `after.jpg` pairs + JSON annotations whenever
 * a throw is manually corrected (or saved via "Zapisz próbkę").
 */

const DB_NAME = 'dartvision-dataset-v1';
const STORE_NAME = 'samples';

export type TipAccuracy = 'exact_verified' | 'predicted_accepted' | 'keypad_approx';

export interface TrainingSampleRecord {
  id: string;
  timestamp: number;
  predictedTip: Point2D;
  predictedLabel: string;
  correctedTip: Point2D;
  correctedLabel: string;
  correctedScore: DartScoreResult;
  allTipsOnBoard: Point2D[];
  tipAccuracy: TipAccuracy;
  wireDistanceMm: number;
  confidence: number;
  parallaxDir: Point2D | null;
  perspectiveSkew: number;
  backend: string;
  beforeJpeg: Blob;
  afterJpeg: Blob;
}

function openDatasetDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function rgbFloatToJpegBlob(
  rgb: Float32Array,
  size = WARP_SIZE,
  quality = 0.92
): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Brak kontekstu Canvas 2D do zapisu JPEG.');
  }
  const img = ctx.createImageData(size, size);
  const data = img.data;
  const n = size * size;
  for (let p = 0; p < n; p++) {
    const s = p * 3;
    const d = p * 4;
    data[d] = Math.max(0, Math.min(255, rgb[s]));
    data[d + 1] = Math.max(0, Math.min(255, rgb[s + 1]));
    data[d + 2] = Math.max(0, Math.min(255, rgb[s + 2]));
    data[d + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);

  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error('Nie udało się zakodować obrazu próbki JPEG.'));
      },
      'image/jpeg',
      quality
    );
  });
}

export async function saveTrainingSample(record: TrainingSampleRecord): Promise<boolean> {
  const db = await openDatasetDb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(record);
      tx.oncomplete = () => {
        db.close();
        resolve(true);
      };
      tx.onerror = () => {
        db.close();
        resolve(false);
      };
    } catch {
      db.close();
      resolve(false);
    }
  });
}

export async function getAllTrainingSamples(): Promise<TrainingSampleRecord[]> {
  const db = await openDatasetDb();
  if (!db) return [];
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => {
        db.close();
        const rows = (req.result as TrainingSampleRecord[]) ?? [];
        rows.sort((a, b) => a.timestamp - b.timestamp);
        resolve(rows);
      };
      req.onerror = () => {
        db.close();
        resolve([]);
      };
    } catch {
      db.close();
      resolve([]);
    }
  });
}

export async function getTrainingSampleCount(): Promise<number> {
  const db = await openDatasetDb();
  if (!db) return 0;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).count();
      req.onsuccess = () => {
        db.close();
        resolve(req.result ?? 0);
      };
      req.onerror = () => {
        db.close();
        resolve(0);
      };
    } catch {
      db.close();
      resolve(0);
    }
  });
}

export async function clearTrainingSamples(): Promise<boolean> {
  const db = await openDatasetDb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).clear();
      tx.oncomplete = () => {
        db.close();
        resolve(true);
      };
      tx.onerror = () => {
        db.close();
        resolve(false);
      };
    } catch {
      db.close();
      resolve(false);
    }
  });
}

export async function exportSamplesAsZip(): Promise<{
  blob: Blob;
  filename: string;
  count: number;
}> {
  const samples = await getAllTrainingSamples();
  const entries: ZipFileEntry[] = [];
  const annotations = [];

  for (const s of samples) {
    const beforePath = `images/${s.id}_before.jpg`;
    const afterPath = `images/${s.id}_after.jpg`;
    const beforeBuf = new Uint8Array(await s.beforeJpeg.arrayBuffer());
    const afterBuf = new Uint8Array(await s.afterJpeg.arrayBuffer());

    entries.push({ path: beforePath, data: beforeBuf });
    entries.push({ path: afterPath, data: afterBuf });

    const allTips =
      Array.isArray(s.allTipsOnBoard) && s.allTipsOnBoard.length > 0
        ? s.allTipsOnBoard
        : [s.correctedTip];
    const tipAccuracy: TipAccuracy = s.tipAccuracy ?? 'predicted_accepted';

    annotations.push({
      id: s.id,
      timestamp: s.timestamp,
      beforeImage: beforePath,
      afterImage: afterPath,
      canonicalSize: WARP_SIZE,
      predictedTip: s.predictedTip,
      predictedLabel: s.predictedLabel,
      correctedTip: s.correctedTip,
      correctedTipNorm: {
        x: Number((s.correctedTip.x / WARP_SIZE).toFixed(6)),
        y: Number((s.correctedTip.y / WARP_SIZE).toFixed(6)),
      },
      allTipsOnBoard: allTips,
      allTipsOnBoardNorm: allTips.map((pt) => ({
        x: Number((pt.x / WARP_SIZE).toFixed(6)),
        y: Number((pt.y / WARP_SIZE).toFixed(6)),
      })),
      tipAccuracy,
      correctedLabel: s.correctedLabel,
      wireDistanceMm: Number(s.wireDistanceMm.toFixed(2)),
      confidence: Number(s.confidence.toFixed(3)),
      parallaxDir: s.parallaxDir,
      perspectiveSkew: Number(s.perspectiveSkew.toFixed(4)),
      backend: s.backend,
    });
  }

  const manifest = JSON.stringify(
    {
      schema: 'dartvision-active-learning-v2',
      exportedAt: new Date().toISOString(),
      canonicalSize: WARP_SIZE,
      sampleCount: samples.length,
      samples: annotations,
    },
    null,
    2
  );
  entries.push({ path: 'annotations.json', data: new TextEncoder().encode(manifest) });

  const stamp = new Date().toISOString().slice(0, 10);
  return {
    blob: buildZipArchive(entries),
    filename: `dartvision-samples-${stamp}.zip`,
    count: samples.length,
  };
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
