/**
 * Offline IndexedDB storage for a user-supplied DeepDarts/YOLO `.onnx` model
 * plus safe loader for an optional bundled `./models/deepdarts.onnx`.
 * Never generates stub or random weights.
 */

const DB_NAME = 'dartvision-models-v1';
const STORE_NAME = 'models';
const MODEL_KEY = 'deepdarts-onnx';

export interface StoredOnnxModel {
  name: string;
  buffer: ArrayBuffer;
  updatedAt: number;
}

function openModelDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function saveUserOnnxModel(name: string, buffer: ArrayBuffer): Promise<boolean> {
  const db = await openModelDb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const record: StoredOnnxModel = {
        name,
        buffer: buffer.slice(0),
        updatedAt: Date.now(),
      };
      store.put(record, MODEL_KEY);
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

export async function loadUserOnnxModel(): Promise<StoredOnnxModel | null> {
  const db = await openModelDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.get(MODEL_KEY);
      req.onsuccess = () => {
        db.close();
        const val = req.result as StoredOnnxModel | undefined;
        if (val && val.buffer instanceof ArrayBuffer && val.buffer.byteLength > 1024) {
          resolve(val);
        } else {
          resolve(null);
        }
      };
      req.onerror = () => {
        db.close();
        resolve(null);
      };
    } catch {
      db.close();
      resolve(null);
    }
  });
}

export async function deleteUserOnnxModel(): Promise<boolean> {
  const db = await openModelDb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(MODEL_KEY);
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

export async function fetchBundledOnnxModel(
  relativeUrl = './models/deepdarts.onnx'
): Promise<{ name: string; buffer: ArrayBuffer } | null> {
  if (typeof fetch === 'undefined') return null;
  try {
    const res = await fetch(relativeUrl, { cache: 'no-cache' });
    if (!res.ok) return null;
    const contentType = res.headers.get('content-type') ?? '';
    // Guard against GitHub Pages SPA 404 returning HTML
    if (contentType.includes('text/html')) return null;
    const buffer = await res.arrayBuffer();
    if (buffer.byteLength <= 1024) return null;
    return { name: 'deepdarts.onnx (wbudowany)', buffer };
  } catch {
    return null;
  }
}
