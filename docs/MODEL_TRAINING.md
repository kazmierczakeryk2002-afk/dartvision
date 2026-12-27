# Trenowanie i eksport modelu ONNX dla DartVision (`OnnxDeepDartsBackend`)

DartVision działa w 100% lokalnie w przeglądarce (iPhone Safari + Android Chrome) i obsługuje dowolny lekki model keypointowy / detekcyjny **YOLOv8n / YOLO11n** wyeksportowany do **ONNX (`opset=12`, `imgsz=640`)**.

> **Ważne:** Repozytorium nie zawiera żadnych zaślepkowych ani losowych wag modelu. Jeśli plik `public/models/deepdarts.onnx` nie istnieje (i nie wgrano własnego `.onnx` w panelu diagnostycznym), aplikacja automatycznie korzysta z silnika **`HeuristicBackend` (High-Res 1080p)**.

---

## 1. Wymagany kontrakt modelu

| Parametr | Wartość |
|---|---|
| Rozmiar wejścia | `640 × 640`, RGB, NCHW `[1, 3, 640, 640]`, `float32` znormalizowane `[0..1]` |
| Układ wyjścia | YOLOv8/YOLO11 `[1, 9, N]` (lub `[1, N, 9]`, `4 + 5 klas`) |
| Opset ONNX | `12` (`dynamic=False`) |
| Kolejność klas | `0: cal_top`, `1: cal_right`, `2: cal_bottom`, `3: cal_left`, `4: dart_tip` |

- Klasa `4` (`dart_tip`) jest dopasowywana w **`fuseOnnxTipsWithDiffMask`** do maski różnicowej `after - before` z `dartTracker.ts` — dzięki temu poprzednie lotki na tarczy nie są dublowane.

---

## 2. Instalacja środowiska Python

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ultralytics onnx onnxslim
```

---

## 3. Przygotowanie zbioru `data.yaml` (DeepDarts + własne próbki z tarczy GOAT)

```yaml
path: ./datasets/dartvision
train: images/train
val: images/val

names:
  0: cal_top
  1: cal_right
  2: cal_bottom
  3: cal_left
  4: dart_tip
```

### Konwersja eksportu z aplikacji („Zbieraj próbki treningowe” → `.zip`)
Po rozpakowaniu pobranego pliku `dartvision-samples-*.zip` użyj poniższego skryptu, aby dołączyć własne poprawione klatki `after.jpg` (tarcza GOAT + płyta OSB + boczna lampka) jako etykiety `dart_tip` (klasa `4`):

```python
import json, pathlib, shutil

src = pathlib.Path("dartvision-samples")
out_img = pathlib.Path("datasets/dartvision/images/train")
out_lbl = pathlib.Path("datasets/dartvision/labels/train")
out_img.mkdir(parents=True, exist_ok=True)
out_lbl.mkdir(parents=True, exist_ok=True)

data = json.loads((src / "annotations.json").read_text(encoding="utf-8"))
for s in data["samples"]:
    img_name = s["afterImage"]  # np. images/<id>_after.jpg
    dst_name = pathlib.Path(img_name).name
    shutil.copy2(src / img_name, out_img / dst_name)
    # Znormalizowane współrzędne poprawionego grotu [0..1] w przestrzeni kanonicznej
    cx, cy = s["correctedTipNorm"]["x"], s["correctedTipNorm"]["y"]
    box_w, box_h = 0.032, 0.032  # ~14mm box wokół punktu grotu
    label_path = out_lbl / f"{pathlib.Path(dst_name).stem}.txt"
    label_path.write_text(f"4 {cx:.6f} {cy:.6f} {box_w:.6f} {box_h:.6f}\n")
print(f"Przekonwertowano {len(data['samples'])} próbek.")
```

---

## 4. Trening YOLO11n (lub YOLOv8n)

```bash
# Zalecany — najszybszy w przeglądarce (WebGPU / WASM SIMD)
yolo detect train model=yolo11n.pt data=data.yaml imgsz=640 epochs=100 batch=16 device=0

# Alternatywa YOLOv8n
yolo detect train model=yolov8n.pt data=data.yaml imgsz=640 epochs=100 batch=16 device=0
```

> Dla czarnych grotów na słabym świetle wyłącz nadmierne `hsv_v` lub zachowaj umiarkowaną augmentację ekspozycji (`hsv_v=0.45`) i dodaj `degrees=5`, `translate=0.05`, `fliplr=0.0` (nie odbijaj tarczy lustrzanie!).

---

## 5. Eksport do ONNX (`opset=12`)

```bash
yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=640 opset=12 simplify=True dynamic=False
```

---

## 6. Użycie w aplikacji DartVision

Masz 2 wygodne opcje:
1. **Lokalnie na telefonie (offline w IndexedDB):** otwórz zakładkę **Diagnostyka** → **Ustawienia CV** → **„Wgraj model .onnx”** i wskaż plik `best.onnx`. Model zapisze się lokalnie w `IndexedDB` i zadziała również offline w PWA.
2. **Na stałe w repozytorium / GitHub Pages:** skopiuj plik do:
   ```bash
   cp runs/detect/train/weights/best.onnx public/models/deepdarts.onnx
   ```
   i uruchom `npm run build` — aplikacja automatycznie go wykryje i załaduje w Web Workerze (`WebGPU` → fallback `WASM SIMD`).
