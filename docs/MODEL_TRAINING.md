# Trenowanie i eksport modelu ONNX dla DartVision (`OnnxDeepDartsBackend`)

DartVision działa w 100% lokalnie w przeglądarce (iPhone Safari + Android Chrome) i obsługuje własny model **YOLO11n** wyeksportowany do **ONNX (`opset=12`, `imgsz=640`)**.

> **Ważne:** Repozytorium nie zawiera żadnych zaślepkowych ani losowych wag modelu. Jeśli plik `public/models/deepdarts.onnx` nie istnieje (i nie wgrano własnego `.onnx` w panelu diagnostycznym), aplikacja automatycznie korzysta z silnika **`HeuristicBackend` (High-Res 1080p)**.

---

## 1. Najszybsza droga: gotowy notatnik Google Colab

Użyj gotowego, samowystarczalnego pipeline’u w repozytorium:
- **Notatnik Google Colab:** [`scripts/DartVision_Train_Colab.ipynb`](../scripts/DartVision_Train_Colab.ipynb)
- **Skrypt Python (CLI / lokalne GPU):** [`scripts/train_dartvision_onnx.py`](../scripts/train_dartvision_onnx.py)

Co robi notatnik krok po kroku:
1. Instaluje `ultralytics`, `onnx`, `onnxslim`, `onnxruntime`, `albumentations`, `opencv-python-headless`.
2. Prostuje surowe zdjęcia ze zbioru DeepDarts funkcją `warp_deepdarts_to_canonical(...)` do **identycznej przestrzeni kanonicznej jak `src/vision/boardGeometry.ts` i `src/vision/homography.ts`** (`640 × 640`, zewnętrzny okrąg Double o promieniu `170 / 440` szerokości obrazu, sektor 20 na górze, kotwice `5|20`, `13|6`, `17|3`, `8|11`).
3. Konwertuje archiwum `dartvision-samples-*.zip` wyeksportowane z aplikacji (podział `85/15` train/val, opcjonalne powtórzenie `repeat_factor=3` przy fine-tuningu).
4. Generuje realistyczne **augmentacje oświetleniowe** (kierunkowe cienie wielokątne z bocznej lampki, liniowy gradient jasności, wieczorny półmrok + szum Poisson/Gauss, przesunięcie AWB i lekkie rozmycie ruchu/drgań OSB), **bez odbić lustrzanych** (`fliplr=0.0`, `flipud=0.0`).
5. Trenuje `yolo11n.pt` (`epochs=80` baza / `epochs=40` fine-tuning, `degrees=4`, `translate=0.04`), eksportuje `deepdarts.onnx` (`opset=12`, `simplify=True`, `dynamic=False`), weryfikuje kształt wyjścia `[1, 9, N]` w `onnxruntime` i udostępnia plik do pobrania.

---

## 2. Wymagany kontrakt modelu

| Parametr | Wartość |
|---|---|
| Rozmiar wejścia | `640 × 640`, RGB, NCHW `[1, 3, 640, 640]`, `float32` znormalizowane `[0..1]` |
| Układ wyjścia | YOLO11 / YOLOv8 `[1, 9, N]` (lub `[1, N, 9]`, `4 + 5 klas`) |
| Opset ONNX | `12` (`dynamic=False`, `simplify=True`) |
| Kolejność klas | `0: cal_top`, `1: cal_right`, `2: cal_bottom`, `3: cal_left`, `4: dart_tip` |

- W trybie hybrydowym (`fuseOnnxTipsWithDiffMask` w `src/vision/detectorBackend.ts`):
  - detekcje ONNX bliżej niż `< 9.5 mm` od poprzednio zaliczonej lotki z `knownTipsInTurn` są pomijane (nie dublują wcześniejszych rzutów),
  - nowe detekcje są weryfikowane maską różnicową w promieniu `15 mm` wokół grotu **oraz** (dla czarnych grotów wbitych w czarne pole przy `box.confidence >= 0.45`) wzdłuż korytarza barrela/piórka `10–45 mm` w kierunku `+parallaxDir` (`±7 mm`).

---

## 3. Nowy format eksportu próbek (`dartvision-active-learning-v2`)

Podczas zbierania danych w zakładce **Diagnostyka** dostępne są dwa przyciski:
- **„Zapisz poprawny rzut”** — zapisuje pozytywną próbkę z `tipAccuracy: 'predicted_accepted'`.
- **„Wskaż dokładny grot”** — pozwala stuknąć dokładne miejsce wbicia grotu na wyprostowanym podglądzie `440×440` i zapisuje próbkę z `tipAccuracy: 'exact_verified'`.

Poprawki wykonane przez `DartKeypad` lub `InteractiveDartboard` zapisują się jako `tipAccuracy: 'keypad_approx'` (przybliżony środek sektora) i są **domyślnie pomijane** przez konwerter, żeby nie obniżać precyzji modelu.

Każdy rekord w `annotations.json` zawiera:

| Pole | Znaczenie |
|---|---|
| `allTipsOnBoard` / `allTipsOnBoardNorm` | Lista **wszystkich** lotek fizycznie widocznych na klatce `after.jpg` (poprzednie lotki z tury + bieżąca lotka), dzięki czemu przy 2. i 3. rzucie sieć nie uczy się traktować wcześniejszych lotek jako tła. |
| `tipAccuracy` | `'exact_verified'` \| `'predicted_accepted'` \| `'keypad_approx'` |
| `correctedTip` / `correctedTipNorm` | Współrzędne ostatniej/poprawianej lotki (fallback dla starszych archiwów `v1`). |
| `parallaxDir`, `perspectiveSkew` | Geometria ustawienia statywu w chwili rzutu. |

Konwerter zapisuje etykiety klasy `4` (`dart_tip`) jako ramki **`0.05 × 0.05`** (stabilniejszy gradient niż `0.032`).

---

## 4. Uruchomienie lokalne (CLI bez Colaba)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ultralytics onnx onnxslim onnxruntime albumentations opencv-python-headless

# Konwersja próbek z aplikacji + augmentacje + trening + eksport + weryfikacja ONNX:
python3 scripts/train_dartvision_onnx.py \
  --mode full \
  --dataset-root datasets/dartvision \
  --zip-path dartvision-samples-2026-12-28.zip \
  --base-weights yolo11n.pt \
  --epochs 40 \
  --repeat-factor 3 \
  --aug-copies 2 \
  --onnx-out deepdarts.onnx

# Sama weryfikacja gotowego pliku ONNX:
python3 scripts/train_dartvision_onnx.py --mode verify --onnx-out deepdarts.onnx
```

---

## 5. Użycie gotowego `deepdarts.onnx` w aplikacji DartVision

1. **Lokalnie na telefonie (offline w IndexedDB):** otwórz **Diagnostyka** → **Ustawienia CV** → **„Wgraj model .onnx”** i wskaż plik `deepdarts.onnx`. Model zapisze się lokalnie w `IndexedDB` i zadziała offline w PWA.
2. **Na stałe w repozytorium / GitHub Pages:** skopiuj plik do:
   ```bash
   cp deepdarts.onnx public/models/deepdarts.onnx
   ```
   i uruchom `npm run build` — aplikacja automatycznie go wykryje i załaduje w Web Workerze (`WebGPU` → fallback `WASM SIMD`).
