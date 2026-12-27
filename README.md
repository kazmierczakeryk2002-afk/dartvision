# DartVision — Auto-Scoring Dart Camera PWA (iPhone & Android)

**Live HTTPS App (GitHub Pages):** https://kazmierczakeryk2002-afk.github.io/dartvision/  
**Repository:** https://github.com/kazmierczakeryk2002-afk/dartvision

> **Dla innego AI / AI Handoff:** Ten plik zawiera pełną architekturę aplikacji, mapę plików, matematykę silnika Computer Vision, specyfikę fizycznego stanowiska użytkownika, listę rozwiązanych błędów (których nie wolno przywrócić), parametry strojenia oraz instrukcje testów i deployu. Możesz wkleić lub załączyć ten `README.md` na początku dowolnej sesji AI.

---

## 1. Cel projektu i realne warunki pracy

**DartVision** to mobilna aplikacja webowa (PWA, React + TypeScript + Vite, bez backendu — 100% przetwarzania lokalnie w przeglądarce) działająca na **iPhone (Safari)** i **Android (Chrome)** w stylu **Dart Counter / Winmau AutoDarts**.

### Realne środowisko użytkownika (ważne przy każdym strojeniu CV!)
- **Ustawienie kamery:** telefon na statywie ustawiony **z boku tarczy pod kątem 30°–50°** (nie na wprost).
- **Tarcza i otoczenie:** profesjonalna tarcza sizalowa **GOAT Everscore NXTLVL** zamontowana na drewnianej **płycie OSB**, z białymi napisami `GOAT` / `EVERSCORE` na czarnym ringu zewnętrznym (`r ≈ 190–215 mm`) oraz pomarańczowymi logotypami `NXTLVL`.
- **Oświetlenie:** często słabe światło wieczorne + boczna lampka rzucająca długie cienie lotek + ciągłe korekty auto-ekspozycji (AE) i balansu bieli (AWB) w iPhonie/Androidzie, gdy gracz porusza się w pokoju.
- **Drgania:** uderzenie lotki w tarczę na płycie OSB potrafi przesunąć obraz tarczy o `0.5–2.0 px`.
- **Lotki:** różne kształty i kolory, w tym **czarne matowe lotki i czarne groty (black coated steel points)**, które mają niski kontrast z ciemnym sizalem.
- **Tempo rzutu:** zmienne — od wolnego po bardzo szybkie (2–3 lotki rzucane szybko jedna po drugiej, bez czekania na aplikację).
- **Lektor głosowy:** polski syntezator mowy (`Web Speech API`) czytający punkty, sumę 3 lotek, ile zostało do końca (checkout) oraz imię kolejnego gracza po wyjęciu lotek.

---

## 2. Stack technologiczny

- **Frontend:** React 19, TypeScript 7 (`verbatimModuleSyntax: true`), Vite 8, `lucide-react`
- **Styling:** Czysty **Vanilla CSS** (`src/index.css`) — bez Tailwinda, responsywny mobile-first (`320–430 px`, zero poziomego scrolla), font `Plus Jakarta Sans` + `JetBrains Mono` (system fallback SF Pro / Roboto).
- **Computer Vision:** Własny silnik w czystym TypeScript (`Float32Array` / `Uint8Array` / `Canvas 2D`), zero ciężkich zewnętrznych bibliotek CV (brak OpenCV/WASM — błyskawiczny start na telefonie).
- **Testy:** Vitest 5 (`npm test`), `sharp` (ładowanie prawdziwych zdjęć tarczy do testów regresyjnych i audytu).
- **Hosting / PWA:** GitHub Pages (`.github/workflows/deploy-pages.yml`), Service Worker (`public/sw.js`), Web App Manifest (`public/manifest.webmanifest`). **HTTPS jest wymagany**, inaczej iOS/Android blokują `navigator.mediaDevices.getUserMedia`.

---

## 3. Mapa plików projektu

```text
dartvision/
├── index.html                        # Meta PWA, iOS viewport-fit=cover, fonty, rejestracja SW
├── vite.config.ts                    # base: './' (wymagane dla GitHub Pages pod /dartvision/)
├── public/
│   ├── manifest.webmanifest          # Manifest PWA ("Dodaj do ekranu głównego")
│   ├── sw.js                         # Service Worker — ZAWSZE podbij CACHE_NAME przy deployu!
│   └── icons/                        # icon-192.png, icon-512.png, apple-touch-icon.png
├── .github/workflows/
│   └── deploy-pages.yml              # Auto-build + deploy dist/ na GitHub Pages po pushu na main
└── src/
    ├── main.tsx                      # Entry point + rejestracja Service Workera
    ├── App.tsx                       # Router widoków (lobby / calibrate / match) + wspólna sesja kamery (gesture-safe)
    ├── index.css                     # Cały design system (Vanilla CSS, brak overflow-x na mobile)
    │
    ├── vision/                       # === SILNIK COMPUTER VISION ===
    │   ├── boardGeometry.ts          # Oficjalne wymiary BDO/WDF/PDC w mm, przestrzeń 440×440 (1 px = 1 mm), punktacja
    │   ├── homography.ts             # 4-punktowa homografia DLT + wektor paralaksy 3D (+grad(w)) + warp RGB
    │   ├── autoDetectBoard.ts        # Auto-kalibracja tarczy bez klikania (filtr crimson/emerald, bull, 72 promienie, 20 sektorów)
    │   ├── shadowInvariant.ts        # Wyrównanie ±2px (Huber), normalizacja 8×8, 4-kanałowa fuzja + filtr cienia + czarne groty
    │   ├── tipLocator.ts             # Wielolotkowa klasteryzacja (1–3 lotki), PCA, taper+paralaksa 3D, ray-tracer czarnych grotów
    │   ├── dartTracker.ts            # Maszyna stanów real-time (30fps), auto-pullout, synchronizacja z Cofnij/Fura
    │   ├── acousticAssist.ts         # Opcjonalna asysta mikrofonu (Web Audio API — stuknięcie w sizal)
    │   ├── simulator.ts              # Fizyczny symulator 3D ze statywu z boku + cienie lampki + 7 presetów lotek (w tym Czarne groty)
    │   ├── vision.test.ts            # Testy jednostkowe i regresyjne CV (10 testów, w tym prawdziwe zdjęcie GOAT i czarne groty)
    │   └── audit.test.ts             # Pełny audyt 26 scenariuszy × 4 rzuty = 104 rzuty (kąty, światła, cienie, kolory lotek, GOAT)
    │
    ├── game/                         # === LOGIKA GRY (501/301) I GŁOS ===
    │   ├── gameEngine.ts             # 501/301, Double/Straight Out, bust (fura), legi, historia, undoStack, średnia 3-lotkowa
    │   ├── gameEngine.test.ts        # Testy logiki gry (4 testy)
    │   ├── checkoutTable.ts          # Podpowiedzi checkoutów (finishy) dla 1–3 lotek
    │   └── voiceCaller.ts            # Polski lektor głosowy (tryby: Pełny / Tylko suma 3 lotek / Cisza) + efekty dźwiękowe WebAudio
    │
    ├── components/                   # === INTERFEJS UŻYTKOWNIKA ===
    │   ├── SetupLobby.tsx            # Wybór graczy, nazw, kolorów, 501/301, Double Out, liczba legów, zapis w localStorage
    │   ├── CalibrationView.tsx       # Podgląd kamery + automatyczna kalibracja + opcjonalne 4-punktowe dociągnięcie z lupą 4×
    │   ├── LiveMatchView.tsx         # Tablica wyników DartCounter, pętla kamery ~30fps, diagnostyka CV, symulator 3D, klawiatura
    │   ├── InteractiveDartboard.tsx  # Klikalna tarcza SVG do ręcznego dodawania/poprawy rzutów
    │   └── DartKeypad.tsx            # Szybka klawiatura S/D/T/Bull/Miss do ręcznej korekty pojedynczej lotki
    │
    └── utils/
        ├── camera.ts                 # Start tylnej kamery (fallbacki dla Androida portrait + iOS), Wake Lock, latarka
        └── storage.ts                # Zapis/odczyt kalibracji tarczy i listy graczy w localStorage
```

---

## 4. Architektura silnika Computer Vision (6 warstw)

### Warstwa 0: Przestrzeń kanoniczna `440 × 440` (`boardGeometry.ts`, `homography.ts`)
- Każda klatka z kamery (`640 × H`) jest prostowana przez 4-punktową homografię rzutową do obrazu **`440 × 440` (`WARP_CENTER = 220`)**, gdzie **`1 px = 1 mm`** na płaszczyźnie tarczy.
- Oficjalne promienie BDO/WDF/PDC:
  - Inner Bull: `6.35 mm`, Outer Bull: `15.9 mm`
  - Treble: `99.0 – 107.0 mm`
  - Double: `162.0 – 170.0 mm`
- Kolejność 20 sektorów zgodnie z ruchem wskazówek zegara od góry: `[20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]`.
- **Kluczowa geometria 3D dla statywu z boku:** Z 3. wiersza homografii (`h6, h7`) wyznaczany jest dokładny wektor **`parallaxDir = +grad(w)`** (wskazujący kierunek, w którym wystające piórko lotki pochyla się na wyprostowanym obrazie — zawsze w stronę dalszej krawędzi tarczy) oraz `perspectiveSkew`.

### Warstwa 1: Automatyczna kalibracja tarczy (`autoDetectBoard.ts`)
- Uruchamia się automatycznie zaraz po otwarciu kamery (użytkownik może dodatkowo dociągnąć 4 punkty z lupą 4×, ale nie musi).
- Ścisły klasyfikator czerwieni/zieleni sizalowej (odrzuca drewno OSB i pomarańczowe logotypy `NXTLVL`).
- Lokalizacja środka (Bullseye) → 72 promienie szukające granicy `[czerwony/zielony Double → matowo-czarny surround]` → 2-harmoniczne dopasowanie elipsy perspektywicznej → optymalizacja obrotu na podstawie 20 sektorów (Czarny/Kremowy).

### Warstwa 2: Subpikselowe wyrównanie drgań `±2 px` (`alignFrameToRef` w `shadowInvariant.ts`)
- Przed różnicowaniem klatek wykonywana jest szybka rejestracja translacji `(dx, dy)` w siatce `[-2, +2] px` z paraboliczną interpolacją subpikselową na próbkowanych punktach wewnątrz strefy punktowej (`r <= 166 mm`).
- **Ograniczenie Hubera (`min(|d|, 24)`):** nowo wbita lotka (< 4% próbki) nie jest w stanie „ściągnąć” wyrównania, natomiast przesunięcie całej tarczy o `0.5–2 px` po uderzeniu w płytę OSB jest kasowane w `< 0.5 ms`.

### Warstwa 3: Normalizacja oświetlenia 8×8 + 4-kanałowy filtr cienia (`shadowInvariant.ts`)
1. **Lokalna normalizacja ekspozycji i AWB (siatka 8×8 kafelków `55×55 mm`):** mediana R/G/B na każdym kafelku (mieszana 72% lokalnie + 28% globalnie) usuwa nierówny cień osoby w pokoju oraz zmiany balansu bieli iPhone'a bez wymazywania wąskiej lotki (~6 mm).
2. **4 komplementarne sygnały (`analyzeDartDifference`):**
   - **Horprasert `alpha` + `CD` (chromaticity distortion):** cień bocznej lampki ściemnia piksel wzdłuż promienia `alpha * refRGB` (`alpha ∈ [0.24, 0.95]`, niskie `CD`) i jest odrzucany do `shadowMask`.
   - **Lokalne 5×5 NCC (Normalized Cross-Correlation):** matematycznie niezmiennicze względem dowolnego liniowego cienia `I_curr = a * I_ref + b`.
   - **Znormalizowana innowacja gradientu Sobela (`gxC / alpha - gxR`):** kasuje multiplikatywne przyciemnienie krawędzi przez cień.
   - **Głęboka nieprzezroczysta okluzja (`deepOcclusionScore`):** wykrywa czarne matowe lotki i czarne groty na kremowym/czerwonym/zielonym sizalu.
3. **Tłumienie statycznych napisów obrzeża (`r > 174 mm`):** wysokogradientowe białe napisy `GOAT`/`EVERSCORE` nie generują fałszywych detekcji `MISS`, podczas gdy wystające piórka na matowym czarnym surroundzie są w pełni zachowane.

### Warstwa 4: Wielolotkowa detekcja i lokalizacja grotu (`tipLocator.ts`)
- `locateDartsInFrame(analysis, options, maxDarts = 3)` wykrywa **1 do 3 osobnych lotek jednocześnie** w tej samej klatce — szybki gracz może rzucać lotka za lotką bez czekania na aplikację.
- **Twarde ograniczenia fizyczne:** długość rzutowana lotki `10–176 mm`, ciągłość przekrojów wzdłuż osi (`>= 8/16` plastrów), odrzucanie słabych szumów (`confidence < 0.52`, a dla `MISS < 0.64`).
- **Rozróżnianie grot vs piórko:** fuzja 4 wskazówek: zwężenie szerokości (taper), wnętrze tarczy vs surround, **wektor paralaksy 3D (`parallaxDir`)**, gęstość masy.
- **Segmentowe śledzenie osi:** odrzuca oderwane pojedyncze piksele szumu na pustym sizalu przed grotem, zachowując poprawne połączenie `piórko → czarny shaft → barrel → grot`.

### Warstwa 5: Dedykowany tryb **Czarne groty (`blackPointsMode`)** (`shadowInvariant.ts`, `tipLocator.ts`)
Domyślnie włączony (`Tryb czarnych grotów` w ustawieniach CV):
1. **Ochrona cienkich czarnych grotów przed filtrem cienia (`isSharpBlackNeedle`):** cienki 2-pikselowy czarny grot po interpolacji dwuliniowej miewa `alpha ~ 0.25–0.44`; wysoki skok NCC/Sobela chroni go przed zjedzeniem przez `shadowMask`.
2. **Etap 5A — 1D Ray-Tracer ciemnego rowka wzdłuż osi barrela:** mając wyznaczoną oś barrela `(refUx, refUy)` (dokładność `< 1.5°`), silnik kroczy co `1 mm` przed wykrytym przodem i porównuje wąski środek `[-1, 0, +1 px]` z czystym sizalem po bokach `±5 px`. Wymaga głębokiej czerni (`alpha < 0.36`, `troughDepth > 12`) i pomija jasne srebrne groty (`!frontIsBrightSilver`), dzięki czemu **nie goni cienia rzuconego przed srebrną lotkę**, a dokładnie śledzi czarny grot na kremowym/czerwonym/zielonym sizalu.
3. **Etap 5B — Kompensacja czarnego grotu na czarnym sizalu (np. pola 20, 18, 13, 10, 2, 3, 7, 8, 14, 12):** gdy matowo-czarny grot wbija się w matowo-czarny sizal (kontrast ~0), detekcja zatrzymuje się na **tępym nosie barrela** (`frontNoseWidth >= 4.4 px`) przed ciemnym sizalem (`refL < 0.44 * meanLuma`). Wtedy silnik projektuje fizycznie oczekiwaną długość grotu (`~21%` widocznej długości lotki) wzdłuż osi i **natychmiast zatrzymuje się na granicy jasnego pola/drutu**, jeśli nie widać na nim ciemnego rowka grotu.

### Warstwa 6: Maszyna stanów i auto-przeskok po wyjęciu lotek (`dartTracker.ts`, `LiveMatchView.tsx`)
- Pętla kamery pracuje adaptacyjnie w **~30 kl./s** (`Math.max(14, 33 - elapsed)`).
- Szybkie przejście: `MOTION` → **2 spokojne klatki** (~66 ms) → `STABILIZING` (**3–6 klatek** = ~100–200 ms) → `evaluateSettledFrame`.
- **Auto-pullout (`checkPulloutOnly`):** sprawdza czy w strefie punktowej (`r <= 174 mm`) jest **0 wykrytych lotek** (`locateDartsInFrame === 0`) oraz wysokie podobieństwo `boardSimilarity` do pustej tarczy (po wyrównaniu drgań ±2px i normalizacji 8×8). W stanie `WAIT_PULLOUT` co ~18 spokojnych klatek (~0.6 s) wykonuje dodatkowe sprawdzenie, więc aplikacja nie zacina się na „Wyjmij lotki z tarczy”.
- **Ścisła synchronizacja (`syncWithTurnState`):** kliknięcie **Cofnij**, **Pudło**, ręczna edycja, **Fura** lub wygrany leg natychmiast synchronizują `DartVisionTracker` ze stanem meczu.

---

## 5. Najważniejsze parametry strojenia (ściągawka dla AI)

| Co chcesz zmienić | Plik | Symbol / Miejsce |
|---|---|---|
| Czułość / siła filtra cienia / czarne groty / liczba klatek stackingu | `src/vision/shadowInvariant.ts` | `buildAutoCalibratedConfig`, `DEFAULT_DETECTION_CONFIG` |
| Zakres kompensacji drgań ściany/statywu (`±2 px`) | `src/vision/shadowInvariant.ts` | `alignFrameToRef` |
| Tłumienie napisów zewnętrznych (`r > 174 mm`) | `src/vision/shadowInvariant.ts` | `SCORING_ROI_MASK`, `analyzeDartDifference` |
| Limity długości lotki, próg pewności, filtr `MISS` | `src/vision/tipLocator.ts` | `analyzeSingleDartCluster` (Guard B/C/D) |
| Śledzenie czarnych grotów (ciemny rowek + czarny sizal) | `src/vision/tipLocator.ts` | Etap 5 w `analyzeSingleDartCluster` |
| Łączenie fragmentów piórko+barrel vs separacja 2 szybkich lotek | `src/vision/tipLocator.ts` | `clusterDartComponents` |
| Tempo reakcji (spokojne klatki, cooldown, watchdog) | `src/vision/dartTracker.ts` | `processCanonicalFrame`, `evaluateSettledFrame` |
| Warunki wykrycia wyjęcia lotek i auto-zmiany gracza | `src/vision/dartTracker.ts` | `checkPulloutOnly` |
| Prędkość pętli kamery i logika UI meczu | `src/components/LiveMatchView.tsx` | `useEffect` (MODE A), `onPulloutDetected`, `handleUndo` |
| Auto-detekcja okręgu i sektorów tarczy | `src/vision/autoDetectBoard.ts` | `autoDetectDartboard` |
| Start kamery na Androidzie / iOS | `src/utils/camera.ts` | `startRearCamera`, `attachStreamToVideo` |

---

## 6. Rozwiązane błędy krytyczne (UWAGA — nie wprowadzaj regresji!)

1. **Znak paralaksy 3D (`homography.ts`):** kierunek lotki od grotu do piórka to **`+grad(w)`**, NIE `-grad(w)`. Odwrócenie znaku zamienia grot z piórkiem na statywie z boku!
2. **Szerokie piórko a PCA (`tipLocator.ts`):** standardowe szerokie piórko może mieć lokalną oś PCA prostopadłą do lotki (`elongation < 1.65`). Nigdy nie filtruj łączenia fragmentów `piórko ↔ barrel` prostopadłością do lokalnej osi PCA samego piórka!
3. **Reset trackera przy re-renderze Reacta (`App.tsx`, `LiveMatchView.tsx`):** `DartVisionTracker` musi być tworzony raz na tryb (`[mode]`), a callbacki meczu przekazywane przez `ref` — inaczej po 1. lotce resetuje klatkę referencyjną.
4. **Uprawnienia kamery na Androidzie (`App.tsx`, `camera.ts`):** `getUserMedia` MUSI być wywołane bezpośrednio w handlerze kliknięcia użytkownika (`onClick`), bez rygorystycznych ograniczeń `min: 640` / `max: 30fps` (które w trybie pionowym na Androidzie rzucają `OverconstrainedError` lub blokują prompt).
5. **Cień rzucony przed srebrny grot (`tipLocator.ts`):** ray-tracer czarnych grotów (Etap 5) musi sprawdzać `!frontIsBrightSilver` oraz surowy próg nieprzezroczystości (`alpha < 0.36`), inaczej przy lampce z tyłu/boku (cień 180°) pogoni cień przed srebrnym grotem.
6. **Cache PWA na telefonie (`public/sw.js`):** po każdej zmianie produkcyjnej podbij `CACHE_NAME` (np. `dartvision-v6`), żeby iOS Safari i Android Chrome odświeżyły paczkę JS.

---

## 7. Uruchomienie, testy i deploy

```bash
# Instalacja zależności
npm install

# Uruchomienie lokalne (dev)
npm run dev

# Pełna bateria testów + 104-rzutowy audyt CV (kąty 3D, światła, cienie, czarne groty, zdjęcie GOAT)
npm test

# Sprawdzenie typów TypeScript + build produkcyjny
npm run build

# Linter
npm run lint
```

### Deploy na GitHub Pages
Każdy `git push origin main` automatycznie uruchamia workflow `.github/workflows/deploy-pages.yml` i publikuje `dist/` pod adresem:
https://kazmierczakeryk2002-afk.github.io/dartvision/

---

## 8. Jak uruchomić aplikację na telefonie (iPhone / Android)

1. Otwórz **https://kazmierczakeryk2002-afk.github.io/dartvision/** w **Safari (iPhone)** lub **Chrome (Android)**.
2. *(Opcjonalnie — jak natywna apka)*:
   - **iPhone:** ikona Udostępnij → **Dodaj do ekranu początkowego**.
   - **Android:** menu ⋮ → **Dodaj do ekranu głównego / Zainstaluj aplikację**.
3. Ustaw telefon na statywie z boku tarczy (cała tarcza widoczna w kadrze), dodaj graczy i kliknij **Rozpocznij z kamerą** → zezwól na dostęp do kamery.
4. Tarcza skalibruje się automatycznie (w razie potrzeby dociągnij 4 punkty z lupą 4×), kliknij **Zacznij mecz** i rzucaj swoim tempem.

---

## 9. Gotowy prompt do wklejenia w innym AI

```text
Pomóż mi rozwinąć/poprawić moją aplikację DartVision (PWA do automatycznego liczenia punktów w darta z kamery telefonu na statywie z boku).
W załączniku / poniżej masz pełny plik README.md z architekturą, mapą plików, opisem silnika CV (w tym trybu czarnych grotów) oraz listą znanych pułapek.
Repozytorium: https://github.com/kazmierczakeryk2002-afk/dartvision
Moje zadanie teraz to: [TU WPISZ CO CHCESZ ZMIENIĆ]
```
