# DartVision — Licznik Darta z Kamery (iPhone & Android PWA)

Aplikacja webowa (PWA) do automatycznego zliczania punktów w darta z kamery telefonu ustawionego na statywie (z przodu lub z boku tarczy 30°–50°).

**Link na telefon (HTTPS):** `https://kazmierczakeryk2002-afk.github.io/dartvision/`

## Najważniejsze funkcje
- **Wielosystemowy silnik wizyjny odporny na cienie bocznej lampki i słabe światło**:
  - 4-punktowa homografia perspektywiczna + model paralaksy 3D dla statywu z boku tarczy
  - Temporal Frame Stacking (6–12 klatek) redukujący szum ISO w ciemnych pokojach
  - 4-kanałowy filtr cienia (Horprasert jasność + chromatyczność, lokalne 5×5 NCC, znormalizowany gradient Sobela $1/\alpha$, detekcja nieprzezroczystych matowo czarnych lotek i refleksów)
  - 1-kliknięciowa kalibracja warunków (**Kalibruj warunki (Światło / Cień)**)
  - Automatyczne wykrywanie wyjęcia lotek i zmiana tury
- **Tryb gry 501 / 301 (Double Out / Straight Out)** w stylu Dart Counter:
  - Dodawanie 1–8 graczy, własne nazwy i kolory, pamięć ostatnich graczy
  - Polski lektor głosowy (czyta pojedyncze lotki + sumę 3 lotek, ile zostało i czyja kolej)
  - Podpowiedzi Checkoutu, statystyki (średnia 3-lotkowa, max, 100+, 180)
  - Interaktywna tarcza + szybka klawiatura S/D/T do błyskawicznej korekty

## Instalacja na telefonie
- **iPhone (Safari):** otwórz link → kliknij **Udostępnij** → **Do ekranu początkowego** → **Dodaj**.
- **Android (Chrome):** otwórz link → menu (trzy kropki) → **Zainstaluj aplikację**.
