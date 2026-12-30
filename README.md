# FFT-Lineæriseringslab v8

**Interaktivt Python 3 / Tkinter-laboratorium for funksjonslineærisering ($f(x) = (f(x) + g(x)) - g(x)$), gjetting av $g(x)$ fra linearitetsgapet, kompleks FFT og eksakt modulær NTT/CRT, naturbilde-dekomponering, tapsfri tekstrekonstruksjon og felles bilde/tekst-koding med både eksakte, vanskelige og matematisk umulige scenarier.**

Programmet kjører rett ut av boksen med ren Python 3-standardbibliotek (`tkinter`, `math`, `zlib`, `ast` — null krav om `pip install`; valgfri `Pillow` gir i tillegg støtte for JPG/BMP/WEBP). Alle fire brukergrensesnitt-temaer oppfyller **WCAG 2.1 AAA**-kontrast ($\ge 7:1$) med Okabe-Ito-inspirerte, fargeblind-sikre kurver, garantert synlige vertikale rullegardiner i alle paneler, auto-brytende verktøylinjer (`WrapBar`) og fullt dimensjonerte nedtrekksmenyer.

> **Vitenskapelig rapport (PDF):** [IEEE Paper - Additive Linearization Before FFT and CRT.pdf](IEEE%20Paper%20-%20Additive%20Linearization%20Before%20FFT%20and%20CRT.pdf) — komplett IEEE-rapport med teoretisk rammeverk, eksperimentelle resultater, tabeller og referanser.

---

## Innholdsfortegnelse

1. [Fane 1: Tidsdomene & +g(x) - g(x)](#fane-1-tidsdomene--gx---gx)
2. [Fane 2: FFT & Modulær NTT/CRT](#fane-2-fft--modulær-nttcrt)
3. [Fane 3: Gjett g(x) fra linearitetsgapet](#fane-3-gjett-gx-fra-linearitetsgapet)
4. [Fane 4: 2D Jensen-gap & Benchmark av alle 8 par](#fane-4-2d-jensen-gap--benchmark-av-alle-8-par)
5. [Fane 5: Naturbilder (1D-profil, FFT, 2D-dekomponering & WCAG-kontrast)](#fane-5-naturbilder-1d-profil-fft-2d-dekomponering--wcag-kontrast)
6. [Fane 6: Tekst & g(x)-rekonstruksjon](#fane-6-tekst--gx-rekonstruksjon)
7. [Fane 7: Modus f(x) + Bilde → g(x) = Tekst (Eksakt, Vanskelig & Umulig)](#fane-7-modus-fx--bilde--gx--tekst-eksakt-vanskelig--umulig)
8. [WCAG AAA-temaer & Universell utforming](#wcag-aaa-temaer--universell-utforming)
9. [Prosjektstruktur](#prosjektstruktur)
10. [Kjøring og tester](#kjøring-og-tester)

---

## Fane 1: Tidsdomene & +g(x) - g(x)

Kjernen i laboratoriet er identiteten:

$$h(x) = f(x) + \alpha \cdot g(x), \qquad \mathrm{FFT}(f) = \mathrm{FFT}(h) - \mathrm{FFT}(\alpha \cdot g), \qquad f_{\text{rek}} = \mathrm{IFFT}\!\big(\mathrm{FFT}(h) - \mathrm{FFT}(\alpha \cdot g)\big)$$

I hovedvisningen velger du ett av 8 kuraterte par $(f(x), g(x))$ eller skriver inn egne matematiske formler via en sikker AST-evaluator (uten `eval()`). KPI-kortene øverst oppdateres i sanntid med lineæritet $R^2$, linearitetsgap RMS, maksimal FFT/IFFT-feil og eksakt modulær NTT/CRT-feil.

### Par 1: Kvadratisk parabel ($\alpha = 1.00$ — full lineærisering)
![Fane 1: Tidsdomene med kvadratisk parabel og full lineærisering](docs/screenshots/01_tid_parabel.png)

### Interaktiv $\alpha$-glidebryter ($\alpha = 0.50$), gap-definisjoner og snarveier
Dra $\alpha$ fra `0.00` til `1.50` for å se kurven rette seg gradvis ut mens FFT- og NTT/CRT-feilen holder seg på null. Venstre kontrollpanel har egen vertikal rullegardin som også gir tilgang til tre definisjoner av linearitetsgapet (minste kvadraters linje, sekantlinje, proporsjonalitet $L(x) = ax$) samt snarveier til alle moduser.

![Fane 1: Interaktiv alpha-glidebryter og bunnen av venstre kontrollpanel](docs/screenshots/02_tid_alpha_slider.png)

---

## Fane 2: FFT & Modulær NTT/CRT

Viser spektral verifikasjon av $\mathrm{FFT}(f) = \mathrm{FFT}(h) - \mathrm{FFT}(\alpha g)$ med egen iterativ Radix-2 Cooley-Tukey FFT/IFFT og en eksakt heltalls **Number Theoretic Transform (NTT)** kombinert med det **kinesiske restteoremet (CRT)** over de to store primtallene $p_1 = 998244353$ og $p_2 = 1004535809$ (primitiv rot $r = 3$, skaleringsfaktor $S = 1000$).

### Lineært magnitudespekter og eksakt NTT/CRT-verifikasjon (`Par 4: To-frekvens harmonisk bølge`)
![Fane 2: Lineært FFT-spekter, identitetsfeil og NTT/CRT-verifikasjon](docs/screenshots/03_fft_crt_lineaer.png)

### Logaritmisk skala i dB (`Par 6: Lorentz-topp`)
![Fane 2: Logaritmisk FFT-spekter i dB på Lorentz-topp](docs/screenshots/04_fft_crt_log_db.png)

---

## Fane 3: Gjett g(x) fra linearitetsgapet

Gitt kun den ikke-lineære funksjonen $f(x)$ beregner programmet linearitetsgapet $\Delta(x) = L_{\text{ref}}(x) - f(x)$ og kjører **4 uavhengige gjettemekanismer** for å finne en kompenserende funksjon $\hat{g}(x)$:

1. **OMP Symbolsk Ordbok (mod $L$):** Projiserer gap og kandidatatomer ortogonalt på $\mathrm{span}\{1, x\}$ og bruker eksakt 2-atoms Gram-søk + Beam-OMP for å finne den enkleste symbolske formelen.
2. **Eksakt $\Delta^2$-integrator:** Dobbel-integrerer negativ diskret krumning $-\Delta^2 f$ slik at $\Delta^2(f + \hat{g}) = 0$ eksakt for enhver funksjon.
3. **Spektral FFT-topp-gjetter:** Hann-vinduet FFT kombinert med gyllent snitt-finjustering av kontinuerlige frekvenser $\omega$.
4. **Polynom- & krumningsgjetter:** Velger laveste polynomgrad (opptil grad 5) som nuller ut krumningen.

Du kan sammenligne alle metodene i søylediagrammet, lese steg-for-steg-loggen og trykke **«Bruk valgt g_hat(x) i FFT»** for å sende gjetningen direkte tilbake til hovedanalysen.

### Gjetting på ikke-glatt hybridfunksjon (`Par 8: Tanh + absoluttverdi (knekk)`)
![Fane 3: Gjett g(x) fra linearitetsgapet på Par 8 Tanh + absoluttverdi](docs/screenshots/05_gjett_g_hybrid.png)

---

## Fane 4: 2D Jensen-gap & Benchmark av alle 8 par

Beregner den todimensjonale **Jensen-defektmatrisen** $J_y(x_i, x_j) = y\!\left(\tfrac{x_i+x_j}{2}\right) - \tfrac{1}{2}\big(y(x_i) + y(x_j)\big)$ før og etter $+g(x)$, og lar deg kjøre automatisk $g(x)$-gjetting og FFT-verifikasjon på alle 8 kuraterte par samtidig (dobbeltklikk en rad for å laste paret inn i Fane 1):

| # | Par | Kategori | $f(x)$ | Fasit $g(x)$ |
| :-: | --- | --- | --- | --- |
| 1 | Kvadratisk parabel (grad 2) | Polynom | `2.0*x + 1.0 + 0.5*x**2` | `-0.5*x**2` |
| 2 | Kubisk polynom (grad 3) | Polynom | `1.5*x - 2.0 + 0.15*x**3 - 0.3*x**2` | `-0.15*x**3 + 0.3*x**2` |
| 3 | Sinus-bølge på lineær rampe | Harmonisk | `1.2*x + 0.5 + 1.8*sin(3.0*x)` | `-1.8*sin(3.0*x)` |
| 4 | To-frekvens harmonisk bølge | Harmonisk | `0.8*x + 1.0 + 1.2*sin(2.0*x) - 0.7*cos(5.0*x)` | `-1.2*sin(2.0*x) + 0.7*cos(5.0*x)` |
| 5 | Eksponentiell vekst + trend | Eksponentiell | `-1.0*x + 2.0 + 0.4*exp(0.6*x)` | `-0.4*exp(0.6*x)` |
| 6 | Lorentz-topp (rasjonell) | Rasjonell | `0.9*x - 0.5 + 2.5/(1.0 + x**2)` | `-2.5/(1.0 + x**2)` |
| 7 | Logaritmisk + kvadratisk | Hybrid | `1.4*x + 0.2 + 1.5*log(abs(x) + 1.0) - 0.25*x**2` | `-1.5*log(abs(x) + 1.0) + 0.25*x**2` |
| 8 | Tanh + absoluttverdi (knekk) | Ikke-glatt / Hybrid | `1.1*x + 0.3 + 1.6*tanh(x) + 0.6*abs(x)` | `-1.6*tanh(x) - 0.6*abs(x)` |

### 2D Jensen-gap varmekart og full benchmark-tabell (alle 8 par oppnår 100.000 % gap-reduksjon)
![Fane 4: 2D Jensen-gap varmekart før/etter og benchmark for alle 8 par](docs/screenshots/06_2d_jensen_benchmark.png)

---

## Fane 5: Naturbilder (1D-profil, FFT, 2D-dekomponering & WCAG-kontrast)

Tre medfølgende naturbilder i `assets/` (`800×450` PNG) samt mulighet for å åpne egne bilder (`PNG` i ren Python, eller `PNG/JPG/BMP/WEBP` med Pillow). Programmet henter ut 1D-skannelinjer (horisontal, vertikal, eller snitt) i kanalene `Y` (Rec.709 luminans), `R`, `G` eller `B`, kjører alle 4 gjettemekanismene + FFT/CRT, beregner RMS-, Michelson- og WCAG-overleggskontrast, og dekomponerer hele 2D-bildet rad for rad til:

$$I(x, y) = L(x, y) - g(x, y)$$

der $L(x, y)$ er den lineære bakgrunnsbelysningen og $g(x, y)$ er den ikke-lineære naturstrukturen (rekonstruert med PSNR $\approx 300\text{ dB}$).

### 1. Norsk fjord & fjellspeiling — Horisontal 1D-profil, kontrastanalyse og FFT
![Fane 5: Norsk fjord med horisontal skannelinje, 1D-profil og FFT](docs/screenshots/07_natur_fjord_oversikt.png)

### 2D-dekomponering av naturbilde: Lineær bakgrunn $L(x, y)$ vs. ikke-lineær struktur $g(x, y)$
![Fane 5: 2D-dekomponering av norsk fjord i lineær bakgrunn og ikke-lineær naturstruktur](docs/screenshots/08_natur_fjord_2d_dekomponering.png)

### 2. Nordisk furuskog & solstråler — Vertikal skannelinje i G-kanal
![Fane 5: Nordisk furuskog med vertikal profil i grønn kanal](docs/screenshots/09_natur_furuskog_vertikal.png)

### 3. Havbølger mot kystklipper — Horisontal profil over bølgekam
![Fane 5: Havbølger mot kystklipper med horisontal profil og FFT](docs/screenshots/10_natur_havbolger_oversikt.png)

---

## Fane 6: Tekst & g(x)-rekonstruksjon

Koder valgfri tekst som et 1D-signal $f[k]$ (som **UTF-8-bytes** eller **Unicode-kodepunkt**, med full støtte for norske bokstaver `æ`, `ø`, `å`), pad-et til nærmeste toerpotens $N = 2^k$. Du kan velge mellom 4 tekstmaler eller redigere teksten fritt, velge $g(x)$ fra egen formel eller én av de 4 gjetterne (med valgfri heltallskvantisering), og teste 100 % tapsfri rekonstruksjon via både **FFT** og **NTT/CRT** verifisert med **SHA-256**.

### 100 % eksakt rekonstruksjon av norsk prosa med `æ, ø, å` (UTF-8, $\Delta^2$-integrator)
![Fane 6: Eksakt rekonstruksjon av norsk tekst via FFT og NTT/CRT](docs/screenshots/11_tekst_eksakt_utf8.png)

### Maskeringstest med feil $-g(x)$ (`Støy -g` på Python-kode med egen formel)
Ved å velge **`Støy -g`** eller **`Uten -g`** som dekomponering verifiserer man at riktig $-g(x)$ er helt nødvendig for å få tilbake originalteksten.

![Fane 6: Maskeringstest på Python-kode med forstyrret -g(x)](docs/screenshots/12_tekst_maskering_feil_g.png)

---

## Fane 7: Modus f(x) + Bilde → g(x) = Tekst (Eksakt, Vanskelig & Umulig)

En dedikert fellesmodus der man tar **en ikke-lineær formel $f(x)$**, **et bilde $I$** (valgfri blanding inn i $f(x)$ samt bruk som bildenøkkel) og **en måltekst $T$**, og konstruerer én funksjon $g(x)$ som samtidig:
1. **Lineæriserer $f(x)$** slik at $h(x) = f(x) + g(x)$ er rett og gjenoppretter $f(x)$ via $+g(x)-g(x)$ i FFT/NTT, **og**
2. **Genererer teksten $T$** sammen med bildet $I$.

Modusen inneholder **8 innebygde scenarier** fordelt på tre klasser:

| # | Scenario | Klasse | Motor | Matematisk mekanisme |
| :-: | --- | :---: | --- | --- |
| 1 | CRT-ring $\mathbb{Z}/(p_1 \cdot 257)\mathbb{Z}$ ($\gcd = 1$) | `EKSAKT` | `crt_ring` | Ekte ringisomorfi: lineærisering mod $p_1 = 998244353$, tekst mod $257$. |
| 2 | Reell to-skala FFT ($\varepsilon = 10^{-5}$) | `EKSAKT` | `real_two_scale` | Makrodel retter ut $f(x)$, mikrorest ($\varepsilon = 10^{-5}$) bærer $T + I$ i `float64`. |
| 3 | Ikke-koprimisk CRT ($\gcd = 16$) | `UMULIG` | `crt_ring` | $m_1 = 998244368, m_2 = 256 \Rightarrow \gcd = 16$; ~15/16 av kongruensene mangler løsning i $\mathbb{Z}$. |
| 4 | Lavpassfilter på FFT (25 %) | `UMULIG` | `real_two_scale` | Nuller øvre 75 % av frekvensene i $\mathrm{FFT}(g)$ — ikke-injektiv projeksjon gir irreversibelt tap. |
| 5 | Float64-kollaps ($f + 10^{11}$) | `UMULIG` | `real_two_scale` | DC-nivå $10^{11}$ med $\varepsilon = 10^{-7}$ krever $> 18$ sifre og spises av 53-bit IEEE-754-avrunding. |
| 6 | Liten modulus ($\bmod\, 64$) | `VANSKELIG` | `crt_ring` | $\gcd(p_1, 64) = 1$, men 256 byte-verdier kolliderer 4-til-1 i 64 restklasser. |
| 7 | Kanalstøy på FFT ($0.65\varepsilon$) | `VANSKELIG` | `real_two_scale` | Deterministisk støy på grensen av $\pm 0.5\varepsilon$ gir delvis overlevende, delvis korrupt tekst. |
| 8 | Feil bilde ved dekoding | `VANSKELIG` | `crt_ring` | Kodet med bilde A, dekodet med bilde B — lineæriseringen er 100 %, men teksten er låst bak feil nøkkel. |

### Eksakte motorer (`EKSAKT`)

#### Scenario 1: CRT-ring $\mathbb{Z}/(p_1 \cdot 257)\mathbb{Z}$ ($\gcd = 1$) — 100 % eksakt
![Modus 7 Scenario 1: Eksakt CRT-ring med 100 prosent teksttreff](docs/screenshots/13_modus7_eksakt_crt.png)

#### Scenario 2: Reell to-skala FFT ($\varepsilon = 10^{-5}$) med bildeblanding i $f(x)$ — Grafer og tekstbærerprofil
![Modus 7 Scenario 2: Reell to-skala FFT med lineæriserings-, FFT- og tekstbærergrafer](docs/screenshots/14_modus7_eksakt_real_fft_grafer.png)

---

### Matematisk umulige scenarier (`UMULIG`)

#### Scenario 3: Ikke-koprimisk CRT ($\gcd = 16$) — 202 av 223 kongruenser uløselige
![Modus 7 Scenario 3: Umulig ikke-koprimisk CRT med gcd=16](docs/screenshots/15_modus7_umulig_crt_non_coprime.png)

#### Scenario 4: Lavpassfilter på FFT (25 %) — Irreversibelt frekvenstap og Gibbs-svingninger
![Modus 7 Scenario 4: Umulig lavpassfilter på FFT med avkuttet spekter og feilprofil](docs/screenshots/16_modus7_umulig_fft_lavpass.png)

#### Scenario 5: Float64-kollaps ($f + 10^{11}$) — Katastrofal kansellering i flyttall
![Modus 7 Scenario 5: Umulig IEEE-754 float64-kollaps](docs/screenshots/17_modus7_umulig_float64_kollaps.png)

---

### Vanskelige scenarier (`VANSKELIG`)

#### Scenario 6: Liten modulus ($\bmod\, 64$) — 4-til-1 restklassekollisjoner
![Modus 7 Scenario 6: Vanskelig liten modulus mod 64](docs/screenshots/18_modus7_vanskelig_liten_modulus.png)

#### Scenario 7: Kanalstøy på FFT ($0.65\varepsilon$) — Delvis lesbar, korrupt rekonstruksjon
![Modus 7 Scenario 7: Vanskelig kanalstøy på FFT](docs/screenshots/19_modus7_vanskelig_kanalstoy.png)

#### Scenario 8: Feil bilde ved dekoding (`01_norsk_fjord.png` $\rightarrow$ `02_furuskog_sollys.png`)
![Modus 7 Scenario 8: Vanskelig feil bilde ved dekoding](docs/screenshots/20_modus7_vanskelig_feil_bilde.png)

---

## WCAG AAA-temaer & Universell utforming

Alle fire temaer i `contrast.py` er matematisk verifisert (også i enhetstestene) til å oppfylle **WCAG 2.1 AAA**:
- **Dagslys Papir (AAA)** — `17.9:1` hovedtekstkontrast (vist i skjermbildene ovenfor).
- **Nordisk Skifer (Mørk AAA)** — `15.5:1` øyevennlig skifermørk flate uten hardt neonskjær.
- **Varm Sepia (Skånsom AAA)** — `16.6:1` lav-blålys bokpapirpalett for lange økter.
- **Høykontrast UU (Maks AAA)** — `18.4:1` svart/krem/gul palett for maksimal tilgjengelighet.

I topplinjen kan du også slå på **Stor tekst**, **Tykke linjer**, samt skjule/vise sidepanelet (`◀ Skjul panel` / `▶ Vis panel`) for full grafbredde.

### Nordisk Skifer (Mørk AAA)
![Tema: Nordisk Skifer Mørk AAA](docs/screenshots/21_tema_nordisk_skifer.png)

### Varm Sepia (Skånsom AAA)
![Tema: Varm Sepia Skånsom AAA](docs/screenshots/22_tema_varm_sepia.png)

### Høykontrast UU (Maks AAA) med «Stor tekst», «Tykke linjer» og skjult sidepanel
![Tema: Høykontrast UU med stor tekst, tykke linjer og skjult sidepanel](docs/screenshots/23_tema_hoykontrast_uu.png)

---

## Prosjektstruktur

```text
.
├── IEEE Paper - Additive Linearization Before FFT and CRT.pdf  # Komplett vitenskapelig rapport (IEEE-format)
├── start_fft_lab.bat     # Windows-oppstartsfil (dobbeltklikk for GUI, --test for tester, --console for konsoll)
├── main.py               # Inngangspunkt for programmet
├── gui.py                # Tkinter-grensesnitt med 7 faner, ScrollableFrame og WrapBar
├── math_engine.py        # Sikker AST-formelevaluator, Radix-2 FFT/IFFT, NTT/CRT og Jensen-gap
├── gap_guesser.py        # 4 uavhengige g(x)-gjettere (Beam-OMP, FFT-topp, Polynom, Eksakt Delta^2)
├── presets.py            # 8 kuraterte (f(x), g(x))-par
├── image_engine.py       # Ren-Python PNG-dekoder (+ valgfri Pillow), 1D-profiler og 2D-dekomponering
├── text_engine.py        # UTF-8/Unicode-tekstkoding, FFT/NTT-CRT-rekonstruksjon og maskeringstest
├── joint_text_mode.py    # Modus 7: f(x) + Bilde -> g(x) = Tekst (8 eksakte, vanskelige & umulige scenarier)
├── plot_canvas.py        # Klippingsfrie Canvas-diagrammer, varmekart, søylediagram og bildevisning
├── contrast.py           # WCAG 2.1 kontrastberegning og 4 AAA-fargepaletter
├── assets/               # 3 medfølgende naturbilder (800x450 PNG)
├── docs/screenshots/     # Skjermbilder av alle faner, scenarier og temaer brukt i README
└── tests/
    └── test_engine.py    # 9 automatiserte enhetstester (WCAG, FFT/CRT, gjettere, bilder, tekst, Modus 7)
```

---

## Kjøring og tester

Krever kun Python 3.9+ med `tkinter` (inkludert i standardinstallasjonen på Windows/macOS).

**Windows (hurtigstart):**
Dobbeltklikk på `start_fft_lab.bat` for å starte programmet uten konsollvindu, eller kjør fra terminal:

```bat
start_fft_lab.bat            :: Start GUI uten konsollvindu
start_fft_lab.bat --console  :: Start GUI med konsollvindu (feilsøking)
start_fft_lab.bat --test     :: Kjør alle 9 automatiserte enhetstester
```

**Python direkte (Windows / macOS / Linux):**

```bash
# Start programmet
python main.py

# Kjør alle 9 automatiserte enhetstester
python -m unittest discover -s tests -v
```
