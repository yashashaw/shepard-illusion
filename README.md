# Shepard Tones & the Risset Glissando

An interactive demo of the Shepard tone illusion: a pitch that seems to rise forever. Made for a Stanford Psych 30 presentation.

- **`index.html`**: the interactive demo. It's one self-contained file (inline CSS and JS, Web Audio API) with no dependencies or build step, and it also works when opened from `file://`.
- **`shepard.py`**: offline generator. It renders WAV files and figures using the same synthesis math and preset values as the web page.

## Quick start

```bash
pip install -r requirements.txt

# render all 8 preset WAVs + both figures into output/
python shepard.py --render-all --figures

# serve the demo locally, then open http://localhost:8000
python -m http.server 8000
```

You can also double-click `index.html` to open it straight from disk.

## How the sound is made

| | |
|---|---|
| Partials | 9 octave-spaced sinusoids from 20 Hz to 10.24 kHz |
| Frequency of partial *k* | `f = 20 · 2^((k + u) mod 9)`, where *u* is the cycle position. A partial that passes the top wraps to the bottom. |
| Envelope | Gaussian over log2-frequency: `exp(-(log2 f − log2 center)² / 2σ²)`, or **flat** (all equal) as the control |
| Loudness | Partial amplitudes are normalized to unit power at every instant. Rendered files are RMS-normalized to −20 dBFS and soft-limited below 0 dBFS. |
| Steps mode | 12 semitone steps per cycle, 0.35 s notes plus a 50 ms gap, 8 ms linear fades |
| Glissando mode | Continuous glide, 10 s per octave by default |
| Click-free | Phase is accumulated rather than computed as `sin(2πft)`. Partials above Nyquist are dropped. |

## Presets (same values on the web page and in Python)

| Name | Settings | Demonstrates |
|---|---|---|
| `base` | steps, up, center 500 Hz, σ = 1 oct | the classic endless Shepard scale |
| `flat_envelope` | flat envelope | the control: an audible reset once per cycle |
| `narrow` | σ = 0.5 | the handoff between partials becomes audible |
| `wide` | σ = 2 | the wraparound leaks through |
| `low_center` | center 150 Hz | same illusion, darker register |
| `high_center` | center 1500 Hz | same illusion, brighter register |
| `gliss` | glissando, 10 s/octave | Risset's continuous version |
| `descending` | steps, down | endlessly falling |

## `shepard.py` CLI

```bash
python shepard.py --mode gliss --direction down --sec-per-octave 6 --out output/fast_down.wav
python shepard.py --flat --cycles 3 --out output/flat3.wav
python shepard.py --center 300 --sigma 0.7 --note-dur 0.25
```

Options: `--mode {steps,gliss}`, `--direction {up,down}`, `--center HZ`, `--sigma OCT`, `--flat`, `--cycles N` (default ≈ 24 s), `--note-dur S`, `--sec-per-octave S`, `--sr HZ` (default 44100), `--out PATH`, `--render-all`, `--figures`.

Figures:
- `output/partials_envelope.png`: partial bars under the fixed Gaussian envelope at three points in one cycle (the key mechanism).
- `output/spectrograms.png`: base vs. flat-envelope spectrograms on a log-frequency axis.

## Deploy to GitHub Pages

```bash
git init
git add .
git commit -m "Shepard tone demo"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

Then on GitHub go to **Settings → Pages → Build and deployment**. Set Source to **Deploy from a branch**, branch **main**, folder **/ (root)**, and save. After a minute the site is live at `https://<your-username>.github.io/<repo-name>/`.

`output/` is git-ignored. To publish specific renders, force-add them:

```bash
git add -f output/base.wav output/flat_envelope.wav output/partials_envelope.png output/spectrograms.png
```

## Reference

Shepard, R. N. (1964). Circularity in judgments of relative pitch. *The Journal of the Acoustical Society of America, 36*(12), 2346–2353.
