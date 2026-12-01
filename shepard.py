#!/usr/bin/env python3
"""
Shepard tone / Risset glissando generator.

Renders WAV files and figures using the same synthesis math as index.html:

  * N_PARTIALS octave-spaced sinusoids spanning F_MIN .. F_MIN * 2**N_PARTIALS
    (20 Hz .. 10.24 kHz with the defaults).
  * Cycle position u (in octaves). Partial k sits at log2-position
        p_k = (k + u) mod N_PARTIALS,   f_k = F_MIN * 2**p_k
    so when a partial passes the top of the range it wraps to the bottom.
  * Spectral envelope = Gaussian over log2-frequency:
        amp = exp(-(log2 f - log2 center)**2 / (2 sigma**2))
    or "flat" (all partials equal) as the control condition.
  * Amplitudes are normalised so sqrt(sum amp**2) = 1 at every instant.
  * Phase-continuous synthesis: phase is the running sum of 2*pi*f/sr.

Examples
--------
    python shepard.py                                   # base preset -> output/shepard.wav
    python shepard.py --mode gliss --direction down --out output/down.wav
    python shepard.py --render-all --figures
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, replace

import numpy as np
from scipy import signal
from scipy.io import wavfile

# ---------------------------------------------------------------------------
# Shared constants (keep in sync with index.html)
# ---------------------------------------------------------------------------
F_MIN = 20.0          # Hz, bottom of the partial range
N_PARTIALS = 9        # 20 Hz * 2**9 = 10240 Hz
STEPS_PER_CYCLE = 12  # semitone steps per octave cycle
FADE = 0.008          # s, linear fade on each note in "steps" mode
GAP = 0.05            # s, silence between notes in "steps" mode

TARGET_RMS_DB = -20.0  # dBFS, loudness every rendered file is normalised to
LIMIT_CEIL = 0.95      # peak ceiling (about -0.45 dBFS)
LIMIT_THRESH = 0.80    # soft limiter knee

OUT_DIR = "output"


@dataclass(frozen=True)
class Params:
    mode: str = "steps"            # "steps" | "gliss"
    direction: str = "up"          # "up" | "down"
    center: float = 500.0          # Hz, envelope centre
    sigma: float = 1.0             # octaves, envelope width
    flat: bool = False             # flat envelope control condition
    note_dur: float = 0.35         # s, sounding length of each step
    sec_per_octave: float = 10.0   # s, glissando speed
    cycles: float | None = None    # number of octave cycles (None -> ~24 s)
    sr: int = 44100


# Presets: identical values to the PRESETS object in index.html
PRESETS: dict[str, Params] = {
    "base":          Params(),
    "flat_envelope": Params(flat=True),
    "narrow":        Params(sigma=0.5),
    "wide":          Params(sigma=2.0),
    "low_center":    Params(center=150.0),
    "high_center":   Params(center=1500.0),
    "gliss":         Params(mode="gliss"),
    "descending":    Params(direction="down"),
}


# ---------------------------------------------------------------------------
# Core math
# ---------------------------------------------------------------------------
def partial_positions(u):
    """log2-positions (octaves above F_MIN) of every partial for cycle position u.

    u may be a scalar or an array; result has shape (N_PARTIALS, *u.shape).
    """
    u = np.asarray(u, dtype=np.float64)
    k = np.arange(N_PARTIALS).reshape((-1,) + (1,) * u.ndim)
    return np.mod(k + u, N_PARTIALS)


def envelope(freq, center, sigma, flat):
    """Spectral envelope evaluated at freq (Hz)."""
    freq = np.asarray(freq, dtype=np.float64)
    if flat:
        return np.ones_like(freq)
    d = np.log2(freq) - np.log2(center)
    return np.exp(-(d ** 2) / (2.0 * sigma ** 2))


def partial_amps(freq, p: Params):
    """Envelope amplitudes, Nyquist-limited and normalised to unit power."""
    amp = envelope(freq, p.center, p.sigma, p.flat)
    amp = np.where(freq < p.sr / 2.0, amp, 0.0)
    norm = np.sqrt(np.sum(amp ** 2, axis=0, keepdims=True))
    return amp / np.maximum(norm, 1e-12)


def default_cycles(p: Params) -> float:
    """Pick a cycle count giving roughly 24 s of audio."""
    if p.mode == "gliss":
        return 24.0 / p.sec_per_octave
    return max(1.0, round(24.0 / (STEPS_PER_CYCLE * (p.note_dur + GAP))))


def synthesize(p: Params) -> np.ndarray:
    """Return a mono float64 signal for the given parameters."""
    sr = p.sr
    sign = 1.0 if p.direction == "up" else -1.0
    cycles = p.cycles if p.cycles is not None else default_cycles(p)

    if p.mode == "gliss":
        dur = cycles * p.sec_per_octave
        n = int(round(dur * sr))
        t = np.arange(n) / sr
        u = sign * t / p.sec_per_octave          # continuous cycle position
        gate = np.ones(n)
        # 50 ms fade at the file edges only
        e = int(0.05 * sr)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, e))
        gate[:e] *= ramp
        gate[-e:] *= ramp[::-1]
    elif p.mode == "steps":
        n_notes = int(round(cycles * STEPS_PER_CYCLE))
        period = p.note_dur + GAP
        n = int(round(n_notes * period * sr))
        t = np.arange(n) / sr
        idx = np.minimum((t // period).astype(np.int64), n_notes - 1)
        u = sign * idx / STEPS_PER_CYCLE           # held constant per note
        # gate: linear fade in/out on each note (identical to the Web Audio
        # linearRampToValueAtTime envelope in index.html), silence in the gap
        local = t - idx * period
        fade = min(FADE, p.note_dur / 2)
        gate = np.clip(np.minimum(local, p.note_dur - local) / fade, 0.0, 1.0)
    else:
        raise ValueError(f"unknown mode {p.mode!r}")

    pos = partial_positions(u)                    # (N, n)
    freq = F_MIN * np.exp2(pos)
    amp = partial_amps(freq, p)                   # (N, n)

    # phase-continuous oscillators: integrate instantaneous frequency
    phase = np.cumsum(2.0 * np.pi * freq / sr, axis=1)
    np.mod(phase, 2.0 * np.pi, out=phase)
    y = np.sum(amp * np.sin(phase), axis=0) * gate
    return y


def normalize(y: np.ndarray) -> np.ndarray:
    """RMS-normalise to TARGET_RMS_DB, then soft-limit peaks below LIMIT_CEIL."""
    rms = np.sqrt(np.mean(y ** 2))
    y = y * (10 ** (TARGET_RMS_DB / 20.0) / max(rms, 1e-12))
    a = np.abs(y)
    over = a > LIMIT_THRESH
    if np.any(over):
        span = LIMIT_CEIL - LIMIT_THRESH
        a_lim = LIMIT_THRESH + span * np.tanh((a[over] - LIMIT_THRESH) / span)
        y[over] = np.sign(y[over]) * a_lim
    return y


def write_wav(path: str, y: np.ndarray, sr: int) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pcm = np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16)
    wavfile.write(path, sr, pcm)
    peak_db = 20 * np.log10(max(np.max(np.abs(y)), 1e-12))
    rms_db = 20 * np.log10(max(np.sqrt(np.mean(y ** 2)), 1e-12))
    print(f"  wrote {path}  ({len(y) / sr:5.1f} s, RMS {rms_db:6.1f} dBFS, peak {peak_db:5.1f} dBFS)")


def render(p: Params, path: str) -> np.ndarray:
    y = normalize(synthesize(p))
    write_wav(path, y, p.sr)
    return y


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
INK = "#1f2328"
MUTED = "#6b7280"
GRID = "#e5e7eb"
BAR = "#2a6fdb"
CURVE = "#d9480f"


def _style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, which="major", axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_partials_envelope(p: Params, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator

    fgrid = np.geomspace(F_MIN, F_MIN * 2 ** N_PARTIALS, 800)
    env_raw = envelope(fgrid, p.center, p.sigma, False)
    times = [0.0, 1 / 3, 2 / 3]
    ticks = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for i, (ax, u) in enumerate(zip(axes, times)):
        pos = partial_positions(u)
        freq = F_MIN * np.exp2(pos)
        amp = envelope(freq, p.center, p.sigma, False)
        ax.plot(fgrid, env_raw, color=CURVE, linewidth=2, label="Gaussian envelope (fixed)")
        ax.vlines(freq, 0, amp, color=BAR, linewidth=3, label="partials (octave-spaced)")
        ax.plot(freq, amp, "o", color=BAR, markersize=5)
        # ghost of the starting positions to show the slide
        if u > 0:
            f0 = F_MIN * np.exp2(partial_positions(0.0))
            ax.vlines(f0, 0, envelope(f0, p.center, p.sigma, False),
                      color=BAR, alpha=0.18, linewidth=3)
        ax.set_xscale("log")
        ax.set_xlim(F_MIN * 0.9, F_MIN * 2 ** N_PARTIALS * 1.1)
        ax.set_ylim(0, 1.08)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t // 1000}k" if t >= 1000 else str(t) for t in ticks])
        ax.set_xlabel("Frequency (Hz, log scale)", color=INK, fontsize=10)
        semis = round(u * 12)
        ax.set_title(f"t = {u:.2f} cycle  (+{semis} semitones)", color=INK, fontsize=11, loc="left")
        _style_axes(ax)
        if i == 0:
            ax.set_ylabel("Amplitude", color=INK, fontsize=10)
            ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle(
        "Partials slide right (up in pitch) under a fixed envelope; they fade out at the top "
        "and re-enter silently at the bottom",
        color=INK, fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"  wrote {path}")


def fig_spectrograms(base: Params, flat: Params, path: str, seconds: float = 12.0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator

    ticks = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    mesh = None
    for ax, (name, p) in zip(axes, [("Gaussian envelope (base)", base),
                                    ("Flat envelope (control)", flat)]):
        y = normalize(synthesize(p))[: int(seconds * p.sr)]
        # Multi-resolution: a long window resolves the low octaves, a short one
        # keeps the note onsets sharp at higher frequencies.
        bands = [(15.0, 250.0, 16384), (250.0, 12000.0, 4096)]
        specs = []
        for lo, hi, nper in bands:
            # zero-pad so every band's frames span the whole 0..seconds range
            f, t, S = signal.spectrogram(np.pad(y, nper // 2), fs=p.sr, nperseg=nper,
                                         noverlap=nper - 256, window="hann",
                                         scaling="spectrum")
            t = t - (nper // 2) / p.sr
            keep = (f >= lo) & (f <= hi)
            specs.append((t, f[keep], 10 * np.log10(S[keep] + 1e-12)))
        ref = max(s[2].max() for s in specs)
        for t, f, S_db in specs:
            mesh = ax.pcolormesh(t, f, S_db - ref, shading="auto",
                                 cmap="magma", vmin=-60, vmax=0, rasterized=True)
        ax.set_xlim(0, seconds)
        ax.set_yscale("log")
        ax.set_ylim(18, 12000)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([f"{v // 1000}k" if v >= 1000 else str(v) for v in ticks])
        ax.set_xlabel("Time (s)", color=INK, fontsize=10)
        ax.set_title(name, color=INK, fontsize=11, loc="left")
        ax.tick_params(colors=MUTED, labelsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Frequency (Hz, log scale)", color=INK, fontsize=10)
    cb = fig.colorbar(mesh, ax=axes, fraction=0.025, pad=0.015)
    cb.set_label("Level (dB re. max)", color=INK, fontsize=9)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    cb.outline.set_visible(False)
    fig.suptitle(
        "Base: energy fades in/out at the edges, no audible reset.  "
        "Flat: a full-level partial vanishes at the top and appears at the bottom every cycle.",
        color=INK, fontsize=11, x=0.01, ha="left")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    d = Params()
    ap = argparse.ArgumentParser(description="Shepard tone / Risset glissando generator")
    ap.add_argument("--mode", choices=["steps", "gliss"], default=d.mode)
    ap.add_argument("--direction", choices=["up", "down"], default=d.direction)
    ap.add_argument("--center", type=float, default=d.center, help="envelope centre (Hz)")
    ap.add_argument("--sigma", type=float, default=d.sigma, help="envelope width (octaves)")
    ap.add_argument("--flat", action="store_true", help="flat envelope (control condition)")
    ap.add_argument("--cycles", type=float, default=None,
                    help="number of octave cycles (default: about 24 s)")
    ap.add_argument("--note-dur", type=float, default=d.note_dur, help="step duration (s)")
    ap.add_argument("--sec-per-octave", type=float, default=d.sec_per_octave,
                    help="glissando speed (s per octave)")
    ap.add_argument("--sr", type=int, default=d.sr, help="sample rate (Hz)")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "shepard.wav"))
    ap.add_argument("--render-all", action="store_true",
                    help="render every preset to output/<name>.wav")
    ap.add_argument("--figures", action="store_true",
                    help="write output/partials_envelope.png and output/spectrograms.png")
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    if a.render_all or a.figures:
        if a.render_all:
            print("Rendering presets:")
            for name, p in PRESETS.items():
                render(replace(p, sr=a.sr), os.path.join(OUT_DIR, f"{name}.wav"))
        if a.figures:
            print("Rendering figures:")
            fig_partials_envelope(PRESETS["base"], os.path.join(OUT_DIR, "partials_envelope.png"))
            fig_spectrograms(replace(PRESETS["base"], sr=a.sr),
                             replace(PRESETS["flat_envelope"], sr=a.sr),
                             os.path.join(OUT_DIR, "spectrograms.png"))
        return

    p = Params(mode=a.mode, direction=a.direction, center=a.center, sigma=a.sigma,
               flat=a.flat, note_dur=a.note_dur, sec_per_octave=a.sec_per_octave,
               cycles=a.cycles, sr=a.sr)
    render(p, a.out)


if __name__ == "__main__":
    main()
