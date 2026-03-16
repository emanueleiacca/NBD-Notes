"""
Plotting utilities for the Signal Processing study notebooks.
Consistent, clean, educational figures.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from typing import Optional, Tuple, List

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
STYLE = {
    "figure.figsize": (10, 4),
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
    "lines.linewidth": 2,
}


def apply_style():
    """Apply the default educational plot style."""
    plt.rcParams.update(STYLE)


# ---------------------------------------------------------------------------
# Single-axis helpers
# ---------------------------------------------------------------------------

def plot_continuous(t, x, title: str = "", xlabel: str = "Time (s)",
                    ylabel: str = "Amplitude", label: str = "",
                    color: str = "#2196F3", ax: Optional[Axes] = None,
                    figsize: Tuple[float, float] = (10, 4)) -> Axes:
    """Plot a continuous-time signal as a smooth line."""
    apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    ax.plot(t, np.real(x), color=color, label=label if label else None)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="gray", linewidth=0.5)
    if label:
        ax.legend()
    return ax


def plot_discrete(n, x, title: str = "", xlabel: str = "n (sample index)",
                  ylabel: str = "Amplitude", label: str = "",
                  color: str = "#E91E63", ax: Optional[Axes] = None,
                  figsize: Tuple[float, float] = (10, 4)) -> Axes:
    """Plot a discrete-time signal as a stem plot."""
    apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    markerline, stemlines, baseline = ax.stem(
        n, np.real(x), linefmt=f"{color}", markerfmt="o", basefmt="gray",
        label=label if label else None
    )
    markerline.set_color(color)
    stemlines.set_color(color)
    markerline.set_markersize(6)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if label:
        ax.legend()
    return ax


# ---------------------------------------------------------------------------
# Side-by-side comparison
# ---------------------------------------------------------------------------

def plot_compare(t1, x1, t2, x2,
                 title1: str = "Signal 1", title2: str = "Signal 2",
                 style1: str = "continuous", style2: str = "continuous",
                 xlabel: str = "Time", ylabel: str = "Amplitude",
                 colors: Tuple[str, str] = ("#2196F3", "#E91E63"),
                 figsize: Tuple[float, float] = (12, 4)) -> Tuple[Axes, Axes]:
    """Plot two signals side by side for comparison."""
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    for ax, t, x, title, style, col in [
        (ax1, t1, x1, title1, style1, colors[0]),
        (ax2, t2, x2, title2, style2, colors[1]),
    ]:
        if style == "continuous":
            ax.plot(t, np.real(x), color=col)
        else:
            mk, sl, bl = ax.stem(t, np.real(x), linefmt=col, markerfmt="o", basefmt="gray")
            mk.set_color(col)
            sl.set_color(col)
            mk.set_markersize(5)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.axhline(0, color="gray", linewidth=0.5)

    fig.tight_layout()
    return ax1, ax2


# ---------------------------------------------------------------------------
# Complex signal helpers
# ---------------------------------------------------------------------------

def plot_complex_plane(z, title: str = "Complex Plane",
                       color: str = "#9C27B0", show_unit_circle: bool = True,
                       ax: Optional[Axes] = None,
                       figsize: Tuple[float, float] = (6, 6)) -> Axes:
    """Plot a complex signal trajectory on the complex plane."""
    apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal")
    if show_unit_circle:
        theta = np.linspace(0, 2 * np.pi, 300)
        ax.plot(np.cos(theta), np.sin(theta), "k--", alpha=0.3, linewidth=1)
    ax.plot(np.real(z), np.imag(z), color=color, linewidth=1.5)
    ax.plot(np.real(z[0]), np.imag(z[0]), "o", color="green", markersize=8, label="Start")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.legend()
    return ax


def plot_magnitude_phase(t, z, title_prefix: str = "",
                         figsize: Tuple[float, float] = (12, 4)) -> Tuple[Axes, Axes]:
    """Plot magnitude and phase of a complex signal side by side."""
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    ax1.plot(t, np.abs(z), color="#FF9800", linewidth=2)
    ax1.set_title(f"{title_prefix}Magnitude |x(t)|", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("|x(t)|")

    ax2.plot(t, np.angle(z), color="#4CAF50", linewidth=2)
    ax2.set_title(f"{title_prefix}Phase ∠x(t)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Phase (radians)")
    ax2.set_yticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
    ax2.set_yticklabels(["-π", "-π/2", "0", "π/2", "π"])

    fig.tight_layout()
    return ax1, ax2


# ---------------------------------------------------------------------------
# Multi-signal overlay
# ---------------------------------------------------------------------------

def plot_overlay(t, signals: List[Tuple[np.ndarray, str, str]],
                 title: str = "", xlabel: str = "Time (s)",
                 ylabel: str = "Amplitude",
                 figsize: Tuple[float, float] = (10, 4)) -> Axes:
    """Plot multiple signals overlaid on the same axes.

    Parameters
    ----------
    signals : list of (x_array, label, color)
    """
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    for x, label, color in signals:
        ax.plot(t, np.real(x), color=color, label=label)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.legend()
    return ax


# ---------------------------------------------------------------------------
# Energy / Power annotation
# ---------------------------------------------------------------------------

def plot_energy(t, x, energy: float, title: str = "Energy of the Signal",
                figsize: Tuple[float, float] = (10, 4)) -> Axes:
    """Plot |x(t)|² filled underneath, annotated with total energy."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    x_sq = np.abs(x) ** 2
    ax.fill_between(t, 0, x_sq, alpha=0.4, color="#FF5722", label="|x(t)|²")
    ax.plot(t, x_sq, color="#FF5722", linewidth=1.5)
    ax.set_title(f"{title}   —   E = {energy:.4f}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("|x(t)|²")
    ax.legend()
    return ax


# ---------------------------------------------------------------------------
# Convolution step-by-step
# ---------------------------------------------------------------------------

def plot_convolution_step(indices, x_padded, h_shifted, product,
                          output_value, t_eval,
                          figsize: Tuple[float, float] = (12, 8)):
    """Plot the four-panel convolution step: x, h_flipped_shifted, product, area."""
    apply_style()
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    axes[0].stem(indices, x_padded, linefmt="#2196F3", markerfmt="o", basefmt="gray")
    axes[0].set_title("x[τ]  — input signal", fontweight="bold")
    axes[0].set_ylabel("x")

    axes[1].stem(indices, h_shifted, linefmt="#FF9800", markerfmt="s", basefmt="gray")
    axes[1].set_title(f"h[{t_eval} − τ]  — flipped & shifted impulse response",
                      fontweight="bold")
    axes[1].set_ylabel("h")

    axes[2].stem(indices, product, linefmt="#E91E63", markerfmt="D", basefmt="gray")
    axes[2].fill_between(indices, 0, product, alpha=0.3, color="#E91E63", step="mid")
    axes[2].set_title(f"x[τ] · h[{t_eval}−τ]   →   y[{t_eval}] = Σ = {output_value:.3f}",
                      fontweight="bold")
    axes[2].set_xlabel("τ")
    axes[2].set_ylabel("product")

    fig.tight_layout()
    return axes


# ---------------------------------------------------------------------------
# Frequency domain
# ---------------------------------------------------------------------------

def plot_spectrum(freqs, X, title: str = "Frequency Spectrum",
                  magnitude_only: bool = True,
                  figsize: Tuple[float, float] = (10, 4)) -> Axes:
    """Plot the magnitude (and optionally phase) of a Fourier spectrum."""
    apply_style()
    if magnitude_only:
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(freqs, np.abs(X), color="#9C27B0", linewidth=2)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("|X(f)|")
        ax.axhline(0, color="gray", linewidth=0.5)
        return ax
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(figsize[0] * 1.2, figsize[1]))
        ax1.plot(freqs, np.abs(X), color="#9C27B0", linewidth=2)
        ax1.set_title(f"{title} — Magnitude", fontsize=13, fontweight="bold")
        ax1.set_xlabel("Frequency (Hz)")
        ax1.set_ylabel("|X(f)|")

        ax2.plot(freqs, np.angle(X), color="#4CAF50", linewidth=2)
        ax2.set_title(f"{title} — Phase", fontsize=13, fontweight="bold")
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("∠X(f) (rad)")
        fig.tight_layout()
        return ax1, ax2


def plot_time_and_frequency(t, x, freqs, X,
                            title_time: str = "Time Domain",
                            title_freq: str = "Frequency Domain",
                            figsize: Tuple[float, float] = (12, 4)):
    """Side-by-side time-domain signal and its frequency spectrum."""
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    ax1.plot(t, np.real(x), color="#2196F3", linewidth=2)
    ax1.set_title(title_time, fontsize=13, fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude")
    ax1.axhline(0, color="gray", linewidth=0.5)

    ax2.plot(freqs, np.abs(X), color="#9C27B0", linewidth=2)
    ax2.set_title(title_freq, fontsize=13, fontweight="bold")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("|X(f)|")
    ax2.axhline(0, color="gray", linewidth=0.5)

    fig.tight_layout()
    return ax1, ax2


def plot_spectrogram(times, freqs, S, title: str = "Spectrogram",
                     max_freq: Optional[float] = None,
                     figsize: Tuple[float, float] = (10, 4),
                     ax: Optional[Axes] = None) -> Axes:
    """Plot a spectrogram (magnitude STFT) as a heatmap."""
    apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    S_dB = 20 * np.log10(S + 1e-12)  # convert to dB

    if max_freq is not None:
        freq_mask = freqs <= max_freq
        S_dB = S_dB[freq_mask, :]
        freqs = freqs[freq_mask]

    im = ax.pcolormesh(times, freqs, S_dB, cmap="magma", shading="auto")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    plt.colorbar(im, ax=ax, label="Magnitude (dB)")
    return ax


# ---------------------------------------------------------------------------
# Filter response
# ---------------------------------------------------------------------------

def plot_filter_response(freqs, H, title: str = "Filter Frequency Response",
                         figsize: Tuple[float, float] = (10, 4)) -> Axes:
    """Plot the magnitude response |H(f)| of a filter."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(freqs, np.abs(H), color="#00BCD4", linewidth=2.5)
    ax.fill_between(freqs, 0, np.abs(H), alpha=0.2, color="#00BCD4")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|H(f)|")
    ax.set_ylim(-0.05, 1.15)
    ax.axhline(1, color="gray", linewidth=0.5, linestyle="--")
    ax.axhline(0, color="gray", linewidth=0.5)
    return ax


# ---------------------------------------------------------------------------
# Sampling / quantization helpers
# ---------------------------------------------------------------------------

def plot_sampling(t, x, t_s, x_s,
                  title: str = "Continuous vs Sampled",
                  figsize: Tuple[float, float] = (10, 4)) -> Axes:
    """Overlay continuous signal with its samples."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(t, x, color="#2196F3", linewidth=1.5, alpha=0.6, label="Continuous")
    mk, sl, bl = ax.stem(t_s, x_s, linefmt="#E91E63", markerfmt="o", basefmt="gray",
                          label="Samples")
    mk.set_color("#E91E63")
    sl.set_color("#E91E63")
    mk.set_markersize(5)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend()
    return ax


def plot_quantization(t, x_orig, x_quant,
                      title: str = "Original vs Quantized",
                      figsize: Tuple[float, float] = (10, 4)) -> Axes:
    """Plot original and quantized signals overlaid."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(t, x_orig, color="#2196F3", linewidth=1.5, alpha=0.5, label="Original")
    ax.step(t, x_quant, color="#FF5722", linewidth=1.5, where="mid", label="Quantized")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend()
    return ax


# ---------------------------------------------------------------------------
# Frequency response plots
# ---------------------------------------------------------------------------

def plot_magnitude_phase_response(freqs, H,
                                   title_prefix: str = "",
                                   figsize: Tuple[float, float] = (12, 4)
                                   ) -> Tuple[Axes, Axes]:
    """Plot magnitude |H(f)| and phase ∠H(f) of a frequency response."""
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    ax1.plot(freqs, np.abs(H), color="#9C27B0", linewidth=2)
    ax1.set_title(f"{title_prefix}Magnitude |H(f)|", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("|H(f)|")
    ax1.axhline(0, color="gray", linewidth=0.5)

    ax2.plot(freqs, np.angle(H), color="#4CAF50", linewidth=2)
    ax2.set_title(f"{title_prefix}Phase ∠H(f)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Phase (radians)")
    ax2.set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax2.set_yticklabels(["-π", "-π/2", "0", "π/2", "π"])

    fig.tight_layout()
    return ax1, ax2


# ---------------------------------------------------------------------------
# Line spectrum (periodic signals)
# ---------------------------------------------------------------------------

def plot_line_spectrum(harmonics, coeffs,
                       title: str = "Line Spectrum",
                       figsize: Tuple[float, float] = (10, 4)) -> Axes:
    """Plot a discrete line spectrum |c_k| vs harmonic index."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    magnitudes = np.abs(coeffs)
    ax.stem(harmonics, magnitudes, linefmt="#9C27B0", markerfmt="o", basefmt="gray")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Harmonic index k")
    ax.set_ylabel("|c_k|")
    ax.axhline(0, color="gray", linewidth=0.5)
    return ax


# ---------------------------------------------------------------------------
# Feature map (1D CNN)
# ---------------------------------------------------------------------------

def plot_feature_map(x, kernel, feature_map,
                     title: str = "1D Convolution (CNN-style)",
                     figsize: Tuple[float, float] = (12, 8)):
    """Plot input signal, kernel, and resulting feature map."""
    apply_style()
    fig, axes = plt.subplots(3, 1, figsize=figsize)

    axes[0].plot(x, color="#2196F3", linewidth=2)
    axes[0].set_title("Input Signal", fontweight="bold")
    axes[0].set_ylabel("Amplitude")

    axes[1].stem(range(len(kernel)), kernel, linefmt="#FF9800",
                 markerfmt="o", basefmt="gray")
    axes[1].set_title("Kernel (Filter Weights)", fontweight="bold")
    axes[1].set_ylabel("Weight")

    axes[2].plot(feature_map, color="#E91E63", linewidth=2)
    axes[2].set_title("Feature Map (Output)", fontweight="bold")
    axes[2].set_xlabel("Sample index")
    axes[2].set_ylabel("Activation")

    fig.tight_layout()
    return axes


def plot_fir_vs_iir(n, x, y_fir, y_iir,
                    title: str = "FIR vs IIR Filter Comparison",
                    figsize: Tuple[float, float] = (12, 4)):
    """Compare FIR and IIR filter outputs."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(n, x, color="#BDBDBD", linewidth=1, alpha=0.6, label="Input")
    ax.plot(n, y_fir, color="#2196F3", linewidth=2, label="FIR output")
    ax.plot(n, y_iir, color="#E91E63", linewidth=2, linestyle="--", label="IIR output")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Sample index n")
    ax.set_ylabel("Amplitude")
    ax.legend()
    fig.tight_layout()
    return ax
