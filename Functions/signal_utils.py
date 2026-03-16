"""
Signal generation utilities for the Signal Processing study notebooks.
All functions are educational — clarity over performance.
"""

import numpy as np
from typing import Tuple, Optional


# ---------------------------------------------------------------------------
# Time axes
# ---------------------------------------------------------------------------

def time_axis(duration: float = 1.0, fs: float = 1000.0,
              start: float = 0.0) -> np.ndarray:
    """Create a continuous-style time vector.

    Parameters
    ----------
    duration : total length in seconds
    fs       : sampling rate (samples per second)
    start    : starting time

    Returns
    -------
    t : 1-D array of time values
    """
    return np.arange(start, start + duration, 1.0 / fs)


def discrete_time_axis(N: int, start: int = 0) -> np.ndarray:
    """Create a discrete integer time index n = start, start+1, ..., start+N-1."""
    return np.arange(start, start + N)


# ---------------------------------------------------------------------------
# Basic signals — continuous time
# ---------------------------------------------------------------------------

def sine_wave(t: np.ndarray, freq: float = 1.0,
              amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """x(t) = amp * sin(2π·freq·t + phase)"""
    return amp * np.sin(2 * np.pi * freq * t + phase)


def cosine_wave(t: np.ndarray, freq: float = 1.0,
                amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """x(t) = amp * cos(2π·freq·t + phase)"""
    return amp * np.cos(2 * np.pi * freq * t + phase)


def complex_exponential(t: np.ndarray, freq: float = 1.0,
                        amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """x(t) = amp * exp(j·(2π·freq·t + phase))"""
    return amp * np.exp(1j * (2 * np.pi * freq * t + phase))


def real_exponential(t: np.ndarray, rate: float = -1.0,
                     amp: float = 1.0) -> np.ndarray:
    """x(t) = amp * exp(rate·t)  — decaying if rate < 0."""
    return amp * np.exp(rate * t)


def unit_step(t: np.ndarray) -> np.ndarray:
    """u(t) = 1 for t >= 0, else 0."""
    return np.where(t >= 0, 1.0, 0.0)


def unit_impulse_ct(t: np.ndarray, width: float = 0.01) -> np.ndarray:
    """Approximate continuous-time impulse (narrow rectangular pulse with unit area).

    Parameters
    ----------
    t     : time vector
    width : half-width of the rectangular pulse
    """
    dt = t[1] - t[0] if len(t) > 1 else 1.0
    pulse = np.where(np.abs(t) <= width, 1.0 / (2 * width), 0.0)
    return pulse


def rect_pulse(t: np.ndarray, width: float = 1.0,
               amp: float = 1.0) -> np.ndarray:
    """Rectangular pulse: amp for |t| <= width/2, else 0."""
    return np.where(np.abs(t) <= width / 2, amp, 0.0)


def sinc_signal(t: np.ndarray) -> np.ndarray:
    """sinc(t) = sin(πt) / (πt), with sinc(0) = 1."""
    return np.sinc(t)  # numpy's sinc already includes the π factor


# ---------------------------------------------------------------------------
# Basic signals — discrete time
# ---------------------------------------------------------------------------

def discrete_sine(n: np.ndarray, omega: float = np.pi / 4,
                  amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """x[n] = amp * sin(ω·n + phase), where ω is digital frequency in rad/sample."""
    return amp * np.sin(omega * n + phase)


def discrete_cosine(n: np.ndarray, omega: float = np.pi / 4,
                    amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """x[n] = amp * cos(ω·n + phase)."""
    return amp * np.cos(omega * n + phase)


def discrete_complex_exp(n: np.ndarray, omega: float = np.pi / 4,
                         amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """x[n] = amp * exp(j·(ω·n + phase))."""
    return amp * np.exp(1j * (omega * n + phase))


def unit_impulse_dt(n: np.ndarray) -> np.ndarray:
    """δ[n] = 1 for n == 0, else 0."""
    return np.where(n == 0, 1.0, 0.0)


def unit_step_dt(n: np.ndarray) -> np.ndarray:
    """u[n] = 1 for n >= 0, else 0."""
    return np.where(n >= 0, 1.0, 0.0)


# ---------------------------------------------------------------------------
# Signal operations
# ---------------------------------------------------------------------------

def time_shift(t: np.ndarray, x: np.ndarray,
               shift: float) -> Tuple[np.ndarray, np.ndarray]:
    """Shift a signal by `shift` units.  Returns new (t_shifted, x) pair."""
    return t + shift, x


def time_scale(t: np.ndarray, x_func, factor: float,
               **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    """Scale time by `factor`.  x_func is a callable that generates x from t.

    factor > 1  → compression (faster)
    0 < factor < 1 → expansion (slower)
    """
    t_new = t / factor
    return t_new, x_func(t * factor, **kwargs)


def time_reverse(t: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """x(-t): flip signal about t = 0."""
    return -t[::-1], x[::-1]


# ---------------------------------------------------------------------------
# Energy and power
# ---------------------------------------------------------------------------

def signal_energy_ct(t: np.ndarray, x: np.ndarray) -> float:
    """Approximate energy of a continuous-time signal via trapezoidal integration.
    E = ∫ |x(t)|² dt
    """
    return float(np.trapezoid(np.abs(x) ** 2, t))


def signal_energy_dt(x: np.ndarray) -> float:
    """Energy of a discrete-time signal.  E = Σ |x[n]|²"""
    return float(np.sum(np.abs(x) ** 2))


def signal_power_ct(t: np.ndarray, x: np.ndarray) -> float:
    """Average power of a continuous-time signal.
    P = (1/T) ∫ |x(t)|² dt  over the given interval.
    """
    T = t[-1] - t[0]
    if T == 0:
        return 0.0
    return signal_energy_ct(t, x) / T


def signal_power_dt(x: np.ndarray) -> float:
    """Average power of a discrete-time signal.  P = (1/N) Σ |x[n]|²"""
    N = len(x)
    if N == 0:
        return 0.0
    return signal_energy_dt(x) / N


# ---------------------------------------------------------------------------
# LTI system helpers
# ---------------------------------------------------------------------------

def check_linearity(system_func, t: np.ndarray,
                    x1: np.ndarray, x2: np.ndarray,
                    a: float = 2.0, b: float = 3.0) -> dict:
    """Test whether a system_func is linear by checking superposition.

    Compares system(a·x1 + b·x2) with a·system(x1) + b·system(x2).
    Returns dict with both outputs and the max absolute error.
    """
    y1 = system_func(t, x1)
    y2 = system_func(t, x2)
    y_combined_input = system_func(t, a * x1 + b * x2)
    y_combined_output = a * y1 + b * y2
    error = np.max(np.abs(y_combined_input - y_combined_output))
    return {
        "y_combined_input": y_combined_input,
        "y_combined_output": y_combined_output,
        "error": error,
        "is_linear": error < 1e-10,
    }


def check_time_invariance(system_func, t: np.ndarray,
                          x_func, shift: float,
                          **kwargs) -> dict:
    """Test whether a system_func is time-invariant.

    Compares system(x(t - t0)) with y(t - t0) where y = system(x(t)).
    x_func must be a callable: x_func(t, **kwargs) -> array.
    """
    dt = t[1] - t[0]
    x_original = x_func(t, **kwargs)
    y_original = system_func(t, x_original)

    x_shifted = x_func(t - shift, **kwargs)
    y_from_shifted = system_func(t, x_shifted)

    shift_samples = int(round(shift / dt))
    y_shifted = np.roll(y_original, shift_samples)
    # Zero out the rolled-in region for a fair comparison
    if shift_samples > 0:
        y_shifted[:shift_samples] = 0
        y_from_shifted[:shift_samples] = 0
    elif shift_samples < 0:
        y_shifted[shift_samples:] = 0
        y_from_shifted[shift_samples:] = 0

    valid = slice(abs(shift_samples) + 10, len(t) - abs(shift_samples) - 10)
    error = np.max(np.abs(y_from_shifted[valid] - y_shifted[valid]))
    return {
        "y_from_shifted_input": y_from_shifted,
        "y_original_shifted": y_shifted,
        "error": error,
        "is_time_invariant": error < 1e-6,
    }


# ---------------------------------------------------------------------------
# Convolution
# ---------------------------------------------------------------------------

def convolve_ct(t: np.ndarray, x: np.ndarray,
                h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Continuous-time convolution via numerical integration.

    Returns (t_out, y) where t_out has length len(t) + len(h) - 1
    and is aligned so that the result starts at 2*t[0].
    """
    dt = t[1] - t[0]
    y = np.convolve(x, h) * dt
    t_out = np.arange(len(y)) * dt + 2 * t[0]
    return t_out, y


def convolve_step_by_step(x: np.ndarray, h: np.ndarray,
                          t_eval: int) -> dict:
    """Show the intermediate steps of convolution at one output time index.

    For educational use: returns the flipped h, shifted h, product, and area.
    All signals are defined on integer indices starting at 0.
    """
    N = len(x)
    M = len(h)
    h_flipped = h[::-1]

    # Pad to allow shifting
    pad = M - 1
    x_padded = np.concatenate([np.zeros(pad), x, np.zeros(pad)])
    h_shifted = np.zeros_like(x_padded)

    start = t_eval
    end = start + M
    if 0 <= start and end <= len(x_padded):
        h_shifted[start:end] = h_flipped

    product = x_padded * h_shifted
    area = np.sum(product)

    return {
        "x_padded": x_padded,
        "h_shifted": h_shifted,
        "product": product,
        "output_value": area,
        "indices": np.arange(len(x_padded)) - pad,
    }


# ---------------------------------------------------------------------------
# Fourier helpers (educational, not production FFT)
# ---------------------------------------------------------------------------

def fourier_transform_ct(t: np.ndarray, x: np.ndarray,
                         freqs: Optional[np.ndarray] = None
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the continuous-time Fourier Transform numerically.

    X(f) = ∫ x(t) e^{-j2πft} dt   (approximated via trapezoidal rule)

    Parameters
    ----------
    t     : time vector
    x     : signal values
    freqs : frequency vector (Hz). If None, auto-generated.

    Returns
    -------
    freqs, X : frequency vector and complex spectrum
    """
    dt = t[1] - t[0]
    if freqs is None:
        N = len(t)
        freqs = np.fft.fftshift(np.fft.fftfreq(N, dt))
    X = np.array([np.trapezoid(x * np.exp(-1j * 2 * np.pi * f * t), t)
                  for f in freqs])
    return freqs, X


def fourier_transform_fft(x: np.ndarray, fs: float
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the Fourier Transform using FFT (fast, practical).

    Returns (freqs, X_magnitude) with frequencies in Hz.
    """
    N = len(x)
    X = np.fft.fft(x) / N
    freqs = np.fft.fftfreq(N, 1 / fs)
    # Shift to centre zero-frequency
    return np.fft.fftshift(freqs), np.fft.fftshift(X)


def inverse_fft(X: np.ndarray, N: int) -> np.ndarray:
    """Inverse FFT: spectrum → time signal."""
    return np.real(np.fft.ifft(np.fft.ifftshift(X) * N))


def compute_spectrogram(x: np.ndarray, fs: float,
                        window_size: int = 256,
                        hop_size: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a simple spectrogram (magnitude STFT).

    Returns (times, freqs, S) where S is the magnitude matrix.
    """
    n_windows = (len(x) - window_size) // hop_size + 1
    freqs = np.fft.rfftfreq(window_size, 1 / fs)
    times = np.arange(n_windows) * hop_size / fs
    S = np.zeros((len(freqs), n_windows))

    window = np.hanning(window_size)
    for i in range(n_windows):
        start = i * hop_size
        segment = x[start:start + window_size] * window
        S[:, i] = np.abs(np.fft.rfft(segment)) / window_size

    return times, freqs, S


# ---------------------------------------------------------------------------
# Filtering helpers
# ---------------------------------------------------------------------------

def ideal_lowpass_impulse(t: np.ndarray, cutoff: float) -> np.ndarray:
    """Impulse response of an ideal low-pass filter: 2·fc·sinc(2·fc·t)."""
    return 2 * cutoff * np.sinc(2 * cutoff * t)


def apply_frequency_filter(x: np.ndarray, fs: float,
                           low: Optional[float] = None,
                           high: Optional[float] = None) -> np.ndarray:
    """Apply an ideal brick-wall frequency filter via FFT.

    Parameters
    ----------
    low  : lower cutoff in Hz (None = no lower bound = low-pass)
    high : upper cutoff in Hz (None = no upper bound = high-pass)
    """
    N = len(x)
    X = np.fft.fft(x)
    freqs = np.fft.fftfreq(N, 1 / fs)

    mask = np.ones(N, dtype=bool)
    if high is not None:
        mask &= np.abs(freqs) <= high
    if low is not None:
        mask &= np.abs(freqs) >= low

    X_filtered = X * mask
    return np.real(np.fft.ifft(X_filtered))


def build_harmonic_signal(t: np.ndarray, fundamental: float,
                          amplitudes: list,
                          phases: Optional[list] = None) -> np.ndarray:
    """Build a signal from a fundamental + harmonics.

    amplitudes[0] → fundamental, amplitudes[1] → 2nd harmonic, etc.
    """
    if phases is None:
        phases = [0.0] * len(amplitudes)
    x = np.zeros_like(t)
    for k, (amp, phi) in enumerate(zip(amplitudes, phases), start=1):
        x += amp * np.sin(2 * np.pi * k * fundamental * t + phi)
    return x


# ---------------------------------------------------------------------------
# Windowing
# ---------------------------------------------------------------------------

def apply_window(x: np.ndarray, window_type: str = "hann") -> np.ndarray:
    """Apply a window function to a signal.

    Supported types: 'rect', 'hann', 'hamming', 'blackman'.
    """
    N = len(x)
    windows = {
        "rect": np.ones(N),
        "hann": np.hanning(N),
        "hamming": np.hamming(N),
        "blackman": np.blackman(N),
    }
    w = windows.get(window_type, np.ones(N))
    return x * w


# ---------------------------------------------------------------------------
# Periodic signals
# ---------------------------------------------------------------------------

def periodic_pulse_train(t: np.ndarray, period: float,
                         pulse_width: float,
                         amp: float = 1.0) -> np.ndarray:
    """Generate a periodic rectangular pulse train.

    Parameters
    ----------
    t           : time vector
    period      : repetition period T (seconds)
    pulse_width : width of each pulse (seconds)
    amp         : pulse amplitude
    """
    phase = np.mod(t, period)
    return np.where(phase < pulse_width, amp, 0.0)


def square_wave(t: np.ndarray, freq: float = 1.0,
                amp: float = 1.0) -> np.ndarray:
    """Square wave: 50% duty cycle at the given frequency."""
    return amp * np.sign(np.sin(2 * np.pi * freq * t))


# ---------------------------------------------------------------------------
# Sampling and quantization
# ---------------------------------------------------------------------------

def sample_signal(t: np.ndarray, x: np.ndarray,
                  fs_new: float) -> Tuple[np.ndarray, np.ndarray]:
    """Down-sample a continuous signal to a new sampling rate.

    Parameters
    ----------
    t      : original dense time vector
    x      : original signal values
    fs_new : desired sampling frequency (Hz)

    Returns
    -------
    t_sampled, x_sampled
    """
    dt_new = 1.0 / fs_new
    t_sampled = np.arange(t[0], t[-1], dt_new)
    x_sampled = np.interp(t_sampled, t, x)
    return t_sampled, x_sampled


def quantize_signal(x: np.ndarray, n_bits: int = 8) -> np.ndarray:
    """Quantize a signal to a given bit depth.

    Maps the signal range to 2^n_bits discrete levels.
    """
    n_levels = 2 ** n_bits
    x_min, x_max = np.min(x), np.max(x)
    if x_max == x_min:
        return x.copy()
    step = (x_max - x_min) / n_levels
    x_q = np.round((x - x_min) / step) * step + x_min
    return x_q


def sinc_reconstruct(t_samples: np.ndarray, x_samples: np.ndarray,
                     t_reconstruct: np.ndarray) -> np.ndarray:
    """Reconstruct a continuous signal from samples using sinc interpolation.

    Parameters
    ----------
    t_samples      : sample time instants
    x_samples      : sample values
    t_reconstruct  : dense time vector for reconstruction
    """
    Ts = t_samples[1] - t_samples[0] if len(t_samples) > 1 else 1.0
    x_rec = np.zeros_like(t_reconstruct)
    for n, (ts, xs) in enumerate(zip(t_samples, x_samples)):
        x_rec += xs * np.sinc((t_reconstruct - ts) / Ts)
    return x_rec


# ---------------------------------------------------------------------------
# Noise generators
# ---------------------------------------------------------------------------

def white_noise(N: int, power: float = 1.0,
                seed: Optional[int] = None) -> np.ndarray:
    """Generate white Gaussian noise with a given power level."""
    rng = np.random.default_rng(seed)
    return np.sqrt(power) * rng.standard_normal(N)


# ---------------------------------------------------------------------------
# Frequency response
# ---------------------------------------------------------------------------

def frequency_response(t: np.ndarray, h: np.ndarray,
                       freqs: Optional[np.ndarray] = None
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the frequency response H(f) of an LTI system from its impulse response.

    H(f) = ∫ h(t) e^{-j2πft} dt   (Fourier transform of h)

    Parameters
    ----------
    t     : time vector
    h     : impulse response values
    freqs : frequency vector (Hz). If None, auto-generated via FFT.

    Returns
    -------
    freqs, H : frequency vector and complex frequency response
    """
    return fourier_transform_ct(t, h, freqs)


def frequency_response_fft(h: np.ndarray, fs: float
                            ) -> Tuple[np.ndarray, np.ndarray]:
    """Compute frequency response using FFT (fast, practical).

    Returns (freqs, H) with frequencies in Hz.
    """
    return fourier_transform_fft(h, fs)


# ---------------------------------------------------------------------------
# FIR / IIR filters
# ---------------------------------------------------------------------------

def fir_filter(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Apply a Finite Impulse Response (FIR) filter.

    y[n] = Σ_k  b[k] · x[n - k]

    Parameters
    ----------
    x : input signal
    b : filter coefficients (impulse response)

    Returns
    -------
    y : filtered output (same length as x)
    """
    y = np.convolve(x, b, mode="full")[:len(x)]
    return y


def iir_filter(x: np.ndarray, b: np.ndarray,
               a: np.ndarray) -> np.ndarray:
    """Apply an Infinite Impulse Response (IIR) filter (direct form I).

    y[n] = Σ_k b[k]·x[n-k]  -  Σ_k a[k]·y[n-k]   (a[0] is ignored / assumed 1)

    Parameters
    ----------
    x : input signal
    b : feed-forward (numerator) coefficients
    a : feed-back (denominator) coefficients, a[0] should be 1

    Returns
    -------
    y : filtered output (same length as x)
    """
    N = len(x)
    M_b = len(b)
    M_a = len(a)
    y = np.zeros(N)
    for n in range(N):
        # Feed-forward part
        for k in range(M_b):
            if n - k >= 0:
                y[n] += b[k] * x[n - k]
        # Feed-back part (skip a[0])
        for k in range(1, M_a):
            if n - k >= 0:
                y[n] -= a[k] * y[n - k]
    return y


def moving_average(x: np.ndarray, window: int = 5) -> np.ndarray:
    """Simple moving average filter (a basic FIR filter).

    Parameters
    ----------
    x      : input signal
    window : number of samples to average

    Returns
    -------
    y : smoothed signal (same length as x)
    """
    b = np.ones(window) / window
    return fir_filter(x, b)


# ---------------------------------------------------------------------------
# 1D convolution (CNN-style)
# ---------------------------------------------------------------------------

def conv1d(x: np.ndarray, kernel: np.ndarray,
           stride: int = 1) -> np.ndarray:
    """1D convolution as used in CNNs (cross-correlation, no flip).

    Parameters
    ----------
    x      : input signal (1-D)
    kernel : filter/kernel weights (1-D)
    stride : step size between successive applications

    Returns
    -------
    y : feature map (output)
    """
    K = len(kernel)
    N = len(x)
    out_len = (N - K) // stride + 1
    y = np.zeros(out_len)
    for i in range(out_len):
        start = i * stride
        y[i] = np.dot(x[start:start + K], kernel)
    return y


def fourier_series_coefficients(t: np.ndarray, x: np.ndarray,
                                 period: float,
                                 n_harmonics: int = 10
                                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Fourier series coefficients of a periodic signal.

    Parameters
    ----------
    t           : time vector (should cover at least one period)
    x           : signal values
    period      : fundamental period T
    n_harmonics : number of harmonics to compute (0 to n_harmonics)

    Returns
    -------
    harmonics : array of harmonic indices [0, 1, 2, ..., n_harmonics]
    coeffs    : complex Fourier coefficients c_k
    """
    f0 = 1.0 / period
    harmonics = np.arange(0, n_harmonics + 1)
    coeffs = np.zeros(n_harmonics + 1, dtype=complex)
    # Use one period of data
    mask = (t >= t[0]) & (t < t[0] + period)
    t_p = t[mask]
    x_p = x[mask]
    for k in harmonics:
        integrand = x_p * np.exp(-1j * 2 * np.pi * k * f0 * t_p)
        coeffs[k] = np.trapezoid(integrand, t_p) / period
    return harmonics, coeffs


def triangle_wave(t: np.ndarray, freq: float = 1.0,
                  amp: float = 1.0) -> np.ndarray:
    """Triangle wave at the given frequency."""
    period = 1.0 / freq
    phase = np.mod(t, period) / period
    return amp * (4 * np.abs(phase - 0.5) - 1)


def sawtooth_wave(t: np.ndarray, freq: float = 1.0,
                  amp: float = 1.0) -> np.ndarray:
    """Sawtooth wave at the given frequency."""
    period = 1.0 / freq
    phase = np.mod(t, period) / period
    return amp * (2 * phase - 1)
