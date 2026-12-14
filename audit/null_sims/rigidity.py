"""Faithful numpy port of modules/spectral_mi.py calc_spectral_entropy_torch + calc_relative_entropy."""
import numpy as np


def spectral_entropy(acts):
    a = np.asarray(acts, dtype=np.float64)
    if a.ndim == 2:
        a = a[None]
    sig = a.mean(axis=-1)                       # [batch, seq]  (spectral_mi.py:61)
    f = np.fft.rfft(sig, axis=1)                # (spectral_mi.py:64)
    power = f.real ** 2 + f.imag ** 2
    p = power / (power.sum(axis=1, keepdims=True) + 1e-12)
    H = -(p * np.log(p + 1e-12)).sum(axis=1)
    return H.mean()


def rigidity(acts, window_size=5):
    """calc_relative_entropy (spectral_mi.py:78-127). window_size=None -> README formula (full length)."""
    a = np.asarray(acts, dtype=np.float64)
    if a.ndim == 2:
        a = a[None]
    L = a.shape[1]
    if window_size is None:
        window_size = L
    eff = min(L, window_size)
    if L > window_size:
        a = a[:, -window_size:, :]
    H = spectral_entropy(a)
    Hmax = np.log(eff // 2 + 1)
    r = 1 - H / Hmax if Hmax > 0 else 0.0
    return max(0.0, min(1.0, r))


def rigidity_1d(sig, window_size=5):
    sig = np.asarray(sig, dtype=np.float64)
    return rigidity(sig[None, :, None], window_size)
