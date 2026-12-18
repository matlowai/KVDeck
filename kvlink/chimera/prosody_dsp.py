"""Formant-preserving WSOLA/PSOLA prosody DSP & single-actor persona minter.

Pure NumPy/SciPy DSP (lazily imported so ``import kvlink.chimera`` never pulls
in ``torch`` or even ``numpy`` on stdlib-only installs). Implements:
  - ``compute_adaptive_max_frames``: word-scaled codec frame ceiling preventing
    clip-tail truncation (`0%`).
  - ``wsola_time_scale``: strictly formant-preserving WSOLA time-scale
    modification (zero naive speed resampling / chipmunk formant drift).
  - ``psola_pitch_shift``: time-domain pitch-synchronous overlap-add (TD-PSOLA)
    F0 shifter preserving glottal cycles and vocal-tract formants with zero
    phase-vocoder buzz.
  - ``cepstral_vtl_warp``: cosine-tapered real-cepstrum vocal-tract length (VTL)
    formant envelope scaler leaving harmonic phases untouched.
  - ``apply_wsola_expressive_dial`` / ``craft_wsola_dial_v2_refs``: continuous
    ``0.0-1.0`` expressive prosody dial locked to base speaker formants.
  - ``mint_persona_variants``: deterministic single-actor multi-persona voice
    minter (``hero``, ``grumpy``, ``sage``, ``scout``, ``chronicler``) from one
    10-second clean studio microphone WAV.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
import struct
from typing import Any, Mapping, Optional, Sequence
import wave

DEFAULT_DSP_SAMPLE_RATE = 24_000
DEFAULT_DIAL_AXES: tuple[str, ...] = ("calm_to_urgent", "calm_to_hushed", "calm_to_excited")
DEFAULT_DIAL_ALPHAS: tuple[float, ...] = (0.00, 0.25, 0.50, 0.75, 1.00)
_SLOW_STYLE_HINTS = frozenset({"whisper", "hushed", "noir", "deadpan"})


def _require_numpy() -> Any:
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "kvlink.chimera.prosody_dsp audio transforms require numpy (pip install numpy)"
        ) from exc
    return np


def _optional_scipy_signal() -> Any:
    try:
        import scipy.signal as spsig  # type: ignore
    except ImportError:  # pragma: no cover
        return None
    return spsig


def compute_adaptive_max_frames(
    spoken_text: str,
    *,
    min_frames: int = 200,
    frames_per_word: float = 16.0,
    pad_frames: int = 60,
    max_frames: int = 768,
    style_hint: str = "calm",
) -> int:
    """Compute an adaptive word-scaled codec frame ceiling preventing tail truncation.

    Formula: ``max(min_frames, int(len(words) * frames_per_word + pad_frames))``,
    with extra headroom for slow speaking styles (``whisper`` / ``hushed`` /
    ``noir`` / ``deadpan``) and an upper safety cap ``max_frames``.
    """
    if min_frames < 1:
        raise ValueError(f"min_frames must be >= 1, got {min_frames}")
    if frames_per_word <= 0.0:
        raise ValueError(f"frames_per_word must be > 0, got {frames_per_word}")
    if pad_frames < 0:
        raise ValueError(f"pad_frames must be >= 0, got {pad_frames}")

    words = [w for w in str(spoken_text or "").strip().split() if w]
    n_words = len(words)
    base = max(int(min_frames), int(n_words * float(frames_per_word) + int(pad_frames)))
    hint = str(style_hint or "calm").strip().lower()
    if hint in _SLOW_STYLE_HINTS:
        slow_rate = max(float(frames_per_word) + 4.0, 20.0)
        slow_pad = int(pad_frames) + 20
        base = max(base, int(n_words * slow_rate + slow_pad))
    if max_frames > 0:
        return min(base, max(int(min_frames), int(max_frames)))
    return base


def apply_hann_edge_fade(wav: Any, sr: int = DEFAULT_DSP_SAMPLE_RATE, fade_ms: float = 10.0) -> Any:
    """Apply symmetric raised-cosine (Hann) fade-in and fade-out at clip edges."""
    np = _require_numpy()
    w = np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    if w.size < 4 or fade_ms <= 0.0:
        return w
    n_fade = min(int(round(fade_ms * 0.001 * sr)), w.size // 4)
    if n_fade > 1:
        t = np.linspace(0.0, math.pi, n_fade, dtype=np.float32)
        w[:n_fade] *= 0.5 * (1.0 - np.cos(t))
        w[-n_fade:] *= 0.5 * (1.0 + np.cos(t))
    return w


def apply_cosine_fade_out(wav: Any, sr: int = DEFAULT_DSP_SAMPLE_RATE, fade_ms: float = 20.0) -> Any:
    """Apply a click-free raised-cosine fade-out for clean barge-in abort tails."""
    np = _require_numpy()
    w = np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    if w.size < 2 or fade_ms <= 0.0:
        return w
    n_fade = min(int(round(fade_ms * 0.001 * sr)), w.size)
    if n_fade > 1:
        t = np.linspace(0.0, math.pi, n_fade, dtype=np.float32)
        w[-n_fade:] *= 0.5 * (1.0 + np.cos(t))
    return w


def trim_edge_silence(
    wav: Any,
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
    *,
    thresh_db: float = -44.0,
    pad_ms: float = 25.0,
    max_sec: Optional[float] = None,
) -> Any:
    """Trim leading/trailing silence while preserving natural breath pads."""
    np = _require_numpy()
    w = np.asarray(wav, dtype=np.float32).reshape(-1)
    if w.size < int(0.08 * sr):
        return w.copy()
    thr = 10.0 ** (float(thresh_db) / 20.0)
    idx = np.where(np.abs(w) > thr)[0]
    if idx.size == 0:
        out = w.copy()
    else:
        pad = int(round(pad_ms * 0.001 * sr))
        i0 = max(0, int(idx[0]) - pad)
        i1 = min(w.size, int(idx[-1]) + pad)
        out = w[i0:i1].copy()
    if max_sec is not None and max_sec > 0.0:
        max_n = int(round(float(max_sec) * sr))
        if out.size > max_n:
            out = out[:max_n].copy()
    return apply_hann_edge_fade(out, sr, fade_ms=8.0)


def detect_clicks(wav: Any, sr: int = DEFAULT_DSP_SAMPLE_RATE) -> tuple[int, float, int]:
    """Detect audible waveform discontinuities / clicks.

    Returns ``(click_count, max_abs_diff, peak_index)``.
    """
    np = _require_numpy()
    w = np.asarray(wav, dtype=np.float64).reshape(-1)
    if w.size < 16:
        return 0, 0.0, 0
    diffs = np.abs(np.diff(w))
    win = max(16, int(round(0.010 * sr)))
    rms = float(np.sqrt(np.mean(w * w) + 1e-12))
    thr = max(0.25, 6.0 * rms)
    max_idx = int(np.argmax(diffs))
    max_diff = float(diffs[max_idx])
    hits = np.where(diffs > thr)[0]
    if hits.size == 0:
        return 0, round(max_diff, 6), max_idx
    # Group adjacent samples within a 10 ms refractory window into single click events
    count = 1
    last = int(hits[0])
    for h in hits[1:]:
        ih = int(h)
        if ih - last >= win:
            count += 1
            last = ih
    return count, round(max_diff, 6), max_idx


def wsola_time_scale(
    wav: Any,
    rate: float,
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
    *,
    win_ms: float = 28.0,
    search_ms: float = 12.0,
) -> Any:
    """Strictly formant-preserving WSOLA time-scale modification.

    ``rate > 1.0`` speeds up speech (shorter duration) while keeping vocal-tract
    formants (F1/F2/F3) and fundamental pitch F0 invariant (zero chipmunk shift).
    ``rate < 1.0`` slows down speech (longer duration) with identical invariance.
    """
    np = _require_numpy()
    spsig = _optional_scipy_signal()

    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    n_in = x.size
    rate_f = float(rate)
    if rate_f <= 0.25 or rate_f >= 4.0:
        raise ValueError(f"WSOLA rate out of safe range (0.25, 4.0): {rate}")
    if n_in < 128 or abs(rate_f - 1.0) < 1e-4:
        return x.astype(np.float32)

    win_len = max(64, int(round(win_ms * 0.001 * sr)))
    if win_len % 2 == 1:
        win_len += 1
    hop_s = win_len // 2
    search_rad = max(16, int(round(search_ms * 0.001 * sr)))

    if n_in <= win_len + hop_s:
        return x.astype(np.float32)

    hann = np.hanning(win_len).astype(np.float64)
    out_len = max(win_len, int(round(n_in / rate_f)))
    out = np.zeros(out_len + win_len, dtype=np.float64)
    wsum = np.zeros(out_len + win_len, dtype=np.float64)

    out[:win_len] += x[:win_len] * hann
    wsum[:win_len] += hann
    prev_in = 0

    n_frames = max(1, (out_len - win_len) // hop_s + 1)
    max_in_start = n_in - win_len

    for k in range(1, n_frames):
        out_pos = k * hop_s
        nom_in = max(0, min(max_in_start, int(round(out_pos * rate_f))))
        ref_start = prev_in + hop_s
        if ref_start + win_len <= n_in:
            ref_seg = x[ref_start : ref_start + win_len]
            c_lo = max(0, nom_in - search_rad)
            c_hi = min(max_in_start, nom_in + search_rad)
            if c_hi > c_lo:
                region = x[c_lo : c_hi + win_len]
                if spsig is not None:
                    corr = spsig.correlate(region, ref_seg, mode="valid", method="fft")
                else:
                    n_cands = c_hi - c_lo + 1
                    strides = (region.strides[0], region.strides[0])
                    mat = np.lib.stride_tricks.as_strided(region, shape=(n_cands, win_len), strides=strides)
                    corr = mat @ ref_seg
                csq = np.concatenate(([0.0], np.cumsum(region * region)))
                cand_energy = np.maximum(csq[win_len:] - csq[:-win_len], 1e-12)
                ncc = corr[: len(cand_energy)] / np.sqrt(cand_energy)
                best_in = c_lo + int(np.argmax(ncc))
            else:
                best_in = nom_in
        else:
            best_in = nom_in

        out[out_pos : out_pos + win_len] += x[best_in : best_in + win_len] * hann
        wsum[out_pos : out_pos + win_len] += hann
        prev_in = best_in

    valid_len = min(out_len, out.size)
    y = out[:valid_len] / np.maximum(wsum[:valid_len], 1e-6)
    return apply_hann_edge_fade(y.astype(np.float32), sr, fade_ms=10.0)


wsola_time_stretch = wsola_time_scale


def estimate_f0_track(
    wav: Any,
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
    *,
    fmin: float = 65.0,
    fmax: float = 360.0,
    hop_ms: float = 10.0,
    win_ms: float = 40.0,
) -> tuple[Any, Any, int]:
    """Estimate a median-smoothed autocorrelation F0 track ``(f0_hz, voiced, hop)``."""
    np = _require_numpy()
    x64 = np.asarray(wav, dtype=np.float64).reshape(-1)
    hop = max(16, int(round(hop_ms * 1e-3 * sr)))
    win = max(64, int(round(win_ms * 1e-3 * sr)))
    min_lag = max(4, int(sr / max(fmax, 1.0)))
    max_lag = min(win - 2, int(sr / max(fmin, 1.0)))
    n_fr = max(1, (x64.size - win) // hop + 1)
    f0 = np.zeros(n_fr, dtype=np.float64)
    voiced = np.zeros(n_fr, dtype=bool)
    nfft = 1 << int(math.ceil(math.log2(max(64, 2 * win))))

    for i in range(n_fr):
        s0 = i * hop
        seg = x64[s0 : s0 + win]
        if seg.size < win or float(np.sqrt(np.mean(seg * seg) + 1e-12)) < 0.012:
            continue
        seg = seg - np.mean(seg)
        sp = np.fft.rfft(seg, n=nfft)
        ac = np.fft.irfft(sp * np.conj(sp), n=nfft)[:win]
        if ac[0] <= 1e-9:
            continue
        ac /= ac[0]
        sl = ac[min_lag:max_lag]
        if sl.size == 0:
            continue
        pk = int(np.argmax(sl))
        best_lag = min_lag + pk
        if sl[pk] > 0.35:
            half_lag = best_lag // 2
            if half_lag >= min_lag + 2:
                lo = max(min_lag, half_lag - 3)
                hi = min(max_lag, half_lag + 4)
                pk2 = int(np.argmax(ac[lo:hi])) + lo
                if ac[pk2] > 0.85 * sl[pk]:
                    best_lag = pk2
            f0[i] = float(sr) / float(best_lag)
            voiced[i] = True

    v_idx = np.where(voiced)[0]
    if v_idx.size >= 3:
        med_global = float(np.median(f0[v_idx]))
        for i in v_idx:
            if f0[i] > 1.65 * med_global:
                f0[i] *= 0.5
            elif f0[i] < 0.60 * med_global:
                f0[i] *= 2.0
        f0_s = f0.copy()
        for i in v_idx:
            nbrs = [f0[j] for j in range(max(0, int(i) - 2), min(n_fr, int(i) + 3)) if voiced[j]]
            f0_s[i] = float(np.median(nbrs))
        f0 = f0_s
    return f0, voiced, hop


def psola_pitch_shift(
    wav: Any,
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
    semitones: float = 0.0,
    *,
    f0_range: tuple[float, float] = (65.0, 360.0),
) -> Any:
    """Pure Time-Domain Pitch-Synchronous Overlap-Add (TD-PSOLA) F0 shifter.

    Operates strictly on glottal pitch-synchronous waveform cycles, preserving
    vocal-tract formants with zero phase-vocoder metallic buzz.
    """
    np = _require_numpy()
    if abs(float(semitones)) < 1e-4:
        return np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    if abs(float(semitones)) > 12.0:
        raise ValueError(f"semitones out of safe natural range [-12, 12]: {semitones}")

    ratio = 2.0 ** (float(semitones) / 12.0)
    x64 = np.asarray(wav, dtype=np.float64).reshape(-1)
    n = x64.size
    if n < 256:
        return x64.astype(np.float32)

    f0_tr, voiced_tr, hop = estimate_f0_track(x64, sr, fmin=f0_range[0], fmax=f0_range[1])
    med_f0 = float(np.median(f0_tr[voiced_tr])) if np.any(voiced_tr) else 0.5 * (f0_range[0] + f0_range[1])
    default_period = max(24, int(round(sr / max(med_f0, 40.0))))

    marks: list[tuple[int, int, bool]] = []
    pos = default_period
    while pos < n - default_period:
        fi = min(len(f0_tr) - 1, pos // hop)
        if voiced_tr[fi] and f0_tr[fi] > 45.0:
            t0 = max(20, int(round(sr / f0_tr[fi])))
            rad = max(4, t0 // 4)
            lo = max(0, pos - rad)
            hi = min(n, pos + rad + 1)
            best = lo + int(np.argmax(x64[lo:hi]))
            marks.append((best, t0, True))
            pos = best + t0
        else:
            t0 = max(24, int(round(0.010 * sr)))
            marks.append((pos, t0, False))
            pos += t0

    if len(marks) < 4:
        return x64.astype(np.float32)

    m_pos = np.array([m[0] for m in marks], dtype=np.int64)
    m_t0 = np.array([m[1] for m in marks], dtype=np.int64)
    m_v = np.array([m[2] for m in marks], dtype=bool)

    out = np.zeros(n, dtype=np.float64)
    wsum = np.zeros(n, dtype=np.float64)
    t_syn = float(m_pos[0])
    while t_syn < n - default_period:
        idx = int(np.searchsorted(m_pos, int(round(t_syn))))
        idx = max(0, min(len(m_pos) - 1, idx))
        if idx > 0 and abs(m_pos[idx - 1] - t_syn) < abs(m_pos[idx] - t_syn):
            idx -= 1
        c_an = int(m_pos[idx])
        t0 = int(m_t0[idx])
        is_v = bool(m_v[idx])
        hw = t0
        win_len = 2 * hw + 1
        win = np.hanning(win_len)

        s0, s1 = c_an - hw, c_an + hw + 1
        grain = np.zeros(win_len, dtype=np.float64)
        g0 = max(0, -s0)
        g1 = win_len - max(0, s1 - n)
        xs0, xs1 = max(0, s0), min(n, s1)
        grain[g0:g1] = x64[xs0:xs1] * win[g0:g1]

        c_syn = int(round(t_syn))
        d0, d1 = c_syn - hw, c_syn + hw + 1
        dg0 = max(0, -d0)
        dg1 = win_len - max(0, d1 - n)
        od0, od1 = max(0, d0), min(n, d1)
        if od1 > od0:
            out[od0:od1] += grain[dg0:dg1]
            wsum[od0:od1] += win[dg0:dg1]
        step = (t0 / ratio) if is_v else float(t0)
        t_syn += max(16.0, step)

    y = np.where(wsum > 1e-4, out / np.maximum(wsum, 1e-4), x64)
    return apply_hann_edge_fade(y.astype(np.float32), sr, fade_ms=8.0)


td_psola_pitch_shift = psola_pitch_shift


def cepstral_vtl_warp(
    wav: Any,
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
    vtl_scale: float = 1.0,
    *,
    lifter_ms: float = 1.30,
    n_fft: int = 1024,
    hop: int = 256,
) -> Any:
    """Vocal-Tract Length (VTL) formant envelope scaler via cosine-tapered cepstrum.

    ``vtl_scale > 1.0`` (e.g. ``1.06``) lengthens the virtual vocal tract and shifts
    formants down by ``1 / vtl_scale``.
    ``vtl_scale < 1.0`` (e.g. ``0.94``) shortens the virtual vocal tract and shifts
    formants up by ``1 / vtl_scale``.
    Harmonic phases remain untouched (zero phase-vocoder buzz).
    """
    np = _require_numpy()
    scale_f = float(vtl_scale)
    if scale_f <= 0.70 or scale_f >= 1.40:
        raise ValueError(f"vtl_scale out of safe range (0.70, 1.40): {vtl_scale}")
    if abs(scale_f - 1.0) < 1e-4:
        return np.asarray(wav, dtype=np.float32).reshape(-1).copy()

    x64 = np.asarray(wav, dtype=np.float64).reshape(-1)
    n = x64.size
    if n < 64:
        return x64.astype(np.float32)

    pad = n_fft
    pad_mode = "reflect" if n > pad else "edge"
    xp = np.pad(x64, (pad, pad), mode=pad_mode)
    win = np.hanning(n_fft)
    n_fr = 1 + (xp.size - n_fft) // hop
    out = np.zeros(xp.size, dtype=np.float64)
    wsum = np.zeros(xp.size, dtype=np.float64)

    n_bins = n_fft // 2 + 1
    freqs = np.arange(n_bins, dtype=np.float64)
    src_bins = np.clip(freqs * scale_f, 0.0, n_bins - 1.0)
    f_hz = freqs * (float(sr) / float(n_fft))
    band_w = np.clip((f_hz - 130.0) / 180.0, 0.0, 1.0) * np.clip((8800.0 - f_hz) / 1400.0, 0.0, 1.0)

    lifter_q = max(10, int(round(lifter_ms * 1e-3 * sr)))
    lifter = np.zeros(n_fft, dtype=np.float64)
    lifter[0] = 1.0
    taper = 6
    for q in range(1, min(n_fft // 2, lifter_q + taper)):
        w_q = 1.0 if q < lifter_q else 0.5 * (1.0 + math.cos(math.pi * (q - lifter_q) / float(taper)))
        lifter[q] = w_q
        lifter[n_fft - q] = w_q

    for i in range(n_fr):
        s0 = i * hop
        frame = xp[s0 : s0 + n_fft] * win
        spec = np.fft.rfft(frame)
        log_mag = np.log(np.maximum(np.abs(spec), 1e-7))
        cep = np.fft.irfft(log_mag, n=n_fft)
        env_log = np.fft.rfft(cep * lifter).real
        env_warp = np.interp(src_bins, freqs, env_log)
        delta_log = np.clip(env_warp - env_log, -1.10, 1.10)
        gain = np.exp(delta_log * band_w)
        out[s0 : s0 + n_fft] += np.fft.irfft(spec * gain, n=n_fft) * win
        wsum[s0 : s0 + n_fft] += win * win

    y = out[pad : pad + n] / np.maximum(wsum[pad : pad + n], 1e-8)
    r0 = float(np.sqrt(np.mean(x64 * x64) + 1e-12))
    r1 = float(np.sqrt(np.mean(y * y) + 1e-12))
    y = y * (r0 / max(r1, 1e-8))
    return apply_hann_edge_fade(y.astype(np.float32), sr, fade_ms=8.0)


def _rbj_biquad_coeffs(
    kind: str,
    sr: int,
    freq_hz: float,
    q: float = 0.707,
    gain_db: float = 0.0,
) -> tuple[Any, Any]:
    np = _require_numpy()
    w0 = 2.0 * math.pi * max(10.0, min(float(freq_hz), 0.48 * sr)) / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(float(q), 0.1))
    if kind == "highpass":
        b0, b1, b2 = (1.0 + cos_w0) * 0.5, -(1.0 + cos_w0), (1.0 + cos_w0) * 0.5
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif kind == "lowpass":
        b0, b1, b2 = (1.0 - cos_w0) * 0.5, 1.0 - cos_w0, (1.0 - cos_w0) * 0.5
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif kind == "peaking":
        amp = 10.0 ** (float(gain_db) / 40.0)
        b0, b1, b2 = 1.0 + alpha * amp, -2.0 * cos_w0, 1.0 - alpha * amp
        a0, a1, a2 = 1.0 + alpha / amp, -2.0 * cos_w0, 1.0 - alpha / amp
    else:
        raise ValueError(f"Unsupported biquad kind: {kind!r}")
    return (
        np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64),
        np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64),
    )


def apply_biquad(
    wav: Any,
    sr: int,
    kind: str,
    freq_hz: float,
    q: float = 0.707,
    gain_db: float = 0.0,
) -> Any:
    """Apply an RBJ biquad filter (``highpass``, ``lowpass``, ``peaking``) without torch."""
    np = _require_numpy()
    spsig = _optional_scipy_signal()
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if freq_hz <= 0.0 or arr.size < 8 or (kind == "peaking" and abs(gain_db) < 1e-4):
        return arr.copy()
    b, a = _rbj_biquad_coeffs(kind, sr, freq_hz, q=q, gain_db=gain_db)
    if spsig is not None:
        return spsig.lfilter(b, a, arr.astype(np.float64)).astype(np.float32)
    x = arr.astype(np.float64)
    n = x.size
    n_fft = 1 << int(math.ceil(math.log2(max(64, n + 256))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0)
    z1 = np.exp(-2j * math.pi * freqs)
    z2 = z1 * z1
    tf = (b[0] + b[1] * z1 + b[2] * z2) / (a[0] + a[1] * z1 + a[2] * z2)
    return np.fft.irfft(np.fft.rfft(x, n=n_fft) * tf, n=n_fft)[:n].astype(np.float32)


def measure_formant_envelope_shift_pct(
    ref_base: Any,
    ref_mod: Any,
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
) -> dict[str, float]:
    """Measure vocal-tract spectral envelope shift (300-3400 Hz) between two stems."""
    np = _require_numpy()

    def _band_centroid(w: Any) -> float:
        x = np.asarray(w, dtype=np.float64).reshape(-1)
        n_fft = 2048
        hop = 512
        if x.size < n_fft:
            x = np.pad(x, (0, n_fft - x.size))
        hann = np.hanning(n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        mask = (freqs >= 300.0) & (freqs <= 3400.0)
        f_sub = freqs[mask]
        cents: list[float] = []
        for i in range(0, x.size - n_fft + 1, hop):
            seg = x[i : i + n_fft]
            if float(np.sqrt(np.mean(seg * seg))) < 0.015:
                continue
            mag = np.abs(np.fft.rfft(seg * hann))[mask]
            s = float(np.sum(mag))
            if s > 1e-8:
                cents.append(float(np.sum(f_sub * mag) / s))
        return float(np.median(cents)) if cents else 0.0

    c0 = _band_centroid(ref_base)
    c1 = _band_centroid(ref_mod)
    shift_pct = ((c1 - c0) / max(c0, 1e-6)) * 100.0
    return {
        "base_formant_band_hz": round(c0, 2),
        "mod_formant_band_hz": round(c1, 2),
        "shift_pct": round(shift_pct, 2),
    }


def _normalize_rms(wav: Any, target_dbfs: float = -19.0, peak_limit: float = 0.90) -> Any:
    np = _require_numpy()
    w = np.asarray(wav, dtype=np.float64).reshape(-1)
    if w.size == 0:
        return w.astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(w * w) + 1e-12))
    target_rms = 10.0 ** (float(target_dbfs) / 20.0)
    y = w * (target_rms / max(cur_rms, 1e-8))
    pk = float(np.max(np.abs(y)))
    if pk > peak_limit:
        y = np.tanh(y / peak_limit) * peak_limit
    return y.astype(np.float32)


def apply_wsola_expressive_dial(
    wav: Any,
    *,
    alpha: float = 0.0,
    axis: str = "calm_to_urgent",
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
) -> Any:
    """Apply the Wave 26 formant-preserving WSOLA-v2 expressive dial (`alpha` in `[0, 1]`)."""
    np = _require_numpy()
    a = max(0.0, min(1.0, float(alpha)))
    base = _normalize_rms(wav, target_dbfs=-19.0, peak_limit=0.88)
    if a <= 1e-6:
        return apply_hann_edge_fade(base, sr, fade_ms=10.0)

    base_rms = float(np.sqrt(np.mean(base.astype(np.float64) ** 2) + 1e-12))

    def _set_rel_gain(w: Any, delta_db: float) -> Any:
        cur = float(np.sqrt(np.mean(w.astype(np.float64) ** 2) + 1e-12))
        target = base_rms * (10.0 ** (delta_db / 20.0))
        y = w.astype(np.float64) * (target / max(cur, 1e-8))
        pk = float(np.max(np.abs(y))) if y.size else 0.0
        if pk > 0.92:
            y = np.tanh(y / 0.92) * 0.92
        return apply_hann_edge_fade(y.astype(np.float32), sr, fade_ms=10.0)

    ax = str(axis or "calm_to_urgent").strip().lower()
    if ax == "calm_to_urgent":
        w = wsola_time_scale(base, rate=1.0 + 0.14 * a, sr=sr)
        w = apply_biquad(w, sr, "peaking", freq_hz=135.0, q=1.15, gain_db=1.5 * a)
        w = apply_biquad(w, sr, "peaking", freq_hz=2600.0, q=0.90, gain_db=3.2 * a)
        return _set_rel_gain(w, delta_db=4.8 * a)
    if ax == "calm_to_hushed":
        w = wsola_time_scale(base, rate=1.0 - 0.08 * a, sr=sr)
        lp_cut = 11000.0 * ((3600.0 / 11000.0) ** a)
        w_lp = apply_biquad(w, sr, "lowpass", freq_hz=lp_cut, q=0.707)
        w = ((1.0 - a) * w + a * w_lp).astype(np.float32)
        return _set_rel_gain(w, delta_db=-7.8 * a)
    if ax == "calm_to_excited":
        w = wsola_time_scale(base, rate=1.0 + 0.12 * a, sr=sr)
        w = apply_biquad(w, sr, "peaking", freq_hz=150.0, q=1.10, gain_db=1.2 * a)
        w = apply_biquad(w, sr, "peaking", freq_hz=3100.0, q=0.85, gain_db=3.5 * a)
        return _set_rel_gain(w, delta_db=4.8 * a)
    raise ValueError(f"Unsupported WSOLA expressive dial axis: {axis!r}")


def craft_wsola_dial_v2_refs(
    dry_24k: Any,
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
) -> dict[str, Any]:
    """Build 18 strictly formant-preserving WSOLA/PSOLA v2 dial + blend reference stems."""
    np = _require_numpy()
    base = _normalize_rms(dry_24k, target_dbfs=-19.0, peak_limit=0.88)
    base_rms = float(np.sqrt(np.mean(base.astype(np.float64) ** 2) + 1e-12))

    def _set_rel_gain(w: Any, delta_db: float) -> Any:
        cur = float(np.sqrt(np.mean(w.astype(np.float64) ** 2) + 1e-12))
        target = base_rms * (10.0 ** (delta_db / 20.0))
        y = w.astype(np.float64) * (target / max(cur, 1e-8))
        pk = float(np.max(np.abs(y))) if y.size else 0.0
        if pk > 0.92:
            y = np.tanh(y / 0.92) * 0.92
        return apply_hann_edge_fade(y.astype(np.float32), sr, fade_ms=10.0)

    refs: dict[str, Any] = {}
    for ax in DEFAULT_DIAL_AXES:
        for a in DEFAULT_DIAL_ALPHAS:
            refs[f"{ax}__{a:.2f}"] = apply_wsola_expressive_dial(base, alpha=a, axis=ax, sr=sr)

    w_cu = wsola_time_scale(base, rate=1.06, sr=sr)
    w_cu = apply_biquad(w_cu, sr, "peaking", freq_hz=220.0, q=0.95, gain_db=1.6)
    w_cu = apply_biquad(w_cu, sr, "peaking", freq_hz=2700.0, q=0.90, gain_db=2.2)
    refs["blend__concerned_urgent"] = _set_rel_gain(w_cu, delta_db=2.6)

    w_ww = wsola_time_scale(base, rate=1.01, sr=sr)
    w_ww = apply_biquad(w_ww, sr, "lowpass", freq_hz=4500.0, q=0.707)
    w_ww = apply_biquad(w_ww, sr, "peaking", freq_hz=2400.0, q=1.00, gain_db=1.6)
    refs["blend__whispered_warning"] = _set_rel_gain(w_ww, delta_db=-4.2)

    w_wd = wsola_time_scale(base, rate=0.92, sr=sr)
    w_wd = apply_biquad(w_wd, sr, "peaking", freq_hz=200.0, q=0.95, gain_db=1.5)
    w_wd = apply_biquad(w_wd, sr, "lowpass", freq_hz=5800.0, q=0.707)
    refs["blend__wry_deadpan"] = _set_rel_gain(w_wd, delta_db=-1.2)
    return refs


@dataclass(frozen=True)
class PersonaMintSpec:
    """Acoustic blueprint for minting a distinct vocal persona from one 10s WAV."""

    persona_id: str
    display_name: str
    archetype: str
    f0_semitones: float = 0.0
    vtl_scale: float = 1.00
    rate_scale: float = 1.00
    tilt_low_hz: float = 180.0
    tilt_low_db: float = 0.0
    tilt_high_hz: float = 3200.0
    tilt_high_db: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "display_name": self.display_name,
            "archetype": self.archetype,
            "f0_semitones": self.f0_semitones,
            "vtl_scale": self.vtl_scale,
            "rate_scale": self.rate_scale,
            "tilt_low_hz": self.tilt_low_hz,
            "tilt_low_db": self.tilt_low_db,
            "tilt_high_hz": self.tilt_high_hz,
            "tilt_high_db": self.tilt_high_db,
        }


DEFAULT_PERSONA_PRESETS: dict[str, PersonaMintSpec] = {
    "hero": PersonaMintSpec(
        persona_id="hero",
        display_name="Studio Hero",
        archetype="Natural Studio Anchor (0.0st, VTL 1.00)",
        f0_semitones=0.0,
        vtl_scale=1.00,
        rate_scale=1.00,
        tilt_low_hz=180.0,
        tilt_low_db=0.0,
        tilt_high_hz=3200.0,
        tilt_high_db=0.0,
    ),
    "sage": PersonaMintSpec(
        persona_id="sage",
        display_name="Elder Sage",
        archetype="Deep Resonant Elder (-2.0st, VTL 1.06)",
        f0_semitones=-2.0,
        vtl_scale=1.06,
        rate_scale=0.93,
        tilt_low_hz=165.0,
        tilt_low_db=1.8,
        tilt_high_hz=4400.0,
        tilt_high_db=-1.6,
    ),
    "grumpy": PersonaMintSpec(
        persona_id="grumpy",
        display_name="Grumpy Mechanic",
        archetype="Gruff Low-Chest (-2.4st, VTL 1.07)",
        f0_semitones=-2.4,
        vtl_scale=1.07,
        rate_scale=0.95,
        tilt_low_hz=155.0,
        tilt_low_db=2.2,
        tilt_high_hz=3600.0,
        tilt_high_db=-1.2,
    ),
    "scout": PersonaMintSpec(
        persona_id="scout",
        display_name="Crisp Scout",
        archetype="Brisk Youthful Scout (+2.2st, VTL 0.94)",
        f0_semitones=+2.2,
        vtl_scale=0.94,
        rate_scale=1.08,
        tilt_low_hz=140.0,
        tilt_low_db=-1.4,
        tilt_high_hz=3300.0,
        tilt_high_db=1.8,
    ),
    "chronicler": PersonaMintSpec(
        persona_id="chronicler",
        display_name="Warm Chronicler",
        archetype="Warm Measured Storyteller (-1.4st, VTL 1.04)",
        f0_semitones=-1.4,
        vtl_scale=1.04,
        rate_scale=0.94,
        tilt_low_hz=210.0,
        tilt_low_db=1.5,
        tilt_high_hz=4200.0,
        tilt_high_db=-1.2,
    ),
}


def mint_persona_stem(
    source_wav: Any,
    spec: PersonaMintSpec | Mapping[str, Any],
    *,
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
    f0_range: tuple[float, float] = (65.0, 360.0),
    lifter_ms: float = 1.30,
) -> Any:
    """Deterministically mint one persona vocal stem from a single clean recording.

    Chain: TD-PSOLA F0 shift -> Cepstral VTL formant warp -> WSOLA cadence scaling
    -> subtle RBJ spectral tilt -> -19 dBFS clean normalization.
    """
    if isinstance(spec, PersonaMintSpec):
        f0_st = spec.f0_semitones
        vtl = spec.vtl_scale
        rate = spec.rate_scale
        tl_hz, tl_db = spec.tilt_low_hz, spec.tilt_low_db
        th_hz, th_db = spec.tilt_high_hz, spec.tilt_high_db
    else:
        f0_st = float(spec.get("f0_semitones", 0.0))
        vtl = float(spec.get("vtl_scale", 1.0))
        rate = float(spec.get("rate_scale", 1.0))
        tl_hz = float(spec.get("tilt_low_hz", 180.0))
        tl_db = float(spec.get("tilt_low_db", 0.0))
        th_hz = float(spec.get("tilt_high_hz", 3200.0))
        th_db = float(spec.get("tilt_high_db", 0.0))

    w = _normalize_rms(source_wav, target_dbfs=-19.0, peak_limit=0.90)
    if abs(f0_st) > 1e-4:
        w = psola_pitch_shift(w, sr=sr, semitones=f0_st, f0_range=f0_range)
    if abs(vtl - 1.0) > 1e-4:
        w = cepstral_vtl_warp(w, sr=sr, vtl_scale=vtl, lifter_ms=lifter_ms)
    if abs(rate - 1.0) > 1e-4:
        w = wsola_time_scale(w, rate=rate, sr=sr)
    if abs(tl_db) > 1e-4:
        w = apply_biquad(w, sr, "peaking", freq_hz=tl_hz, q=0.95, gain_db=tl_db)
    if abs(th_db) > 1e-4:
        w = apply_biquad(w, sr, "peaking", freq_hz=th_hz, q=0.85, gain_db=th_db)

    w = _normalize_rms(w, target_dbfs=-19.0, peak_limit=0.90)
    return apply_hann_edge_fade(w, sr, fade_ms=10.0)


def mint_persona_variants(
    source_wav: Any,
    *,
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
    personas: Optional[Sequence[str | PersonaMintSpec]] = None,
    f0_range: tuple[float, float] = (65.0, 360.0),
    lifter_ms: float = 1.30,
) -> dict[str, Any]:
    """Mint a cast of natural vocal personas (default: ``hero``, ``grumpy``, ``sage``)
    from ONE clean 10-second studio recording with zero robotic buzz.
    """
    target_specs: list[PersonaMintSpec] = []
    if personas is None:
        names: Sequence[str | PersonaMintSpec] = ("hero", "grumpy", "sage")
    else:
        names = personas
    for item in names:
        if isinstance(item, PersonaMintSpec):
            target_specs.append(item)
        else:
            key = str(item).strip().lower()
            if key not in DEFAULT_PERSONA_PRESETS:
                raise KeyError(
                    f"Unknown persona preset {item!r}; available: {sorted(DEFAULT_PERSONA_PRESETS)}"
                )
            target_specs.append(DEFAULT_PERSONA_PRESETS[key])

    minted: dict[str, Any] = {}
    for spec in target_specs:
        minted[spec.persona_id] = mint_persona_stem(
            source_wav,
            spec,
            sr=sr,
            f0_range=f0_range,
            lifter_ms=lifter_ms,
        )
    return minted


def craft_persona_style_slots(
    persona_wav: Any,
    *,
    sr: int = DEFAULT_DSP_SAMPLE_RATE,
    max_anchor_sec: float = 10.0,
    slot_sec: float = 5.2,
    chest_hz: float = 135.0,
    tilt_hz: float = 2650.0,
) -> dict[str, Any]:
    """Build 6 conditioning slots (``anchor_10s``, ``calm``, ``hushed``, ``urgent``,
    ``deadpan``, ``warm``) from a single minted persona stem.
    """
    np = _require_numpy()
    base_10s = trim_edge_silence(persona_wav, sr=sr, max_sec=max_anchor_sec)
    core_5s = trim_edge_silence(base_10s, sr=sr, max_sec=slot_sec)
    base_rms = float(np.sqrt(np.mean(core_5s.astype(np.float64) ** 2) + 1e-12))

    def _rel_gain(w: Any, delta_db: float) -> Any:
        cur = float(np.sqrt(np.mean(w.astype(np.float64) ** 2) + 1e-12))
        y = w.astype(np.float64) * ((base_rms * (10.0 ** (delta_db / 20.0))) / max(cur, 1e-8))
        pk = float(np.max(np.abs(y))) if y.size else 0.0
        if pk > 0.92:
            y = np.tanh(y / 0.92) * 0.92
        return apply_hann_edge_fade(y.astype(np.float32), sr, fade_ms=10.0)

    w_urgent = wsola_time_scale(core_5s, rate=1.10, sr=sr)
    w_urgent = apply_biquad(w_urgent, sr, "peaking", freq_hz=tilt_hz, q=0.90, gain_db=2.6)
    w_hushed = wsola_time_scale(core_5s, rate=0.93, sr=sr)
    w_hushed = apply_biquad(w_hushed, sr, "lowpass", freq_hz=4200.0, q=0.707)
    w_deadpan = wsola_time_scale(core_5s, rate=0.95, sr=sr)
    w_deadpan = apply_biquad(w_deadpan, sr, "peaking", freq_hz=chest_hz * 1.15, q=0.95, gain_db=1.2)
    w_deadpan = apply_biquad(w_deadpan, sr, "lowpass", freq_hz=6000.0, q=0.707)
    w_warm = wsola_time_scale(core_5s, rate=1.03, sr=sr)
    w_warm = apply_biquad(w_warm, sr, "peaking", freq_hz=tilt_hz, q=0.90, gain_db=1.2)

    return {
        "anchor_10s": base_10s,
        "calm": core_5s,
        "hushed": _rel_gain(w_hushed, -6.5),
        "urgent": _rel_gain(w_urgent, +3.6),
        "deadpan": _rel_gain(w_deadpan, -1.2),
        "warm": _rel_gain(w_warm, +1.0),
    }


def wav_bytes_to_float32(wav_bytes: bytes) -> tuple[Any, int]:
    """Decode mono/stereo PCM16 RIFF WAV bytes into mono float32 ``[-1, 1]`` + sample rate."""
    np = _require_numpy()
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Only 16-bit PCM WAV supported, got sample width {sw * 8} bits")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)
    return pcm.astype(np.float32), int(sr)


def float32_to_wav_bytes(wav: Any, sr: int = DEFAULT_DSP_SAMPLE_RATE) -> bytes:
    """Encode mono float32 ``[-1, 1]`` audio into PCM16 RIFF WAV bytes."""
    np = _require_numpy()
    arr = np.clip(np.asarray(wav, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = np.round(arr * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm)
    return buf.getvalue()


def pcm16_bytes_from_samples(samples: Sequence[float]) -> bytes:
    """Stdlib-safe PCM16 encoder for lightweight loopback chunks."""
    out = bytearray(len(samples) * 2)
    for i, s in enumerate(samples):
        clamped = max(-1.0, min(1.0, float(s)))
        val = max(-32767, min(32767, int(round(clamped * 32767.0))))
        struct.pack_into("<h", out, i * 2, val)
    return bytes(out)


__all__ = [
    "DEFAULT_DSP_SAMPLE_RATE",
    "DEFAULT_DIAL_AXES",
    "DEFAULT_DIAL_ALPHAS",
    "PersonaMintSpec",
    "DEFAULT_PERSONA_PRESETS",
    "compute_adaptive_max_frames",
    "apply_hann_edge_fade",
    "apply_cosine_fade_out",
    "trim_edge_silence",
    "detect_clicks",
    "wsola_time_scale",
    "wsola_time_stretch",
    "estimate_f0_track",
    "psola_pitch_shift",
    "td_psola_pitch_shift",
    "cepstral_vtl_warp",
    "apply_biquad",
    "measure_formant_envelope_shift_pct",
    "apply_wsola_expressive_dial",
    "craft_wsola_dial_v2_refs",
    "mint_persona_stem",
    "mint_persona_variants",
    "craft_persona_style_slots",
    "wav_bytes_to_float32",
    "float32_to_wav_bytes",
    "pcm16_bytes_from_samples",
]
