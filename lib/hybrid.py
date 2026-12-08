"""Hybrid: keep the ORIGINAL waveform below the crossover (natural, no vocoder artifacts),
tone-matched to the AI output's balance, and take only the high band from the AI output."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly, welch, firwin2, oaconvolve as fftconvolve, correlate
from math import gcd

def to_rate(x, sr, target):
    if sr == target: return x
    g = gcd(sr, target); return resample_poly(x, target//g, sr//g)

def _env(x, sr, dec):
    from scipy.ndimage import uniform_filter1d
    x = sosfiltfilt(butter(4, [300, 7000], 'bp', fs=sr, output='sos'), x)
    # 20 ms smoothing removes the pitch-pulse ripple (else it locks onto a neighbouring pitch period).
    # The running mean can come out a hair below zero after loud parts followed by digital silence
    # (round-off); sqrt of that is NaN, which made the whole alignment fail (clamped to -15 ms).
    p = np.maximum(uniform_filter1d(x**2, int(0.020*sr)), 0.0)
    e = np.log(np.sqrt(p) + 1e-5)[::dec]
    return e - e.mean()


def align(ref, x, sr, max_ms=15):
    """shift x so it lines up with ref. Uses the loudness ENVELOPE, not the waveform:
    the AI output has its own phases, so waveform correlation locks onto wrong pitch periods."""
    dec = 4
    n = min(len(ref), len(x))
    a, b = _env(ref[:n], sr, dec), _env(x[:n], sr, dec)
    m = int(max_ms*1e-3*sr/dec)
    c = correlate(a, b, mode='full', method='fft')[len(a)-1-m:len(a)+m]
    k = int(np.argmax(c)) if np.all(np.isfinite(c)) else m
    # peak on the search limit = no real match found; the AI output is time-locked to the input
    # (run_ai), so leaving it unshifted is the safe choice
    if k in (0, len(c) - 1):
        k = m
    lag = (k - m) * dec
    return np.roll(x, lag), lag

def tone_match(src, ref, sr, fmax, max_db=9.0):
    """linear-phase EQ that gives src the long-term spectral balance of ref (below fmax)"""
    f, ps = welch(src, sr, nperseg=4096); _, pr = welch(ref, sr, nperseg=4096)
    d = 10*np.log10((pr+1e-20)/(ps+1e-20))
    sm = np.empty_like(d)                       # 1/3-octave smoothing
    for i, fi in enumerate(f):
        lo, hi = fi/2**(1/6), fi*2**(1/6)
        k = (f >= lo) & (f <= hi); sm[i] = np.mean(d[k]) if k.any() else d[i]
    sm[f < 40] = sm[np.argmin(abs(f-40))]
    ref_k = (f > fmax*0.8) & (f < fmax)       # hold the curve flat above fmax (crossover takes over)
    sm[f >= fmax] = np.mean(sm[ref_k])
    sm = np.clip(sm - np.median(sm[(f > 300) & (f < fmax)]), -max_db, max_db)
    h = firwin2(4097, f/(sr/2), 10**(sm/20))
    return fftconvolve(src, h, mode='same'), f, sm

def bant_ust_siniri(x, sr, alt_db=45.0):
    """the highest frequency the recording really contains (long-term spectrum): e.g. ~7.5 kHz for
    a USB mic that samples internally at 16 kHz"""
    f, p = welch(x, sr, nperseg=4096)
    ref = np.median(p[(f > 1000) & (f < 4000)])
    k = np.where(p > ref * 10**(-alt_db/10))[0]
    return float(f[k[-1]]) if len(k) else sr/2


def tiz_siniri(xe, ai, hi, sr, fc, pay_db, dec=32):
    """Sibilance guard. With a band-limited mic the AI invents the s/sh/ch highs from nothing and
    makes them 5-9 dB hotter than the real recording, which is heard as crackle. Here the AI's
    high part (hi) is turned down, moment by moment, to the level the REAL recording has in the
    shared band (fc .. its upper limit) + pay_db. It only ever turns down, never up; where the AI
    matches the recording (vowels, most of the time) nothing changes."""
    from scipy.ndimage import uniform_filter1d, minimum_filter1d
    ust = min(bant_ust_siniri(xe, sr) * 0.97, 12000.0)
    if ust < fc * 1.15:
        return hi, None                       # no shared band to compare with
    sos = butter(4, [fc, ust], 'bp', fs=sr, output='sos')
    w = int(0.010*sr)
    eo = np.maximum(uniform_filter1d(sosfiltfilt(sos, xe)**2, w), 0.0)[::dec]
    ea = np.maximum(uniform_filter1d(sosfiltfilt(sos, ai)**2, w), 0.0)[::dec]
    g = np.sqrt(eo * 10**(pay_db/10) / (ea + 1e-12))
    g = np.clip(g, 0.1, 1.0)
    # fast down, slow up (15 ms), then a 10 ms smoothing: no audible pumping
    g = minimum_filter1d(g, max(1, int(0.015*sr/dec)))
    g = uniform_filter1d(g, max(1, int(0.010*sr/dec)))
    g = np.interp(np.arange(len(hi)), np.arange(len(g))*dec, g)
    return hi * g, dict(ust_hz=round(ust), kisilan_oran=round(float(np.mean(g < 0.89)), 3),
                        en_fazla_db=round(float(20*np.log10(g.min())), 1))


def hybrid(orig, orig_sr, ai, ai_sr, fc=4500.0, tiz_pay_db=None):
    """tiz_pay_db: None = AI highs as they are; a number = sibilance guard (see tiz_siniri)"""
    x = to_rate(orig, orig_sr, ai_sr); sr = ai_sr
    n = min(len(x), len(ai)); x, ai = x[:n], ai[:n]
    x, lag = align(ai, x, sr)
    xe, f, curve = tone_match(x, ai, sr, fmax=fc)
    # level match in the band just under the crossover
    sos_b = butter(4, [fc/2, fc], 'bp', fs=sr, output='sos')
    g = np.sqrt(np.mean(sosfiltfilt(sos_b, ai)**2) / (np.mean(sosfiltfilt(sos_b, xe)**2)+1e-20))
    xe *= g
    # narrow power-complementary crossover (cos/sin), linear-phase FIRs -> no dip when the two
    # sources aren't phase-coherent (the AI output's phases are its own)
    f_ = np.linspace(0, sr/2, 4097)
    t = np.clip((np.log2(np.maximum(f_, 1.0)/fc) + 0.25) / 0.5, 0, 1)        # +-1/4 octave transition
    t[0] = 0.0
    h_lo = firwin2(8193, f_/(sr/2), np.cos(np.pi/2*t)); h_hi = firwin2(8193, f_/(sr/2), np.sin(np.pi/2*t))
    lo = fftconvolve(xe, h_lo, mode='same'); hi = fftconvolve(ai, h_hi, mode='same')
    tiz = None
    if tiz_pay_db is not None:
        hi, tiz = tiz_siniri(xe, ai, hi, sr, fc, tiz_pay_db)
    info = dict(lag_ms=lag/sr*1e3, band_gain_db=20*np.log10(g), tiz=tiz,
                eq_db={int(k): round(float(curve[np.argmin(abs(f-k))]),1) for k in (100,150,250,500,1000,2000,3000,4000)})
    return lo + hi, sr, info
