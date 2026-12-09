"""Klasik konusma mastering zinciri (ffmpeg filtreleri) + YouTube ses seviyesi.

Zincir:  high-pass -> EQ (bogukluk / netlik) -> yumusak gurultu kapisi -> de-esser -> kompresor
Seviye:  hedef LUFS'a kazanc + 4x ornekli limiter (gercek tepe), olcerek birkac turda oturtulur.
         Dogrusal loudnorm konusmada tepeler yuzunden hedefi tutturamaz; bu yuzden once limiter.
"""
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

OUT_SR = 48000          # video/YouTube icin 48 kHz

# ---- Zincir ayarlari (dB / Hz) -------------------------------------------
HPF_HZ = 80             # bunun alti (ugultu, masaya vurma, telefon tutma sesi) kesilir
LOW_SHELF = (150, -2.0)     # (Hz, dB) telefonun yakinlik basi
BOX_CUT = (300, -3.0, 1.0)  # (Hz, dB, oktav genisligi) "kutu/bogukluk" bolgesi
CLARITY = (1400, 3.0, 1.2)  # (Hz, dB, oktav) netlik: kayitta 1-1.6 kHz belirgin eksik
GATE_RANGE_DB = -12     # duraklamalardaki oda sesi en fazla bu kadar kisilir
GATE_THR_DB = -20       # kapi esigi, seviyeye gore (olculdu: -45 dBFS ustu konusma karelerine dokunmuyor)
DEESS = 0.6             # de-esser siddeti (0-1); 0.6 ile "s" tepeleri ElevenLabs sesine yakin
COMP = dict(threshold_db=-20, ratio=2, attack=20, release=250, knee=6)   # yumusak
PRE_LUFS = -20.0        # zincire girmeden once seviye (kapi/kompresor esikleri buna gore)
# -------------------------------------------------------------------------


def _db2lin(db):
    return 10 ** (db / 20)


def chain_filter():
    ls_f, ls_g = LOW_SHELF
    bx_f, bx_g, bx_w = BOX_CUT
    cl_f, cl_g, cl_w = CLARITY
    c = COMP
    return ",".join([
        f"highpass=f={HPF_HZ}:p=2", f"highpass=f={HPF_HZ}:p=2",          # 24 dB/oktav
        f"lowshelf=f={ls_f}:g={ls_g}:t=q:w=0.7",
        f"equalizer=f={bx_f}:t=o:w={bx_w}:g={bx_g}",
        f"equalizer=f={cl_f}:t=o:w={cl_w}:g={cl_g}",
        f"agate=threshold={_db2lin(PRE_LUFS + GATE_THR_DB):.5f}:ratio=2"
        f":range={_db2lin(GATE_RANGE_DB):.4f}:attack=5:release=120:knee=2.8",
        f"acompressor=threshold={_db2lin(c['threshold_db']):.5f}"   # dBFS (giris PRE_LUFS'ta)
        f":ratio={c['ratio']}:attack={c['attack']}:release={c['release']}"
        f":knee={c['knee']}:makeup=1",
        # kompresor "s"leri one cikarir; de-esser bu yuzden ondan sonra
        f"deesser=i={DEESS}:m=0.5:f=0.5:s=o",
    ])


def measure(path, ff):
    """-> (entegre LUFS, gercek tepe dBTP, LRA)"""
    r = subprocess.run([ff, "-hide_banner", "-nostats", "-i", str(path), "-af",
                        "ebur128=peak=true:framelog=quiet", "-f", "null", "-"],
                       capture_output=True, text=True, errors="ignore").stderr
    i = float(re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", r)[-1])
    tp = re.findall(r"Peak:\s+(-?[\d.]+|-inf) dBFS", r)[-1]
    lra = float(re.findall(r"LRA:\s+(-?[\d.]+) LU", r)[-1])
    return i, float(tp), lra


def _run(ff, src, dst, af, extra=()):
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-af", af,
                    *extra, str(dst)], check=True)


def master(y, sr, ff, target_lufs=-14.0, ceiling_dbtp=-1.0, log=print, zincir=True, out_sr=OUT_SR):
    """y: mono float dizi. Doner: (out_sr float32 mono, olcum dict)
    zincir=False: EQ/kapi/kompresor/de-esser yok, sadece seviye (kazanc + tepe sinirlayici)."""
    tmp = Path(tempfile.mkdtemp())
    src, pre, chained = tmp / "a.wav", tmp / "b.wav", tmp / "c.wav"
    sf.write(src, np.asarray(y, np.float32), sr, subtype="FLOAT")
    i0, _, _ = measure(src, ff)
    g0 = min(40.0, PRE_LUFS - i0)           # sessiz kayitta sonsuz kazanc olmasin
    _run(ff, src, pre, f"volume={g0:.3f}dB,aresample={out_sr}:filter_size=64",
         ("-c:a", "pcm_f32le"))
    if zincir:
        _run(ff, pre, chained, chain_filter(), ("-c:a", "pcm_f32le"))
    else:
        pre.replace(chained)
    i1, _, _ = measure(chained, ff)

    # kazanc + limiter: 4x ornekleme ile tepe "gercek tepe"ye yakin olculur.
    # Sinir, AAC kodlamanin tepe tasmasina pay birakmak icin hedefin 0.5 dB altinda.
    limit = ceiling_dbtp - 0.5
    gain = target_lufs - i1
    out = tmp / "d.wav"
    for k in range(6):
        gain = max(-24.0, min(36.0, gain))   # alimiter level_in siniri: 1/64 - 64
        af = (f"aresample={out_sr * 4}:filter_size=64,"
              f"alimiter=level_in={_db2lin(gain):.5f}:limit={_db2lin(limit):.5f}"
              f":attack=5:release=60:level=0:latency=1,"
              f"aresample={out_sr}:filter_size=64")
        _run(ff, chained, out, af, ("-c:a", "pcm_f32le"))
        i2, tp2, lra2 = measure(out, ff)
        log(f"    seviye turu {k + 1}: {i2:.1f} LUFS, tepe {tp2:.1f} dBTP")
        if abs(i2 - target_lufs) <= 0.15 and tp2 <= ceiling_dbtp - 0.2:
            break
        if tp2 > ceiling_dbtp - 0.2:          # yeniden ornekleme tasmasi: siniri biraz indir
            limit -= (tp2 - (ceiling_dbtp - 0.3))
        gain += target_lufs - i2
    z, _ = sf.read(out, dtype="float32")
    for p in (src, pre, chained, out):
        p.unlink(missing_ok=True)
    return z, dict(lufs=i2, tp=tp2, lra=lra2, limit_db=limit, pre_gain_db=g0)


def write_outputs(z, channels, wav_path, m4a_path, ff, ceiling_dbtp=-1.0, sr=OUT_SR):
    """24-bit WAV + AAC m4a. AAC tepeyi biraz tasirabilir; olcup gerekirse m4a'yi kisar.
    wav_path None: sadece m4a (WAV gecici). Doner: m4a olcumu (lufs, tp)."""
    data = np.repeat(np.asarray(z)[:, None], channels, axis=1)
    gecici = wav_path is None
    if gecici:
        wav_path = Path(tempfile.mkdtemp()) / "o.wav"
    sf.write(wav_path, data, sr, subtype="PCM_24")
    att = 0.0
    for _ in range(3):
        af = ["-af", f"volume={att:.2f}dB"] if att else []
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav_path), *af,
                        "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(m4a_path)],
                       check=True)
        i, tp, _ = measure(m4a_path, ff)
        if tp <= ceiling_dbtp:
            break
        att -= (tp - ceiling_dbtp) + 0.1
    if gecici:
        wav_path.unlink(missing_ok=True)
    return i, tp
