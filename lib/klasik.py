"""Klasik (yapay zekasiz) konusma isleme: high-pass + hafif kompresor; seviye icin
mastering.master (-14 LUFS, 4x ornekli gercek tepe sinirlayici, -1 dBTP).

Mikrofon artik tam bant (~20 kHz) ve temiz kaydediyor: yapay zekanin tiz uretmesine gerek yok,
gercek ses oldugu gibi kalir. Alt bolge yukseltilmez (hibritteki ton eslemesi bas'i +4 dB
yukseltiyordu)."""
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.ndimage import uniform_filter1d

# ---- Ayarlar --------------------------------------------------------------
GURULTU_AZALT = True    # arka plan gurultusunu azalt (lib/gurultu.py; profil duraklamalardan)
HPF_HZ = 75.0           # bunun alti (ugultu, masa/kablo sesi) kesilir
HPF_KADEME = 3          # Butterworth derecesi: 3 = 18 dB/oktav
BAS_SHELF_DB = 0.0      # istege bagli genis bas shelf (180 Hz), en fazla +2 dB; 0 = yok
KOMP_ORAN = 2.5         # 2.5:1
KOMP_GR_DB = 3.5        # konusmanin yuksek kisimlarinda (%90'lik seviye) bu kadar kisar
KOMP_ATAK_MS = 10.0
KOMP_BIRAK_MS = 120.0
KOMP_DIZ_DB = 6.0       # yumusak diz
HEDEF_LUFS = -14.0      # YouTube
TEPE_DBTP = -1.0
CIKIS_SR = 44100        # cikti ornekleme hizi (24 bit WAV / AAC)
# ---------------------------------------------------------------------------


def high_pass(x, sr, hz=HPF_HZ, kademe=HPF_KADEME):
    return sosfilt(butter(kademe, hz, "hp", fs=sr, output="sos"), x)


def bas_shelf(x, sr, db, hz=180.0, s=0.5):
    """RBJ low-shelf (genis, S=0.5)"""
    if not db:
        return x
    A = 10 ** (db / 40)
    w0 = 2 * np.pi * hz / sr
    alpha = np.sin(w0) / 2 * np.sqrt((A + 1 / A) * (1 / s - 1) + 2)
    c = np.cos(w0)
    b = [A * ((A + 1) - (A - 1) * c + 2 * np.sqrt(A) * alpha),
         2 * A * ((A - 1) - (A + 1) * c),
         A * ((A + 1) - (A - 1) * c - 2 * np.sqrt(A) * alpha)]
    a = [(A + 1) + (A - 1) * c + 2 * np.sqrt(A) * alpha,
         -2 * ((A - 1) + (A + 1) * c),
         (A + 1) + (A - 1) * c - 2 * np.sqrt(A) * alpha]
    sos = np.array([[b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]]])
    return sosfilt(sos, x)


def kompresor(x, sr, oran=KOMP_ORAN, gr_db=KOMP_GR_DB, atak_ms=KOMP_ATAK_MS,
              birak_ms=KOMP_BIRAK_MS, diz_db=KOMP_DIZ_DB):
    """RMS (10 ms) algilayicili, yumusak dizli kompresor. Esik kaydin kendi seviyesine gore
    secilir: konusmanin %90'lik seviyesinde gr_db kadar kisma. Doner: (y, bilgi)"""
    hop = max(1, int(0.001 * sr))                       # 1 ms kontrol adimi
    p = uniform_filter1d(np.asarray(x, np.float64) ** 2, max(1, int(0.010 * sr)))[::hop]
    L = 10 * np.log10(np.maximum(p, 0.0) + 1e-12)
    konusma = L > np.percentile(L, 95) - 30
    if konusma.sum() < 100:
        return x, dict(esik_db=None, gr_ort=0.0, gr_p90=0.0, gr_max=0.0)
    T = float(np.percentile(L[konusma], 90)) - gr_db / (1 - 1 / oran)
    d = L - T
    W = diz_db
    G = np.where(2 * d < -W, 0.0,
                 np.where(2 * np.abs(d) <= W, (1 / oran - 1) * (d + W / 2) ** 2 / (2 * W),
                          (1 / oran - 1) * d))
    gr = -G                                             # kisma (dB, >= 0)
    a_at, a_bi = np.exp(-1.0 / atak_ms), np.exp(-1.0 / birak_ms)   # 1 ms adim
    s = 0.0
    out = np.empty_like(gr)
    for k, v in enumerate(gr):
        a = a_at if v > s else a_bi
        s = a * s + (1 - a) * v
        out[k] = s
    g = 10 ** (-np.interp(np.arange(len(x)), np.arange(len(out)) * hop, out) / 20)
    gk = out[konusma]
    return x * g, dict(esik_db=round(T, 1), gr_ort=round(float(gk.mean()), 1),
                       gr_p90=round(float(np.percentile(gk, 90)), 1), gr_max=round(float(gk.max()), 1))


def isle(x, sr, gurultu_azalt=None):
    """high-pass -> gurultu azaltma -> (istege bagli bas shelf) -> kompresor. Seviye sonra
    (mastering.master). Gurultu kompresorden once azaltilir: kompresor ve seviye yukseltme
    gurultuyu de yukseltiyordu."""
    y = high_pass(np.asarray(x, np.float64), sr)
    nr = dict(yapildi=False)
    if GURULTU_AZALT if gurultu_azalt is None else gurultu_azalt:
        import gurultu
        y, nr = gurultu.temizle(y, sr)
    y = bas_shelf(y, sr, min(BAS_SHELF_DB, 2.0))
    y, bilgi = kompresor(y, sr)
    bilgi["gurultu"] = nr
    return y, bilgi


def seviyele(y, sr, ff, kanal=1, log=print):
    """-14 LUFS + gercek tepe sinirlayici (-1 dBTP), CIKIS_SR'de. Doner: (float32 mono, olcum)
    kanal: dosyaya kac kanal yazilacak. Ayni sinyal iki kanala yazilinca LUFS olcumu (BS.1770,
    kanal gucleri toplanir) 3 dB artar; hedef buna gore mono'da 3 dB asagida tutulur."""
    import numpy as np
    import mastering
    fark = 10 * np.log10(max(1, kanal))
    z, o = mastering.master(y, sr, ff, HEDEF_LUFS - fark, TEPE_DBTP, log=log, zincir=False,
                            out_sr=CIKIS_SR)
    o["lufs"] += fark
    return z, o


def aciklama(bilgi=None):
    k = f", kompresör {KOMP_ORAN:g}:1" + (f" (yüksek yerlerde ~{bilgi['gr_p90']:.1f} dB)" if bilgi and bilgi.get("gr_p90") else "")
    nr = (bilgi or {}).get("gurultu") or {}
    g = (f", gürültü azaltma {nr['azalt_db']:g} dB (profil duraklamalardan, {nr['profil_sn']:g} sn)"
         if nr.get("yapildi") else "")
    return (f"yapay zekâsız: high-pass {HPF_HZ:g} Hz{g}{k}, {HEDEF_LUFS:g} LUFS, tepe en fazla {TEPE_DBTP:g} dBTP")
