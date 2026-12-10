"""Gurultu azaltma (yapay zekasiz): Wiener filtresi, karar yonlendirmeli SNR (Ephraim-Malah /
Scalart), gurultu profili kaydin kendi duraklamalarindan otomatik. Her frekans bandinda o anki
sesin gurultuye gore ne kadar guclu oldugu tahmin edilir; gurultu baskin olan bantlar AZALT_DB'ye
kadar kisilir, konusma baskin olan bantlar dokunulmadan gecer. Sabit sesler (fan, oda ugultusu,
cizirti, 13 kHz civari islik) profile girdigi icin hepsi birlikte azalir.

Onceki spektral kapi (Audacity tarzi) konusma sirasinda gurultunun neredeyse hepsini geciriyordu
(-0.6 dB) ve kelime kenarlarinda az kisiyordu (-5 dB): gurultu konusmayla acilip kapaniyor gibi
duyuluyordu. Wiener ayni kayitta (eklenen bilinen gurultuyle olculdu): konusma sirasinda -2.7 dB,
kelime kenarlarinda -13 dB, duraklamada -22 dB; konusmanin enerjisi -0.05 dB.

Uzun kayitlarda bellek sismesin diye kare bloklari halinde islenir."""
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

# ---- Ayarlar --------------------------------------------------------------
AZALT_DB = 30.0         # gurultu en fazla bu kadar kisilir (2026-12-10 dinlenip secildi)
ASIRI_DB = 6.0          # gurultu profili bu kadar guclu varsayilir (asiri cikarma): gurultunun anlik
                        # dalgalanmalari konusma sanilmaz. Yuksek = daha temiz ama zayif sesler biraz kisilir
ALFA = 0.98             # karar yonlendirmeli SNR yumusatmasi (yuksek = daha az "civilti")
EN_AZ_KARE = 3          # bir bant en az bu kadar ardisik karede (~35 ms) gurultuden guclu olmali
EN_AZ_PROFIL_SN = 0.5   # duraklamalar toplami bundan kisaysa gurultu azaltma yapilmaz
N_FFT = 2048
HOP = 512
# ---------------------------------------------------------------------------


def _pencere():
    return np.hanning(N_FFT + 1)[:-1].astype(np.float64)


def _kareler(xp, f0, f1, w):
    idx = (np.arange(f0, f1) * HOP)[:, None] + np.arange(N_FFT)[None, :]
    return np.fft.rfft(xp[idx] * w, axis=1)


def gurultu_parcalari(y, sr, min_sn=0.3, kenar=0.05):
    """duraklamalar [(a, b)] sn: seviyenin konusma tepesinin 30 dB altinda kaldigi >= min_sn
    araliklar (kenarlardan kirpilmis). Nefes/dudak sesi kareleri profilde ayiklanir."""
    import kurgu
    en = kurgu.Enerji(y, sr)
    esik = np.percentile(en.db, 95) - 30
    out = []
    for i, j in kurgu._kosu(en.db < esik):
        a, b = en.t(i) + kenar, en.t(j - 1) - kenar
        if b - a >= min_sn - 2 * kenar:
            out.append((a, b))
    return out


def profil(y, sr, parcalar):
    """-> dict(guc=her frekans bandinin ortalama gurultu gucu, sn=kullanilan sure) ya da None"""
    w = _pencere()
    xp = np.pad(np.asarray(y, np.float64), N_FFT // 2)
    fr = []
    for a, b in parcalar:
        f0 = int(np.ceil(a * sr / HOP)) + 1
        f1 = int((b * sr) / HOP) - 1
        if f1 > f0:
            fr.extend(range(f0, f1))
    if len(fr) * HOP / sr < EN_AZ_PROFIL_SN:
        return None
    fr = np.array(fr)
    if len(fr) > 4000:
        fr = fr[np.linspace(0, len(fr) - 1, 4000).astype(int)]
    S = np.concatenate([_kareler(xp, f, f + 1, w) for f in fr])
    P = np.abs(S) ** 2
    L = 10 * np.log10(P.mean(1) + 1e-30)
    # nefes / tik gibi gurultu olmayan kareler (tipik duraklamadan 6 dB yuksek) ve kayit basindaki
    # tamamen sessiz (sifir) kareler profile girmez
    ort = np.percentile(L, 50)
    P = P[(L <= ort + 6) & (L >= ort - 20)]
    return dict(guc=P.mean(0) + 1e-20, sn=len(fr) * HOP / sr)


def azalt(y, sr, prof, azalt_db=None, asiri_db=None, blok=2000):
    """y ile ayni uzunlukta float64 dondurur"""
    azalt_db = AZALT_DB if azalt_db is None else azalt_db
    asiri_db = ASIRI_DB if asiri_db is None else asiri_db
    taban = 10 ** (-azalt_db / 20)
    lam = prof["guc"] * 10 ** (asiri_db / 10)
    w = _pencere()
    y = np.asarray(y, np.float64)
    n = len(y)
    xp = np.pad(y, (N_FFT, 2 * N_FFT))                # basta N: ilk ornek de 4 kareyle ortulur
    F = 1 + (n + N_FFT) // HOP
    out = np.zeros(len(xp))
    norm = (w ** 2).sum() / HOP                         # Hann %75 ortusme: 1.5
    M = EN_AZ_KARE + 2                                  # blok kenar payi (kare)
    Gp, gp = np.full(N_FFT // 2 + 1, taban), np.ones(N_FFT // 2 + 1)
    onceki = None                                       # onceki blogun son M karesinin ham kazanci
    for b0 in range(0, F, blok):
        b1 = min(F, b0 + blok)
        f0, f1 = max(0, b0 - M), min(F, b1 + M)
        S = _kareler(xp, f0, f1, w)
        gam = np.abs(S) ** 2 / lam                      # anlik SNR (a posteriori)
        gmin = minimum_filter(gam, size=(EN_AZ_KARE, 1)) if EN_AZ_KARE > 1 else gam
        Gh = np.empty(gam.shape)
        if b0 > f0:
            Gh[:b0 - f0] = onceki[-(b0 - f0):]
        for k in range(b0 - f0, f1 - f0):
            xi = ALFA * Gp ** 2 * gp + (1 - ALFA) * np.maximum(gmin[k] - 1, 0)
            g = xi / (1 + xi)
            Gh[k] = g
            Gp, gp = np.maximum(g, taban), gam[k]
            if k == b1 - f0 - 1:
                durum = (Gp, gp)
        Gp, gp = durum                                  # sonraki blok b1'den devam eder
        onceki = Gh[b1 - f0 - M:b1 - f0].copy()
        # acma ile kisalan kenarlari geri al, frekans/zamanda hafif yumusat
        g = maximum_filter(Gh, size=(EN_AZ_KARE, 3))
        g = np.maximum(uniform_filter(g, size=(3, 3), mode="nearest"), taban)
        Z = np.fft.irfft(S * g, n=N_FFT, axis=1) * w / norm
        for k in range(b0, b1):
            out[k * HOP:k * HOP + N_FFT] += Z[k - f0]
    return out[N_FFT:N_FFT + n]


def temizle(y, sr, log=None):
    """profili duraklamalardan alip gurultuyu azaltir. Doner: (y, bilgi dict)"""
    prof = profil(y, sr, gurultu_parcalari(y, sr))
    if prof is None:
        if log:
            log("    gurultu azaltma: yeterli duraklama yok, yapilmadi")
        return np.asarray(y, np.float64), dict(yapildi=False)
    z = azalt(y, sr, prof)
    return z, dict(yapildi=True, profil_sn=round(prof["sn"], 1), azalt_db=AZALT_DB)
