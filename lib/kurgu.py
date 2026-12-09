"""Kurgu: tutulacak parcalar, kesim noktalarini sessizlige oturtma, uzun duraklamalari kisaltma,
kisa capraz gecislerle birlestirme ve kayit zamani -> anlatim zamani donusumu."""
import numpy as np

HOP = 0.01          # 10 ms kare adimi


class Enerji:
    """20 ms pencereli, 10 ms adimli seviye (dB) ve sessizlik esigi."""

    def __init__(self, y, sr):
        self.sr = sr
        h = int(HOP * sr)
        w = 2 * h
        n = max(1, (len(y) - w) // h + 1)
        cs = np.concatenate([[0.0], np.cumsum(np.asarray(y, np.float64) ** 2)])
        st = np.arange(n) * h
        self.db = 10 * np.log10((cs[np.minimum(st + w, len(y))] - cs[st]) / w + 1e-12)
        p95, p10 = np.percentile(self.db, 95), np.percentile(self.db, 10)
        self.thr = max(p10 + 8, p95 - 38)
        self.quiet = self.db < self.thr
        self.dur = len(y) / sr

    def k(self, t):
        return int(np.clip(round(t / HOP - 1), 0, len(self.db) - 1))

    @staticmethod
    def t(k):
        return k * HOP + HOP

    def refine_end(self, t, limit):
        """Whisper'in kelime sonu erken olabilir: ses sessizlige inene kadar ilerle (limit'e kadar)."""
        k, kl = self.k(t), self.k(limit)
        while k < kl and not self.quiet[k]:
            k += 1
        return min(max(t, self.t(k)), limit)

    def refine_start(self, t, limit):
        k, kl = self.k(t), self.k(limit)
        while k > kl and not self.quiet[k]:
            k -= 1
        return max(min(t, self.t(k)), limit)

    def quietest(self, t0, t1):
        a, b = self.k(t0), self.k(t1)
        if b <= a:
            return (t0 + t1) / 2
        return self.t(a + int(np.argmin(self.db[a:b + 1])))

    def is_quiet_at(self, t, half=0.02):
        a, b = self.k(t - half), self.k(t + half)
        return bool(np.all(self.quiet[a:b + 1]))

    def silent_runs(self, t0, t1, min_len, blip=0.08):
        """sessiz araliklar; sessizligin ortasindaki kisa 'tik'ler (dudak sesi vb., < blip sn)
        sessizligi bolmez"""
        a, b = self.k(t0), self.k(t1)
        q = self.quiet[a:b + 1].copy()
        nb = int(round(blip / HOP))
        i = 0
        while i < len(q):
            if not q[i]:
                j = i
                while j < len(q) and not q[j]:
                    j += 1
                if i > 0 and j < len(q) and j - i <= nb:
                    q[i:j] = True
                i = j
            else:
                i += 1
        runs, i = [], 0
        while i < len(q):
            if q[i]:
                j = i
                while j < len(q) and q[j]:
                    j += 1
                if (j - i) * HOP >= min_len:
                    runs.append((self.t(a + i), self.t(a + j - 1)))
                i = j
            else:
                i += 1
        return runs

    def speech_bounds(self, min_run=0.15, loud_db=20):
        """konusmanin ilk ve son ani. Telefon tusu 'tik'i gibi kisa sesler ve telefonu tutarken
        cikan alcak sesler sayilmaz: konusma, normal konusma seviyesine loud_db kadar yaklasmali."""
        act = ~self.quiet
        loud = np.percentile(self.db, 95) - loud_db
        runs, i = [], 0
        while i < len(act):
            if act[i]:
                j = i
                while j < len(act) and act[j]:
                    j += 1
                if (j - i) * HOP >= min_run and self.db[i:j].max() >= loud:
                    runs.append((self.t(i), self.t(j - 1)))
                i = j
            else:
                i += 1
        if not runs:
            return 0.0, self.dur
        return runs[0][0], runs[-1][1]


def kurgu_listesi(pieces, en, lead=0.3, tail=0.6, pad=0.35):
    """pieces: anlatim sirasinda [dict(start, end, prev_end, next_start)] (kayit zamani, sn).
    prev_end/next_start: kayitta parcanin hemen oncesindeki/sonrasindaki kelime (yoksa None).
    Doner: tutulacak araliklar [(a, b)] ve sikisik kesimler (sessizlige denk gelmeyen) listesi."""
    keep, tight = [], []
    n = len(pieces)
    for k, p in enumerate(pieces):
        lo = 0.0 if p["prev_end"] is None else en.refine_end(p["prev_end"], p["start"])
        hi = en.dur if p["next_start"] is None else en.refine_start(p["next_start"], p["end"])
        s = en.refine_start(p["start"], max(lo, p["start"] - 0.3))
        e = en.refine_end(p["end"], min(hi, p["end"] + 0.4))
        before = lead if k == 0 else pad
        after = tail if k == n - 1 else pad
        a = s - min(before, (s - lo) / 2 if p["prev_end"] is not None else before)
        b = e + min(after, (hi - e) / 2 if p["next_start"] is not None else after)
        # kesim noktasini en sessiz yere kaydir (kelimeye tasmadan)
        a = en.quietest(max(lo, a - 0.04), min(s, a + 0.04))
        b = en.quietest(max(e, b - 0.04), min(hi, b + 0.04))
        a, b = max(0.0, a), min(en.dur, b)
        for t, side in ((a, "bas"), (b, "son")):
            interior = (side == "bas" and k > 0) or (side == "son" and k < n - 1)
            if interior and not en.is_quiet_at(t):
                tight.append(t)
        keep.append((a, b))
    return keep, tight


def duraklama_kisalt(keep, en, max_len, target):
    """Tutulan araliklar icindeki max_len'den uzun sessizlikleri target'a indirir (ortasindan keser)."""
    out, shortened = [], []
    for a, b in keep:
        cur = a
        for s, e in en.silent_runs(a, b, max_len):
            if s <= a + 0.05 or e >= b - 0.05:
                continue
            out.append((cur, s + target / 2))
            cur = e - target / 2
            shortened.append((s, e))
        out.append((cur, b))
    return out, shortened


def _kosu(maske):
    """True kosulari: [(i, j)] (j dahil degil)"""
    out, i, n = [], 0, len(maske)
    while i < n:
        if maske[i]:
            j = i
            while j < n and maske[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def duraklama_kurali(keep, en, gecisler, cumle_max=0.45, kisa_max=0.25, konusma_db=25.0,
                     pay_min=0.08, nefes_min=0.15, kenar=0.02):
    """Kelime gecislerindeki duraklamalari kisaltir: cumle sonunda en fazla cumle_max, digerlerinde
    (virgul, kisa duraklama) en fazla kisa_max sn kalir. Duraklama, gecis civarinda seviyenin
    konusma esiginin (en yuksek seviyenin konusma_db altı) altinda kaldigi en uzun araliktir:
    nefes ve oda sesi duraklamaya dahildir (konusma sayilmaz). Ortasindan kesilir; konusmanin iki
    yaninda en az pay_min (pratikte sinirin yarisi: 0.225 / 0.125 sn) kalir.
    gecisler: [(lo, son, bas, hi, tur)] kayit zamani: onceki kelimenin bitisi (son) ve sonrakinin
    baslangici (bas, Whisper); lo/hi arama sinirlari (kelimelerin ortasi); tur 'cumle' | 'kisa'.
    gecisler None: metin yok, tum duraklamalar cumle_max ile.
    Tekrar kesimlerinin birlesme yerlerindeki duraklama da en fazla cumle_max olur.
    Doner: (yeni keep, kisaltilan [(s, e, hedef)], nefes [(a, b)] kisilacak araliklar)"""
    esik = float(np.percentile(en.db, 95)) - konusma_db
    sessiz = en.db < esik
    kisaltilan = []
    # tekrar kesimlerinin birlesme yerleri: iki parcanin sessizlik paylari toplanip uzun bir duraklama
    # oluyordu (0.7-0.9 sn). Kesim yeri (hangi okuma, kelimeye gore nerede) degismez; sadece iki
    # yandaki fazla sessizlik kirpilir, toplam cumle_max olur.
    keep = [list(k) for k in keep]
    for k in range(len(keep) - 1):
        b, a = keep[k][1], keep[k + 1][0]
        i = en.k(b)
        while i > en.k(keep[k][0]) and sessiz[i]:
            i -= 1
        t1 = max(0.0, b - en.t(i + 1))             # parcanin sonundaki sessizlik
        j = en.k(a)
        while j < en.k(keep[k + 1][1]) and sessiz[j]:
            j += 1
        t2 = max(0.0, en.t(j - 1) - a)             # sonraki parcanin basindaki sessizlik
        if t1 + t2 <= cumle_max + 0.02:
            continue
        y1 = min(t1, max(cumle_max / 2, cumle_max - t2))
        y2 = min(t2, cumle_max - y1)
        keep[k][1], keep[k + 1][0] = b - (t1 - y1), a + (t2 - y2)
        kisaltilan.append((b - t1, b + t2, y1 + y2))
    keep = [tuple(k) for k in keep]
    adaylar = []                                   # (s, e, sinir)
    if gecisler is None:
        for a, b in keep:
            ka, kb = en.k(a), en.k(b)
            for i, j in _kosu(sessiz[ka:kb + 1]):
                adaylar.append((en.t(ka + i), en.t(ka + j - 1), cumle_max))
    else:
        goruldu = set()
        for lo, son, bas, hi, tur in gecisler:
            ka, kb = en.k(max(lo, son - 0.25)), en.k(min(hi, bas + 0.25))
            if kb <= ka:
                continue
            runs = _kosu(sessiz[ka:kb + 1])
            if not runs:
                continue
            i, j = max(runs, key=lambda r: r[1] - r[0])
            if (ka + i) in goruldu:
                continue
            goruldu.add(ka + i)
            adaylar.append((en.t(ka + i), en.t(ka + j - 1), cumle_max if tur == "cumle" else kisa_max))
    kes, nefes = [], []
    for s, e, sinir in sorted(adaylar):
        # duraklamanin icindeki uzunca sesler (nefes; konusma esiginin altinda ama duyulur)
        # (iki yaninda sessizlik olmali: kelimeye bitisik yumusak son ses nefes sayilmaz)
        ka, kb = en.k(s + kenar), en.k(e - kenar)
        if kb > ka:
            q = ~en.quiet[ka:kb + 1]
            for i, j in _kosu(q):
                if (j - i) * HOP >= nefes_min and i > 0 and j < len(q):
                    nefes.append((en.t(ka + i) - HOP, en.t(ka + j - 1) + HOP))
        if e - s <= sinir + 0.02:
            continue
        p = max(pay_min, sinir / 2)
        if not any(a + 0.05 <= s and e <= b - 0.05 for a, b in keep):
            continue                               # tutulan bir parcanin icinde degil
        kes.append((s + p, e - p))
        kisaltilan.append((s, e, sinir))
    out = []
    for a, b in keep:
        cur = a
        for c0, c1 in kes:
            if a < c0 and c1 < b:
                out.append((cur, c0))
                cur = c1
        out.append((cur, b))
    return out, sorted(kisaltilan), nefes


def gecis_listesi(analiz):
    """metin_hizala.analyze sonucundan duraklama_kurali icin kelime gecisleri. Cumle sonu: metindeki
    cumlenin son okunan kelimesi ya da Whisper'in . ! ? ile bitirdigi kelime; digerleri 'kisa'.
    Parcalarin (tekrar kesimlerinin) birlesme yerleri dahil degil."""
    tw = analiz["words"]
    son = {max(s["heard"]) for s in analiz["sentences"] if s.get("heard")}
    out = []
    for a, b in analiz["pieces"]:
        for i in range(a, b):
            w0, w1 = tw[i], tw[i + 1]
            cumle = i in son or w0["text"].strip().endswith((".", "!", "?", "…"))
            out.append(((w0["start"] + w0["end"]) / 2, w0["end"], w1["start"],
                        (w1["start"] + w1["end"]) / 2, "cumle" if cumle else "kisa"))
    return out


def kazanc_zarfi(n, sr, araliklar, db, rampa=0.01):
    """araliklarda db kadar kisan, rampa sn yumusak gecisli kazanc dizisi (uzunluk n)"""
    g = np.ones(n)
    if not araliklar or not db:
        return g
    hedef = 10 ** (db / 20)
    r = max(1, int(rampa * sr))
    egri = np.cos(np.linspace(0, np.pi, r)) * 0.5 + 0.5       # 1 -> 0
    for a, b in araliklar:
        i, j = max(0, int(a * sr)), min(n, int(b * sr))
        if j - i < 2 * r:
            continue
        g[i:j] = np.minimum(g[i:j], hedef)
        g[i:i + r] = np.minimum(g[i:i + r], hedef + (1 - hedef) * egri)
        g[j - r:j] = np.minimum(g[j - r:j], hedef + (1 - hedef) * egri[::-1])
    return g


class Zaman:
    """kayit zamani -> anlatim zamani"""

    def __init__(self, segs):
        self.segs = segs        # [(a, b, out_start)]

    def __call__(self, t):
        for a, b, o in self.segs:
            if t < a:
                return o
            if t <= b:
                return o + (t - a)
        a, b, o = self.segs[-1]
        return o + (b - a)


def birlestir(y, sr, keep, xf=0.025):
    """araliklari esit guclu kisa capraz gecislerle birlestirir"""
    n_xf = int(xf * sr)
    th = np.linspace(0, np.pi / 2, n_xf)
    fin, fout = np.sin(th), np.cos(th)
    parts = [np.asarray(y[int(a * sr):int(b * sr)], np.float64) for a, b in keep]
    total = sum(len(p) for p in parts) - n_xf * max(0, len(parts) - 1)
    out = np.zeros(max(total, 1))
    pos, segs = 0, []
    for k, (p, (a, b)) in enumerate(zip(parts, keep)):
        if k == 0 or len(p) <= n_xf or pos < n_xf:
            out[pos:pos + len(p)] = p
            segs.append((a, b, pos / sr))
            pos += len(p)
            continue
        start = pos - n_xf
        out[start:pos] = out[start:pos] * fout + p[:n_xf] * fin
        out[pos:pos + len(p) - n_xf] = p[n_xf:]
        segs.append((a, b, start / sr))
        pos = start + len(p)
    return out[:pos], Zaman(segs)
