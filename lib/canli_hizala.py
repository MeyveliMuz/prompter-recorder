"""Canli takip: kayit surerken Whisper'in duydugu kelimeleri metne hizalar ve metindeki her
kelimenin durumunu verir (okunmadi / dogru / yanlis / eksik / emin degil / gecici).

Bitiste kullanilan analizle (metin_hizala.analyze) ayni bedelleri ve ayni "geri donuste o
noktadan sonrasi silinir, son okuma tutulur" mantigini kullanir. Fark: kayit henuz bitmedigi
icin okunmamis kalan kisim ceza almaz ve Whisper'in ara (gecici) sonuclari hic kirmizi yapmaz.
"""
import numpy as np

from metin_hizala import (FILLERS, INF, JUMP_CLAUSE, JUMP_SENT, JUMP_WORD, START, UNSURE, _ratio, _sub_tables,
                          ayni, baslangic_D, geri_izle, parse_script, prepare_transcript,
                          viterbi_adim)

BEKLIYOR, DOGRU, YANLIS, EKSIK, EMIN_DEGIL, GECICI = range(6)
# bir yazili kelime birden fazla alt kelimeyse (or. "20.000") en kotu durum gosterilir
_ONCELIK = {YANLIS: 0, EKSIK: 1, EMIN_DEGIL: 2, BEKLIYOR: 3, GECICI: 4, DOGRU: 5}


def hata_sayisi(d):
    """durum() sonucundaki kesin hata sayisi (yanlis + eksik kelime + fazla kelime yerleri)"""
    st = d["st"]
    return int(np.count_nonzero(st == YANLIS) + np.count_nonzero(st == EKSIK)) + len(d["fazla"])


class Hizalayici:
    def __init__(self, text, bas=0):
        """bas: okumaya baslanacak cumle (0'dan). Oradan baslamak bedelsizdir; baska bir cumleden
        baslanirsa da takip eder (her cumle basi gibi kucuk bir bedelle)."""
        self.sents = parse_script(text)
        script, jump, sent_of, first_of = [], [], [], []
        for k, s in enumerate(self.sents):
            first_of.append(len(script) + 1)
            for n, w in enumerate(s["words"]):
                script.append(w)
                sent_of.append(k)
                jump.append(JUMP_SENT if n == 0 else (JUMP_CLAUSE if s["clause"][n] else JUMP_WORD))
        self.script, self.sent_of, self.first_of = script, sent_of, first_of
        self.N = N = len(script)
        self.jump = np.asarray(jump, float)
        self.idx = np.arange(N + 1)
        self.sv = sorted(set(script))
        sv_id = {w: k for k, w in enumerate(self.sv)}
        self.s_ids = np.array([sv_id[w] for w in script], int)
        stems = {s["words"][n] for s in self.sents for n in range(1, len(s["words"]))
                 if s["shown"][n][:1].isupper()}
        self.names = frozenset(w for w in script if any(w.startswith(st) for st in stems))
        # ekranda gosterilen yazili kelimeler: (metin, cumle, paragraf, [genel kelime indeksleri])
        self.tokens = []
        for k, s in enumerate(self.sents):
            base = first_of[k] - 1
            for tok, ws in s["tokens"]:
                self.tokens.append((tok, k, s["para"], [base + w for w in ws]))
        self._rows = {}
        # metnin ortasindaki bir cumleden de baslanabilir (uzun metin parca parca kaydedilir)
        self.D = baslangic_D(self.jump)
        self.bas = bas if 0 <= bas < len(self.sents) else 0
        if self.bas:
            self.D[0] = START
            self.D[first_of[self.bas] - 1] = 0.0
        self.bt, self.bp, self.tw = [], [], []
        self._src = 0

    # ---------------------------------------------------------------- Viterbi
    def _row(self, w):
        r = self._rows.get(w)
        if r is None:
            r = np.empty(self.N + 1)
            r[0] = INF
            r[1:] = _sub_tables(self.sv, [w])[0][self.s_ids]
            self._rows[w] = r
        return r

    def _ilerle(self, D, tw):
        bts, bps = [], []
        for w in tw:
            D, t, p = viterbi_adim(D, self._row(w["norm"]), w["norm"] in FILLERS, self.jump, self.idx)
            bts.append(t)
            bps.append(p)
        return D, bts, bps

    def _hazirla(self, whisper_words, gecici, kararli=0):
        """kararli: gecici sonucun ilk bu kadar kelimesi kesin gibi degerlendirilir
        (art arda iki ara dinlemede ayni duyulan kelimeler)"""
        tw = prepare_transcript(whisper_words)
        for w in tw:
            w["ara"] = gecici                                  # ara dinlemeden mi?
            w["gecici"] = gecici and w["src"] >= kararli       # ...ve henuz kararli degil mi?
            w["src"] += self._src
        return tw

    def ekle(self, whisper_words):
        """Kesinlesmis kelimeler [(start, end, text, prob)] (kayit zamaniyla)."""
        if self.N == 0:
            return
        tw = self._hazirla(whisper_words, False)
        if not tw:
            return
        self._src = tw[-1]["src"] + 1
        self.D, bts, bps = self._ilerle(self.D, tw)
        self.bt += bts
        self.bp += bps
        self.tw += tw

    # ---------------------------------------------------------------- durum
    def durum(self, gecici_words=None, deneme_words=None, kararli=0):
        """-> dict(st: kelime durumlari (N), duyulan {kelime: duyulan}, fazla: set(kelime),
        sira: siradaki kelime, cumle: her cumle icin None/'ok'/'kontrol'/'hata')
        gecici_words: Whisper'in ara sonucu (kirmizi yapmaz); deneme_words: kesin sonuc gibi
        degerlendirilir ama eklenmez (iki dinlemeden hangisinin daha uygun oldugunu secmek icin)."""
        N = self.N
        st = np.full(N, BEKLIYOR, np.int8)
        bos = dict(st=st, duyulan={}, fazla=set(), sira=self.first_of[self.bas] - 1 if N else 0,
                   cumle=[None] * len(self.sents))
        if N == 0:
            return bos
        tw = list(self.tw)
        D, bts, bps = self.D, self.bt, self.bp
        ekler = []
        if deneme_words:
            ekler.append(self._hazirla(deneme_words, False))
        if gecici_words:
            ekler.append(self._hazirla(gecici_words, True, kararli))
        for g in ekler:
            if g:
                D, b2, p2 = self._ilerle(D, g)
                tw += g
                bts = bts + b2
                bps = bps + p2
        if not tw:
            return bos
        path = geri_izle(bts, bps, int(np.argmin(D)))

        pid = 0
        pos, back, pas = [], [], []
        for t, j, _ in path:
            if t == 1:
                pid += 1
            pas.append(pid)
            pos.append(j if t != 2 else None)
            back.append(t == 1)
        # yarim kalan baslangic (bkz. analyze): sonraki okumanin basina benzeyen fazla kelimeler
        atla = [False] * len(tw)
        i = 0
        while i < len(tw):
            if pos[i] is not None:
                i += 1
                continue
            r0 = i
            while i < len(tw) and pos[i] is None:
                i += 1
            r1 = i - 1
            if i >= len(tw) or tw[i]["ara"] or tw[i]["start"] - tw[r1]["end"] < 0.15:
                continue
            said = "".join(tw[q]["norm"] for q in range(r0, r1 + 1))
            nxt = "".join(self.script[pos[i] - 1:pos[i] + 30])[:len(said) + 3]
            if len(said) >= 3 and _ratio(said, nxt) >= 0.6:
                for q in range(r0, r1 + 1):
                    atla[q] = True
        # yigin: geri donuste o noktadan sonrasi silinir
        assign = [None] * (N + 1)
        for i in range(len(tw)):
            j = pos[i]
            if j is None:
                continue
            if back[i]:
                for q in range(j, N + 1):
                    assign[q] = None
            assign[j] = i
        # eksik kelime ve cumle isareti yalnizca kesin sonuclardan (ara dinlemeler kelime atlayabilir)
        on_kesin = max((j for j in range(1, N + 1) if assign[j] is not None
                        and not tw[assign[j]]["ara"]), default=0)
        on_hepsi = max((j for j in range(1, N + 1) if assign[j] is not None), default=0)
        # ilk okunan cumleden oncesi bu kaydin disinda (metnin ortasindan baslandi): eksik sayilmaz
        ilk_j = next((j for j in range(1, N + 1) if assign[j] is not None), None)
        ilk_k = self.sent_of[ilk_j - 1] if ilk_j else self.bas

        duyulan, fazla, cumle = {}, set(), []
        for k, s in enumerate(self.sents):
            if k < ilk_k:
                cumle.append(None)
                continue
            a = self.first_of[k]
            b = a + len(s["words"]) - 1
            items = self._okuma(a, b, assign, tw, pas, pos, atla)
            # ardisik farkli parcalar birlestirilince ayniysa sorun yok ("birsey" ~ "bir sey")
            n = 0
            while n < len(items):
                if items[n][0] == "ok":
                    n += 1
                    continue
                e = n
                while e < len(items) and items[e][0] != "ok":
                    e += 1
                s_cat = "".join(self.script[o[1] - 1] for o in items[n:e] if o[1])
                h_cat = "".join(tw[o[2]]["norm"] for o in items[n:e] if o[2] is not None)
                if s_cat and ayni(s_cat, h_cat):
                    for o in items[n:e]:
                        o[0] = "ok"
                n = e
            sorun = False
            kontrol = False
            sonraki = None
            for kind, j, i in reversed(items):
                if j is not None:
                    sonraki = j
                if kind == "ok" and j is not None:
                    st[j - 1] = GECICI if tw[i]["gecici"] else DOGRU
                elif kind == "sub":
                    sw, hw = self.script[j - 1], tw[i]["norm"]
                    # ara dinleme yalnizca acikca farkli bir kelimeyi kirmizi yapar; ek farki
                    # ("kendine" ~ "kendi") ve ozel isimler kesin sonucu bekler (hizli dinleme
                    # bunlari sik yanlis duyuyor)
                    # kelimenin yarisi/eki farkli duyulduysa (son kelime henuz bitmemis olabilir:
                    # "ediyor" ~ "ediyorum") ya da ozel isimse beklemeden beyaz gosterilir
                    yakin = (sw in self.names or (len(hw) >= 3 and (hw.startswith(sw) or sw.startswith(hw))))
                    if tw[i]["ara"] and yakin:
                        st[j - 1] = GECICI
                        continue
                    if tw[i]["gecici"]:
                        st[j - 1] = BEKLIYOR
                        continue
                    if (sw in self.names and _ratio(sw, hw) >= 0.7) or tw[i]["prob"] < UNSURE:
                        st[j - 1] = EMIN_DEGIL
                        kontrol = True
                    else:
                        st[j - 1] = YANLIS
                        sorun = True
                    duyulan[j - 1] = tw[i]["text"].strip()
                elif kind == "del":
                    if j < on_kesin:
                        st[j - 1] = EKSIK
                        sorun = True
                elif kind == "ins" and not tw[i]["ara"] and tw[i]["norm"] not in FILLERS:
                    if sonraki is not None:
                        fazla.add(sonraki - 1)
                    if tw[i]["prob"] >= UNSURE:
                        sorun = True
                    else:
                        kontrol = True
            if b <= on_kesin and all(st[j - 1] not in (BEKLIYOR, GECICI) for j in range(a, b + 1)):
                cumle.append("hata" if sorun else ("kontrol" if kontrol else "ok"))
            else:
                cumle.append(None)
        return dict(st=st, duyulan=duyulan, fazla=fazla, sira=on_hepsi, cumle=cumle)

    def _okuma(self, a, b, assign, tw, pas, pos, atla):
        """cumlenin tutulan okumasi: [tur, metin kelimesi (1..N)|None, transkript|None]
        tur: ok/sub/del/ins (analyze.reading_items ile ayni kurallar)"""
        items = []
        i_first = next((assign[q] for q in range(a, b + 1) if assign[q] is not None), None)
        i_prev = next((assign[q] for q in range(a - 1, 0, -1) if assign[q] is not None), None)
        if (i_first is not None and i_prev is not None and i_first > i_prev
                and pas[i_first] == pas[i_prev]
                and all(pos[q] is None for q in range(i_prev + 1, i_first))):
            items += [["ins", None, q] for q in range(i_prev + 1, i_first) if not atla[q]]
        for j in range(a, b + 1):
            i = assign[j]
            if i is None:
                items.append(["del", j, None])
                continue
            items.append(["ok" if ayni(tw[i]["norm"], self.script[j - 1]) else "sub", j, i])
            nxt = next((assign[q] for q in range(j + 1, b + 1) if assign[q] is not None), None)
            if nxt is not None and nxt > i and pas[nxt] == pas[i]:
                for q in range(i + 1, nxt):
                    if pos[q] is None and not atla[q]:
                        items.append(["ins", None, q])
        return items

    # ---------------------------------------------------------------- ekran
    def ekran(self, d):
        """kelime durumlarini ekrandaki yazili kelimelere cevirir"""
        st = d["st"]
        durum, duy, faz = [], {}, []
        cur = None
        onceki = BEKLIYOR
        for n, (_, k, _, ws) in enumerate(self.tokens):
            if ws:
                s = min((int(st[w]) for w in ws), key=_ONCELIK.get)
                h = " ".join(d["duyulan"][w] for w in ws if w in d["duyulan"])
                if h:
                    duy[n] = h
                if any(w in d["fazla"] for w in ws[:1]):
                    faz.append(n)
                if cur is None and d["sira"] in ws:
                    cur = n
            else:
                s = onceki
            durum.append(s)
            onceki = s
        # her cumlenin son kelimesi -> cumle isareti
        son = {}
        for n, (_, k, _, _) in enumerate(self.tokens):
            son[k] = n
        isaret = {son[k]: c for k, c in enumerate(d["cumle"]) if c}
        return dict(s="".join(str(x) for x in durum), h=duy, f=faz,
                    c=cur if cur is not None else (len(self.tokens) if d["sira"] >= self.N else 0),
                    i=isaret)
