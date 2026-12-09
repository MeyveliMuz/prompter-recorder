"""Anlatim metni ile Whisper transkriptini hizalar.

- Geri donuslere izin veren bir hizalama (Viterbi) yapar: okuyan kisi hata yapip cumlenin
  basina (ya da virgulden sonraki kisma) donup tekrar okursa bu bir "geri sicrama" olarak bulunur.
- Geri sicramadan once okunan kisim atilir, son okuma tutulur. Son okuma hataliysa ve ayni
  cumlenin daha once hatasiz bir okumasi varsa o kullanilir ("son dogru okuma").
- Her cumlenin tutulan okumasi metinle karsilastirilir: yanlis / eksik / fazla kelime, takilma.
"""
import re
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np

# ---------------------------------------------------------------- normalizasyon
_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})
_FOLD = str.maketrans("çşğıöüâîû", "csgiouaiu")
FILLERS = {"ı", "ıı", "ııı", "ıııı", "e", "ee", "eee", "eeee", "hı", "hım", "hmm", "hm",
           "mm", "mmm", "aa", "aaa", "ah", "eh", "öö", "ööö", "ım", "ııım"}

ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
SCALES = [(10 ** 12, "trilyon"), (10 ** 9, "milyar"), (10 ** 6, "milyon"), (1000, "bin")]


def tr_lower(s):
    return s.translate(_TR_LOWER).lower()


def _hundreds(n):
    w = []
    h, r = divmod(n, 100)
    if h:
        w += ([] if h == 1 else [ONES[h]]) + ["yüz"]
    t, o = divmod(r, 10)
    if t:
        w.append(TENS[t])
    if o:
        w.append(ONES[o])
    return w


def num_words(n):
    if n == 0:
        return ["sıfır"]
    w = []
    for val, name in SCALES:
        q, n = divmod(n, val)
        if q:
            w += (["bin"] if (val == 1000 and q == 1) else _hundreds(q) + [name])
    return w + _hundreds(n)


def _sayi(rakamlar):
    """rakam dizisi -> kelimeler; katrilyon ve ustu (Whisper ara sira uzun rakam dizisi yaziyor)
    rakam rakam okunur"""
    n = int(rakamlar)
    if n < 10 ** 15:
        return num_words(n)
    return [d for c in rakamlar for d in num_words(int(c))]


def _number(s):
    """'20.000' -> yirmi bin, '3,5' -> uc virgul bes, '1954' -> bin dokuz yuz elli dort"""
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
        return _sayi(s.replace(".", ""))
    if re.fullmatch(r"\d+", s):
        return _sayi(s)
    m = re.fullmatch(r"(\d+)[.,](\d+)", s)
    if m:
        return _sayi(m[1]) + ["virgül"] + _sayi(m[2])
    return [d for c in s if c.isdigit() for d in num_words(int(c))]


def norm_token(tok):
    """bir yazili kelimeyi karsilastirma bicimine cevirir; sayilar yaziya acilir.
    Doner: liste (bir sayi birden fazla kelime olabilir)."""
    t = tr_lower(tok)
    t = t.replace("â", "a").replace("î", "i").replace("û", "u")
    t = re.sub(r"[’'`´ʼ]", "", t)
    t = re.sub(r"[-–—/]", " ", t)
    out = []
    for part in t.split():
        part = part.strip(".,;:!?\"“”„«»()[]{}…*_")
        if not part:
            continue
        m = re.fullmatch(r"(%?)(\d[\d.,]*\d|\d)(\D*)", part)
        if m:
            pct, num, suf = m.groups()
            words = (["yüzde"] if pct else []) + _number(num)
            suf = re.sub(r"[^\w]", "", suf)
            if suf:
                words[-1] += suf
            out += words
            continue
        part = re.sub(r"[^\w]", "", part)
        if part:
            out.append(part)
    return out


def _clean_display(s):
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- metin
def parse_script(text):
    """-> cumleler: dict(text, words(norm), clause(bool: virgulle baslayan parca), shown,
    tokens [(yazili kelime, [words indeksleri])], para (paragraf no))"""
    text = text.replace("\r", "").replace("﻿", "")
    sents = []
    pi = -1
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        pi += 1
        parts = re.split(r"(?<=[.!?…])\s+|(?<=[.!?…][\"”»’')])\s+", para)
        for s in parts:
            s = s.strip()
            words, clause, shown, tokens = [], [], [], []
            new_clause = True
            for tok in s.split():
                subs = norm_token(tok)
                tokens.append((tok, list(range(len(words), len(words) + len(subs)))))
                for k, w in enumerate(subs):
                    words.append(w)
                    clause.append(new_clause and k == 0)
                    shown.append(tok if k == 0 else "")
                    new_clause = False
                if re.search(r"[,;:—–]$", tok.rstrip("\"”»’')")) or (not subs and re.search(r"[,;:—–]", tok)):
                    new_clause = True
            if words:
                sents.append(dict(text=_clean_display(s), words=words, clause=clause, shown=shown,
                                  tokens=tokens, para=pi))
    return sents


# ---------------------------------------------------------------- transkript
def prepare_transcript(wwords):
    """Whisper kelimeleri [(start, end, text, prob)] -> alt kelimeler (sayilar acilmis).
    Whisper '20.000'i bazen '20' + '.000' diye boler; once birlestirilir."""
    merged = []
    for st, en, tx, pr in wwords:
        t = tx.strip()
        if merged and re.fullmatch(r"[.,]\d+\S*", t) and re.search(r"\d$", merged[-1][2]):
            a = merged[-1]
            merged[-1] = (a[0], en, a[2] + t, min(a[3], pr))
        else:
            merged.append((st, en, t, pr))
    out = []
    for k, (st, en, tx, pr) in enumerate(merged):
        subs = norm_token(tx)
        if not subs:
            continue
        tot = sum(len(s) for s in subs)
        t0 = st
        for s in subs:
            dt = (en - st) * len(s) / tot
            out.append(dict(start=t0, end=t0 + dt, norm=s, text=tx, prob=pr, src=k))
            t0 += dt
    return out


# ---------------------------------------------------------------- hizalama
DEL, INS, INS_FILLER = 1.0, 1.0, 0.3
JUMP_SENT, JUMP_CLAUSE, JUMP_WORD = 1.0, 1.5, 2.0
SUB_FAR = 1.6
# okumaya metnin ortasindaki bir cumleden baslama bedeli (uzun metin parca parca kaydedilebilir;
# sondaki okunmayan kisim da ceza almaz). Tek bir fazla kelimeden (INS) pahali olsun ki
# kaydin basindaki konusma uzak bir cumleye eslenmesin.
START = 2.0
# geri sicrama (tekrar okuma) mesafesi: o anki cumle ve birkac onceki cumleye donmek eskisi gibi
# ucuz; daha uzaga her kelime icin ek bedel. Yoksa yanlis duyulan tek kelime (or. "Onun" yerine
# "Onu") metnin cok yukarisindaki ayni kelimeyle baslayan bir cumleye "tekrar okuma" sanilip
# imleci paragraflarca geri atiyordu. 300 kelime geri: +13; gercekten oraya donup okunursa
# birkac kelime sonra yine bulunur.
GERI_SERBEST = 40      # kelime
GERI_KELIME = 0.05     # serbest bolgenin otesinde kelime basina bedel


def ayni(a, b):
    """Turkce harf farki disinda ayni mi? (metinde "Izlemediyseniz", Whisper'da "İzlemediyseniz";
    ya da Turkce karaktersiz yazilmis metin: "gunes" ~ "güneş")"""
    return a == b or a.translate(_FOLD) == b.translate(_FOLD)


def baslangic_D(jump):
    """Viterbi baslangic bedelleri: metnin basi 0, diger cumle baslari START."""
    jump = np.asarray(jump, float)
    D = np.full(len(jump) + 1, INF)
    D[:-1][jump == JUMP_SENT] = START
    D[0] = 0.0
    return D


@lru_cache(maxsize=200000)
def _ratio(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _sub_tables(script_vocab, trans_vocab):
    by_first = {}
    for k, w in enumerate(script_vocab):
        by_first.setdefault(w[:1].translate(_FOLD), []).append(k)
    long_sv = [(k, w) for k, w in enumerate(script_vocab) if len(w) >= 3]
    tables = []
    for tw in trans_vocab:
        arr = np.full(len(script_vocab), SUB_FAR)
        cand = set(by_first.get(tw[:1].translate(_FOLD), []))
        # birbirini iceren kelimeler de benzer sayilir ("kolay" ~ "olay", "sol" ~ "solarya")
        if len(tw) >= 3:
            cand.update(k for k, sw in long_sv if sw in tw or tw in sw)
        for k in cand:
            sw = script_vocab[k]
            arr[k] = 0.0 if ayni(sw, tw) else 0.4 + 1.2 * (1 - _ratio(sw, tw))
        tables.append(arr)
    return tables


def viterbi(script_words, jump, trans_words):
    """script_words: N norm kelime; jump: N (j'+1. kelimeden yeniden baslama bedeli);
    trans_words: M norm kelime. Doner: her transkript kelimesi icin (tip, durum, onceki durum)
    tip: 0 ileri (eslesme), 1 geri sicrama + eslesme, 2 fazla kelime."""
    N, M = len(script_words), len(trans_words)
    sv = sorted(set(script_words))
    tv = sorted(set(trans_words))
    sv_id = {w: k for k, w in enumerate(sv)}
    tv_id = {w: k for k, w in enumerate(tv)}
    s_ids = np.array([sv_id[w] for w in script_words])
    tables = [t[s_ids] for t in _sub_tables(sv, tv)]
    idx = np.arange(N + 1)
    D = baslangic_D(jump)
    bt = np.zeros((M, N + 1), np.int8)
    bp = np.zeros((M, N + 1), np.int32)
    jump = np.asarray(jump, float)
    for i in range(M):
        w = trans_words[i]
        sub = np.empty(N + 1)
        sub[0] = INF
        sub[1:] = tables[tv_id[w]]
        D, bt[i], bp[i] = viterbi_adim(D, sub, w in FILLERS, jump, idx)
    # okumanin bittigi yer: okunmayan son kisim ceza almaz (yoksa kisa bir kayitta yol, kalan
    # kelimeleri "tuketmek" icin metnin sonuna dogru kelime kelime sicriyordu)
    return geri_izle(bt, bp, int(np.argmin(D)))


INF = 1e15


def _kaydir(x, L, dolgu):
    """y[j] = x[j+L] (sondan tasan yerler dolgu)"""
    y = np.full_like(x, dolgu)
    if L < len(x):
        y[:len(x) - L] = x[L:]
    return y


def _pencere_min(D, W, idx):
    """her j icin D[j..j+W-1] en kucugu ve en kucuk indeksli yeri (metnin sonu INF sayilir).
    Ikiye katlama: log2(W) adim (kayan pencere argmin'inden ~5 kat hizli)."""
    v, a = D, idx
    L = 1
    while 2 * L <= W:
        v2, a2 = _kaydir(v, L, INF), _kaydir(a, L, 0)
        k = v2 < v                      # esitlikte soldaki (kucuk indeks) kalir
        v, a = np.where(k, v2, v), np.where(k, a2, a)
        L *= 2
    r = W - L                           # kalan: [j, j+L) ile [j+r, j+r+L) ortusur
    if r:
        v2, a2 = _kaydir(v, r, INF), _kaydir(a, r, 0)
        k = v2 < v
        v, a = np.where(k, v2, v), np.where(k, a2, a)
    return v, a


def viterbi_adim(D, sub, filler, jump, idx):
    """Tek transkript kelimesi icin bir Viterbi adimi (canli takip de bunu kullanir).
    D: N+1 durum bedeli; sub: N+1 benzerlik bedeli (sub[0]=INF). Doner: yeni D, tip, onceki."""
    N = len(D) - 1
    G = D - DEL * idx
    PM = np.minimum.accumulate(G)
    PA = np.maximum.accumulate(np.where(G <= PM, idx, -1))
    F = np.full(N + 1, INF)
    F[1:] = PM[:-1] + DEL * (idx[1:] - 1)
    Fa = np.zeros(N + 1, np.int64)
    Fa[1:] = PA[:-1]
    # geri sicrama: j. kelimeye k >= j durumundan. k <= j + GERI_SERBEST bedelsiz (kayan pencere
    # en kucugu), daha uzaktan kelime basina GERI_KELIME (sonek en kucugu)
    S = GERI_SERBEST
    A, Aa = _pencere_min(D, S + 1, idx)
    Hr = (D + GERI_KELIME * idx)[::-1]
    HMr = np.minimum.accumulate(Hr)
    HAr = np.maximum.accumulate(np.where(Hr <= HMr, idx, -1))
    HM = HMr[::-1]
    HA = (N - HAr)[::-1]
    m = idx + S + 1
    ok = m <= N
    far = np.full(N + 1, INF)
    far[ok] = HM[m[ok]] - GERI_KELIME * (idx[ok] + S)
    fa = np.zeros(N + 1, np.int64)
    fa[ok] = HA[m[ok]]
    SM = np.minimum(A, far)
    SA = np.where(A <= far, Aa, fa)
    B = np.full(N + 1, INF)
    B[1:] = SM[1:] + jump
    I = D + (INS_FILLER if filler else INS)
    cf, cb = F + sub, B + sub
    new = np.minimum(np.minimum(cf, cb), I)
    t = np.where(new == cf, 0, np.where(new == cb, 1, 2)).astype(np.int8)
    p = np.where(t == 0, Fa, np.where(t == 1, SA, idx))
    return np.minimum(new, INF), t, p


def geri_izle(bt, bp, j):
    """bt/bp: her transkript kelimesi icin tip/onceki dizileri; j: son durum."""
    M = len(bt)
    path = [None] * M
    for i in range(M - 1, -1, -1):
        t, p = int(bt[i][j]), int(bp[i][j])
        path[i] = (t, j, p)
        j = p
    return path


# ---------------------------------------------------------------- degerlendirme
UNSURE = 0.5     # Whisper'in bu guvenin altindaki kelimeleri "emin degil" sayilir


def _classify(items, tw, names=frozenset()):
    """items: [(kind, script_word|None, trans_idx|None)] kind: al/del/ins
    names: metinde buyuk harfle yazilmis (ozel isim) kelimeler.
    Doner: durum, sorunlar [(tur, metin kelimesi, transkript indeksi)], duyulan indeksler."""
    out = []
    for kind, sw, ti in items:
        hw = tw[ti]["norm"] if ti is not None else None
        if kind == "al":
            out.append(["ok" if ayni(sw, hw) else "sub", sw, ti])
        else:
            out.append([kind, sw, ti])
    # ardisik farkli parcalar birlestirilince ayniysa (or. "birsey" ~ "bir sey") sorun yok
    k = 0
    while k < len(out):
        if out[k][0] == "ok":
            k += 1
            continue
        e = k
        while e < len(out) and out[e][0] != "ok":
            e += 1
        s_cat = "".join(o[1] for o in out[k:e] if o[1])
        h_cat = "".join(tw[o[2]]["norm"] for o in out[k:e] if o[2] is not None)
        if s_cat and ayni(s_cat, h_cat):
            for o in out[k:e]:
                o[0] = "ok"
        k = e
    issues = []
    heard = [o[2] for o in out if o[2] is not None]
    for n, (kind, sw, ti) in enumerate(out):
        hw = tw[ti]["norm"] if ti is not None else None
        if kind == "sub":
            # ozel isimlerin yazimi Whisper'da sik farkli cikar (Solaria/Solarya); digerleri hata
            small = sw in names and _ratio(sw, hw) >= 0.7
            issues.append(("kucuk" if small else "yanlis", sw, ti))
        elif kind == "del":
            issues.append(("eksik", sw, None))
        elif kind == "ins":
            if hw in FILLERS:
                issues.append(("dolgu", None, ti))
            else:
                nb = [tw[o[2]]["norm"] for o in out[max(0, n - 1):n + 2] if o[2] is not None and o[2] != ti]
                nxt_s = next((o[1] for o in out[n + 1:] if o[1]), "")
                stut = hw in nb or (len(hw) >= 2 and nxt_s.startswith(hw))
                issues.append(("takilma" if stut else "fazla", None, ti))
        elif ti is not None and tw[ti]["prob"] < UNSURE:
            issues.append(("belirsiz", sw, ti))
    serious = [i for i in issues if i[0] in ("yanlis", "eksik", "fazla", "takilma")]
    # kesin hatalar: Whisper'in emin oldugu (ya da eksik kelime) farklar
    sure = [i for i in serious if i[2] is None or tw[i[2]]["prob"] >= UNSURE]
    kinds = {i[0] for i in issues}
    if sure:
        status = "hatali"
    elif kinds:
        status = "kontrol"
    else:
        status = "dogru"
    return status, issues, heard


def analyze(script_text, whisper_words):
    sents = parse_script(script_text)
    tw = prepare_transcript(whisper_words)
    if not sents or not tw:
        return None
    script, jump, sent_of, first_of = [], [], [], []
    for k, s in enumerate(sents):
        first_of.append(len(script) + 1)
        for n, w in enumerate(s["words"]):
            script.append(w)
            sent_of.append(k)
            jump.append(JUMP_SENT if n == 0 else (JUMP_CLAUSE if s["clause"][n] else JUMP_WORD))
    N = len(script)
    # ozel isimler: metinde cumle ortasinda buyuk harfle yazilan kelimeler (ve ekli halleri)
    stems = {s["words"][n] for s in sents for n in range(1, len(s["words"]))
             if s["shown"][n][:1].isupper()}
    names = frozenset(w for w in script if any(w.startswith(st) for st in stems))
    path = viterbi(script, jump, [w["norm"] for w in tw])

    # gecisler (pass): her geri sicrama yeni bir okuma baslatir
    pid, passes = 0, []
    for i, (t, j, p) in enumerate(path):
        if t == 1:
            pid += 1
        passes.append(pid)
        tw[i]["pass"] = pid
        tw[i]["pos"] = j if t != 2 else None
        tw[i]["back"] = t == 1
        tw[i]["atla"] = False
    # yarim kalan baslangic: metinde olmayan kelimeler (Whisper yarim kelimeyi baska yazar:
    # "Olay orgumuz Solar-" -> "Kolay orgumuz sol orgu") bir duraklamadan sonra gelen okumanin
    # basina benziyorsa, bu bir yanlis baslangictir: kesilir.
    i = 0
    while i < len(tw):
        if tw[i]["pos"] is not None:
            i += 1
            continue
        r0 = i
        while i < len(tw) and tw[i]["pos"] is None:
            i += 1
        r1 = i - 1
        if i >= len(tw) or tw[i]["start"] - tw[r1]["end"] < 0.15:
            continue
        said = "".join(tw[q]["norm"] for q in range(r0, r1 + 1))
        nxt = "".join(script[tw[i]["pos"] - 1:tw[i]["pos"] + 30])[:len(said) + 3]
        if len(said) >= 3 and _ratio(said, nxt) >= 0.6:
            for q in range(r0, r1 + 1):
                tw[q]["atla"] = True
    # yigin mantigi: geri sicramada o noktadan sonrasi silinir -> son okuma kalir
    assign = [None] * (N + 1)
    pass_align = {}
    for i, w in enumerate(tw):
        j = w["pos"]
        if j is None:
            continue
        if w["back"]:
            for q in range(j, N + 1):
                assign[q] = None
        assign[j] = i
        pass_align.setdefault(w["pass"], {})[j] = i

    def kept_seq(asg):
        return [(j, asg[j]) for j in range(1, N + 1) if asg[j] is not None]

    def reading_items(k, asg):
        a = first_of[k]
        b = a + len(sents[k]["words"]) - 1
        items = []
        # cumleden hemen once (onceki cumleyle ayni kesintisiz okumada) soylenen fazla kelimeler
        i_first = next((asg[q] for q in range(a, b + 1) if asg[q] is not None), None)
        i_prev = next((asg[q] for q in range(a - 1, 0, -1) if asg[q] is not None), None)
        if (i_first is not None and i_prev is not None and i_first > i_prev
                and tw[i_first]["pass"] == tw[i_prev]["pass"]
                and all(tw[q]["pos"] is None for q in range(i_prev + 1, i_first))):
            items += [("ins", None, q) for q in range(i_prev + 1, i_first) if not tw[q]["atla"]]
        for j in range(a, b + 1):
            i = asg[j]
            if i is None:
                items.append(("del", script[j - 1], None))
                continue
            items.append(("al", script[j - 1], i))
            # ayni okumada bir sonraki tutulan kelimeye kadar olan fazla kelimeler
            nxt = next((asg[q] for q in range(j + 1, b + 1) if asg[q] is not None), None)
            if nxt is not None and nxt > i and tw[nxt]["pass"] == tw[i]["pass"]:
                for q in range(i + 1, nxt):
                    if tw[q]["pos"] is None and not tw[q]["atla"]:
                        items.append(("ins", None, q))
        return items

    # "son dogru okuma": tutulan okuma hataliysa, ayni cumlenin daha once hatasiz okumasi var mi?
    overrides = {}
    for k in range(len(sents)):
        status, _, _ = _classify(reading_items(k, assign), tw, names)
        if status != "hatali":
            continue
        a = first_of[k]
        b = a + len(sents[k]["words"]) - 1
        best = None
        for p, al in pass_align.items():
            if all(j in al for j in range(a, b + 1)):
                if any(assign[j] == al[j] for j in range(a, b + 1)):
                    continue
                alt = list(assign)
                for j in range(a, b + 1):
                    alt[j] = al[j]
                st, _, _ = _classify(reading_items(k, alt), tw, names)
                if st != "hatali" and (best is None or p > best[0]):
                    best = (p, al)
        if best:
            for j in range(a, b + 1):
                assign[j] = best[1][j]
            overrides[k] = best[0]

    # tutulan kelimelerden kesintisiz parcalar
    K = kept_seq(assign)
    pieces = []
    for n, (j, i) in enumerate(K):
        if pieces:
            i0 = pieces[-1][1]
            gap_ok = (i > i0 and tw[i]["pass"] == tw[i0]["pass"]
                      and all(tw[q]["pos"] is None and not tw[q]["atla"] for q in range(i0 + 1, i)))
            if gap_ok:
                pieces[-1][1] = i
                continue
        pieces.append([i, i])
    matched = sum(1 for j in range(1, N + 1) if assign[j] is not None
                  and ayni(tw[assign[j]]["norm"], script[j - 1]))
    if not pieces or matched < max(3, 0.1 * min(N, len(tw))):
        return None     # metin bu kayda ait degil gibi

    # cumle sonuclari
    results = []
    for k, s in enumerate(sents):
        items = reading_items(k, assign)
        status, issues, heard = _classify(items, tw, names)
        kept = [i for kind, _, i in items if kind == "al" and i is not None]
        span = (tw[min(kept)]["start"], tw[max(kept)]["end"]) if kept else None
        attempts = len({tw[i]["pass"] for i, w in enumerate(tw)
                        if w["pos"] is not None and sent_of[w["pos"] - 1] == k})
        if not kept:
            status = "okunmamis"
        results.append(dict(n=k + 1, text=s["text"], status=status, issues=issues,
                            heard=heard, span=span, kept=kept, attempts=attempts,
                            override=overrides.get(k)))
    # ilk okunan cumleden onceki ve son okunan cumleden sonraki cumleler bu kaydin kapsami disinda
    # (metin parca parca kaydedilebilir); sadece aradaki okunmayan cumleler "okunmamis" sayilir
    okunan = [r["n"] for r in results if r["kept"]]
    for r in results:
        if not r["kept"] and (r["n"] < okunan[0] or r["n"] > okunan[-1]):
            r["status"] = "kapsam_disi"

    # atilan transkript parcalari
    covered = set()
    for a, b in pieces:
        covered.update(range(a, b + 1))
    removed, run = [], []
    for i in range(len(tw) + 1):
        if i < len(tw) and i not in covered:
            run.append(i)
            continue
        if run:
            a, b = run[0], run[-1]
            if a < min(p[0] for p in pieces) and all(tw[q]["pos"] is None for q in run):
                why = "bas"
            elif b > max(p[1] for p in pieces) and all(tw[q]["pos"] is None for q in run):
                why = "son"
            elif (b + 1 < len(tw) and tw[b + 1]["back"]) or any(tw[q]["atla"] for q in run):
                why = "tekrar"
            elif any(tw[q]["pos"] is not None and sent_of[tw[q]["pos"] - 1] in overrides for q in run):
                why = "hatali_son_okuma"
            elif all(tw[q]["pos"] is None for q in run):
                why = "fazla"
            else:
                why = "tekrar"
            removed.append(dict(a=a, b=b, start=tw[a]["start"], end=tw[b]["end"], why=why,
                                text=_words_text(tw, a, b)))
            run = []
    return dict(sentences=results, words=tw, pieces=[tuple(p) for p in pieces],
                removed=removed, n_words=N)


def _words_text(tw, a, b):
    out, last = [], None
    for q in range(a, b + 1):
        if tw[q]["src"] != last:
            out.append(tw[q]["text"])
            last = tw[q]["src"]
    return " ".join(out)


def heard_text(tw, idxs):
    return _words_text_list(tw, idxs)


def _words_text_list(tw, idxs):
    out, last = [], None
    for q in idxs:
        if tw[q]["src"] != last:
            out.append(tw[q]["text"])
            last = tw[q]["src"]
    return " ".join(out)
