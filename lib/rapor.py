"""Hata raporu (UTF-8 metin dosyasi, Not Defteri'nde acilir)."""
import datetime as _dt

from metin_hizala import FILLERS, norm_token  # noqa: F401  (FILLERS raporda kullaniliyor)

NEDEN = {
    "tekrar": "cümle (ya da bir kısmı) tekrar okunduğu için, son okuma tutuldu",
    "hatali_son_okuma": "bu okuma hatalıydı, aynı cümlenin önceki hatasız okuması kullanıldı",
    "bas": "kayıt başındaki konuşma (metinde yok)",
    "son": "kayıt sonundaki konuşma (metinde yok)",
    "fazla": "metinde olmayan konuşma",
}


def zt(t):
    if t is None:
        return "--:--.-"
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m):02d}:{s:04.1f}"


def _shown_map(text):
    """normalize kelime -> metindeki yazilisi (ilk gorulen)"""
    mp = {}
    for tok in text.split():
        for w in norm_token(tok):
            mp.setdefault(w, tok.strip(".,;:!?\"“”«»()…"))
    return mp


def _issue_lines(s, tw):
    shown = _shown_map(s["text"])
    lines = []
    for kind, sw, ti in s["issues"]:
        hw = tw[ti]["text"].strip(".,;:!?\"“”«»()…") if ti is not None else None
        sd = shown.get(sw, sw) if sw else None
        guven = (f" (Whisper emin değil, güven %{round(tw[ti]['prob'] * 100)})"
                 if ti is not None and tw[ti]["prob"] < 0.5 else "")
        if kind == "yanlis":
            lines.append(f'"{sd}" yerine "{hw}" okunmuş{guven}')
        elif kind == "kucuk":
            lines.append(f'"{sd}" → "{hw}" (özel isim; muhtemelen sadece yazım farkı){guven}')
        elif kind == "eksik":
            lines.append(f'"{sd}" okunmamış (ya da duyulmuyor)')
        elif kind == "fazla":
            lines.append(f'fazladan "{hw}" söylenmiş{guven}')
        elif kind == "takilma":
            lines.append(f'"{hw}" üzerinde takılma / tekrar{guven}')
        elif kind == "dolgu":
            lines.append(f'dolgu sesi "{hw}"')
        elif kind == "belirsiz":
            lines.append(f'"{sd}" net anlaşılmıyor{guven}')
    # ayni satiri bir kez yaz
    seen, out = set(), []
    for ln in lines:
        if ln not in seen:
            seen.add(ln)
            out.append(ln)
    return out


def yaz(path, d):
    """d: dict(kayit, metin, cikti_wav, cikti_m4a, sure_kayit, sure_anlatim, analiz|None, zaman,
    kesimler, sikisik, kisaltilan, olcum, olcum_m4a)"""
    A = d.get("analiz")
    T = d["zaman"]
    L = []
    w = L.append
    w(d.get("baslik", "ANLATIM HAZIRLA - RAPOR"))
    w("=" * 60)
    w(f"Kayıt  : {d['kayit']}")
    if A:
        w(f"Metin  : {d['metin']} ({len(A['sentences'])} cümle, {A['n_words']} kelime)")
    else:
        w("Metin  : verilmedi (okuma hatası kontrolü yapılmadı)")
    w(f"Çıktı  : {d['cikti_wav']}")
    w(f"         {d['cikti_m4a']}")
    for ln in d.get("ek_cikti", []):
        w(f"         {ln}")
    w(f"Tarih  : {_dt.datetime.now():%Y-%m-%d %H:%M}")
    w("")
    for ln in d.get("uyarilar", []):
        w(ln if ln.startswith("Bilgi:") else f"UYARI: {ln}")
        w("")
    oku = [s for s in A["sentences"] if s["status"] in ("hatali", "okunmamis")] if A else []
    kontrol = [s for s in A["sentences"] if s["status"] == "kontrol"] if A else []
    kesilen = [r for r in A["removed"] if r["why"] not in ("bas", "son")] if A else []
    w("ÖZET")
    w(f"  Süre                : kayıt {zt(d['sure_kayit'])} → anlatım {zt(d['sure_anlatim'])}")
    if A:
        okunan = [s["n"] for s in A["sentences"] if s["status"] != "kapsam_disi"]
        if okunan and len(okunan) < len(A["sentences"]):
            w(f"  Bu kayıttaki bölüm  : cümle {okunan[0]}-{okunan[-1]} (metnin geri kalanı bu kayıtta "
              f"okunmadı; hata sayılmaz)")
        w(f"  Yeniden okunacak    : {len(oku)} cümle")
        w(f"  Dinleyip kontrol et : {len(kontrol)} cümle")
        w(f"  Otomatik kesilen    : {len(kesilen)} yer (tekrar okunan kısımlar)")
    w(f"  Kısaltılan duraklama: {len(d['kisaltilan'])}"
      + (f" ({d['duraklama_notu']})" if d.get("duraklama_notu") else ""))
    if d.get("nefes"):
        w(f"  Kısılan nefes sesi  : {d['nefes']} (duraklamalarda, -12 dB)")
    o, om = d["olcum"], d["olcum_m4a"]
    w(f"  Ses seviyesi        : WAV {o['lufs']:.1f} LUFS / tepe {o['tp']:.1f} dBTP, "
      f"m4a {om[0]:.1f} LUFS / tepe {om[1]:.1f} dBTP  "
      + d.get("seviye_notu", "(YouTube hedefi: -14 LUFS, en fazla -1 dBTP)"))
    w("")
    w(d.get("zaman_notu", 'Zamanlar dakika:saniye. "Anlatım" hazır dosyadaki yer, "kayıt" orijinal dosyadaki yer.'))
    w("")

    if A:
        tw = A["words"]
        w("1) YENİDEN OKUNMASI GEREKENLER")
        w("-" * 60)
        if oku:
            w("  (Whisper ara sıra aynı sesi farklı duyabiliyor; yeniden okumadan önce o yeri bir kez dinle.)")
            w("")
        if not oku:
            w("  Yok. Bütün cümleler metne uygun okunmuş.")
        for s in oku:
            if s["status"] == "okunmamis":
                prev = next((p for p in reversed(A["sentences"][:s["n"] - 1]) if p["span"]), None)
                yer = f"anlatımda {zt(T(prev['span'][1]))} civarına girmeli" if prev else "anlatımın başına girmeli"
                w(f"  [Cümle {s['n']}]  KAYITTA BULUNAMADI ({yer})")
                w(f"     Metin   : {s['text']}")
                w("")
                continue
            a, b = s["span"]
            w(f"  [Cümle {s['n']}]  Anlatım {zt(T(a))}-{zt(T(b))}   (kayıt {zt(a)}-{zt(b)})")
            w(f"     Metin   : {s['text']}")
            w(f"     Duyulan : {_heard(tw, s['heard'])}")
            for ln in _issue_lines(s, tw):
                w(f"     Sorun   : {ln}")
            w("")
        w("")
        w("2) DİNLEYİP KONTROL ET (büyük ihtimalle sorun yok, Whisper emin olamadı)")
        w("-" * 60)
        if not kontrol:
            w("  Yok.")
        for s in kontrol:
            a, b = s["span"]
            w(f"  [Cümle {s['n']}]  Anlatım {zt(T(a))}-{zt(T(b))}   (kayıt {zt(a)}-{zt(b)})")
            w(f"     Metin   : {s['text']}")
            w(f"     Duyulan : {_heard(tw, s['heard'])}")
            for ln in _issue_lines(s, tw):
                w(f"     Not     : {ln}")
            w("")
        w("")
        w("3) OTOMATİK KESİLENLER (son okuma tutuldu; kesim yerini bir kez dinle)")
        w("-" * 60)
        if not kesilen:
            w("  Yok.")
        for r in kesilen:
            w(f"  - Kayıt {zt(r['start'])}-{zt(r['end'])} kesildi → anlatımda {zt(T(r['start']))} noktası")
            w(f"    \"{r['text']}\"")
            w(f"    Neden: {NEDEN.get(r['why'], r['why'])}")
        bs = [r for r in A["removed"] if r["why"] in ("bas", "son")]
        for r in bs:
            w(f"  - Kayıt {zt(r['start'])}-{zt(r['end'])}: \"{r['text']}\" ({NEDEN[r['why']]}, çıkarıldı)")
        if d["sikisik"]:
            w("  Dikkat: şu kesimler tam bir sessizliğe denk gelmedi, dinleyip kontrol et: "
              + ", ".join(f"anlatım {zt(T(t))}" for t in d["sikisik"]))
        w("")
        w("")
    w(("4" if A else "1") + ") KISALTILAN DURAKLAMALAR"
      + (f" ({d['duraklama_notu']})" if d.get("duraklama_notu") else ""))
    w("-" * 60)
    if not d["kisaltilan"]:
        w("  Yok.")
    for s, e, hedef in d["kisaltilan"]:
        w(f"  - Kayıt {zt(s)}: {e - s:.2f} sn → {hedef:.2f} sn  (anlatımda {zt(T(s))})")
    w("")
    if A and oku:
        w("")
        w("5) YENİDEN OKUNACAK CÜMLELER (tek seferde okuyabilmen için)")
        w("-" * 60)
        for s in oku:
            w(f"  Cümle {s['n']}: {s['text']}")
        w("")
    with open(path, "w", encoding="utf-8-sig", newline="\r\n") as f:
        f.write("\n".join(L) + "\n")
    return dict(oku=len(oku), kontrol=len(kontrol), kesilen=len(kesilen))


def _heard(tw, idxs):
    out, last = [], None
    for q in idxs:
        if tw[q]["src"] != last:
            out.append(tw[q]["text"].strip())
            last = tw[q]["src"]
    return " ".join(out)
