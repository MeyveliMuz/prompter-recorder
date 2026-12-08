"""
Anlatim Hazirla - telefonla kaydedilmis anlatimi YouTube'a hazir hale getirir.

Kullanim: ses dosyasini (istersen anlatim metnini .txt olarak da) "Anlatim Hazirla" kisayolunun
uzerine birlikte surukleyip birak. Metin, ses dosyasiyla ayni adli bir .txt olarak yaninda
duruyorsa ayrica birakmana gerek yok.

Adimlar:
  1. (metin varsa) Whisper large-v3 ile kelime zamanli transkript, metne hizalama:
     tekrar okunan kisimlar bulunur, son (dogru) okuma tutulur, digerleri kesilir.
  2. Yapay zeka temizligi (Sesi Temizle'deki ayni model, hibrit).
  3. Kesimler + uzun duraklamalarin kisaltilmasi (kisa capraz gecislerle).
  4. Mastering: high-pass, EQ, gurultu kapisi, kompresor, de-esser, -14 LUFS / -1 dBTP.
  5. Cikti: <ad>_anlatim.wav (24 bit, 48 kHz) + <ad>_anlatim.m4a, metin varsa <ad>_rapor.txt
Hicbir sey internete gonderilmez.
"""
import gc
import os
import sys
import time
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))

# ---- Ayarlar -------------------------------------------------------------
TABAN = os.environ.get("ANLATIM_TABAN", "hibrit")   # "hibrit" (dogal) ya da "ai" (tamamen yapay zeka)
DURAKLAMA_KISALT = True     # uzun duraklamalari kisalt
DURAKLAMA_MAX = 1.2         # sn: bundan uzun sessizlikler...
DURAKLAMA_HEDEF = 0.8       # sn: ...bu uzunluga indirilir
OTOMATIK_KES = True         # metin varsa tekrar okunan kisimlari otomatik kes
HEDEF_LUFS = -14.0          # YouTube
TEPE_DBTP = -1.0
WHISPER_DIR = HERE / "model" / "whisper-large-v3"
# -------------------------------------------------------------------------

SES_UZANTI = (".m4a", ".mp3", ".wav", ".ogg", ".opus", ".flac", ".aac", ".wma", ".mp4", ".webm", ".3gp", ".amr")


def eslestir(args):
    """birakilan dosyalardan (ses, metin|None) ciftleri"""
    sesler = [Path(a) for a in args if Path(a).suffix.lower() != ".txt"]
    metinler = [Path(a) for a in args if Path(a).suffix.lower() == ".txt"]
    isler = []
    for s in sesler:
        m = next((t for t in metinler if t.stem.lower() == s.stem.lower()), None)
        if m is None and len(sesler) == 1 and len(metinler) == 1:
            m = metinler[0]
        if m is None and s.with_suffix(".txt").exists():
            m = s.with_suffix(".txt")
        isler.append((s, m))
    return isler


def metin_oku(p):
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1254"):
        try:
            t = raw.decode(enc)
            if enc == "utf-16" and not raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
                continue
            return t
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def sec_dosyalar():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    sesler = filedialog.askopenfilenames(
        title="Anlatim kaydini sec",
        filetypes=[("Ses dosyalari", " ".join("*" + u for u in SES_UZANTI)), ("Tum dosyalar", "*.*")])
    sesler = list(sesler)
    metin = []
    if len(sesler) == 1 and not Path(sesler[0]).with_suffix(".txt").exists():
        t = filedialog.askopenfilename(
            title="Anlatim metnini sec (.txt) - metin yoksa Iptal'e bas",
            filetypes=[("Metin", "*.txt")], initialdir=str(Path(sesler[0]).parent))
        if t:
            metin = [t]
    root.destroy()
    return sesler + metin


# ---------------------------------------------------------------- Whisper
def whisper_yukle():
    from faster_whisper import WhisperModel
    cublas = HERE / "venv" / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin"
    try:
        import ctypes
        if cublas.exists():
            os.environ["PATH"] = str(cublas) + os.pathsep + os.environ["PATH"]
            ctypes.WinDLL(str(cublas / "cublasLt64_12.dll"))
            ctypes.WinDLL(str(cublas / "cublas64_12.dll"))
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            m = WhisperModel(str(WHISPER_DIR), device="cuda", compute_type="float16")
            import numpy as np
            m.transcribe(np.zeros(16000, np.float32), language="tr")   # GPU gercekten calisiyor mu?
            return m, "ekran karti"
    except Exception as e:  # GPU olmazsa islemciye gec
        print(f"    (Whisper ekran kartinda acilamadi: {e}; islemci kullaniliyor)")
    return WhisperModel(str(WHISPER_DIR), device="cpu", compute_type="int8",
                        cpu_threads=max(1, (os.cpu_count() or 4) - 2)), "islemci"


def konusma_parcalari(mono16k, min_pause=0.25, pad=0.1):
    """Kaydi duraklamalardan ifadelere boler. Whisper her ifadeyi ayri yazar: boylece
    yarim birakilip bastan okunan cumleyi 'temizleyip' tek seferde yazamaz ve onceki cumlenin
    anlamina bakarak yanlis okunan kelimeyi 'duzeltemez'."""
    import numpy as np
    import kurgu
    en = kurgu.Enerji(mono16k, 16000)
    clips, cur = [], 0.0
    for s, e in en.silent_runs(0, en.dur, min_pause):
        if s - cur > 0.15:
            clips.append((cur, s))
        cur = e
    if en.dur - cur > 0.15:
        clips.append((cur, en.dur))
    # yalnizca tutma sesi / nefes olan parcalar Whisper'a verilmez (orada metin uydurur)
    loud = np.percentile(en.db, 95) - 20
    clips = [(s, e) for s, e in clips if en.db[en.k(s):en.k(e) + 1].max() >= loud]
    return [(max(0.0, s - pad), min(en.dur, e + pad)) for s, e in clips]


def yaziya_dok(model, mono16k, ilerleme=None):
    """ilerleme: istege bagli, 0-1 arasi oranla cagrilir"""
    dur = len(mono16k) / 16000
    clips = konusma_parcalari(mono16k)
    segs, _ = model.transcribe(
        mono16k, language="tr", word_timestamps=True, beam_size=5,
        condition_on_previous_text=False, vad_filter=False,
        clip_timestamps=[v for c in clips for v in c] if clips else "0",
        # dolgu/tekrar iceren ornek: Whisper'i tekrarlari da yazmaya yonlendirir
        initial_prompt="Ee, şey, yani... Bu, bu cümleyi tekrar okuyorum.")
    words = []
    for s in segs:
        for w in s.words or []:
            words.append((w.start, w.end, w.word, w.probability))
        print(f"\r    yaziya dokme: %{min(100, round(s.end / dur * 100))}", end="", flush=True)
        if ilerleme:
            ilerleme(min(1.0, s.end / dur))
    print()
    return words


# ---------------------------------------------------------------- ana is
def hazirla(job, ff, words):
    import numpy as np
    import torch
    import ses_temizle as st
    from hybrid import hybrid
    import kurgu
    import mastering
    import metin_hizala
    import rapor

    ses, metin = job
    t_start = time.time()
    print(f"\n>>> {ses.name}" + (f"  (metin: {metin.name})" if metin else "  (metin yok)"))
    x, sr = st.decode(ses, ff)
    channels = x.shape[1]
    mono = x.mean(1)
    dur = len(mono) / sr

    analiz = None
    if metin is not None and words is not None:
        if os.environ.get("ANLATIM_DEBUG"):      # gelistirme icin: transkripti kaydet
            import json
            Path(os.environ["ANLATIM_DEBUG"], f"{ses.stem}_kelimeler.json").write_text(
                json.dumps(words, ensure_ascii=False), encoding="utf-8")
        analiz = metin_hizala.analyze(metin_oku(metin), words)
        if analiz is None:
            print(f"    UYARI: {metin.name} bu kayitla eslesmedi (bos ya da baska bir metin?). "
                  "Hata kontrolu atlandi, sadece temizlik + mastering yapiliyor.")
            metin = None

    print("    yapay zeka temizligi...")
    model = st.load_model()
    torch.manual_seed(0)
    with torch.inference_mode():
        ai, ai_sr = st.run_ai(model, mono, sr, chunk_s=12.0 if st.DEVICE == "cuda" else 30.0)
    ai = ai.astype(np.float64)
    if TABAN == "ai":
        y, ysr = ai, ai_sr
    else:
        y, ysr, _ = hybrid(mono.astype(np.float64), sr, ai, ai_sr, fc=st.CROSSOVER_HZ,
                             tiz_pay_db=st.TIZ_SINIRI_DB)

    # --- kurgu
    en = kurgu.Enerji(y, ysr)
    tw = analiz["words"] if analiz else None
    if analiz and OTOMATIK_KES:
        pieces = []
        for a, b in analiz["pieces"]:
            pieces.append(dict(start=tw[a]["start"], end=tw[b]["end"],
                               prev_end=tw[a - 1]["end"] if a > 0 else None,
                               next_start=tw[b + 1]["start"] if b + 1 < len(tw) else None))
    elif analiz:   # kesme kapali: kaydin tamami, sadece bas/son konusma disi
        pieces = [dict(start=tw[analiz["pieces"][0][0]]["start"], end=tw[analiz["pieces"][-1][1]]["end"],
                       prev_end=None, next_start=None)]
    else:
        s0, s1 = en.speech_bounds()
        pieces = [dict(start=s0, end=s1, prev_end=None, next_start=None)]
    keep, sikisik = kurgu.kurgu_listesi(pieces, en)
    kisaltilan = []
    if DURAKLAMA_KISALT:
        keep, runs = kurgu.duraklama_kisalt(keep, en, DURAKLAMA_MAX, DURAKLAMA_HEDEF)
        kisaltilan = [(s, e, DURAKLAMA_HEDEF) for s, e in runs]
    y2, zaman = kurgu.birlestir(y, ysr, keep)
    n_kes = len([r for r in analiz["removed"] if r["why"] not in ("bas", "son")]) if analiz else 0
    print(f"    kurgu: {n_kes} tekrar kesildi, {len(kisaltilan)} duraklama kisaltildi, "
          f"{dur:.1f} sn -> {len(y2) / ysr:.1f} sn")

    # --- mastering
    print("    mastering (EQ, kompresor, de-esser, -14 LUFS)...")
    z, olcum = mastering.master(y2, ysr, ff, HEDEF_LUFS, TEPE_DBTP)
    wav = st.free_name(ses.with_name(f"{ses.stem}_anlatim.wav"))
    m4a = st.free_name(ses.with_name(f"{ses.stem}_anlatim.m4a"))
    olcum_m4a = mastering.write_outputs(z, channels, wav, m4a, ff, TEPE_DBTP)
    print(f"    kaydedildi: {wav}")
    print(f"    kaydedildi: {m4a}")
    print(f"    seviye: {olcum['lufs']:.1f} LUFS, tepe {olcum['tp']:.1f} dBTP (m4a {olcum_m4a[1]:.1f} dBTP)")

    rp = st.free_name(ses.with_name(f"{ses.stem}_rapor.txt"))
    ozet = rapor.yaz(rp, dict(kayit=ses.name, metin=metin.name if metin else None,
                              cikti_wav=wav.name, cikti_m4a=m4a.name, sure_kayit=dur,
                              sure_anlatim=len(z) / mastering.OUT_SR, analiz=analiz, zaman=zaman,
                              sikisik=sikisik, kisaltilan=kisaltilan, olcum=olcum,
                              olcum_m4a=olcum_m4a))
    print(f"    rapor: {rp}")
    if analiz:
        print(f"    yeniden okunacak: {ozet['oku']} cumle, kontrol: {ozet['kontrol']}, "
              f"otomatik kesilen: {ozet['kesilen']}")
    print(f"    sure: {time.time() - t_start:.0f} sn")
    return rp


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    import ses_temizle as st

    args = [a for a in sys.argv[1:] if a.strip()] or sec_dosyalar()
    isler = eslestir(args)
    if not isler:
        print("Ses dosyasi secilmedi.")
        return
    ff = st.ffmpeg_exe()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    if torch.cuda.is_available():
        st.DEVICE = "cuda"
        print(f"Ekran karti: {torch.cuda.get_device_name(0)}")
    else:
        print("Ekran karti bulunamadi, islemci kullaniliyor (yavas).")

    # 1) metinli kayitlari yaziya dok (Whisper), sonra bellegi bosalt
    kelimeler = {}
    metinli = [j for j in isler if j[1] is not None]
    if metinli:
        if not WHISPER_DIR.exists():
            print(f"UYARI: Whisper modeli yok ({WHISPER_DIR}); hata kontrolu yapilmayacak.")
        else:
            print("Whisper yukleniyor...")
            wm, yer = whisper_yukle()
            print(f"    Whisper: {yer}")
            for ses, metin in metinli:
                try:
                    print(f">>> yaziya dokuluyor: {ses.name}")
                    raw = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-i", str(ses),
                                          "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                         capture_output=True, check=True).stdout
                    kelimeler[ses] = yaziya_dok(wm, np.frombuffer(raw, np.float32))
                except Exception as e:
                    print(f"    HATA (yaziya dokme): {e}")
            del wm
            gc.collect()

    # 2) temizlik + kurgu + mastering
    print("Ses modeli yukleniyor...")
    st.load_model()
    raporlar, ok = [], 0
    for job in isler:
        try:
            raporlar.append(hazirla(job, ff, kelimeler.get(job[0])))
            ok += 1
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"    HATA: {e}")
    print(f"\nBitti: {ok}/{len(isler)} dosya.")
    for r in raporlar:
        try:
            os.startfile(r)
        except Exception:
            pass


if __name__ == "__main__":
    main()
