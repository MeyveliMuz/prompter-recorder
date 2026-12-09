"""
Ses Temizleyici - konusma kayitlarini temizler (Prompter Recorder ile ayni ses islemi).

Kullanim: bir ya da birden fazla ses dosyasini "Sesi Temizle.bat" uzerine surukleyip birak
(ya da cift tikla ve dosya sec). Islemden once hangi surumun uretilecegi sorulur:
  1) <ad>_temiz_klasik.m4a -> yapay zekasiz: senin sesin, high-pass 75 Hz + hafif kompresor (Enter)
  2) <ad>_temiz_ai.m4a     -> ayni zincir, 4.5 kHz ustunu yapay zeka yeniden uretir (hibrit)
  3) karsilastirma: ikisi birden
  4) <ad>_tam_ai.m4a       -> sesin tamamen yapay zeka ile yeniden olusturulmus hali
1-3: seviye -14 LUFS, tepe en fazla -1 dBTP (lib/klasik.py). 4: seviye orijinalle ayni.

Model: Resemble Enhance (MIT lisansi, lib/resemble_enhance/LICENSE).
"""
import os
import sys
import time
import json
import logging
import subprocess
import tempfile
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))

# ---- Ayarlar -------------------------------------------------------------
CIKTI = os.environ.get("SES_CIKTI", "")   # bos = sor; "karsilastir", "klasik", "hibrit", "ai"
CIKTILAR = ("karsilastir", "klasik", "hibrit", "ai")
NFE = int(os.environ.get("SES_NFE", 128))   # model adim sayisi (yuksek = daha temiz ama daha yavas)
TAU = 0.3          # modelin "yaraticiligi" (dusuk = orijinale daha sadik)
LAMBD = 0.1        # modelin icindeki gurultu temizleyici gucu (0-1)
CROSSOVER_HZ = 4500.0   # hibritte bu frekansin altinda senin gercek sesin kullanilir
TIZ_SINIRI_DB = 0.0     # yapay zekanin tizleri (s/s/c) gercek kaydin ayni banttaki seviyesini bu
                        # kadar dB gecemez; None = sinir yok (eski davranis). Tizleri kaydetmeyen
                        # mikrofonda (or. 7.5 kHz) yapay zeka s/s/c seslerini sert uretip cizirdatiyordu
# -------------------------------------------------------------------------

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode(path, ff):
    """any audio/video file -> float32 wav (original rate/channels)"""
    import soundfile as sf
    tmp = Path(tempfile.mkdtemp()) / "in.wav"
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
                    "-vn", "-c:a", "pcm_f32le", str(tmp)], check=True)
    x, sr = sf.read(tmp, dtype="float32", always_2d=True)
    tmp.unlink()
    return x, sr


def loudness(path, ff):
    r = subprocess.run([ff, "-hide_banner", "-nostats", "-i", str(path), "-af",
                        "loudnorm=print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True, errors="ignore")
    js = r.stderr[r.stderr.rindex("{"):r.stderr.rindex("}") + 1]
    v = float(json.loads(js)["input_i"])
    return v if v > -70 else None


def free_name(p: Path) -> Path:
    if not p.exists():
        return p
    i = 2
    while (p.with_name(f"{p.stem}_{i}{p.suffix}")).exists():
        i += 1
    return p.with_name(f"{p.stem}_{i}{p.suffix}")


def write_m4a(y, sr, channels, out_path, ff, target_lufs):
    """write AAC, matching the original's loudness (never above -1 dBFS peak)"""
    import numpy as np
    import soundfile as sf
    tmpdir = Path(tempfile.mkdtemp())
    wav = tmpdir / "o.wav"
    data = np.repeat(y[:, None], channels, axis=1).astype(np.float32)
    sf.write(wav, data, sr, subtype="FLOAT")
    if target_lufs is not None:
        now = loudness(wav, ff)
        if now is not None:
            g = 10 ** ((target_lufs - now) / 20)
            peak = float(np.abs(data).max()) * g
            if peak > 10 ** (-1 / 20):
                g *= 10 ** (-1 / 20) / peak
            sf.write(wav, data * g, sr, subtype="FLOAT")
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav),
                    "-c:a", "aac", "-b:a", "192k", str(out_path)], check=True)
    wav.unlink()


_MODEL = None
DEVICE = "cpu"
# saniyelik ses basina islem suresi (saniye), olculmus degerler; tahmin icin
HIZ = {("cuda", 128): 0.39, ("cuda", 64): 0.25, ("cpu", 128): 5.2, ("cpu", 64): 3.1}


def load_model():
    global _MODEL
    if _MODEL is None:
        import torch
        from resemble_enhance.enhancer.enhancer import Enhancer
        from resemble_enhance.enhancer.hparams import HParams
        run_dir = HERE / "model" / "enhancer_stage2"
        hp = HParams.load(run_dir)
        m = Enhancer(hp)
        sd = torch.load(run_dir / "ds/G/default/mp_rank_00_model_states.pt",
                        map_location="cpu", weights_only=False)["module"]
        m.load_state_dict(sd)
        m.eval()
        m.to(DEVICE)
        from resemble_enhance.inference import remove_weight_norm_recursively
        remove_weight_norm_recursively(m)
        m.configurate_(nfe=NFE, solver="midpoint", lambd=LAMBD, tau=TAU)
        _MODEL = m
    return _MODEL


def run_ai(model, mono, sr, chunk_s):
    """Chunked inference that keeps every chunk time-locked to the INPUT.
    (The library's own merge shifts chunks by guessed offsets, which drifts up to ~20 ms
    on long files and smears the hybrid.) Chunks are joined with a short equal-power
    crossfade in the middle of the 1 s overlap."""
    import math
    import torch
    from torchaudio.functional import resample
    from resemble_enhance.inference import inference_chunk
    osr = model.hp.wav_rate
    dwav = resample(torch.from_numpy(mono.astype("float32")), orig_freq=sr, new_freq=osr,
                    lowpass_filter_width=64, rolloff=0.9475937167399596,
                    resampling_method="sinc_interp_kaiser", beta=14.769656459379492)
    total = dwav.shape[-1]
    L, ov, xf = int(chunk_s * osr), int(1.0 * osr), int(0.1 * osr)
    hop = L - ov
    out = torch.zeros(total)
    t = torch.linspace(0, math.pi / 2, xf)
    fin, fout = torch.sin(t), torch.cos(t)
    starts = list(range(0, max(1, total - ov), hop)) or [0]
    for i, s in enumerate(starts):
        y = inference_chunk(model, dwav[s:s + L], osr, DEVICE)
        if i == 0:
            out[s:s + len(y)] = y
        else:
            k = ov // 2 - xf // 2
            c0 = s + k
            out[c0:c0 + xf] = out[c0:c0 + xf] * fout + y[k:k + xf] * fin
            out[c0 + xf:s + len(y)] = y[k + xf:]
        print(f"\r    yapay zeka: %{min(100, round((s + L) / total * 100))}", end="", flush=True)
    print()
    return out.numpy(), osr


def yapay_zeka_lazim():
    return CIKTI in ("karsilastir", "hibrit", "ai")


def zincirle_yaz(y, sr, channels, out_path, ff):
    """high-pass + kompresor (lib/klasik.py), -14 LUFS / -1 dBTP, AAC m4a"""
    import klasik
    import mastering
    z, kb = klasik.isle(y, sr)
    u, o = klasik.seviyele(z, sr, ff, channels, log=lambda *a: None)
    i, tp = mastering.write_outputs(u, channels, None, out_path, ff, klasik.TEPE_DBTP, sr=klasik.CIKIS_SR)
    print(f"    {out_path.name}: {i:.1f} LUFS, tepe {tp:.1f} dBTP, kompresor ~{kb['gr_p90']:.1f} dB")


def process(path: Path, ff):
    import numpy as np

    print(f"\n>>> {path.name}")
    x, sr = decode(path, ff)
    channels = x.shape[1]
    mono = x.mean(1).astype(np.float64)
    dur = len(mono) / sr
    outs = []
    if CIKTI in ("karsilastir", "klasik"):
        p = free_name(path.with_name(f"{path.stem}_temiz_klasik.m4a"))
        zincirle_yaz(mono, sr, channels, p, ff)
        outs.append(p)
    if yapay_zeka_lazim():
        import torch
        from hybrid import hybrid
        hiz = HIZ.get((DEVICE, NFE))
        # +0.12: hibrit, ses seviyesi olcumu ve kaydetme (20 dk'lik dosyada olculdu)
        tahmin = f"~{max(1, round(dur * (hiz + 0.12) / 60))} dk" if hiz else "bilinmiyor"
        print(f"    sure: {dur / 60:.1f} dk  (yapay zeka icin tahmini sure: {tahmin})")
        model = load_model()
        t0 = time.time()
        torch.manual_seed(0)
        with torch.inference_mode():
            # GPU: 12 sn'lik parcalar 8 GB bellege rahat sigar (20+ sn tasar ve cok yavaslar)
            ai, ai_sr = run_ai(model, mono, sr, chunk_s=12.0 if DEVICE == "cuda" else 30.0)
        ai = ai.astype(np.float64)
        print(f"    yapay zeka bitti ({time.time() - t0:.0f} sn)")
        if CIKTI in ("karsilastir", "hibrit"):
            y, osr, _ = hybrid(mono, sr, ai, ai_sr, fc=CROSSOVER_HZ, tiz_pay_db=TIZ_SINIRI_DB)
            p = free_name(path.with_name(f"{path.stem}_temiz_ai.m4a"))
            zincirle_yaz(y, osr, channels, p, ff)
            outs.append(p)
        if CIKTI == "ai":
            p = free_name(path.with_name(f"{path.stem}_tam_ai.m4a"))
            write_m4a(ai, ai_sr, channels, p, ff, loudness(path, ff))
            outs.append(p)
    for p in outs:
        print(f"    kaydedildi: {p}")


def sor_cikti():
    print("\nHangi surum uretilsin?")
    print("  1) Klasik        - yapay zekasiz, senin sesin (hizli)   (Enter'a basarsan bu)")
    print("  2) Yapay zekali  - 4.5 kHz ustunu yapay zeka yeniden uretir")
    print("  3) Karsilastirma - klasik + yapay zekali, ikisi de")
    print("  4) Tam AI        - tamamen yapay zeka ile yeniden olusturulmus")
    secenek = {"": "klasik", "1": "klasik", "2": "hibrit", "3": "karsilastir", "4": "ai"}
    while True:
        try:
            s = input("Secimin [1]: ").strip()
        except EOFError:
            s = ""
        if s in secenek:
            ad = {"karsilastir": "Karsilastirma", "klasik": "Klasik", "hibrit": "Yapay zekali",
                  "ai": "Tam AI"}[secenek[s]]
            print(f"-> {ad}\n")
            return secenek[s]
        print("Lutfen 1, 2, 3 ya da 4 yaz.")


def pick_files():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    files = filedialog.askopenfilenames(
        title="Temizlenecek ses dosyalarini sec",
        filetypes=[("Ses dosyalari", "*.m4a *.mp3 *.wav *.ogg *.opus *.flac *.aac *.wma *.mp4 *.webm"),
                   ("Tum dosyalar", "*.*")])
    root.destroy()
    return list(files)


def main():
    global DEVICE
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    if torch.cuda.is_available():
        DEVICE = "cuda"
        print(f"Ekran karti kullaniliyor: {torch.cuda.get_device_name(0)}")
    else:
        print("Ekran karti bulunamadi, islemci kullaniliyor (yavas).")
    files = [a for a in sys.argv[1:] if a.strip()] or pick_files()
    if not files:
        print("Dosya secilmedi.")
        return
    global CIKTI
    if CIKTI not in CIKTILAR:
        CIKTI = sor_cikti()
    ff = ffmpeg_exe()
    if yapay_zeka_lazim():
        print("Model yukleniyor...")
        load_model()
    ok = 0
    for f in files:
        try:
            process(Path(f), ff)
            ok += 1
        except Exception as e:  # keep going with the other files
            print(f"    HATA: {e}")
    print(f"\nBitti: {ok}/{len(files)} dosya.")


if __name__ == "__main__":
    main()
