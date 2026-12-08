"""Mikrofon kaydi: ffmpeg (Windows DirectShow) ile ham ses alinir ve aninda diske yazilir.

- WAV basligi her saniye guncellenir: program cokse ya da pencere kapansa bile kayit en fazla
  ~1 sn kayipla diskte kalir.
- Ses hicbir sekilde islenmez (ham kayit, mikrofonun verdigi gibi).
"""
import os
import re
import struct
import subprocess
import threading
import time

import numpy as np

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def cihazlar(ff):
    """-> [dict(ad, kimlik)] ses girisleri (kimlik: ffmpeg'e verilen degisik olmayan ad)"""
    r = subprocess.run([ff, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                       capture_output=True, creationflags=_NO_WINDOW)
    txt = r.stderr.decode("utf-8", "replace")
    out, last = [], None
    for line in txt.splitlines():
        m = re.search(r'"(.+)" \((audio|video|none)\)', line)
        if m:
            last = dict(ad=m.group(1), kimlik="audio=" + m.group(1)) if m.group(2) == "audio" else None
            if last:
                out.append(last)
            continue
        m = re.search(r'Alternative name "(.+)"', line)
        if m and last is not None:
            last["kimlik"] = "audio=" + m.group(1)
            last = None
    return out


def varsayilan_cihaz(liste):
    """USB mikrofon > diger mikrofonlar > Bluetooth kulaklik (kulaklik mikrofonu sesi bogar)"""
    def puan(c):
        a = c["ad"].lower()
        if "usb" in a:
            return 0
        if any(k in a for k in ("headset", "hands-free", "kulaklık", "bluetooth")):
            return 3
        if "array" in a or "dizi" in a:
            return 2
        return 1
    return sorted(liste, key=puan)[0] if liste else None


def bogaz_mi(ad):
    a = ad.lower()
    return any(k in a for k in ("headset", "hands-free", "kulaklık"))


def bicim(ff, kimlik):
    """cihazin varsayilan bicimi -> (ornekleme hizi, kanal)"""
    if kimlik.startswith("dosya:"):
        return 48000, 1
    r = subprocess.run([ff, "-hide_banner", "-list_options", "true", "-f", "dshow", "-i", kimlik],
                       capture_output=True, creationflags=_NO_WINDOW)
    txt = r.stderr.decode("utf-8", "replace")
    m = re.search(r"ch=\s*(\d+),\s*bits=\s*16,\s*rate=\s*(\d+)", txt)
    if not m:
        return 44100, 2
    return int(m.group(2)), min(2, int(m.group(1)))


class WavYazici:
    """16 bit PCM WAV; baslik her saniye guncellenir (cokmeye dayanikli)."""

    def __init__(self, path, sr, ch):
        self.f = open(path, "wb")
        self.sr, self.ch, self.n = sr, ch, 0
        self.f.write(self._baslik(0))
        self._t = time.time()

    def _baslik(self, n):
        return (b"RIFF" + struct.pack("<I", 36 + n) + b"WAVEfmt " +
                struct.pack("<IHHIIHH", 16, 1, self.ch, self.sr, self.sr * self.ch * 2, self.ch * 2, 16) +
                b"data" + struct.pack("<I", n))

    def yaz(self, data):
        self.f.write(data)
        self.n += len(data)
        if time.time() - self._t > 1.0:
            self._guncelle()

    def _guncelle(self):
        pos = self.f.tell()
        self.f.seek(0)
        self.f.write(self._baslik(self.n))
        self.f.seek(pos)
        self.f.flush()
        try:
            os.fsync(self.f.fileno())
        except OSError:
            pass
        self._t = time.time()

    def kapat(self):
        if not self.f.closed:
            self._guncelle()
            self.f.close()


class Mikrofon:
    """ffmpeg ile mikrofonu dinler; her ~20 ms'lik blok icin geri_cagir(bytes, self) cagrilir
    (int16, kanallar ic ice). kimlik 'dosya:<yol>' ise dosyayi gercek zamanli calar (test icin)."""

    def __init__(self, ff, kimlik, geri_cagir, hata=None):
        self.sr, self.ch = bicim(ff, kimlik)
        self.kimlik = kimlik
        if kimlik.startswith("dosya:"):
            giris = ["-re", "-i", kimlik[6:]]
        else:
            giris = ["-f", "dshow", "-audio_buffer_size", "40", "-i", kimlik]
        self.proc = subprocess.Popen(
            [ff, "-hide_banner", "-nostdin", "-loglevel", "error", *giris, "-vn",
             "-ac", str(self.ch), "-ar", str(self.sr), "-f", "s16le", "-acodec", "pcm_s16le", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
            creationflags=_NO_WINDOW)
        self.geri_cagir = geri_cagir
        self.hata = hata
        self.blok = int(self.sr * 0.02) * self.ch * 2
        self.hata_metni = ""
        self.calisiyor = True
        threading.Thread(target=self._oku, daemon=True).start()
        threading.Thread(target=self._hatalar, daemon=True).start()

    def _oku(self):
        out = self.proc.stdout
        while self.calisiyor:
            data = out.read(self.blok)
            if not data:
                break
            try:
                self.geri_cagir(data, self)
            except Exception as e:      # kayit akisi asla durmasin
                print(f"[mikrofon] blok islenemedi: {e}")
        if self.calisiyor and self.hata:
            self.calisiyor = False
            self.hata(self.hata_metni.strip() or "mikrofon akisi durdu")

    def _hatalar(self):
        for line in self.proc.stderr:
            self.hata_metni += line.decode("utf-8", "replace")

    def kapat(self):
        self.calisiyor = False
        try:
            self.proc.kill()
        except Exception:
            pass


def bant_genisligi(mono, sr):
    """Konusmanin 8-11 kHz bandi, 1-4 kHz'e gore kac dB? Tam bant kayitta ~ -25 dB,
    Bluetooth kulaklik mikrofonunda ~ -55 dB (7.5 kHz ustu yok). None: olculemedi."""
    from scipy.signal import welch
    x = np.asarray(mono, np.float64)
    fr = int(0.03 * sr)
    n = len(x) // fr
    if n < 100 or sr < 24000:
        return None if sr >= 24000 else -99.0
    e = 10 * np.log10((x[:n * fr].reshape(n, fr) ** 2).mean(1) + 1e-12)
    loud = np.where(e > np.percentile(e, 95) - 15)[0]
    if len(loud) < 30:
        return None
    seg = x[(loud[:, None] * fr + np.arange(fr)).ravel()]
    f, P = welch(seg, sr, nperseg=2048)
    ref = P[(f >= 1000) & (f < 4000)].mean()
    return float(10 * np.log10(P[(f >= 8000) & (f < 11000)].mean() / ref + 1e-20))


BOGUK_ESIK = -45.0      # dB: bunun altindaysa kayit bogucuk (8 kHz ustu yok)
