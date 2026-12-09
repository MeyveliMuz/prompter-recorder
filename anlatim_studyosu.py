"""
Prompter Recorder (eski adi Anlatim Studyosu) - metni ekranda karaoke gibi gosterip anlatim kaydi alir.

- Metni yukle, "Kaydi Baslat"a bas, oku. Okudukca kelimeler beyaza doner; yanlis okunan
  kelime kirmizi olur. Durup cumlenin basindan tekrar oku: son okuma tutulur.
- Ham kayit her an diske yazilir (program cokse bile kayit kaybolmaz).
- "Bitir"e basinca ayni klasore: 1 ham kayit, 2 temiz (kesilmemis), 3 anlatim (kesilmis), rapor.
- Hicbir sey internete gonderilmez: Whisper ve ses temizleme bu bilgisayarda calisir.
  Arayuz sadece bu bilgisayardan erisilebilen yerel bir sayfadir (127.0.0.1).
"""
import datetime
import gc
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import gcd
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))

import numpy as np

import kayit
from canli_hizala import Hizalayici, hata_sayisi
from metin_hizala import norm_token

# ---- Ayarlar -------------------------------------------------------------
PORT = 47321
KAYIT_KOK = Path(os.environ.get("STUDYO_KAYIT_KOK") or Path.home() / "Documents" / "Anlatım Kayıtları")
# Ses (Sesi Temizle ile ayni islem, lib/klasik.py): "klasik" = yapay zekasiz (high-pass 75 Hz +
# hafif kompresor; 2026-12-09 karsilastirmasinda secildi), "ai" = Sesi Temizle hibriti (yapay zeka
# 4.5 kHz ustunu yeniden uretir) + ayni zincir, "ikisi" = karsilastirma icin ikisi de (dosya adinin
# sonunda " - klasik" / " - yapay zekâ"). Seviye her surumde YouTube: -14 LUFS, tepe en fazla
# -1 dBTP, 24 bit WAV 44.1 kHz + AAC m4a.
SES_SURUMU = os.environ.get("STUDYO_SES", "klasik")
SURUM_EKI = {"klasik": " - klasik", "ai": " - yapay zekâ"}
DURAKLAMA_KISALT = True     # kesilmis surumde duraklamalari kisalt
DURAKLAMA_CUMLE = 0.45      # sn: cumle sonundaki duraklama en fazla bu kadar kalir
DURAKLAMA_KISA = 0.25       # sn: virgul ve diger kisa duraklamalar en fazla bu kadar kalir
NEFES_DB = -12.0            # kesilmis surumde duraklamalardaki nefes sesleri bu kadar kisilir (0 = dokunma)
IFADE_SONU = 0.25           # sn: bu kadar sessizlik olunca ifade bitti sayilir (canli takip)
IFADE_EN_UZUN = 15.0        # sn: duraklamadan okunan cok uzun kisim en uzun sessiz araliktan bolunur
ARA_PENCERE = 3.0           # sn: uzun ifadede ara (hizli) dinleme sadece son bu kadar sesi dinler
# ara (hizli) dinleme modeli: model klasorundeki adi. Yoksa ya da "" ise ara dinlemeyi de large-v3
# yapar (daha yavas). Kirmizi kararlarini her zaman large-v3 verir.
ARA_MODEL = os.environ.get("STUDYO_ARA_MODEL", "whisper-large-v3-turbo")
DEBUG = bool(os.environ.get("STUDYO_DEBUG"))   # canli takip surelerini konsola yazar
# -------------------------------------------------------------------------

AYAR_DOSYASI = Path(os.environ.get("STUDYO_AYAR") or HERE / "studyo_ayar.json")
WEB = HERE / "web" / "studyo.html"
# pencere/gorev cubugu ikonu (Edge --app penceresi sayfanin favicon'unu kullanir)
IKONLAR = {"/favicon.ico": ("favicon.ico", "image/x-icon"), "/ikon.svg": ("ikon.svg", "image/svg+xml")}
PROMPT = "Ee, şey, yani... Bu, bu cümleyi tekrar okuyorum."
DOSYA_ADI = dict(ham="1 ham kayıt.wav", tam="2 temiz (kesilmemiş)", kes="3 anlatım (kesilmiş)",
                 rapor="rapor.txt", metin="metin.txt")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_HALUSINASYON = ("altyazı", "izlediğiniz için", "abone ol", "teşekkürler", "beğenmeyi unutmayın",
                 "bu cümleyi tekrar okuyorum", "ee şey yani")


def _sade(text):
    t = re.sub(r"[^\w\s]", "", text.replace("İ", "i").replace("I", "ı").lower())
    return re.sub(r"\s+", " ", t).strip()


METIN_SADE = ""     # yuklu metnin sade hali: metinde gercekten gecen cumleler atilmaz


def halusinasyon(text):
    """Whisper'in sessizlikte/gurultude uydurdugu bilinen metinler (ve yonlendirme cumlesi);
    okunan metnin icinde geciyorsa uydurma sayilmaz ("izlediginiz icin tesekkurler")."""
    t = _sade(text)
    return (bool(t) and len(t.split()) <= 6
            and any(h in t and h not in METIN_SADE for h in _HALUSINASYON))


def guvenli_ad(s):
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", s).strip(" .")
    return s[:60] or "anlatim"


class Motor:
    def __init__(self):
        import ses_temizle as st
        self.ff = st.ffmpeg_exe()
        self.kilit = threading.RLock()
        self.whisper_kilit = threading.Lock()
        self.ayar = self._ayar_oku()
        self.cihazlar = kayit.cihazlar(self.ff)
        test = os.environ.get("STUDYO_TEST_DOSYA")
        if test:
            self.cihazlar.insert(0, dict(ad=f"TEST dosyası: {Path(test).name}", kimlik="dosya:" + test))
        self.mic = None
        self.mic_hata = ""
        self.seviye = -100.0
        self.kirpma = False
        # metin
        self.metin, self.metin_ad = None, None
        self.hiz = None
        self.bas_cumle = 0                # okumaya baslanacak cumle (metinde tiklanarak secilir)
        # kayit
        self.kayitta = False
        self.oturum = 0
        self.klasor = None
        self.wav = None
        self.sr, self.ch = 44100, 1
        self.mono = bytearray()
        self.kareler = []
        self._artik = np.zeros(0, np.float32)
        self.ifade_bas, self.son_konusma, self.ifade_max = None, None, -200.0
        self.esik, self.yuksek = -50.0, -45.0
        self.bant = None
        # canli takip
        self.whisper, self.whisper_durum = None, "yükleniyor"
        self.whisper_ara = None           # ara dinleme icin hizli model (ARA_MODEL)
        self.asr_q = queue.Queue()
        self.ekran, self.v = None, 0
        self.mesaj = ""
        self.islem = None
        self.baglanti = 0                 # acik arayuz baglantisi (pencere acik mi?)
        self.son_baglanti = time.time()
        self.kapandi = None               # sayfanin "kapaniyorum" haberi
        self.kapaniyor = False
        if self.ayar.get("metin"):        # son kullanilan metin
            try:
                self.metni_ayarla(self.ayar["metin"], self.ayar.get("metin_ad") or "metin", kaydet=False)
            except Exception as e:
                log("son metin yuklenemedi:", e)
        threading.Thread(target=self._whisper_yukle, daemon=True).start()
        threading.Thread(target=self._asr_dongu, daemon=True).start()
        sec = self.ayar.get("cihaz")
        if not any(c["kimlik"] == sec for c in self.cihazlar):
            c = kayit.varsayilan_cihaz(self.cihazlar) if not test else self.cihazlar[0]
            sec = c["kimlik"] if c else None
        if test:
            sec = self.cihazlar[0]["kimlik"]
        if sec:
            self.cihaz_sec(sec)

    # ---------------------------------------------------------------- ayarlar
    def _ayar_oku(self):
        try:
            return json.loads(AYAR_DOSYASI.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def ayar_kaydet(self, **kw):
        self.ayar.update(kw)
        try:
            AYAR_DOSYASI.write_text(json.dumps(self.ayar, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            log("ayar kaydedilemedi:", e)

    # ---------------------------------------------------------------- metin
    def metni_ayarla(self, text, ad, kaydet=True):
        # yeni metin bastan baslar; uygulama acilirken hatirlanan metin kaldigi cumleden
        bas = 0 if kaydet else int(self.ayar.get("bas_cumle") or 0)
        h = Hizalayici(text, bas)
        if h.N == 0:
            raise ValueError("Metinde okunacak kelime bulunamadı.")
        with self.kilit:
            if self.kayitta:
                raise ValueError("Kayıt sürerken metin değiştirilemez.")
            self.metin, self.metin_ad, self.hiz, self.bas_cumle = text, ad, h, h.bas
            global METIN_SADE
            METIN_SADE = _sade(text)
            self._yayinla(h.durum())
        if kaydet:
            self.ayar_kaydet(metin=text, metin_ad=ad, bas_cumle=0)

    def bas_sec(self, k):
        """okumaya baslanacak cumle (0'dan); kayit yokken metinde tiklanarak secilir"""
        with self.kilit:
            if self.kayitta:
                raise ValueError("Kayıt sürerken başlangıç değiştirilemez.")
            if not self.metin:
                raise ValueError("Önce metin yükle.")
            self.hiz = Hizalayici(self.metin, int(k))
            self.bas_cumle = self.hiz.bas
            self._yayinla(self.hiz.durum())
        self.ayar_kaydet(bas_cumle=self.bas_cumle)
        return self.bas_cumle

    def metin_bilgisi(self):
        if not self.hiz:
            return None
        return dict(ad=self.metin_ad, cumle=len(self.hiz.sents), kelime=self.hiz.N, bas=self.bas_cumle,
                    tokens=[[t, k, p] for t, k, p, _ in self.hiz.tokens])

    # ---------------------------------------------------------------- mikrofon
    def cihaz_sec(self, kimlik):
        with self.kilit:
            if self.kayitta:
                raise ValueError("Kayıt sürerken mikrofon değiştirilemez.")
            if self.mic:
                self.mic.kapat()
                self.mic = None
            self.mic_hata = ""
            try:
                self.mic = kayit.Mikrofon(self.ff, kimlik, self._blok, self._mic_koptu)
            except Exception as e:
                self.mic_hata = f"Mikrofon açılamadı: {e}"
                raise
        self.ayar_kaydet(cihaz=kimlik)
        ad = next((c["ad"] for c in self.cihazlar if c["kimlik"] == kimlik), kimlik)
        log(f"mikrofon: {ad} ({self.mic.sr} Hz, {self.mic.ch} kanal)")

    def _mic_koptu(self, neden):
        log("mikrofon akisi durdu:", neden[-300:])
        self.mic_hata = "Mikrofon sesi gelmiyor (bağlantı koptu ya da başka bir program kullanıyor)."
        if self.kayitta:
            self.mesaj = "Mikrofon koptu: kayıt durduruldu, o ana kadarki kısım işleniyor."
            self.bitir()

    def _blok(self, data, mic):
        if mic is not self.mic:          # eski mikrofondan gelen son bloklar
            return
        x = np.frombuffer(data, np.int16)
        ch = mic.ch
        x = x[:len(x) // ch * ch].reshape(-1, ch)
        pk = int(np.abs(x.astype(np.int32)).max()) if len(x) else 0
        db = 20 * np.log10(pk / 32768 + 1e-9)
        self.seviye = max(self.seviye, db)
        if pk >= 32700:
            self.kirpma = True
        with self.kilit:
            if not self.kayitta:
                return
            self.wav.yaz(data)
            m = x.mean(1) if ch > 1 else x[:, 0].astype(np.float32)
            self.mono += m.astype(np.int16).tobytes()
            self._vad(m.astype(np.float32) / 32768)

    # ---------------------------------------------------------------- ifade bulma
    def _vad(self, m):
        fr = self.sr // 100                       # 10 ms kareler
        buf = np.concatenate([self._artik, m])
        n = len(buf) // fr
        self._artik = buf[n * fr:]
        if n == 0:
            return
        e = 10 * np.log10((buf[:n * fr].reshape(n, fr).astype(np.float64) ** 2).mean(1) + 1e-10)
        for v in e:
            self.kareler.append(float(v))
            k = len(self.kareler)
            t = k * 0.01
            if k % 50 == 0:
                a = np.array(self.kareler[-6000:])
                p10, p95 = np.percentile(a, [10, 95])
                self.esik = max(p10 + 8, p95 - 38, -60.0)
                self.yuksek = max(p95 - 20, self.esik + 3)
            if v > self.esik:
                if self.ifade_bas is None:
                    self.ifade_bas, self.ifade_max = t - 0.01, v
                self.son_konusma = t
                self.ifade_max = max(self.ifade_max, v)
            if self.ifade_bas is None:
                continue
            if t - self.son_konusma >= IFADE_SONU:
                self._ifade_bitti(self.ifade_bas, self.son_konusma)
                self.ifade_bas = None
            elif t - self.ifade_bas > IFADE_EN_UZUN:
                # duraklamadan cok uzun okuma (Whisper 30 sn'ye kadar dinler): son 4 sn'deki en uzun
                # sessiz araliktan bol (kelimenin ortasindan bolmemek icin tek en sessiz kareye bakilmaz)
                a, b = int((t - 4) / 0.01), int((t - 0.3) / 0.01)
                seg = np.array(self.kareler[a:b])
                alt = seg <= self.esik
                en_iyi, bas, kos = None, None, 0
                for q, s in enumerate(alt):
                    if s:
                        bas = q if kos == 0 else bas
                        kos += 1
                        if en_iyi is None or kos > en_iyi[1]:
                            en_iyi = (bas, kos)
                    else:
                        kos = 0
                if en_iyi and en_iyi[1] >= 3:
                    kes = (a + en_iyi[0] + en_iyi[1] // 2) * 0.01
                else:
                    kes = (a + int(np.argmin(seg))) * 0.01
                self._ifade_bitti(self.ifade_bas, kes)
                self.ifade_bas, self.ifade_max = kes, v

    def _ifade_bitti(self, t0, t1):
        # nefes / tik sesi gibi kisik parcalar Whisper'a verilmez (orada metin uydurur)
        if t1 - t0 < 0.15 or self.ifade_max < self.yuksek or self.hiz is None:
            return
        self.asr_q.put((self.oturum, max(0.0, t0 - 0.2), t1 + 0.15))

    # ---------------------------------------------------------------- Whisper
    def _whisper_yukle(self):
        import anlatim_hazirla as ah
        if not ah.WHISPER_DIR.exists():
            self.whisper_durum = "yok"
            log(f"Whisper modeli yok: {ah.WHISPER_DIR}")
            return
        self.whisper_durum = "yükleniyor"
        try:
            t = time.time()
            m, yer = ah.whisper_yukle()
            # ses parcasini 16 kHz'e ceviren kutuphane ilk kullanimda ~0.7 sn'de yukleniyordu;
            # kayittaki ilk kelimeler gecikmesin diye simdiden yuklenir
            import scipy.signal  # noqa: F401
            with self.whisper_kilit:
                self.whisper = m
            self.whisper_durum = "hazır"
            log(f"Whisper hazir ({yer}, {time.time() - t:.0f} sn)")
        except Exception as e:
            self.whisper_durum = "hata"
            log("Whisper acilamadi:", e)
            return
        self._ara_modeli_yukle(yer)

    def _ara_modeli_yukle(self, yer):
        """Ara dinleme (kelimeleri beyaz yapan hizli tahmin) icin hizli model. Yuklenene kadar
        ya da yuklenemezse ara dinlemeyi large-v3 yapar."""
        yol = HERE / "model" / ARA_MODEL if ARA_MODEL else None
        if yol is None or not yol.exists():
            return
        try:
            from faster_whisper import WhisperModel
            t = time.time()
            if yer == "ekran karti":
                m = WhisperModel(str(yol), device="cuda", compute_type="float16")
            else:
                m = WhisperModel(str(yol), device="cpu", compute_type="int8",
                                 cpu_threads=max(1, (os.cpu_count() or 4) - 2))
            list(m.transcribe(np.zeros(16000, np.float32), language="tr", beam_size=1,
                              without_timestamps=True, max_new_tokens=4)[0])
            with self.whisper_kilit:
                if self.whisper is not None:      # bu arada kayit islenmeye basladiysa yuklenmez
                    self.whisper_ara = m
            log(f"hizli model hazir ({ARA_MODEL}, {time.time() - t:.0f} sn)")
        except Exception as e:
            log(f"hizli model acilamadi ({e}); ara dinleme large-v3 ile yapilir")

    def _ses_parcasi(self, t0, t1):
        from scipy.signal import resample_poly
        a, b = int(t0 * self.sr) * 2, int(t1 * self.sr) * 2
        x = np.frombuffer(bytes(self.mono[a:b]), np.int16).astype(np.float32) / 32768
        g = gcd(self.sr, 16000)
        return resample_poly(x, 16000 // g, self.sr // g).astype(np.float32)

    def _yaziya_dok(self, t0, t1, tur):
        """tur: 'kesin' (ifade bitti), 'ikinci' (kesin sonucta hata cikinca ikinci dinleme,
        farkli ayarla), 'ara' (ifade surerken hizli ara sonuc; kirmizi yapmaz).
        Canli parcalarda yonlendirme cumlesi (PROMPT) kullanilmaz: kisa parcalarda Whisper onu
        aynen geri yaziyor ya da parcanin bir kismini atliyordu (olculdu)."""
        x = self._ses_parcasi(t0, t1)
        if len(x) < 1600:
            return []
        ortak = dict(language="tr", condition_on_previous_text=False, vad_filter=False)
        with self.whisper_kilit:
            if self.whisper is None:
                return []
            if tur == "ara":
                # tek deneme (temperature=0): Whisper begenmediginde sonucu tekrar tekrar cozmesin
                m = self.whisper_ara or self.whisper
                segs, _ = m.transcribe(x, beam_size=1, without_timestamps=True, temperature=0.0, **ortak)
                return [(0.0, 0.0, w, 1.0) for s in segs if not halusinasyon(s.text)
                        for w in s.text.split()]
            ek = dict(initial_prompt=PROMPT) if tur == "ikinci" else {}
            segs, _ = self.whisper.transcribe(x, word_timestamps=True, beam_size=5, **ortak, **ek)
            out = []
            for s in segs:
                if (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0) or halusinasyon(s.text):
                    continue
                out += [(w.start + t0, w.end + t0, w.word, w.probability) for w in s.words or []]
            return out

    def _asr_dongu(self):
        son_ara = 0.0                    # son ara dinlemenin kapsadigi kayit zamani
        onceki_ara = [None, [], []]      # [ifade baslangici, onceki ara sonuc (normal), (yazildigi gibi)]
        while not self.kapaniyor:
            if self.whisper is None or self.hiz is None:
                time.sleep(0.1)
                continue
            try:
                job = self.asr_q.get(timeout=0.05)
            except queue.Empty:
                job = None
            try:
                if job:
                    oturum, t0, t1 = job
                    if oturum != self.oturum or self.islem:
                        continue
                    z0 = time.time()
                    w = self._yaziya_dok(t0, t1, "kesin")
                    z1 = time.time()
                    h = self.hiz
                    if oturum != self.oturum or h is None:
                        continue
                    # yeni hata cikti mi? Whisper bazen dogru okunan kelimeyi farkli duyar:
                    # o parca bir kez daha (farkli ayarla) dinlenir, daha az hatali olan alinir
                    e0 = hata_sayisi(h.durum())
                    e1 = hata_sayisi(h.durum(deneme_words=w))
                    if DEBUG:
                        log(f"[zaman] kesin {t0:.1f}-{t1:.1f}: whisper {z1 - z0:.2f} sn, "
                            f"hizalama x2 {time.time() - z1:.2f} sn, kayit saati {self.sure():.1f}")
                    if e1 > e0:
                        # ikinci dinleme ~0.5-0.8 sn surer: bu arada dogru kelimeler hemen beyaz
                        # olsun (gecici sonuc gibi gosterilir, kirmizi yapmaz); kirmizi sonra gelir
                        if oturum == self.oturum:
                            self._yayinla(h.durum(gecici_words=w))
                        w2 = self._yaziya_dok(t0, t1, "ikinci")
                        e2 = hata_sayisi(h.durum(deneme_words=w2))
                        log(f"ikinci dinleme {t0:.1f}-{t1:.1f} sn: hata {e1 - e0} -> {e2 - e0}")
                        if e2 < e1:
                            w = w2
                    if oturum == self.oturum:
                        h.ekle(w)
                        self._yayinla(h.durum())
                        if DEBUG:
                            log(f"[kesin] {t0:.1f}-{t1:.1f}: {' '.join(x[2].strip() for x in w)}")
                    continue
                ib = self.ifade_bas
                if not self.kayitta or ib is None or not self.asr_q.empty():
                    continue
                simdi = len(self.kareler) * 0.01
                # ara dinlemeler art arda: yeni 0.25 sn ses birikince bir sonraki (Whisper ~0.4-0.6 sn
                # surdugu icin pratikte biri biter bitmez digeri baslar; kelimeler ~1 sn icinde yanar)
                if simdi - ib >= 0.4 and (simdi - son_ara >= 0.25 or simdi < son_ara):   # < : yeni kayit
                    oturum = self.oturum
                    z0 = time.time()
                    bas = max(0.0, ib - 0.2)
                    # uzun ifadede sadece son ARA_PENCERE saniye dinlenir ve onceki ara sonuca
                    # eklenir: Whisper'in suresi ifade uzadikca artmasin (10 sn ses ~1 sn suruyordu)
                    pencere = simdi - bas > ARA_PENCERE + 0.5 and onceki_ara[0] == ib and onceki_ara[2]
                    w = self._yaziya_dok(simdi - ARA_PENCERE if pencere else bas, simdi, "ara")
                    if pencere:
                        birlesik = ara_birlestir(onceki_ara[2], [x[2] for x in w])
                        if birlesik is None:            # ortak kelime bulunamadi: tamamini dinle
                            w = self._yaziya_dok(bas, simdi, "ara")
                        else:
                            w = [(0.0, 0.0, s, 1.0) for s in birlesik]
                    son_ara, z1 = simdi, time.time()
                    # art arda iki ara dinlemede ayni duyulan bastaki kelimeler "kararli":
                    # ifade bitmeden de kirmizi gosterilebilir (sondaki iki kelime yarim/eksik
                    # duyulmus olabilir, onlar haric)
                    yeni = [norm_token(x[2]) for x in w]
                    kararli = 0
                    if onceki_ara[0] == ib:
                        for p, q in zip(onceki_ara[1], yeni):
                            if p != q:
                                break
                            kararli += 1
                        kararli = min(kararli, len(yeni) - 2)
                    onceki_ara[:] = [ib, yeni, [x[2] for x in w]]
                    if self.ifade_bas == ib and oturum == self.oturum and self.asr_q.empty():
                        self._yayinla(self.hiz.durum(w, kararli=max(0, kararli)))
                    if DEBUG:
                        log(f"[ara] {simdi:.2f}: {' '.join(x[2] for x in w)}")
                        log(f"[zaman] ara {ib:.1f}-{simdi:.1f}{' (pencere)' if pencere else ''}: whisper "
                            f"{z1 - z0:.2f} sn, hizalama {time.time() - z1:.2f} sn, {len(w)} kelime, "
                            f"kararli {kararli}")
                # mikrofon bogucuk mu? (konusmanin ilk ~15 sn'sinden sonra bir kez)
                if self.bant is None and len(self.kareler) > 2500:
                    sn = len(self.mono) // 2
                    if sn > self.sr * 20:
                        x = np.frombuffer(bytes(self.mono[:self.sr * 40 * 2]), np.int16) / 32768
                        self.bant = kayit.bant_genisligi(x, self.sr)
                        if self.bant is None:
                            self.bant = 0.0
                        log(f"bant kontrolu: 8-11 kHz {self.bant:.1f} dB")
            except Exception:
                traceback.print_exc()
                time.sleep(0.2)

    def _yayinla(self, d):
        if not self.hiz:
            return
        e = self.hiz.ekran(d)
        with self.kilit:
            self.v += 1
            e["v"] = self.v
            self.ekran = e

    # ---------------------------------------------------------------- kayit
    def basla(self):
        with self.kilit:
            if self.kayitta:
                return
            if self.islem and not self.islem.get("bitti"):
                raise ValueError("Önceki kayıt hâlâ işleniyor.")
            if not self.mic or not self.mic.calisiyor:
                raise ValueError("Mikrofon seçili değil ya da ses gelmiyor.")
            ad = guvenli_ad(Path(self.metin_ad).stem if self.metin_ad else "metinsiz")
            klasor = KAYIT_KOK / f"{datetime.datetime.now():%Y-%m-%d %H.%M} {ad}"
            n = 2
            while klasor.exists():
                klasor = klasor.with_name(f"{datetime.datetime.now():%Y-%m-%d %H.%M} {ad} ({n})")
                n += 1
            klasor.mkdir(parents=True)
            if self.metin:
                (klasor / DOSYA_ADI["metin"]).write_text(self.metin, encoding="utf-8-sig")
            self.sr, self.ch = self.mic.sr, self.mic.ch
            self.wav = kayit.WavYazici(klasor / DOSYA_ADI["ham"], self.sr, self.ch)
            self.klasor = klasor
            self.mono = bytearray()
            self.kareler = []
            self._artik = np.zeros(0, np.float32)
            self.ifade_bas, self.son_konusma = None, None
            self.esik, self.yuksek = -50.0, -45.0
            self.bant = None
            self.oturum += 1
            self.islem = None
            self.mesaj = ""
            if self.metin:
                self.hiz = Hizalayici(self.metin, self.bas_cumle)
                self._yayinla(self.hiz.durum())
            self.t_basla = time.time()
            self.kayitta = True
        log(f"kayit basladi: {klasor}")

    def sure(self):
        if not self.wav:
            return 0.0
        return self.wav.n / (self.sr * self.ch * 2)

    def bitir(self):
        with self.kilit:
            if not self.kayitta:
                return
            self.kayitta = False
            self.oturum += 1
            self.wav.kapat()
            sure = self.sure()
            # canli takipte bekleyen ifadeler artik gerekmiyor
            while not self.asr_q.empty():
                try:
                    self.asr_q.get_nowait()
                except queue.Empty:
                    break
            self.islem = dict(adim=0, adimlar=[], yuzde=0.0, bitti=False, hata=None,
                              klasor=str(self.klasor), rapor=None, ozet=None, sure=sure,
                              basla=time.time())
        log(f"kayit bitti: {sure:.1f} sn")
        threading.Thread(target=self._isle_guvenli, args=(self.klasor, self.metin, self.metin_ad),
                         daemon=True).start()

    # ---------------------------------------------------------------- bitis islemi
    def _isle_guvenli(self, klasor, metin, metin_ad):
        try:
            self._isle(klasor, metin, metin_ad)
        except Exception as e:
            traceback.print_exc()
            self.islem.update(hata=f"{type(e).__name__}: {e}", bitti=True)
        finally:
            if self.whisper is None and not self.kapaniyor:
                threading.Thread(target=self._whisper_yukle, daemon=True).start()

    def _adim(self, ad, yuzde=0.0):
        I = self.islem
        I["adimlar"].append(ad)
        I["adim"] = len(I["adimlar"]) - 1
        I["yuzde"] = yuzde
        log("  " + ad)

    def _isle(self, klasor, metin, metin_ad):
        import soundfile as sf
        import anlatim_hazirla as ah
        import ses_temizle as st
        import klasik
        import kurgu
        import mastering
        import metin_hizala
        import rapor
        I = self.islem
        ham = klasor / DOSYA_ADI["ham"]
        x, sr = sf.read(ham, dtype="float32", always_2d=True)
        mono = x.mean(1).astype(np.float64)
        dur = len(mono) / sr
        if dur < 2.0:
            I.update(hata="Kayıt çok kısa (2 saniyeden az); işlenmedi.", bitti=True)
            return
        lufs, _, _ = mastering.measure(ham, self.ff)
        if lufs < -55:
            I.update(hata=f"Kayıtta konuşma bulunamadı (seviye {lufs:.0f} LUFS). Mikrofon sessize "
                          "alınmış ya da yanlış mikrofon seçili olabilir.", bitti=True)
            return
        uyarilar = []
        bant = kayit.bant_genisligi(mono, sr)
        if bant is not None and bant < kayit.BOGUK_ESIK:
            ad = next((c["ad"] for c in self.cihazlar if self.mic and c["kimlik"] == self.mic.kimlik), "")
            if kayit.bogaz_mi(ad):
                uyarilar.append("Kayıt boğuk: Bluetooth kulaklık mikrofonuyla kaydedildi. Uygulamada USB "
                                "mikrofonu seç.")
            else:
                uyarilar.append("Kayıtta 8 kHz üstü yok (ses biraz boğuk). Genelde Windows'un ses işlemesi "
                                "yapar: Ayarlar > Ses > mikrofon > Ses geliştirmeleri: Kapalı; intelliGo "
                                "Neptune'da \"Original Sound Recording\" işaretli olsun."
                                + (" Yapay zekâlı sürüm tizleri bir ölçüde tamamlar." if SES_SURUMU != "klasik" else ""))

        # 1) yaziya dok + metinle karsilastir
        analiz = None
        if metin and self.whisper is None and self.whisper_durum == "yükleniyor":
            self._adim("Whisper hazırlanıyor")
            for _ in range(600):
                if self.whisper is not None or self.whisper_durum != "yükleniyor":
                    break
                time.sleep(0.2)
        if metin and self.whisper is not None:
            self._adim("Yazıya dökülüyor (Whisper)")
            raw = subprocess.run([self.ff, "-hide_banner", "-loglevel", "error", "-i", str(ham),
                                  "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                 capture_output=True, check=True,
                                 creationflags=0x08000000).stdout
            with self.whisper_kilit:
                words = ah.yaziya_dok(self.whisper, np.frombuffer(raw, np.float32),
                                      ilerleme=lambda r: I.__setitem__("yuzde", r))
            (klasor / "_kelimeler.json").write_text(json.dumps(words, ensure_ascii=False),
                                                     encoding="utf-8")
            self._adim("Metinle karşılaştırılıyor")
            analiz = metin_hizala.analyze(metin, words)
            if analiz is None:
                uyarilar.append("Kayıt metinle eşleşmedi; hata kontrolü ve otomatik kesme yapılmadı.")
        elif metin:
            uyarilar.append("Whisper hazır olmadığı için hata kontrolü yapılmadı.")
        # Whisper ekran kartindan cikarilir (ses modeli icin yer acilir)
        with self.whisper_kilit:
            self.whisper = self.whisper_ara = None
        self.whisper_durum = "işlem sırasında kapalı"
        gc.collect()

        surumler = {"klasik": ["klasik"], "ai": ["ai"]}.get(SES_SURUMU, ["klasik", "ai"])

        def dosya(temel, v):
            return temel + ("" if len(surumler) == 1 else SURUM_EKI[v])

        # 2) yapay zeka temizligi (sadece "ai" surumu icin; Sesi Temizle'deki hibrit)
        islenmemis = {"klasik": (mono, sr)}
        if "ai" in surumler:
            import torch
            st.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
            self._adim("Yapay zekâ temizliği")
            tahmin = dur * st.HIZ.get((st.DEVICE, st.NFE), 0.5) + 10
            t0 = time.time()
            bitti = threading.Event()

            def sayac():
                while not bitti.wait(0.5):
                    I["yuzde"] = min(0.97, (time.time() - t0) / tahmin)
            threading.Thread(target=sayac, daemon=True).start()
            try:
                model = st.load_model()
                torch.manual_seed(0)
                with torch.inference_mode():
                    ai, ai_sr = st.run_ai(model, mono, sr, chunk_s=12.0 if st.DEVICE == "cuda" else 30.0)
            finally:
                bitti.set()
            from hybrid import hybrid
            y, ysr, _ = hybrid(mono, sr, ai.astype(np.float64), ai_sr, fc=st.CROSSOVER_HZ,
                              tiz_pay_db=st.TIZ_SINIRI_DB)
            islenmemis["ai"] = (y, ysr)
            st._MODEL = None
            del model
            gc.collect()
            if st.DEVICE == "cuda":
                torch.cuda.empty_cache()

        # 3) ses zinciri (high-pass + kompresor) ve kesilmemis surum(ler), -14 LUFS
        self._adim("Temiz (kesilmemiş) sürüm kaydediliyor")
        ch = x.shape[1]
        islenmis, cikti = {}, {}
        for v in surumler:
            z, zsr = islenmemis[v]
            z, kb = klasik.isle(z, zsr)
            islenmis[v] = (z, zsr, kb)
            u, o = klasik.seviyele(z, zsr, self.ff, ch, log=log)
            tw_, tm_ = (klasor / (dosya(DOSYA_ADI["tam"], v) + e) for e in (".wav", ".m4a"))
            mastering.write_outputs(u, ch, tw_, tm_, self.ff, klasik.TEPE_DBTP, sr=klasik.CIKIS_SR)
            cikti[v] = dict(tam_wav=tw_, tam_m4a=tm_, bilgi=kb)

        # 4) kurgu: tekrar okunan kisimlar + duraklamalar. Kesim yerleri eskisi gibi (yapay zekali
        # surum varsa onun, yoksa high-pass'li kaydin seviyesinden); butun surumlerde ayni.
        self._adim("Kesimler ve duraklamalar")
        if "ai" in islenmemis:
            en = kurgu.Enerji(*islenmemis["ai"])
        else:
            en = kurgu.Enerji(klasik.high_pass(mono, sr), sr)
        tw = analiz["words"] if analiz else None
        if analiz:
            pieces = [dict(start=tw[a]["start"], end=tw[b]["end"],
                           prev_end=tw[a - 1]["end"] if a > 0 else None,
                           next_start=tw[b + 1]["start"] if b + 1 < len(tw) else None)
                      for a, b in analiz["pieces"]]
        else:
            s0, s1 = en.speech_bounds()
            pieces = [dict(start=s0, end=s1, prev_end=None, next_start=None)]
        keep, sikisik = kurgu.kurgu_listesi(pieces, en)
        kisaltilan, nefes = [], []
        if DURAKLAMA_KISALT:
            keep, kisaltilan, nefes = kurgu.duraklama_kurali(
                keep, en, kurgu.gecis_listesi(analiz) if analiz else None, DURAKLAMA_CUMLE, DURAKLAMA_KISA)

        # 5) kesilmis anlatim(lar)
        self._adim("Kesilmiş anlatım kaydediliyor")
        zaman = None
        for v in surumler:
            z, zsr, _ = islenmis[v]
            z = z * kurgu.kazanc_zarfi(len(z), zsr, nefes, NEFES_DB)
            z2, zm = kurgu.birlestir(z, zsr, keep)
            zaman = zaman or zm
            u2, o2 = klasik.seviyele(z2, zsr, self.ff, ch, log=log)
            kw, km = (klasor / (dosya(DOSYA_ADI["kes"], v) + e) for e in (".wav", ".m4a"))
            om = mastering.write_outputs(u2, ch, kw, km, self.ff, klasik.TEPE_DBTP, sr=klasik.CIKIS_SR)
            cikti[v].update(kes_wav=kw, kes_m4a=km, olcum=o2, olcum_m4a=om,
                            sure=len(u2) / klasik.CIKIS_SR)
        ana = cikti[surumler[0]]
        kes_wav, kes_m4a, o2, o2_m4a = ana["kes_wav"], ana["kes_m4a"], ana["olcum"], ana["olcum_m4a"]
        sure_anlatim = ana["sure"]
        seviye_notu = f"(YouTube hedefi: {klasik.HEDEF_LUFS:g} LUFS, en fazla {klasik.TEPE_DBTP:g} dBTP)"
        ek = []
        for v in surumler[1:]:
            c = cikti[v]
            ek.append(f"{c['kes_wav'].name} / .m4a  (karşılaştırma için yapay zekâlı sürüm: "
                      f"{c['olcum']['lufs']:.1f} LUFS / tepe {c['olcum']['tp']:.1f} dBTP)")
        for v in surumler:
            ek.append(f"{cikti[v]['tam_wav'].name} / .m4a  (kesilmemiş: hiçbir şey çıkarılmadı)")
        ses_notu = "Ses: " + (klasik.aciklama(ana["bilgi"]) if surumler[0] == "klasik" else
                              "yapay zekâ 4.5 kHz üstünü yeniden üretir; " + klasik.aciklama(ana["bilgi"]))
        if len(surumler) > 1:
            ses_notu += ". Yapay zekâlı sürüm de aynı zincirden geçti; tek fark 4.5 kHz üstü ve ton eşlemesi."

        # 6) rapor
        self._adim("Rapor yazılıyor")
        rp = klasor / DOSYA_ADI["rapor"]
        ozet = rapor.yaz(rp, dict(
            baslik="PROMPTER RECORDER - RAPOR", kayit=DOSYA_ADI["ham"],
            metin=metin_ad if metin else None, cikti_wav=kes_wav.name, cikti_m4a=kes_m4a.name,
            ek_cikti=ek, uyarilar=uyarilar + [f"Bilgi: {ses_notu}"], sure_kayit=dur, sure_anlatim=sure_anlatim,
            analiz=analiz, zaman=zaman, sikisik=sikisik, kisaltilan=kisaltilan, olcum=o2,
            olcum_m4a=o2_m4a, seviye_notu=seviye_notu, nefes=len(nefes),
            duraklama_notu=f"cümle sonu en fazla {DURAKLAMA_CUMLE:g} sn, diğerleri {DURAKLAMA_KISA:g} sn",
            zaman_notu=('Zamanlar dakika:saniye. "Anlatım" = 3 anlatım (kesilmiş) dosyasındaki yer, '
                        '"kayıt" = 1 ham kayıt ve 2 temiz (kesilmemiş) dosyalarındaki yer.')))
        oku = [f"{s['n']}. {s['text']}" for s in analiz["sentences"]
               if s["status"] in ("hatali", "okunmamis")] if analiz else []
        # sonraki kayit kalinan yerden baslar: son okunan cumle tamamsa bir sonrakinden, degilse
        # ondan (metin bittiyse bastan). Kullanici metinde tiklayarak degistirebilir.
        sonraki = None
        okunan = [s for s in analiz["sentences"] if s["status"] != "kapsam_disi"] if analiz else []
        if okunan and metin == self.metin:
            son = okunan[-1]
            sonraki = son["n"] - 1 if son["status"] in ("hatali", "okunmamis") else son["n"]
            if sonraki >= len(analiz["sentences"]):
                sonraki = 0
            self.bas_cumle = sonraki
            self.ayar_kaydet(bas_cumle=sonraki)
        I.update(bitti=True, rapor=str(rp), ozet=ozet, uyarilar=uyarilar, yuzde=1.0, oku=oku, surumler=surumler,
                 sonraki=None if sonraki is None else sonraki + 1,
                 sure_anlatim=sure_anlatim, gecen=time.time() - I["basla"])
        log(f"bitti: {klasor} ({time.time() - I['basla']:.0f} sn)")

    # ---------------------------------------------------------------- arayuz verisi
    def baslangic(self):
        return dict(cihazlar=[dict(ad=c["ad"], kimlik=c["kimlik"], boguk=kayit.bogaz_mi(c["ad"]))
                              for c in self.cihazlar],
                    cihaz=self.mic.kimlik if self.mic else None, metin=self.metin_bilgisi(),
                    font=self.ayar.get("font", 44), klasor=str(KAYIT_KOK))

    def durum(self, v):
        sev, self.seviye = self.seviye, -100.0
        kir, self.kirpma = self.kirpma, False
        I = self.islem
        out = dict(seviye=round(sev, 1), kirpma=kir, kayit=self.kayitta, sure=round(self.sure(), 1)
                   if self.kayitta else 0, whisper=self.whisper_durum, mesaj=self.mesaj,
                   mic_hata=self.mic_hata, bekleyen=self.asr_q.qsize(),
                   boguk=self.bant is not None and self.bant < kayit.BOGUK_ESIK,
                   sessiz=self.kayitta and len(self.kareler) > 1000 and max(self.kareler[-1000:]) < -65,
                   v=self.v, islem=None, bas=self.bas_cumle)
        if I:
            gecen = time.time() - I["basla"]
            out["islem"] = {k: I.get(k) for k in ("adim", "adimlar", "yuzde", "bitti", "hata",
                                                   "klasor", "rapor", "ozet", "sure", "uyarilar",
                                                   "sure_anlatim", "oku", "sonraki", "surumler")}
            out["islem"]["gecen"] = round(I.get("gecen") or gecen)
        with self.kilit:
            if self.ekran and self.ekran["v"] != v:
                out["ekran"] = self.ekran
        return out

    def ac(self, ne):
        I = self.islem or {}
        yol = {"klasor": I.get("klasor"), "rapor": I.get("rapor"), "kayitlar": str(KAYIT_KOK)}.get(ne)
        if ne == "kayitlar":
            KAYIT_KOK.mkdir(parents=True, exist_ok=True)
        if yol and Path(yol).exists():
            os.startfile(yol)

    def yeni(self):
        with self.kilit:
            if self.islem and not self.islem.get("bitti"):
                raise ValueError("İşlem sürüyor.")
            self.islem = None
            self.mesaj = ""
            if self.metin:
                self.hiz = Hizalayici(self.metin, self.bas_cumle)
                self._yayinla(self.hiz.durum())

    def kapat(self):
        self.kapaniyor = True
        if self.mic:
            self.mic.kapat()


# ---------------------------------------------------------------- HTTP
M = None


def ara_birlestir(onceki, pencere, anahtar=2):
    """onceki: ifadenin bu ana kadarki ara sonucu; pencere: son birkac saniyenin ara sonucu
    (kelimeler, yazildigi gibi). Pencerenin ilk kelimesi ortadan kesilmis olabilir: sonraki iki
    kelimesi oncekinin sonlarinda aranir, bulunan yerden itibaren pencere ustune yazilir.
    Bulunamazsa None."""
    from metin_hizala import ayni

    def n(s):
        return "".join(norm_token(s))
    P = [n(s) for s in onceki]
    W = [n(s) for s in pencere]
    for atla in (1, 2):
        A = W[atla:atla + anahtar]
        if len(A) < anahtar or not all(A):
            continue
        for i in range(len(P) - anahtar, max(-1, len(P) - 25), -1):
            if all(ayni(P[i + k], A[k]) for k in range(anahtar)):
                return list(onceki[:i]) + list(pencere[atla:])
    return None


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MC_YEDEK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"


def docx_metni(raw):
    """Word (.docx) belgesinin duz metni; her paragraf bir satir. Silinmis (degisiklik izleme)
    metin ve alan kodlari alinmaz."""
    import io
    import zipfile
    import xml.etree.ElementTree as ET
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            kok = ET.fromstring(z.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ET.ParseError):
        raise ValueError("Bu dosya okunamadı. Word belgesi (.docx) ya da .txt seç.")
    satirlar, parca = [], []

    def gez(el):
        for c in el:
            if c.tag == _MC_YEDEK:          # metin kutusunun eski surum kopyasi: iki kez okunmasin
                continue
            if c.tag == _W + "t":
                parca.append(c.text or "")
            elif c.tag == _W + "tab":
                parca.append(" ")
            elif c.tag in (_W + "br", _W + "cr"):
                parca.append("\n")
            elif c.tag == _W + "noBreakHyphen":
                parca.append("-")
            elif c.tag == _W + "p":
                dis = parca[:]
                parca.clear()
                gez(c)
                satirlar.append("".join(parca))
                parca[:] = dis
            else:
                gez(c)
    gez(kok)
    return "\n".join(satirlar)


def metin_coz(raw):
    if raw[:4] == b"PK\x03\x04":
        return docx_metni(raw)
    if raw[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise ValueError("Eski Word biçimi (.doc) okunamıyor. Word'de Dosya > Farklı Kaydet ile "
                         "\"Word Belgesi (.docx)\" olarak kaydedip onu seç.")
    if raw[:5] in (b"{\\rtf", b"%PDF-"):
        raise ValueError("Bu biçim okunamıyor. Metni Word belgesi (.docx) ya da .txt olarak ver.")
    for enc in ("utf-8-sig", "utf-16", "cp1254"):
        try:
            if enc == "utf-16" and raw[:2] not in (b"\xff\xfe", b"\xfe\xff"):
                continue
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


class Istek(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _gonder(self, body, tip, kod=200):
        self.send_response(kod)
        self.send_header("Content-Type", tip)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, kod=200):
        self._gonder(json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                     "application/json; charset=utf-8", kod)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/":
                self._gonder(WEB.read_bytes(), "text/html; charset=utf-8")
            elif u.path in IKONLAR:
                ad, tip = IKONLAR[u.path]
                self._gonder((WEB.parent / ad).read_bytes(), tip)
            elif u.path == "/api/ping":
                self._json(dict(uygulama="anlatim-studyosu"))
            elif u.path == "/api/baslangic":
                self._json(M.baslangic())
            elif u.path == "/api/durum":
                self._json(M.durum(int(q.get("v", ["-1"])[0])))
            elif u.path == "/api/canli":
                self._canli()
            else:
                self._json(dict(hata="yok"), 404)
        except Exception as e:
            traceback.print_exc()
            self._json(dict(hata=str(e)), 500)

    def _canli(self):
        """Surekli acik baglanti (server-sent events): durum saniyede ~8 kez gonderilir.
        Baglanti acik oldukca pencere acik demektir (simge durumunda bile)."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        v = -1
        M.baglanti += 1
        self.connection.settimeout(5)     # okumayan (yari acik) baglanti sunucuyu kilitlemesin
        try:
            while not M.kapaniyor:
                d = M.durum(v)
                v = d["v"]
                self.wfile.write(b"data: " + json.dumps(d, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()
                time.sleep(0.05)
        except OSError:
            pass
        finally:
            M.baglanti -= 1
            M.son_baglanti = time.time()

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        # yalnizca bu uygulamanin sayfasindan gelen istekler (baska sitelerden gelen istekleri engeller)
        origin = self.headers.get("Origin")
        if origin and origin not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
            return self._json(dict(hata="izin yok"), 403)
        try:
            if u.path == "/api/metin":
                ad = unquote(q.get("ad", ["metin"])[0])
                M.metni_ayarla(metin_coz(body), ad)
                self._json(dict(metin=M.metin_bilgisi()))
            elif u.path == "/api/cihaz":
                M.cihaz_sec(json.loads(body)["kimlik"])
                self._json(dict(tamam=True))
            elif u.path == "/api/basla":
                M.basla()
                self._json(dict(tamam=True))
            elif u.path == "/api/bitir":
                M.bitir()
                self._json(dict(tamam=True))
            elif u.path == "/api/kapandi":
                M.kapandi = time.time()
                self._json(dict(tamam=True))
            elif u.path == "/api/bas":
                self._json(dict(bas=M.bas_sec(json.loads(body)["cumle"])))
            elif u.path == "/api/yeni":
                M.yeni()
                self._json(dict(tamam=True))
            elif u.path == "/api/ac":
                M.ac(json.loads(body)["ne"])
                self._json(dict(tamam=True))
            elif u.path == "/api/ayar":
                M.ayar_kaydet(**{k: v for k, v in json.loads(body).items() if k in ("font",)})
                self._json(dict(tamam=True))
            else:
                self._json(dict(hata="yok"), 404)
        except ValueError as e:
            self._json(dict(hata=str(e)), 400)
        except Exception as e:
            traceback.print_exc()
            self._json(dict(hata=str(e)), 500)


class Sunucu(ThreadingHTTPServer):
    # Windows'ta varsayilan SO_REUSEADDR ayni portu ikinci bir kopyaya da verir; tek kopya icin
    # port ozel kullanima alinir (ikinci acilista "zaten calisiyor" yolu calissin)
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        if os.name == "nt":
            import socket
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def pencere_ac(url):
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"):
        if Path(p).exists():
            subprocess.Popen([p, f"--app={url}", "--window-size=1280,900"])
            return
    import webbrowser
    webbrowser.open(url)


def main():
    global M
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    import warnings
    warnings.filterwarnings("ignore")
    url = f"http://127.0.0.1:{PORT}/"
    try:
        srv = Sunucu(("127.0.0.1", PORT), Istek)
    except OSError:
        # zaten acik: sadece pencereyi ac
        log("Prompter Recorder zaten calisiyor, pencere aciliyor.")
        if not os.environ.get("STUDYO_PENCERESIZ"):
            pencere_ac(url)
        return
    log("Prompter Recorder baslatiliyor...")
    M = Motor()
    log(f"hazir: {url}  (bu pencereyi kapatma; uygulama penceresi kapaninca kendiligiden kapanir)")
    if not os.environ.get("STUDYO_PENCERESIZ"):
        pencere_ac(url)

    def bekci():
        # uygulama penceresi kapandiysa (sayfa artik sormuyorsa) programi kapat;
        # kayit suruyorsa once kaydi bitir ve isle
        while True:
            time.sleep(1)
            if M.baglanti > 0:
                continue
            # pencere kapatilirken sayfa haber verir; haber yoksa baglanti baska bir nedenle
            # kopmus olabilir (pencere donduruldu vb.): o zaman uzun sure beklenir
            gercek = M.kapandi is not None and M.kapandi > M.son_baglanti - 5
            sinir = 3 if gercek else (600 if M.kayitta else 1800)
            if time.time() - M.son_baglanti < sinir:
                continue
            if M.kayitta:
                log("pencere kapandi: kayit bitiriliyor ve isleniyor")
                M.bitir()
                continue
            if M.islem and not M.islem.get("bitti"):
                continue
            log("pencere kapandi, cikiliyor")
            M.kapat()
            srv.shutdown()
            return
    threading.Thread(target=bekci, daemon=True).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
