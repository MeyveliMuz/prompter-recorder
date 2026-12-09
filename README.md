# Prompter Recorder

YouTube anlatımı için yerel (internetsiz) ses araçları. Ses bilgisayardan çıkmaz.

- **Sesi Temizle** (`ses_temizle.py`): Konuşma kaydını temizler. Varsayılan klasik zincir (`lib/klasik.py`: 75 Hz high-pass, hafif kompresör, -14 LUFS, tepe -1 dBTP); istenirse aynı zincir + Resemble Enhance'in 4.5 kHz üstünü yeniden ürettiği hibrit sürüm.
- **Anlatım Hazırla** (`anlatim_hazirla.py`): Kaydı metinle karşılaştırır, hataları ve tekrarları keser, rapor yazar.
- **Prompter Recorder** (`anlatim_studyosu.py`, `Prompter Recorder.bat`): Karaoke gibi prompter. Okudukça kelimeler beyazlar, yanlış okunanlar kırmızı olur. Kayıt bitince hem kesilmiş anlatımı (duraklamalar kısaltılmış) hem de kesilmemiş sürümü verir; ses işlemi Sesi Temizle ile aynı. Başlangıç cümlesi seçilebilir.

Ayrıntılı kullanım: [OKUBENI.txt](OKUBENI.txt)

## Kurulum (Windows)

NVIDIA ekran kartı (CUDA) önerilir; 8 GB yeterli.

```
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

Modeller depoda yok (toplam ~5 GB). Hugging Face'ten şu klasörlere indir:

| Klasör | Kaynak |
|---|---|
| `model/whisper-large-v3` | [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) |
| `model/whisper-large-v3-turbo` | [mobiuslabsgmbh/faster-whisper-large-v3-turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) |
| `model/enhancer_stage2` | [ResembleAI/resemble-enhance](https://huggingface.co/ResembleAI/resemble-enhance) içindeki `enhancer_stage2` |

Sonra `.bat` dosyalarıyla çalıştır.

## Lisanslar

`lib/resemble_enhance` Resemble AI'ın Resemble Enhance kodudur (MIT, `lib/resemble_enhance/LICENSE`).
