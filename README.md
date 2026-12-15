# BIL307 Akıllı Fabrika Hackathonu

Arıza tespiti (sınıflandırma) ve makine segmentasyonu (kümeleme + PCA). Tüm çalışma tek bir `notebook.ipynb`'de toplanır ve teslim zip'i oradan üretilir.

Ekip: Alperen (veri hazırlığı + teslim) · Murat (sınıflandırma) · Ruveyda (kümeleme + PCA)
Plan ve süreler: [PLAN.md](PLAN.md) · Sütun kararlarının kanıtı: [ABLATION.md](ABLATION.md)

---

## ⚠️ Açık kararlar (birleştirmeden önce netleşmeli)
| Konu | Durum | Kim |
|---|---|---|
| **Kütüphane sürümleri** | `Alperen` branch'i: Python 3.13 / pandas 2.3.3 / scikit-learn 1.8.0. `Ruveyda` branch'i: pandas 3.1.2 / scikit-learn 1.10.0. **Tek set seçilmeli**, yoksa F1 ve küme sayıları ortamdan ortama değişebilir. | Ekip |
| **Verinin yeri** | `Alperen` branch'i: `Veri Dosyaları/` (6 dosya). `Ruveyda` branch'i: kökte `train.csv` ve `kumeleme.csv`. **Tek yer seçilmeli** (öneri: `Veri Dosyaları/`, 6 dosyanın hepsiyle). | Ekip |
| **`nem_yuzde`** | Ablation'da çıkarılınca F1 yaklaşık +0.04 arttı. Final modelde test edilecek. | Murat |

Seçilen kararları bu tabloya yazın ve satırı kapatın.

---

## Hızlı başlangıç (~5 dk)
```powershell
# 1. Ortam (Python 3.13, sürüm kararına göre değişebilir)
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1          # "scripts disabled" hatası: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -r requirements.txt

# 2. Veri: Veri Dosyaları\ klasöründe şu 6 dosya olmalı
#    train.csv  test.csv  kumeleme.csv  ozet.json  kontrol.py  Readme.txt

# 3. Notebook
#    VS Code: notebook.ipynb -> Select Kernel -> venv (Python 3.13) -> Restart & Run All
```
**Başarılı kurulumun işareti:** 1.4'te "Tüm kontroller geçti" yazar, 1.5'teki temel F1 **0.6514** çıkar. Farklı bir sayı görüyorsan ortamın farklıdır, sürümleri kontrol et.

---

## Notebook yapısı ve sözleşme
Sıra: **0. Ayarlar → 1. Veri hazırlığı → 2. Kümeleme → 3. PCA → 4. Sınıflandırma → 5. Teslim**

Her bölüm bir öncekinin ürettiği değişkenleri kullanır. İsimler değişirse teslim hücresi çalışmaz.

| Değişken | Üreten | Ne |
|---|---|---|
| `tr`, `te`, `km` | 0 | Ham `train`, `test`, `kumeleme` (dosyalar **değiştirilmez**) |
| `temizle(df)` | 1 · Alperen | Ham veri → özellik matrisi. `id`, `ariza` ve `CIKARILAN` sütunlarını çıkarır. NaN'ları **doldurmaz**. |
| `CIKARILAN` | 1 · Alperen | `id, seri_no, teknisyen_cagrildi, sicaklik_c, kalibrasyon_kodu` |
| `X_tr`, `y_tr` | 1 · Alperen | Eğitim özellikleri (12 sütun) ve etiket (`ariza`) |
| `X_te`, `id_te` | 1 · Alperen | Test özellikleri (aynı 12 sütun) ve test id'leri |
| `CV` | 1 · Alperen | `StratifiedKFold(5, shuffle=True, random_state=42)`: ekibin ortak CV'si |
| `km_etiket` | 2 · Ruveyda | 800 tam sayı, `km` ile aynı sırada |
| `tip_ata(df)` | 2 · Ruveyda | Sınıflandırmada özellik olarak kullanılabilir |
| `tahmin_te` | 4 · Murat | 1000 adet 0/1, `id_te` ile aynı sırada |
| `OZET` | 1 → 5 | `ozet.json` şablonunun kopyası. Her bölüm kendi alanını doldurur. |

**Kurallar:**
- Medyan doldurma ve ölçekleme **pipeline içinde** yapılır, `temizle`'ye eklenmez. Böylece CV'de sızıntı olmaz.
- Değer atamalarında `df.loc[maske, 'sutun'] = ...` kullanın. `df['sutun'][maske] = ...` pandas 3'te **hata vermeden etkisiz** kalır.
- `random_state=42` (`SEED`) kullanın, sonuçlar tekrarlanabilir olsun.

---

## Git akışı
- Herkes kendi branch'inde çalışır: `Alperen`, `Murat`, `Ruveyda`. Birleştirmeyi Alperen yapar (PLAN Faz 2).
- **Commit'ten önce notebook çıktılarını temizleyin** (Clear All Outputs). Çıktılar ve çalıştırma sayaçları her çalıştırmada değiştiği için merge conflict üretir.
- **Final teslimde ise çıktılar dolu olmalı.** Restart & Run All yapıp Ctrl+S ile kaydedin.
- Commit'e girmemesi gerekenler: `venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.zip`. `.gitignore`'da satır başında boşluk olmamalı, yoksa kural çalışmaz.
- Repo **private** kalmalı (ders verisi).

---

## Teslim (son 30 dk)
1. 5. bölümde `GRUP_NO`, 3 üyenin adı ve öğrenci numarası (`B000000000` kalmasın), `ZIP_ADI` (Türkçe karakter ve boşluk olmadan) ve `gerekceler` alanlarını (her biri en az 20 karakter) doldur.
2. **Restart & Run All**: hiçbir hücre hata vermemeli.
3. **Ctrl+S**: zip, diskteki kayıtlı notebook'u alır.
4. Son hücre `tahmin_ariza.csv`, `tahmin_kume.csv` ve `ozet.json`'u yazar, klasörsüz zip'i oluşturur ve `kontrol.py`'yi çalıştırır. Çıktıda **`Yuklemeye hazir.`** yazmalı.
5. Üç kişi de aynı zip'i kendi adıyla LMS'e yükler ve yükledikten sonra dosyayı kontrol eder.

Rapordaki ve `ozet.json`'daki sayılar, **final Restart & Run All çıktısıyla** aynı olmalı.

---

## Sık karşılaşılan sorunlar
| Belirti | Neden | Çözüm |
|---|---|---|
| `ModuleNotFoundError: pandas` | Yanlış Python ya da çekirdek | Çekirdek olarak venv'i seç. `python --version` 3.13 göstermeli. |
| İlk hücrede `StopIteration` ya da `FileNotFoundError` | Veri eksik, ya da kökte de bir `train.csv` var | `Veri Dosyaları/` içinde 6 dosyanın olduğunu kontrol et. Kökte başka bir `train.csv` varsa notebook önce onu bulur ve `test.csv`'yi orada arar. |
| 1.4'te `AssertionError` | `temizle` ya da veri değişmiş | Hata mesajı hangi kontrolün bozulduğunu söyler |
| F1, `ABLATION.md`'den farklı | Kütüphane sürümü farklı | `pip install -r requirements.txt` |
| `kontrol.py`: "uyeler ... dolu olmali" | Öğrenci numarası hâlâ `B000000000` | 5. bölümdeki `UYELER`'i doldur |
| `kontrol.py`: "kume tam sayi olmali" | `km_etiket` float | `.astype(int)` (teslim hücresi zaten yapıyor) |
