# PLAN.md — BIL307 Akıllı Fabrika Hackathonu (Grup)

Hackathon: 15.12.2026 (30 dk grup + 3 saat) · Rapor: 20.12.2026 23:59 · Sunum: 22.12.2026 (5 slayt)

## Veri bulguları (ilk inceleme)
- train 3000 satır, arıza oranı %12.7 (dengesiz). test 1000, kumeleme 800.
- `-999` sentinel değeri: sicaklik_c, titresim_mm_s, akim_a. Gerçek eksik (NaN) ~%5: 7 sütun, test'te de var.
- `nem_yuzde` max 150 (imkânsız). kumeleme'de max 70.
- `sicaklik_f` hiç eksik değil. `sicaklik_c` ile aynı bilgi. c'nin bozuk değerleri f'den kurtarılabilir.
- `teknisyen_cagrildi`: 1 ise arıza %90, 0 ise %1.3 → SIZINTI. Teknisyen arızadan sonra çağrılır.
- `seri_no` kimlik. `id` kimlik. `kalibrasyon_kodu`: 50 kod, arıza oranı düz → büyük ihtimalle gürültü (CV ile doğrula).
- `basinc_bar` 160–220 değerleri hata değil, muhtemelen kompresör tipi. Körlemesine kırpma (clip) yapma.

## Roller (üçü paralel, birbirine bağımlı değil)
| Kişi | Görev | Girdi dosyası | Çıktı |
|---|---|---|---|
| **Murat** | Görev 2: sınıflandırma | train, test | `tahmin_ariza.csv` |
| **Alperen** | Görev 1: veri hazırlığı + teslim paketi | train, test | `temizle()`, `ozet.json`, zip |
| **Ruveyda** | Görev 3 ve 4: kümeleme + PCA | kumeleme | `tahmin_kume.csv`, `tip_ata()` |

Sözleşme: `temizle(df)`, `CIKARILAN` (Alperen) · `tip_ata(df)` (Ruveyda). Murat ilk 90 dk kendi geçici kodunu kullanır.
Kural: Son 30 dk'da herkes diğer ikisinin bölümünü anlatır. Soru-cevap %45.

## Faz 1 — Paralel çalışma (dk 0–90)
- [x] Murat: CV + 6 model + eşik + hiperparametre (geçici temizlikle) ✓2026-12-15 kanıt: git_yukle/murat_ariza.ipynb
- [ ] Alperen: veri analizi, `temizle()` (dk 45), kanıt tabloları
- [ ] Ruveyda: k seçimi, GMM, PCA, `tip_ata()` (dk 60)

## Faz 2 — Entegrasyon (dk 90–140)
- [x] Murat: `temizle` + `tip_ata` + oran özellikleri, ablation, final tahmin ✓2026-12-15 kanıt: git_yukle/tahmin_ariza.csv
- [ ] Alperen: tek notebook'ta birleştir, Restart & Run All
- [ ] Ruveyda: PCA yorumu, ozet.json kümeleme/PCA alanları

## Faz 3 — Paket ve karşılıklı anlatım (dk 140–165)
- [ ] Alperen: `ozet.json`, zip, `kontrol.py` → [OK]
- [ ] Herkes: diğerlerinin bölümünü anlat (karşılıklı)

## Faz 4 — Yükleme (dk 165–180)
- [ ] Her üye aynı zip'i kendi adıyla LMS'e yükler.
- [ ] Yüklemeden sonra LMS'te dosyayı kontrol et.

## Faz 5 — Rapor (16–20.12)
- [ ] Literatür: ≥5 gerçek makale (son 5 yıl), IEEE format, DOI doğrulaması. Uydurma = sıfır.
- [ ] Rapor şablonunu doldur. Sayılar ozet.json ile aynı olmalı.
- [ ] İş bölümü + Yapay Zekâ Kullanım Beyanı.
- [ ] Rapor PDF'i LMS'e yükle (20.12, 23:59).

## Faz 6 — Sunum (21–22.12)
- [ ] 5 slayt, 5 dk.
- [ ] Her üye tüm adımları anlatmaya hazır.
- [ ] Notebook açık ve çalışır durumda.

## Günlük
- 2026-12-15 Murat: git_yukle/murat_ariza.ipynb çalıştırıldı. Tipli GB: F1(OOF)=0.814, eşik 0.376, params n=100 d=3 lr=0.1. Ablation: tipsiz 0.781, tipli 0.813, +kalibrasyon 0.797, +teknisyen(sızıntı) 0.921. Ön sonuçlardan (0.83/0.90) küçük sapma var. Kanıt: git_yukle/murat_ariza.ipynb, git_yukle/tahmin_ariza.csv.
