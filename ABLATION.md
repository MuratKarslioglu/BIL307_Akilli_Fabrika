# ABLATION.md: Sütun kararlarının F1 kanıtı

Kaynak: `notebook.ipynb`, bölüm 1.5 · Sahibi: Alperen · Tarih: 15.12.2026

## Özet
- **`teknisyen_cagrildi` bir sızıntı.** Modele eklenince F1 0.651'den 0.907'ye çıkıyor (+0.255). Teknisyen arızadan sonra çağrıldığı için bu bilgi tahmin anında yok. **Çıkarıldı.**
- **`kalibrasyon_kodu` gürültü.** Eklenince F1 0.069 düşüyor. **Çıkarıldı.**
- **`basinc_bar` önemli.** Çıkarılınca F1 0.050 düşüyor. 160–220 aralığındaki değerler **kırpılmadı**.
- **`sicaklik_c` yeni bilgi taşımıyor.** Eklenince F1 +0.036 artıyor, ama bu Random Forest'ın bir yan etkisi (aşağıda). **Çıkarıldı.**
- **`nem_yuzde` açık bir konu.** Çıkarılınca F1 +0.038 artıyor. Murat final modelle kontrol edecek.

## Yöntem
| Ayar | Değer |
|---|---|
| Veri | `train.csv`, 3000 satır, arıza oranı %12.7 |
| Özellikler | `temizle(tr)` çıktısı: 12 sütun (9 sayısal ve 3 vardiya dummy'si) |
| Model | `SimpleImputer(median)` → `RandomForestClassifier(n_estimators=300, class_weight='balanced', min_samples_leaf=2, random_state=42)` |
| Doğrulama | `RepeatedStratifiedKFold(5 kat × 3 tekrar, random_state=42)`, toplam 15 skor |
| Metrik | F1 (pozitif sınıf = arıza). `F1_se` = std / √15 |
| Karar kuralı | Fark ±2·se içindeyse gürültü sayılır (bu deneyde ±0.025 civarı) |

Imputer pipeline içinde olduğu için medyan her katta **yalnızca eğitim kısmından** hesaplanıyor. Bu yüzden doğrulama katlarından modele bilgi sızmıyor.

Bir sütunu "geri eklerken" `temizle`'deki adımın aynısı uygulanıyor: -999 değerleri NaN yapılıyor, gerisi olduğu gibi bırakılıyor.

## Sonuçlar
| Deneme | F1_ort | F1_se | Temele göre fark | Karar |
|---|---|---|---|---|
| **temel (`temizle`)** | **0.6514** | 0.0127 | — | — |
| + `teknisyen_cagrildi` | 0.9067 | 0.0065 | **+0.2553** | çıkar (sızıntı) |
| + `kalibrasyon_kodu` | 0.5825 | 0.0182 | −0.0689 | çıkar (gürültü) |
| + `sicaklik_c` | 0.6876 | 0.0106 | +0.0362 | çıkar (tekrar eden bilgi, aşağıya bak) |
| − `basinc_bar` | 0.6017 | 0.0133 | −0.0497 | tut, kırpma |
| − `nem_yuzde` | 0.6897 | 0.0094 | +0.0383 | açık, Murat'a |
| − `titresim_mm_s` (canlı deneme) | 0.2118 | 0.0110 | −0.4396 | tut, en güçlü sinyal |

## Yorum

### `teknisyen_cagrildi`: sızıntı
Ham veride teknisyen çağrıldığında arıza oranı %90, çağrılmadığında %1.3. Arızayla korelasyonu 0.89. Bu sütun arızanın **sonucu**, nedeni değil. Modelde kalırsa F1 0.91 çıkar, ama gerçek kullanımda arıza olmadan önce bu bilgi bilinmediği için o başarı elde edilemez.

### `sicaklik_c`: F1 neden artıyor?
- `sicaklik_f` ile korelasyonu **0.9999**.
- `sicaklik_f − (1.8·c + 32)` farkı ortalama 0, standart sapması 0.30, aralığı yaklaşık ±1. Arızayla korelasyonu 0.04. Yani fark rastgele yuvarlama veya ölçüm gürültüsü.
- `sicaklik_f` hiç eksik değil, `sicaklik_c`'de ise ~%5 NaN ve -999 var.

Artışın nedeni şu: Random Forest her bölmede sütunların bir alt kümesine bakıyor (`max_features='sqrt'`). Sıcaklık bilgisi iki sütunda olunca ağaçlarda daha sık seçiliyor. Model yeni bir bilgi öğrenmiyor, sadece sıcaklığa daha çok ağırlık veriyor. Doğru çözüm sütunu kopyalamak değil, `max_features` hiperparametresini ayarlamak.

### `nem_yuzde`: açık konu
Arızayla korelasyonu −0.007. Çıkarılınca F1'deki artış (+0.038 ≈ 4·se) gürültü sınırının üstünde. Nedeni muhtemelen `sicaklik_c` ile aynı: gürültülü bir sütun azalınca RF güçlü sütunları daha sık seçiyor. **Öneri:** Murat bunu `max_features` ayarlanmış final modelde de denesin. Orada da artış varsa `nem_yuzde` sütununu `CIKARILAN` listesine ekleyin ve `ozet.json`'u güncelleyin.

### `kalibrasyon_kodu`: gürültü
50 farklı kod var ve kod başına arıza oranı %3.6 ile %22.6 arasında. Ama koda düşen satır sayısı az (~60), bu yüzden bu dağılım tesadüfle açıklanabilir. Sütun eklenince F1 **düşüyor**: model bu rastgele farkları ezberliyor (overfit).

## Tekrar üretme
```bash
py -3.13 -m jupyter nbconvert --to notebook --execute notebook.ipynb --output notebook_out.ipynb
```
Ya da Jupyter'de **Restart & Run All**. Başka bir sütunu denemek için 1.5'ten sonraki hücrede `SUTUN = '...'` satırını değiştir.

> Rapora ve `ozet.json`'a yazılacak sayılar, final notebook çalıştırıldığında çıkan değerlerle **aynı** olmalı. Model, CV ya da `temizle` değişirse bu tablo da güncellenmeli.

## Savunma için hazır cevaplar
- **"Bir sütunu çıkarırsan F1 nasıl değişir?"** Canlı deneme hücresini çalıştır. Örneğin `titresim_mm_s` çıkarılınca F1 0.65'ten 0.21'e düşüyor.
- **"sicaklik_c'yi ekleyince F1 artıyor, neden attınız?"** Yeni bilgi taşımıyor: f ile korelasyonu 0.9999 ve aradaki fark gürültü. Artış RF'nin sütun seçme yönteminden kaynaklanıyor, çözüm `max_features` ayarı.
- **"Sızıntıyı nasıl kanıtladınız?"** İki yoldan: sütunun anlamı (teknisyen arızadan sonra çağrılıyor) ve ablation (+0.255 F1, gerçekçi olmayacak kadar yüksek).
