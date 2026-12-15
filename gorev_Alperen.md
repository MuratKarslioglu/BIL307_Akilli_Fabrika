# Görev — Alperen: Veri hazırlığı (Görev 1) + Teslim paketi

**Kural:** Kodun başkasının koduna bağlı değil. Sadece `train.csv` ve `test.csv` ile çalış. Dk 45'te `temizle` hazır olsun.

## Çıktılar
- [ ] Veri analizi hücreleri (eksik, -999, aykırı, sızıntı tabloları)
- [ ] `temizle(df)` ve `CIKARILAN` (Murat dk 90'da alacak)
- [ ] Kararların kanıt tablosu (her sütun için neden çıktı/kaldı)
- [ ] `ozet.json` şablonu (dk 90'dan sonra diğer sayılarla tamamlanır)
- [ ] Final birleştirme: tek notebook, zip, `kontrol.py`

## Hücre 1 — İnceleme (paste-ready)
```python
import numpy as np, pandas as pd
tr = pd.read_csv('train.csv'); te = pd.read_csv('test.csv')
S = ['sicaklik_c','sicaklik_f','titresim_mm_s','basinc_bar','devir_rpm','akim_a','nem_yuzde','gurultu_db','calisma_saati','son_bakim_gun']
print(tr.ariza.mean())
print(pd.DataFrame({'NaN_tr': tr[S].isna().sum(), 'NaN_te': te[S].isna().sum(), '-999_tr': (tr[S] <= -900).sum(), '-999_te': (te[S] <= -900).sum()}))
print('nem>100:', (tr.nem_yuzde > 100).sum(), (te.nem_yuzde > 100).sum())
print(tr[S].describe().T[['min','50%','max']])
```

## Hücre 2 — Sızıntı ve gereksiz sütun kanıtı (paste-ready)
```python
print(tr.groupby('teknisyen_cagrildi').ariza.agg(['mean','size']))
print(tr.groupby('vardiya').ariza.mean())
print('seri_no benzersiz:', tr.seri_no.nunique(), '| test ile ortak:', te.seri_no.isin(tr.seri_no).sum())
print(tr.groupby('kalibrasyon_kodu').ariza.mean().describe())
ok = tr.sicaklik_c > -900
print((tr.loc[ok,'sicaklik_f'] - (tr.loc[ok,'sicaklik_c']*1.8+32)).abs().median())
print(tr.select_dtypes('number').corr()['ariza'].sort_values())
```

## Hücre 3 — temizle (paste-ready)
```python
CIKARILAN = ['id','seri_no','teknisyen_cagrildi','sicaklik_c','kalibrasyon_kodu']
def temizle(df):
    d = df.copy()
    for c in ['sicaklik_c','sicaklik_f','titresim_mm_s','basinc_bar','devir_rpm','akim_a','gurultu_db','son_bakim_gun','calisma_saati','nem_yuzde']:
        d.loc[d[c] <= -900, c] = np.nan
    d.loc[d.nem_yuzde > 100, 'nem_yuzde'] = np.nan
    d['sicaklik_f'] = d['sicaklik_f'].fillna(d['sicaklik_c']*1.8+32)
    return pd.get_dummies(d, columns=['vardiya'], dtype=float)
```
Not: `basinc_bar` 160–220 değerlerini silme. Kompresör tipi olabilir (kumeleme.csv'de de var).

## Hücre 4 — Kanıt: kalibrasyon_kodu işe yaramıyor mu? (kendi testin)
Aynı CV ile basit bir RF kur. `kalibrasyon_kodu` ile ve onsuz F1'i karşılaştır. Fark küçükse çıkarma kararı doğrulanır.

## Teslim paketi (dk 90 sonrası)
1. Murat, Ruveyda ve senin kodunu tek notebook'a koy. Sıra: ayarlar → hazırlık → kümeleme → PCA → sınıflandırma → teslim dosyaları.
2. **Restart & Run All** ile test et.
3. `ozet.json`: şablon alan adlarını değiştirme. `grup_no`, 3 üye adı/numarası, `gerekceler` (en az 20 karakter), `denenen_modeller` (≥3, `dogrulama_f1` sayı) dolu olsun. Sayılar notebook ile tutarlı olsun.
4. Zip: `ogrencino_adsoyad.zip`, klasörsüz, 4 dosya. `python kontrol.py zipadi.zip` → "Yuklemeye hazir."
5. Son 15 dk: üçü aynı zip'i kendi adıyla LMS'e yükler.

Sık hatalar: `index=False` unutmak, zip içinde klasör, notebook'ta dosya yolu.

## Veri bulguları tablosu (kendi kodunla doğrula)
| Sorun | Kanıt | Karar |
|---|---|---|
| -999 | sicaklik_c, titresim, akim | NaN |
| nem > 100 | max 150 | NaN |
| NaN | ~%5, 7 sütun | medyan (CV içinde) |
| sicaklik_c ≈ f | aynı bilgi | c'yi at |
| teknisyen_cagrildi | 1→%90, 0→%1.3 | sızıntı, at |
| id, seri_no | kimlik | at |
| kalibrasyon_kodu | düz oran | at |
| basinc 160–220 | kompresör | kırpma yok |
| sınıf dengesi | %12.7 | F1 |

## Savunman gereken sorular
- Neden -999 → NaN? Neden ortalama değil medyan?
- Veri sızıntısı nedir? İki örnek ver.
- `basinc_bar` neden aykırı sayılmadı?
- Imputer neden CV içinde fit edilir?
- Bir sütunu çıkarırsan F1 nasıl değişir? (Canlı dene.)
