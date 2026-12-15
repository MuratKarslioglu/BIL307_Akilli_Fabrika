# Görev — Ruveyda: Kümeleme + PCA (Görev 3 ve 4)

**Kural:** Kodun başkasının koduna bağlı değil. Sadece `kumeleme.csv` ile çalış. Dk 60'ta `tip_ata` hazır olsun.

## Çıktılar
- [ ] `tahmin_kume.csv` (id, kume — 800 satır, tam sayı)
- [ ] k seçimi tablosu + grafik (silhouette, BIC; k=2..8)
- [ ] PCA tablosu, scree grafiği, yorum
- [ ] `tip_ata(df)` (Murat dk 90'da alacak)

## Hücre 1 — Ön işleme ve k seçimi (paste-ready)
```python
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
km = pd.read_csv('kumeleme.csv')
COLS = ['sicaklik_c','titresim_mm_s','basinc_bar','devir_rpm','akim_a','gurultu_db','nem_yuzde']
def hazirla(D):
    D = D[COLS].copy(); D['basinc_bar'] = np.log1p(D['basinc_bar']); return D
sc = StandardScaler().fit(hazirla(km)); Z = sc.transform(hazirla(km))
rows = []
for k in range(2, 9):
    l = KMeans(k, n_init=20, random_state=42).fit_predict(Z)
    g = GaussianMixture(k, n_init=10, random_state=42).fit(Z)
    rows.append((k, silhouette_score(Z, l), g.bic(Z)))
print(pd.DataFrame(rows, columns=['k','silhouette','BIC']).round(3))
```

## Hücre 2 — Yöntem karşılaştırma (paste-ready)
```python
K = 4
gm = GaussianMixture(K, covariance_type='full', n_init=20, random_state=42).fit(Z)
lab = gm.predict(Z)
for ct in ['diag','tied']:
    print(ct, adjusted_rand_score(lab, GaussianMixture(K, covariance_type=ct, n_init=20, random_state=42).fit_predict(Z)))
print('KMeans', adjusted_rand_score(lab, KMeans(K, n_init=50, random_state=42).fit_predict(Z)))
print('Ward', adjusted_rand_score(lab, AgglomerativeClustering(K).fit_predict(Z)))
print(np.bincount(lab)); print(km.assign(kume=lab).groupby('kume')[COLS].mean().round(1))
pd.DataFrame({'id': km.id, 'kume': lab.astype(int)}).to_csv('tahmin_kume.csv', index=False)
```
`K = 4`: BIC en düşük k'yı tabloda kendin doğrula. Gerekçeni yaz.

## Hücre 3 — PCA (paste-ready)
```python
from sklearn.decomposition import PCA
p = PCA().fit(Z); oran = p.explained_variance_ratio_; kum = oran.cumsum()
print(pd.DataFrame({'PC': range(1, 8), 'oran': oran.round(3), 'kumulatif': kum.round(3)}))
N = int(np.argmax(kum >= 0.90) + 1); print('90% için bileşen:', N, kum[N-1])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].bar(range(1, 8), oran); ax[0].plot(range(1, 8), kum, 'ro-'); ax[0].axhline(0.9, ls='--')
Z2 = p.transform(Z)[:, :2]; ax[1].scatter(Z2[:, 0], Z2[:, 1], c=lab, s=8, cmap='tab10'); plt.show()
print(pd.DataFrame(p.components_[:N].T, index=COLS).round(2))
```

## Hücre 4 — tip_ata (paste-ready)
```python
med = km[COLS].median()
def tip_ata(df):
    d = pd.DataFrame({'sicaklik_c': (df['sicaklik_f'] - 32) / 1.8, **{c: df[c] for c in COLS[1:]}})
    d = d.mask(d <= -900)
    d.loc[d.nem_yuzde > 100, 'nem_yuzde'] = np.nan   # imkansız nem
    d = d.fillna(med)                                # NaN -> kumeleme.csv medyanı
    return gm.predict(sc.transform(hazirla(d[COLS])))
```
Girdi: `sicaklik_f`, `titresim_mm_s`, `basinc_bar`, `devir_rpm`, `akim_a`, `gurultu_db`, `nem_yuzde` sütunları olan DataFrame. Kendi başına test et: `tip_ata(pd.read_csv('train.csv'))` hata vermemeli.

## Ön sonuçlar (benim denemem, kendin doğrula)
- BIC en düşük k=4. Silhouette k=2'ye kayıyor.
- GMM full/diag/tied: ARI = 1.0. KMeans/Ward ile ARI ≈ 0.65.
- Küme boyutları ≈ 254/202/175/169. PCA: ilk 4 bileşen ≈ %95.
- Küme numaralarına "pres, CNC" gibi ad verme. Kanıt yok.

## Savunman gereken sorular
- Neden k=4? Silhouette ile BIC neden farklı?
- Neden log + ölçekleme? Yapmazsan ne olur? (Canlı dene.)
- KMeans ile GMM farkı? ARI nedir?
- PCA ne yapar? Varyans oranını nasıl yorumlarsın?
