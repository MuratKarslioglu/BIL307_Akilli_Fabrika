# Görev — Murat: Arıza tahmini (Görev 2)

**Kural:** Kodun başkasının koduna bağlı değil. Kendi geçici temizliğini kullan. Entegrasyon dk 90'dan sonra.

## Çıktılar
- [ ] `tahmin_ariza.csv` (id, ariza — 1000 satır, 0/1)
- [ ] 6 modelin karşılaştırma tablosu (F1)
- [ ] Seçilen model, eşik, karmaşıklık matrisi, en önemli 3 özellik
- [ ] Ablation tablosu (aşağıda)

## Paylaşılan sözleşme (herkes aynı adları kullanır)
- Alperen verir: `temizle(df)` ve `CIKARILAN`. Sen şimdilik aşağıdaki geçici kodu kullan.
- Ruveyda verir: `tip_ata(df)` → her satır için 0..3 tip numarası. Dk 90'da entegre edersin.
- Çıktı dosya adları: `tahmin_ariza.csv`. Sen yazarsın.

## Hücre 1 — Geçici temizlik (paste-ready)
```python
import numpy as np, pandas as pd
tr = pd.read_csv('train.csv'); te = pd.read_csv('test.csv')
def gecici(df):
    d = df.copy()
    for c in ['sicaklik_c','sicaklik_f','titresim_mm_s','basinc_bar','devir_rpm','akim_a','gurultu_db','son_bakim_gun','calisma_saati','nem_yuzde']:
        d.loc[d[c] <= -900, c] = np.nan
    d.loc[d.nem_yuzde > 100, 'nem_yuzde'] = np.nan
    d['sicaklik_f'] = d['sicaklik_f'].fillna(d['sicaklik_c']*1.8+32)
    d = pd.get_dummies(d, columns=['vardiya'], dtype=float)
    return d.drop(columns=['id','seri_no','teknisyen_cagrildi','sicaklik_c','kalibrasyon_kodu'], errors='ignore')
y = tr.ariza.values
X = gecici(tr.drop(columns='ariza')); Xt = gecici(te)
```

## Hücre 2 — CV ve eşik (paste-ready)
```python
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, precision_recall_curve
cv = StratifiedKFold(5, shuffle=True, random_state=42)
def en_iyi_esik(y, p):
    pc, rc, th = precision_recall_curve(y, p); f = 2*pc*rc/(pc+rc+1e-12); i = int(np.argmax(f[:-1])); return float(th[i]), float(f[i])
def degerlendir(model, X, scale=True):
    steps = [SimpleImputer(strategy='median')] + ([StandardScaler()] if scale else []) + [model]
    oof = cross_val_predict(make_pipeline(*steps), X, y, cv=cv, method='predict_proba')[:, 1]
    th, f1 = en_iyi_esik(y, oof); return oof, th, f1
```

## Hücre 3 — 6 model (paste-ready)
```python
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
modeller = {
 'LR':  (LogisticRegression(class_weight='balanced', max_iter=3000), True),
 'kNN': (KNeighborsClassifier(15), True),
 'SVM': (SVC(class_weight='balanced', probability=True, random_state=42), True),
 'DT':  (DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42), False),
 'RF':  (RandomForestClassifier(300, min_samples_leaf=3, class_weight='balanced', random_state=42, n_jobs=-1), False),
 'GB':  (GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42), False),
}
for ad, (m, sc) in modeller.items():
    _, th, f1 = degerlendir(m, X, sc); print(f'{ad:4s} F1={f1:.3f} eşik={th:.2f}')
```

## Hücre 4 — Hiperparametre (paste-ready)
```python
import itertools
gb = []
for ne, md_, lr in itertools.product([100,200,300],[2,3,4],[0.05,0.1]):
    _, th, f1 = degerlendir(GradientBoostingClassifier(n_estimators=ne, max_depth=md_, learning_rate=lr, random_state=42), X, False)
    gb.append((f1, th, dict(n_estimators=ne, max_depth=md_, learning_rate=lr)))
gb.sort(key=lambda t: -t[0]); print(gb[:3])
```

## Hücre 5 — Final tahmin (paste-ready)
```python
f1_cv, TH, P = gb[0]
oof, _, _ = degerlendir(GradientBoostingClassifier(random_state=42, **P), X, False)
from sklearn.metrics import confusion_matrix; print(confusion_matrix(y, oof > TH))
imp = SimpleImputer(strategy='median').fit(X)
m = GradientBoostingClassifier(random_state=42, **P).fit(imp.transform(X), y)
pd.DataFrame({'id': te.id, 'ariza': (m.predict_proba(imp.transform(Xt))[:,1] > TH).astype(int)}).to_csv('tahmin_ariza.csv', index=False)
print(pd.Series(m.feature_importances_, index=X.columns).sort_values(ascending=False).head(5))
```

## Entegrasyon (dk 90 sonrası)
1. `gecici` yerine Alperen'in `temizle` + `CIKARILAN` kullan. Sonuç aynı olmalı.
2. Ruveyda'nın `tip_ata` ile `tip0..tip3` (one-hot) ve oran özelliği ekle:
   `X[c+'_rel'] = X[c] / X[c].groupby(tip).transform('median')` — c: titresim_mm_s, sicaklik_f, akim_a, gurultu_db, basinc_bar. Test için medyanları **train'den** al.
3. Ablation: (a) tipsiz, (b) tipli, (c) +kalibrasyon_kodu, (d) +teknisyen_cagrildi (sızıntı, kullanılmaz).

## Ön sonuçlar (benim denemem, kendin doğrula)
Tipsiz GB/RF F1 ≈ 0.75. Tipli GB F1 ≈ 0.83. LR/kNN/SVM 0.4–0.55. Sızıntılı sütunla ≈ 0.90 (yapay, kullanma).

## Savunman gereken sorular
- Neden F1, accuracy değil? `class_weight` ve eşik ayarı ne yapar?
- OOF tahmin nedir? Pipeline içinde imputer neden CV içinde fit edilir?
- LR neden zayıf, GB neden güçlü?
- `teknisyen_cagrildi` neden sızıntı?
- Bir hiperparametreyi değiştirirsen F1 nasıl değişir? (Canlı dene.)
