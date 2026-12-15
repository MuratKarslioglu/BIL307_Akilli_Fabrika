from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

COLS = ["sicaklik_c", "titresim_mm_s", "basinc_bar", "devir_rpm",
        "akim_a", "gurultu_db", "nem_yuzde"]
# Modeli yalnızca kumeleme.csv ile eğitiyoruz.
km = pd.read_csv(Path(__file__).with_name("kumeleme.csv"))
med = km[COLS].median()


def hazirla(df):
    d = df[COLS].copy()
    # Yüksek basınç değerlerinin etkisini azaltıyoruz.
    d["basinc_bar"] = np.log1p(d["basinc_bar"])
    return d


# Sensör değerlerini standartlaştırıyoruz.
sc = StandardScaler()
Z = sc.fit_transform(hazirla(km))
# BIC en düşük değerini dört kümede aldı.
with threadpool_limits(limits=1):
    gm = GaussianMixture(4, covariance_type="full", n_init=20, random_state=42).fit(Z)


def tip_ata(df):
    d = df[["sicaklik_f", *COLS[1:]]].copy()
    # Hatalı ölçümleri eksik sayıp sıcaklığı Celsius’a çeviriyoruz.
    d = d.mask(d <= -900)
    d["sicaklik_c"] = (d.pop("sicaklik_f") - 32) / 1.8
    d.loc[d.nem_yuzde > 100, "nem_yuzde"] = np.nan
    # Eksik değerleri eğitim verisinin medyanlarıyla dolduruyoruz.
    return gm.predict(sc.transform(hazirla(d.fillna(med))))
