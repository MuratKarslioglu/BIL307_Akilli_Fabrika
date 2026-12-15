# Akıllı Fabrika Hackathonu — Sensör verilerinin kümelenmesi

Bu proje, yedi sensör ölçümünden yola çıkarak benzer kayıtları dört kümeye ayırır. Küme numaraları (`0`–`3`) birer grup etiketidir. Makine türü veya arıza riski belirtmez.

## Hangi dosyayı kullanmalıyım?

| Amacınız | Kullanacağınız dosyalar |
| --- | --- |
| Hazır küme etiketlerini almak | [tahmin_kume.csv](tahmin_kume.csv) dosyasındaki 800 etiketi [kumeleme.csv](kumeleme.csv) ile `id` üzerinden eşleştirin. |
| Küme sayısının nasıl seçildiğini ve verinin dağılımını görmek | [Küme seçimi grafiğini](k_secimi.png) ve [temel bileşen analizi (PCA) grafiğini](pca.png) açın. |
| Yeni kayıtlara küme atamak | [tip_ata.py](tip_ata.py) ve [kumeleme.csv](kumeleme.csv) dosyalarını aynı klasörde tutun. Aşağıdaki örnekte [train.csv](train.csv) kullanılıyor. |
| Analizi baştan çalıştırmak | [Ruveyda.ipynb](Ruveyda.ipynb) için `tip_ata.py`, `kumeleme.csv` ve `train.csv` aynı klasörde bulunmalı. |
| İlk görev tanımını okumak | [gorev_Ruveyda.md](gorev_Ruveyda.md) görev notlarını ve örnek kodları içerir. Çalıştırmak için gerekli değildir. |

Hazır sonuçları ve grafikleri incelemek için kurulum gerekmez.

## Kurulum

Proje klasöründe PowerShell açın. Örnek Python 3.12 ile test edildi. Mevcut bir `.venv` ortamınız varsa ilk komutu atlayın.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Yeni kayıtlara küme atama

Proje klasöründe aşağıdaki Python kodunu çalıştırın. Kendi verinizi kullanmak için `train.csv` yerine dosyanızın yolunu yazın.

```python
import pandas as pd
from tip_ata import tip_ata

df = pd.read_csv("train.csv")
df["kume"] = tip_ata(df)
print(df[["id", "kume"]].head())
```

Fonksiyon her satır için aynı sırada bir etiket döndürür. Örnekteki `id` sütunu yalnızca sonuçları göstermek için kullanılır.

**Sıcaklık birimine dikkat edin.** Fonksiyon `sicaklik_f` sütununu Fahrenheit olarak okur ve Celsius’a çevirir. Gerekli diğer sütunlar `titresim_mm_s`, `basinc_bar`, `devir_rpm`, `akim_a`, `gurultu_db` ve `nem_yuzde` şeklindedir.

`tip_ata.py` ilk kez içe aktarıldığında Gauss karışım modelini (GMM) yalnızca `kumeleme.csv` ile eğitir. Bu dosyada sıcaklık zaten Celsius cinsindedir. `train.csv` içindeki 3.000 kayıt için etiketleri yukarıdaki kodla hesaplayın. Hazır `tahmin_kume.csv` yalnızca `kumeleme.csv` kayıtlarını kapsar.

## Analizi yeniden çalıştırma

1. Proje klasörünü Jupyter eklentisi yüklü VS Code’da açın.
2. `Ruveyda.ipynb` dosyasını açıp çekirdek olarak `.venv` ortamını seçin.
3. **Run All** ile hücreleri sırayla çalıştırın.

Defter 2–8 küme için K-Means Silhouette puanını ve GMM BIC değerini karşılaştırır. En düşük BIC değeri dört kümede elde edilir. PCA grafiği, sensörlerdeki değişimin ne kadarını ilk bileşenlerin açıkladığını ve kümelerin ilk iki bileşende nasıl dağıldığını gösterir.

**Run All**, `tahmin_kume.csv`, `k_secimi.png` ve `pca.png` dosyalarının üzerine yazar.
