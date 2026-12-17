# yzm5110-practical

> **Durum: geliştirme aşamasında.**

YZM5110 dersi Practical dönem projesi: **güvenilirlik kapılı optik + SAR füzyonu ile deprem hasarı tespiti**.
Afet öncesi optik ve afet sonrası SAR görüntüsünden (BRIGHT, Türkiye 2023) bina hasarını tahmin eden,
girdiler kaymış, gürültülü ya da eksik olduğunda hangisine güveneceğini ayarlayan ve emin olmadığı
binaları "saha ekibi baksın" diye ayıran bir model.

Proje kuralları, mimari ve deney planı: [`CLAUDE.md`](CLAUDE.md)

## Yapı

```
configs/              deney ayarları
data/                 veri (git'e eklenmez, bkz. data/README.md)
docs/                 rapor, notlar, diyagramlar
results/              deney çıktıları (büyük dosyalar git'e eklenmez)
scripts/              çalıştırma betikleri
notebooks/kaggle/     Kaggle defterleri
src/gated_fusion/     kaynak kod
tests/                testler
```

## Kurulum

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q          # CPU'da, veri olmadan ~30 sn
```

Veri indirme, önbellek ve eğitim adımları: [`docs/runbook.md`](docs/runbook.md).
Kaggle defteri: [`notebooks/kaggle/day1_data_and_baseline.ipynb`](notebooks/kaggle/day1_data_and_baseline.ipynb).

## Teslim

23 Aralık 2026.
