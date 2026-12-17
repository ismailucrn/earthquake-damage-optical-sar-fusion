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
src/gated_fusion/     kaynak kod
tests/                testler
```

## Kurulum

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Teslim

23 Aralık 2026.
