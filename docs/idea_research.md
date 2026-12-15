# Practical proje fikir araştırması (YZM5110)

> **Not:** Bu sürüm bir özetten yeniden oluşturuldu; ayrıntılı kaynak notları kayboldu. Kaynak bağlantıları ve sayfa düzeyindeki ayrıntılar bu sürümde yok. "Doğrulanmadı" diye işaretlenen her şey tekrar kontrol edilmeli.

Teslim: 23 Aralık 2026 (8 gün). Ağırlık %30, bireysel. Teslim edilecekler: public repo ve rapor.

## 1. Başlangıç noktası

Önceki Research projesi `colpali-hybrid-retrieval` (tag `v1.0-submission`):
- ColPali DocVQA sonucu yeniden üretildi: 0.575 (yayınlanan değer 0.585).
- Metin sinyali eklemek (BM25, BGE-M3, cross-encoder, VLM, seçici füzyon) sonucu iyileştirmedi.
- Tek iyileşme daha güçlü bir görsel modelden geldi: Tomoro ColQwen3 ile +6.6 puan.
- Her sorgu için en iyi modaliteyi seçen bir oracle 0.866 skoruna ulaşıyor. Yani iyileştirme payı var, ama sabit füzyon bunu kullanamıyor.
- Değerlendirme altyapısı hazır.

**Öneri:** Aynı alanda kal, ama aynı projeyi tekrar sunma. **Hocaya sor:** Practical projesi, Research projesinin üzerine kurulabilir mi? Ödev PDF'inde bu konu geçmiyor.

## 2. Önerilen fikir A: Güvenilirlik kapılı füzyon

Sistem, görsel aramayı (ColPali) ve metin aramayı (BM25; metin kaynağı OCR çıktısı ya da PDF'in metin katmanı) sorgu başına ağırlıklandıran hafif bir kapı kullanır. Kapının baktığı sinyaller ucuzdur:
- OCR güveni, bulanıklık ölçüsü
- PDF'te metin katmanı var mı
- skor netliği: en iyi skorla ikinci skor arasındaki fark
- iki modalitenin ilk sıralardaki sayfaları ne kadar örtüşüyor

Kapı emin olmadığında ColPali'ye döner. Böylece sistemin en kötü durumu tek başına ColPali kadar olur.

**Hipotez:** Füzyon başarısız oluyor çünkü hangi modaliteye ne zaman güveneceğini bilmiyor.

### Modaliteler
| Modalite | Kaynak | Model |
|---|---|---|
| Sayfa görüntüsü | render edilmiş sayfa veya telefon fotoğrafı | ColPali (gerekirse ColQwen) |
| Metin | PDF metin katmanı (V3 finance) veya OCR | BM25 |
| Kalite sinyalleri | görüntü ve OCR meta verisi | basit özellikler |

### Öğrenilen kısım
Küçük bir kapı modeli (lojistik regresyon veya küçük bir MLP), sinyallerden füzyon ağırlığını tahmin eder. Hedef etiket, o sorguda hangi modalitenin daha iyi sonuç verdiğidir (oracle etiketi).

### Eğitim ile gerçek kullanım farkı
Kapı sentetik bozulmalarla (Degradis tarzı) eğitilir. Gerçek kullanımı temsil etmesi için telefonla çekilmiş sayfalardan oluşan bir set üzerinde test edilir (bkz. 4).

## 3. Yenilik boşluğu (bu kadarına bakıldığında)

> **15 Aralık güncellemesi:** Tam metinler okundu. DVI, sayfa düzeyinde OCR kalite kapısını açıkça gelecek iş olarak bırakıyor. Degradis, sabit füzyonun her koşulda iyi olan bileşenin altında kaldığını gösteriyor. VLD-RAG sabit bir kural kullanıyor. Yenilik iddiası "sayfa durumuna bakan, öğrenilen kapı" olarak daraltıldı. Ayrıntı için: [`literature_scan_2026-12-15.md`](literature_scan_2026-12-15.md).

- **Degradis (13 Aralık 2026):** Sabit füzyonun, iki bileşenden iyi olanını geçemediğini gösteriyor. Bir kapı önermiyor.
- **RetrievalRouter (EMNLP 2026):** Yönlendirme kararını yalnızca sorgu metnine bakarak veriyor; belgenin durumunu görmüyor.
- **GQR:** Kalite sinyali kullanmıyor ve bozuk sayfalarda test edilmemiş.

Bu karşılaştırmalar tam metinlerden yapıldı, ama her bölüm okunmadı. Buradan "bunu yapan başka çalışma yok" sonucu çıkmaz; bulunan bu arama sonucudur. Degradis çok yeni olduğu ve iki çalışma bu yönü "gelecek iş" olarak andığı için **ilk gün güncel bir arXiv ve Google Scholar taraması yapılmalı.**

## 4. Veri
- **ViDoRe V1 / DocVQA:** Önceki projeyle karşılaştırma için.
- **ViDoRe V3 finance + PDF metin katmanı (zorunlu):** Metin, OCR çıktısı değil gerçek ayrı bir modalite olmalı. V1'deki OCR metni ayrı bir modalite sayılmayabilir. *Açık konu:* corpus sayfalarının PDF sayfalarıyla nasıl eşlendiği kontrol edilmedi.
- **Sentetik bozulma:** Degradis tarzı bulanıklık, gürültü, düşük çözünürlük.
- **Gerçek bozulma seti:** 30–50 sayfa yazdırılır ve telefonla fotoğraflanır.
- **Fikir B'den alınan parça:** Metin katmanı ile görünen sayfanın tutarsız olduğu PDF'ler. Bunlar, ödevin "çelişkili girdi" şartını karşılar.

## 5. Başarı kriterleri (eşikler öneridir, sabitlenecek)
- **S1:** Bozulmuş sayfalarda kapılı füzyon, ColPali ve BM25'in en iyisini nDCG@5'te anlamlı farkla geçer.
- **S2:** Temiz sayfalarda ColPali'nin gerisine düşmez; küçük bir tolerans tanınır.
- **S3:** Telefon setinde, sentetik veriyle eğitilmiş kapı yine kazanç sağlar.
- **S4:** Kapının ek gecikmesi, arama süresinin küçük bir kesrinde kalır.
- **S5:** Hata analizi yapılır: kapının yanlış karar verdiği sorgular kategorilere ayrılır.

## 6. Karşılaştırılacak sistemler
- Yalnız ColPali, yalnız BM25
- RRF ve sabit ağırlıklı füzyon
- Weaviate ve Actian hibrit arama tutorial'larındaki kurulumlar (ödevin işaret ettiği kaynaklar)
- Oracle (üst sınır)

*Açık konu:* ViDoRe v1'de ColPali + BM25 için RRF'nin yayınlanmış bir sayısı bulunamadı. ColSmol ve ColFlor skorları da bulunamadı.

## 7. Diğer fikirler
- **B:** PDF metin katmanı ile görüntü arasındaki çelişkiyi tespit etmek.
- **C:** Kanıt zayıf olduğunda sistemin cevap vermekten kaçınması.
- **D:** Layout'a dayanan sorular için hedefli düzeltme.

## 8. Endüstri karşılaştırması
Unstructured, Azure Document Intelligence ve Google Document AI ile karşılaştırma yapılacak. **Doğrulanmadı:** Bu ürünlerin özellikleri birincil kaynaktan kontrol edilmeli.

## 9. Etik, lisans, demo
- Veri setlerinin lisansları kontrol edilecek. Telefon setinde kişisel bilgi içeren sayfa kullanılmayacak.
- Canlı demo çalışmazsa diye yedek bir demo videosu hazırlanacak.
- Repoda CPU'da çalışan küçük bir örnek bulunacak.
- Rapora bir sistem diyagramı eklenecek.

## 10. 8 günlük plan
| Gün | İş |
|---|---|
| 1 | Hocaya izin sorusu; arXiv ve Scholar taraması; V3 finance sayfa eşlemesinin kontrolü |
| 2 | Bozulma pipeline'ı; telefon setinin çekilmesi |
| 3 | Kalite sinyallerinin çıkarılması; oracle etiketleri |
| 4 | Kapı modeli; baseline'lar |
| 5 | Deneyler (V1, V3, sentetik, telefon) |
| 6 | Hata analizi; çelişkili-girdi alt seti |
| 7 | Rapor, diyagram, demo |
| 8 | Repo temizliği, CPU örneği, tampon gün |

**Zaman yetmezse kesilecekler:** ColQwen3-4B, BGE-M3, tatdqa.
**Kesilmemesi gerekenler:** V3 finance ve telefon seti.

## 11. Ödev kriterlerine uyum kontrolü
| Kriter | Durum |
|---|---|
| Gerçek problem | Bozuk ya da taranmış belgelerde arama |
| Çok modlu | Görüntü + PDF metin katmanı (V3 finance zorunlu) |
| Yenilik | Belge durumuna bakan kapı (bkz. 3; taramayla teyit edilecek) |
| Ölçülebilir hedef | S1–S5 |
| Gerçek veri / gerçek kullanım | Telefon seti |
| Çelişkili girdi | Metin katmanı ile görüntünün tutarsız olduğu PDF'ler |
| Değerlendirme + hata analizi | Bölüm 5, 6 ve Gün 6 |
| Endüstri karşılaştırması | Bölüm 6 ve 8 (ürünler doğrulanmadı) |
| Etik, lisans, demo, repo | Bölüm 9 |
