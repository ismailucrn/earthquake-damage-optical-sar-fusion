# Güncel literatür taraması (15 Aralık 2026)

**Yöntem ve sınırlar:** Taramada web araması yapıldı. Çalışma ortamı arxiv.org'a erişemediği için hiçbir makalenin tam metni okunamadı. Aşağıdaki her bilgi **arama sonucu özetlerinden** alınmıştır ve rapora kanıt olarak yazılmadan önce tam metinden doğrulanmalıdır. Kendi içinde çelişen bilgiler ayrıca işaretlendi.

## Fikir A'ya en yakın çalışmalar

| Çalışma | Ne yapıyor (özete göre) | Fikir A ile ilişkisi | Durum |
|---|---|---|---|
| **VLD-RAG** (arXiv 2607.24748, Mayıs 2026) | Lexical ve dense görsel-metin aramayı birleştirir. "Consistency-constrained fusion" ile iki modalitenin anlaşmadığı adayların ağırlığını düşürür. Eğitim gerektirmez. Sonuç bölümünde "adaptive, query-dependent modality weighting" gelecek iş olarak anılıyor. | **En yakın rakip.** Bizim "iki modalite aynı sayfaları buluyor mu" sinyalimiz bu çalışmayla örtüşüyor. Fark (doğrulanmalı): sayfa kalitesi sinyali kullanmıyor, bozuk sayfalarda test edilmemiş. | özet |
| **MoR** (Kalra vd., EMNLP 2025, arXiv 2506.15862) | Sparse ve dense arama sistemlerine, retrieval öncesi ve sonrası sinyallerden sorgu başına "güven ağırlığı" verir. Zero-shot, ağırlıkları skor düzeyinde birleştirir. | Skor netliği gibi post-retrieval sinyallerimiz MoR'a benziyor. Ancak MoR yalnızca metin üzerinde çalışıyor ve belge kalitesine bakmıyor. | özet |
| **Deferred Visual Ingestion** (arXiv 2602.14162, Şubat 2026) | Bir özete göre: OCR metnini birleştirmek vektör PDF'lerde +21.3 puan kazandırıyor, taranmış belgelerde −40.9 puan kaybettiriyor. En iyi stratejinin sayfa düzeyinde adaptif karar olduğu, per-page OCR kalite ölçümünün ise gelecek iş bırakıldığı söyleniyor. | Doğruysa **en güçlü motivasyon**: fikrimiz tam bu boşluğu dolduruyor. Ama bu aynı zamanda fikrin önceden öngörüldüğü anlamına geliyor. | **çelişkili**: ikinci bir özet bu iddiayı makalede bulamadı. Doğrulanmadan kullanılmamalı. |
| **Degradis** (arXiv 2612.20428, Aralık 2026) | 12 bozulma tipi × 4 şiddet, 13.551 sayfa (ViDoRe V1'in 10 alt kümesi, 2 finans alt kümesi ve 1.600 üretilmiş sayfa). 12 görsel retriever ve 3 OCR pipeline'ı test ediliyor. Kayıp, piksel değişiminden çok okunabilirlikle ilişkili: r = −0.574 (V1), −0.78 (finans). Güçlü OCR, bulanıklık dışındaki bozulmalarda görsel retriever kadar iyi. GitHub kodu ve leaderboard var. | (1) **Bozulma kodunu kullanabiliriz** (lisansı kontrol edilmeli). (2) "Okunabilirlik kaybı belirler" bulgusu, OCR güvenini kapı sinyali olarak kullanmayı destekliyor. (3) "Blur dışında OCR iyi" bulgusu, kapının bozulma tipine göre karar vermesi gerektiğini gösteriyor. | özet |

## Destekleyici ve ilgili çalışmalar

- **Chaos in the Text** (arXiv 2610.11816): Retriever'lar metin temsillerine görüntü temsillerinden sistematik olarak daha yüksek skor veriyor. Bu yüzden ham skorları füzyondan önce kalibre etmek gerekiyor.
- **Found but Not Read** (arXiv 2610.02880): OCR, PDF'in kendi metin katmanı kadar kazanç sağlamıyor. Bu, V3 finance'te PDF metin katmanını zorunlu yapma kararını destekliyor.
- **Capability-Routed Visual Retrieval** (arXiv 2609.13268): Düşük DPI'lı taramaları kalan iş olarak listeliyor.
- **Lost in OCR Translation?** (arXiv 2505.05666): ColPali ile OCR'ı farklı belge kalitelerinde karşılaştırıyor. Önceki çalışma olarak kaynakçaya girmeli.
- **UNIDOC-BENCH** (arXiv 2510.03663): Metin tabanlı RAG (0.619), görüntü tabanlı RAG'i (0.527) geçmiş. Hangi modalitenin kazanacağı veri setine göre değişiyor.
- **ViSAR** (arXiv 2609.02486): Retrieval sayısını (k) adaptif seçiyor. Farklı bir eksen, karıştırılmamalı.
- **Retriever Portfolios** (arXiv 2605.31176): Sorguya göre küçük bir retriever kümesi seçen bir router.
- **Hybrid-vector retrieval for visually rich documents** (ACL 2026 Findings): Yalnızca künyesi görüldü. **Mutlaka kontrol edilmeli.**

## Fikir A için sonuçlar

1. **Yenilik iddiası daraltılmalı.** "Sorgu başına modalite ağırlığı" tek başına yeni değil: VLD-RAG'de anlaşma ağırlığı, MoR'da güven ağırlığı var. Savunulabilir iddia şu: **sayfa kalitesi sinyallerine** (OCR güveni, okunabilirlik, bulanıklık, metin katmanı var/yok veya tutarsız) bakan bir kapı, kontrollü bozulmada (Degradis) ve gerçek telefon fotoğraflarında test ediliyor.
2. **Yeni baseline'lar eklenmeli:**
   - yalnızca anlaşma sinyali kullanan bir kapı (VLD-RAG benzeri)
   - yalnızca skor ve QPP sinyalleri kullanan bir kapı (MoR benzeri)
   
   Bunlar ablation tablosuna da girer: kalite sinyalleri, anlaşma ve skor sinyallerinin üzerine bir şey katıyor mu?
3. **Skor kalibrasyonu:** "Chaos in the Text" bulgusu yüzünden füzyondan önce skorlar normalize edilmeli ya da rank tabanlı füzyon kullanılmalı.
4. **Bozulma pipeline'ı:** Kendimiz yazmak yerine Degradis kodu kullanılabilir. Plandaki Gün 2'nin yükünü azaltır.
5. **Riskler:**
   - Aralık 2026'da çıkan ve tam olarak bunu yapan bir çalışma olabilir. Bu tarama tam metne erişmeden yapıldı.
   - DVI iddiası doğrulanmadı.

## Doğrulama listesi (arxiv.org erişimi gerekiyor)

- [ ] DVI 2602.14162: +21.3/−40.9 sayıları ve "page-level adaptive, future work" ifadesi.
- [ ] VLD-RAG 2607.24748: Füzyon ağırlıkları hangi sinyallerden geliyor? Bozuk sayfa testi var mı? Gelecek iş cümlesi.
- [ ] Degradis 2612.20428: Kapı veya adaptif füzyon önerisi var mı? Kodun lisansı.
- [ ] ACL 2026 Findings hybrid-vector makalesi.
- [ ] arXiv listing'inde son iki haftanın taraması (cs.IR, cs.CV).
