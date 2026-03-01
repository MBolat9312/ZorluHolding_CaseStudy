"""
Translate the English PPTX presentation to Turkish.
Copies the file first, then replaces text run-by-run to preserve all formatting.
"""
from pptx import Presentation
from pptx.shapes.group import GroupShape
import os

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "Presentation - Quarterly Review.pptx")
DST = os.path.join(BASE, "Presentation - Quarterly Review - TR.pptx")

# ── Translation map: English text -> Turkish text ──
TRANSLATIONS = {
    # Slide 1
    "Netflix": "Netflix",
    "Presented by ": "Sunan: ",
    "Mert Bolat": "Mert Bolat",
    "Content Investment Strategy for Q3 2019": "2019 3. Çeyrek İçerik Yatırım Stratejisi",

    # Slide 2
    "Executive Summary": "Yönetici Özeti",
    "01": "01",
    "02": "02",
    "03": "03",
    "04": "04",
    "0": "0",
    "4": "4",
    "The UK viewing market is growing at 17% YoY":
        "İngiltere izleme pazarı yıldan yıla %17 büyüyor",
    ", driven by Sci-Fi (+28%), Adventure (+23%), and Mystery (+23%). Drama and Comedy remain volume leaders but are decelerating.":
        ", Bilim Kurgu (+%28), Macera (+%23) ve Gizem (+%23) öncülüğünde. Drama ve Komedi hacim lideri olmaya devam ediyor ama yavaşlıyor.",
    "Content value lives in genre combinations, not single genres. ":
        "İçerik değeri tek türlerde değil, tür kombinasyonlarında yaşıyor. ",
    "Action + Adventure retains ~6,000 subscribers quarterly — the highest of any combination. Comedy + Romance retains ~5,500 with the best subscriber-per-watch-hour efficiency. Investing in standalone genres misses this.":
        "Aksiyon + Macera çeyreklik ~6.000 aboneyi elde tutuyor — tüm kombinasyonların en yükseği. Komedi + Romantik ~5.500'ü en iyi izleme saati başına abone verimliliğiyle tutuyor. Tek türlere yatırım yapmak bunu kaçırır.",
    "Retention is the revenue lever. ":
        "Elde tutma gelir kaldıracıdır. ",
    "The difference between the best-retaining combination (Comedy + Romance at 24.7%) and the worst (Action + Thriller at 12.1%) is significant — double the proportion of viewers who stay subscribed. Volume without retention is a leaky bucket.":
        "En iyi elde tutan kombinasyon (Komedi + Romantik %24,7) ile en kötüsü (Aksiyon + Gerilim %12,1) arasındaki fark önemli — abone kalan izleyici oranının iki katı. Elde tutma olmadan hacim sızdıran bir kova.",
    "Our models are validated and actionable. ":
        "Modellerimiz doğrulanmış ve eyleme dönüştürülebilir. ",
    "Monthly forecasts hit within 4.1% of actuals. With Drama already well-established as the viewing foundation, we recommend directing growth investment across four tiers: 40% Action + Adventure (core volume), 25% Comedy + Romance (retention anchor), 20% Sci-Fi blends (growth engine), 15% Crime-Drama-Thriller (strategic niche).":
        "Aylık tahminler gerçek değerlerin %4,1'i içinde. Drama zaten izleme temeli olarak iyi konumlanmışken, büyüme yatırımının dört katmana yönlendirilmesini öneriyoruz: %40 Aksiyon + Macera (çekirdek hacim), %25 Komedi + Romantik (elde tutma çapası), %20 Bilim Kurgu karışımları (büyüme motoru), %15 Suç-Drama-Gerilim (stratejik niş).",

    # Slide 3
    "What should Netflix invest in next quarter?":
        "Netflix gelecek çeyrekte neye yatırım yapmalı?",
    "Netflix asked us to ":
        "Netflix bizden ",
    "analyse":
        "analiz etmemizi",
    " 2.5 years of UK viewing data to answer one question: Where should content investment go for Q3 2019?":
        " istedi: 2,5 yıllık İngiltere izleme verisini inceleyerek tek bir soruya yanıt bulmamızı: 2019 3. çeyrek için içerik yatırımı nereye yönlendirilmeli?",
    "~290K viewing events": "~290K izleme olayı",
    "~31K unique users": "~31K benzersiz kullanıcı",
    "~5.6K titles across 10 genres": "10 türde ~5,6K başlık",
    "We looked beyond simple popularity. We asked:":
        "Basit popülerliğin ötesine baktık. Şunu sorduk:",
    "What do people actually watch, and how long do they stay?":
        "İnsanlar gerçekte ne izliyor ve ne kadar kalıyor?",
    "Which content keeps subscribers coming back month after month?":
        "Hangi içerik aboneleri her ay geri getiriyor?",
    "Which genres — and critically, which genre combinations — retain the most subscribers?":
        "Hangi türler — ve kritik olarak, hangi tür kombinasyonları — en çok aboneyi elde tutuyor?",

    # Slide 4
    "T": "T",
    "otal": "oplam",
    " watch-hours grew 17% YoY (2017 → 2018); H1 2019 is tracking ahead of prior year":
        " izleme saatleri yıldan yıla %17 büyüdü (2017 → 2018); 2019 ilk yarısı önceki yılın önünde gidiyor",
    " watch-hours grew 17% YoY (2017 \u2192 2018); H1 2019 is tracking ahead of prior year":
        " izleme saatleri yıldan yıla %17 büyüdü (2017 → 2018); 2019 ilk yarısı önceki yılın önünde gidiyor",
    "Drama commands 30%+ of all viewing — it is the established foundation and our forecast confirms this holds into Q3 2019. The recommendation: maintain current Drama investment — it's already well-funded.":
        "Drama tüm izlemelerin %30'undan fazlasına hükmediyor — yerleşik temeldir ve tahminimiz bunun 2019 3. çeyrekte devam ettiğini doğruluyor. Öneri: mevcut Drama yatırımını koruyun — zaten iyi finanse ediliyor.",
    "Drama commands 30%+ of all viewing \u2014 it is the established foundation and our forecast confirms this holds into Q3 2019. The recommendation: maintain current Drama investment \u2014 it\u2019s already well-funded.":
        "Drama tüm izlemelerin %30'undan fazlasına hükmediyor — yerleşik temeldir ve tahminimiz bunun 2019 3. çeyrekte devam ettiğini doğruluyor. Öneri: mevcut Drama yatırımını koruyun — zaten iyi finanse ediliyor.",
    "Growth is not evenly distributed — Sci-Fi (+28%), Adventure (+23%), Mystery (+23%) are accelerating fastest":
        "Büyüme eşit dağılmıyor — Bilim Kurgu (+%28), Macera (+%23), Gizem (+%23) en hızlı ivmeleniyor",
    "Growth is not evenly distributed \u2014 Sci-Fi (+28%), Adventure (+23%), Mystery (+23%) are accelerating fastest":
        "Büyüme eşit dağılmıyor — Bilim Kurgu (+%28), Macera (+%23), Gizem (+%23) en hızlı ivmeleniyor",
    "Drama and Comedy remain volume leaders (33% combined share), but their growth rate is decelerating — the momentum and the investment opportunity is in the faster-growing genres":
        "Drama ve Komedi hacim lideri olmaya devam ediyor (%33 birleşik pay), ama büyüme hızları yavaşlıyor — momentum ve yatırım fırsatı daha hızlı büyüyen türlerde",
    "Drama and Comedy remain volume leaders (33% combined share), but their growth rate is decelerating \u2014 the momentum and the investment opportunity is in the faster-growing genres":
        "Drama ve Komedi hacim lideri olmaya devam ediyor (%33 birleşik pay), ama büyüme hızları yavaşlıyor — momentum ve yatırım fırsatı daha hızlı büyüyen türlerde",
    "The Market is Growing": "Pazar Büyüyor",

    # Slide 12
    "Thank You": "Teşekkürler",
    "We appreciate your attention and welcome any questions or feedback.":
        "İlginiz için teşekkür ederiz; sorularınızı ve geri bildirimlerinizi bekliyoruz.",
    "Phone: ": "Telefon: ",
    "Email: ": "E-posta: ",

    # Slide 5
    "Viewers don't watch one genre — content lives at the intersection":
        "İzleyiciler tek bir tür izlemiyor — içerik türlerin kesişiminde yaşıyor",
    "Viewers don't think in single genres. The most-watched content blends genres. We analyzed the top ":
        "İzleyiciler tek tür düşünmez. En çok izlenen içerikler türleri harmanlıyor. En çok izlenen ",
    "10 two-genre ": "10 iki-tür ",
    "and": "ve",
    " top 8 three-genre combinations.": " 8 üç-tür kombinasyonunu analiz ettik.",
    "Content Lives at the Intersection of Genres":
        "İçerik Türlerin Kesişiminde Yaşıyor",

    # Slide 6
    "We identified 7 viewer segments using clustering analysis: 1 broad casual group and 6 preference-based segments.":
        "Kümeleme analizi ile 7 izleyici segmenti belirledik: 1 geniş sıradan grup ve 6 tercih bazlı segment.",
    "Cluster Profile Heatmap": "Küme Profili Isı Haritası",
    ":": ":",
    "Engaged clusters (Sci-Fi Enthusiasts, Drama Devotees, Action Fans) watch 2\u20133\u00d7 longer per session":
        "Aktif kümeler (Bilim Kurgu Tutkunları, Drama Bağımlıları, Aksiyon Hayranları) oturum başına 2-3 kat daha uzun izliyor",
    "Engaged clusters (Sci-Fi Enthusiasts, Drama Devotees, Action Fans) watch 2–3× longer per session":
        "Aktif kümeler (Bilim Kurgu Tutkunları, Drama Bağımlıları, Aksiyon Hayranları) oturum başına 2-3 kat daha uzun izliyor",
    "Casual viewers (~40% of base) sample widely but have low retention — they're at churn risk":
        "Sıradan izleyiciler (tabanın ~%40'ı) geniş örnekliyor ama elde tutma düşük — kayıp riski altındalar",
    "Casual viewers (~40% of base) sample widely but have low retention \u2014 they\u2019re at churn risk":
        "Sıradan izleyiciler (tabanın ~%40'ı) geniş örnekliyor ama elde tutma düşük — kayıp riski altındalar",
    "Content strategy must serve both: tentpole titles for casuals, deep catalogues for loyalists":
        "İçerik stratejisi her ikisine de hizmet etmeli: sıradanlar için büyük yapımlar, sadıklar için derin kataloglar",
    "Who are the viewers?": "İzleyiciler kim?",

    # Slide 7
    "High watch-hours don't always mean high subscriber retention. The number of subscribers who stay active varies dramatically across genre combinations.":
        "Yüksek izleme saatleri her zaman yüksek abone elde tutma anlamına gelmiyor. Aktif kalan abone sayısı tür kombinasyonları arasında çarpıcı şekilde değişiyor.",
    "High watch-hours don\u2019t always mean high subscriber retention. The number of subscribers who stay active varies dramatically across genre combinations.":
        "Yüksek izleme saatleri her zaman yüksek abone elde tutma anlamına gelmiyor. Aktif kalan abone sayısı tür kombinasyonları arasında çarpıcı şekilde değişiyor.",
    "Comedy + Romance retains nearly as many subscribers as Action + Adventure (~5,500 vs ~6,000) despite having 28% fewer watch-hours — because its viewers are the most loyal. Action + Thriller, despite being #2 in volume, retains fewer subscribers than combinations with half its watch-hours.":
        "Komedi + Romantik, %28 daha az izleme saatine rağmen neredeyse Aksiyon + Macera kadar abone tutuyor (~5.500 vs ~6.000) — çünkü izleyicileri en sadık olanlar. Aksiyon + Gerilim, hacimde 2. sırada olmasına rağmen, yarı izleme saatine sahip kombinasyonlardan daha az abone tutuyor.",
    "Comedy + Romance retains nearly as many subscribers as Action + Adventure (~5,500 vs ~6,000) despite having 28% fewer watch-hours \u2014 because its viewers are the most loyal. Action + Thriller, despite being #2 in volume, retains fewer subscribers than combinations with half its watch-hours.":
        "Komedi + Romantik, %28 daha az izleme saatine rağmen neredeyse Aksiyon + Macera kadar abone tutuyor (~5.500 vs ~6.000) — çünkü izleyicileri en sadık olanlar. Aksiyon + Gerilim, hacimde 2. sırada olmasına rağmen, yarı izleme saatine sahip kombinasyonlardan daha az abone tutuyor.",
    "Not All Watch-Hours Are Equal": "Tüm İzleme Saatleri Eşit Değil",

    # Slide 8
    "Some content keeps delivering value; other content burns out fast":
        "Bazı içerikler değer üretmeye devam ediyor; diğerleri hızla tükeniyor",
    'We modelled "content half-life" — how many weeks before viewership drops by 50%.':
        '"İçerik yarı ömrü" modelledik — izleyiciliğin %50 düşmesi kaç hafta sürüyor.',
    'We modelled \u201ccontent half-life\u201d \u2014 how many weeks before viewership drops by 50%.':
        '\u201cİçerik yarı ömrü\u201d modelledik — izleyiciliğin %50 düşmesi kaç hafta sürüyor.',
    " + Comedy has the longest half-life (2.5 weeks) — content keeps attracting viewers":
        " + Komedi en uzun yarı ömre sahip (2,5 hafta) — içerik izleyici çekmeye devam ediyor",
    " + Comedy has the longest half-life (2.5 weeks) \u2014 content keeps attracting viewers":
        " + Komedi en uzun yarı ömre sahip (2,5 hafta) — içerik izleyici çekmeye devam ediyor",
    "Drama + Thriller decays fastest (1.2 weeks) — high demand but needs constant refresh":
        "Drama + Gerilim en hızlı tükeniyor (1,2 hafta) — yüksek talep ama sürekli yenileme gerekiyor",
    "Drama + Thriller decays fastest (1.2 weeks) \u2014 high demand but needs constant refresh":
        "Drama + Gerilim en hızlı tükeniyor (1,2 hafta) — yüksek talep ama sürekli yenileme gerekiyor",
    "Durable genres offer better ROI: same content generates returns over a longer period":
        "Dayanıklı türler daha iyi yatırım getirisi sunar: aynı içerik daha uzun süre getiri sağlar",
    "Content Durability Matters": "İçerik Dayanıklılığı Önemli",

    # Slide 9
    "Multi-dimensional ranking reveals the best bets":
        "Çok boyutlu sıralama en iyi yatırımları ortaya koyuyor",
    "Every genre combination scored across 7 dimensions:":
        "Her tür kombinasyonu 7 boyutta puanlandı:",
    " ": " ",
    "Volume": "Hacim",
    "Return Rate": "Dönüş Oranı",
    "Retention, Durability": "Elde Tutma, Dayanıklılık",
    "Forecast Accuracy": "Tahmin Doğruluğu",
    "Growth Momentum": "Büyüme Momentumu",
    "Subscriber Value.": "Abone Değeri.",
    "Investment Score Card": "Yatırım Puan Kartı",

    # Slide 10
    "Drama (30%+ viewing share) is the established foundation. ":
        "Drama (%30+ izleme payı) yerleşik temeldir. ",
    "Our forecast confirms Drama dominance holds into Q3 — current Drama budgets should be maintained. ":
        "Tahminimiz Drama hakimiyetinin 3. çeyrekte devam ettiğini doğruluyor — mevcut Drama bütçeleri korunmalıdır. ",
    "Our forecast confirms Drama dominance holds into Q3 \u2014 current Drama budgets should be maintained. ":
        "Tahminimiz Drama hakimiyetinin 3. çeyrekte devam ettiğini doğruluyor — mevcut Drama bütçeleri korunmalıdır. ",
    "The allocations below represent where growth investment should be directed.":
        "Aşağıdaki tahsisler büyüme yatırımının nereye yönlendirilmesi gerektiğini göstermektedir.",
    "Where to grow": "Nereye büyümeli",

    "Additional reccomendation is":
        "Ek öneri olarak",
    " a 10–15% strategic flex reserve within these tiers to react to emerging trends, competitive releases, or a stronger-than-expected summer.":
        " bu katmanlar içinde ortaya çıkan trendlere, rekabet eden yayınlara veya beklenenden güçlü bir yaza tepki vermek için %10-15 stratejik esneklik rezervi ayrılmasıdır.",
    " a 10\u201315% strategic flex reserve within these tiers to react to emerging trends, competitive releases, or a stronger-than-expected summer.":
        " bu katmanlar içinde ortaya çıkan trendlere, rekabet eden yayınlara veya beklenenden güçlü bir yaza tepki vermek için %10-15 stratejik esneklik rezervi ayrılmasıdır.",

    # Slide 11
    "❌ Action + Thriller — The volume trap":
        "❌ Aksiyon + Gerilim — Hacim tuzağı",
    "❌ Action + Thriller \u2014 The volume trap":
        "❌ Aksiyon + Gerilim — Hacim tuzağı",
    "#2 in watch-hours (110K) but worst retention (12.1%) — only ~3,100 retained subscribers despite 25,760 unique viewers":
        "İzleme saatlerinde 2. sırada (110K) ama en kötü elde tutma (%12,1) — 25.760 benzersiz izleyiciye rağmen sadece ~3.100 tutulan abone",
    "#2 in watch-hours (110K) but worst retention (12.1%) \u2014 only ~3,100 retained subscribers despite 25,760 unique viewers":
        "İzleme saatlerinde 2. sırada (110K) ama en kötü elde tutma (%12,1) — 25.760 benzersiz izleyiciye rağmen sadece ~3.100 tutulan abone",
    "Viewers watch and leave — volume without loyalty":
        "İzleyiciler izleyip gidiyor — sadakatsiz hacim",
    "Viewers watch and leave \u2014 volume without loyalty":
        "İzleyiciler izleyip gidiyor — sadakatsiz hacim",
    "❌ Adventure + Comedy — The durability illusion":
        "❌ Macera + Komedi — Dayanıklılık yanılsaması",
    "❌ Adventure + Comedy \u2014 The durability illusion":
        "❌ Macera + Komedi — Dayanıklılık yanılsaması",
    "Longest content half-life (2.5 weeks) but lowest volume (68K WH) and worst return rate (27.8%)":
        "En uzun içerik yarı ömrü (2,5 hafta) ama en düşük hacim (68K İS) ve en kötü dönüş oranı (%27,8)",
    "Durable but too niche to justify heavy investment":
        "Dayanıklı ama ağır yatırımı haklı çıkarmak için çok niş",
    "❌ Over-indexing on Thriller volume":
        "❌ Gerilim hacmine aşırı yatırım",
    "Thriller users are paradoxically the highest-churn segment despite being the largest engaged cluster — suggesting content exhaustion":
        "Gerilim kullanıcıları paradoks olarak en büyük aktif küme olmalarına rağmen en yüksek kayıp segmenti — içerik tükenmesi işaret ediyor",
    "Thriller users are paradoxically the highest-churn segment despite being the largest engaged cluster \u2014 suggesting content exhaustion":
        "Gerilim kullanıcıları paradoks olarak en büyük aktif küme olmalarına rağmen en yüksek kayıp segmenti — içerik tükenmesi işaret ediyor",
    "The fix: shift Thriller spend from volume toward complex, ":
        "Çözüm: Gerilim harcamasını hacimden karmaşık, ",
    "serialised":
        "seri",
    " content that blends Thriller with Crime and Drama (Crime + Drama + Thriller retains 19.7% vs Action + Thriller's 12.1%)":
        " içeriğe kaydırın; Gerilimi Suç ve Drama ile harmanlamak (Suç + Drama + Gerilim %19,7 vs Aksiyon + Gerilim'in %12,1'i)",
    " content that blends Thriller with Crime and Drama (Crime + Drama + Thriller retains 19.7% vs Action + Thriller\u2019s 12.1%)":
        " içeriğe kaydırın; Gerilimi Suç ve Drama ile harmanlamak (Suç + Drama + Gerilim %19,7 vs Aksiyon + Gerilim'in %12,1'i)",
    "❌ Ignoring genre combinations in acquisition":
        "❌ Satın almada tür kombinasyonlarını görmezden gelmek",
    "Most acquired content spans 2+ genres. Evaluating titles by their primary genre alone misses how viewers actually engage":
        "Satın alınan içeriklerin çoğu 2+ türü kapsar. Başlıkları yalnızca birincil türe göre değerlendirmek, izleyicilerin nasıl etkileşime girdiğini kaçırır",
    "The real value emerges in combinations: Drama + Thriller, Comedy + Romance, Action + Adventure":
        "Gerçek değer kombinasyonlarda ortaya çıkar: Drama + Gerilim, Komedi + Romantik, Aksiyon + Macera",
    "Investment traps to avoid": "Kaçınılması gereken yatırım tuzakları",
}

TABLE_TRANSLATIONS = {
    "Combination": "Kombinasyon",
    "Co": "Ko",
    "mbination": "mbinasyon",
    "C": "K",
    "ombination": "ombinasyon",
    "Watch-Hours": "İzleme Saati",
    "Retained Subscribers": "Elde Tutulan Aboneler",
    "Retention Rate": "Elde Tutma Oranı",
    "Quadrant": "Kadran",
    "Action + Adventure": "Aksiyon + Macera",
    "Comedy + Romance": "Komedi + Romantik",
    "Action + Sci-Fi": "Aksiyon + Bilim Kurgu",
    "Drama + Thriller": "Drama + Gerilim",
    "Action + Thriller": "Aksiyon + Gerilim",
    "\u2b50 Star": "\u2b50 Yıldız",
    "Star": "Yıldız",
    "\u26a0 Volume Play": "\u26a0 Hacim Oyunu",
    "Retention": "Elde Tutma",
    "Half-Life": "Yarı Ömür",
    "Return Rate": "Dönüş Oranı",
    "Adventure + Comedy": "Macera + Komedi",
    "1.4 weeks": "1,4 hafta",
    "1.3 weeks": "1,3 hafta",
    "1.5 weeks": "1,5 hafta",
    "2.5 weeks": "2,5 hafta",
    "1.2 weeks": "1,2 hafta",
    "Rank": "Sıra",
    "Composite Score": "Bileşik Puan",
    "Strongest Dimensions": "En Güçlü Boyutlar",
    "Volume, Growth, Subscriber Value": "Hacim, Büyüme, Abone Değeri",
    "Retention, Return Rate, Subscriber Efficiency": "Elde Tutma, Dönüş Oranı, Abone Verimliliği",
    "Return Rate, Growth": "Dönüş Oranı, Büyüme",
    "Action + Adventure + Sci-Fi": "Aksiyon + Macera + Bilim Kurgu",
    "Crime + Drama + Thriller": "Suç + Drama + Gerilim",
    "Return Rate, Retention": "Dönüş Oranı, Elde Tutma",
    "Priority": "Öncelik",
    "Allocation": "Tahsis",
    "Genre Combination": "Tür Kombinasyonu",
    "Strategy": "Strateji",
    "Rationale": "Gerekçe",
    "1 — Core": "1 — Çekirdek",
    "1 \u2014 Core": "1 — Çekirdek",
    "40%": "%40",
    "Tentpole acquisitions": "Büyük yapım satın alımları",
    "#1 combo volume (124K WH), 20.5% retention, ~6K retained subs, best composite score (0.81). Target summer blockbusters aligned with school holidays.":
        "1 numaralı kombo hacmi (124K İS), %20,5 elde tutma, ~6K tutulan abone, en iyi bileşik puan (0,81). Okul tatilleriyle uyumlu yaz gişe rekorlarını hedefleyin.",
    "2 — Retention Anchor": "2 — Elde Tutma Çapası",
    "2 \u2014 Retention Anchor": "2 — Elde Tutma Çapası",
    "25%": "%25",
    "Steady catalogue expansion": "İstikrarlı katalog genişletme",
    "Highest retention (24.7%), ~5.5K retained subs from fewer viewers. Best subscriber efficiency of any combination.":
        "En yüksek elde tutma (%24,7), daha az izleyiciden ~5,5K tutulan abone. Tüm kombinasyonların en iyi abone verimliliği.",
    "3 — Growth Engine": "3 — Büyüme Motoru",
    "3 \u2014 Growth Engine": "3 — Büyüme Motoru",
    "20%": "%20",
    "Action + Sci-Fi, Adventure + Sci-Fi": "Aksiyon + Bilim Kurgu, Macera + Bilim Kurgu",
    "Franchise & original IP": "Franchise ve orijinal IP",
    "Sci-Fi +28% YoY, Adventure +23% YoY. ~5.1K retained subs. High upside potential.":
        "Bilim Kurgu yıldan yıla +%28, Macera yıldan yıla +%23. ~5,1K tutulan abone. Yüksek büyüme potansiyeli.",
    "4 — Strategic Niche": "4 — Stratejik Niş",
    "4 \u2014 Strategic Niche": "4 — Stratejik Niş",
    "15%": "%15",
    "Crime + Drama + Thriller, Drama + Mystery + Thriller": "Suç + Drama + Gerilim, Drama + Gizem + Gerilim",
    "Prestige programming": "Prestij programlama",
    "Highest return-to-finish rates (31–34%), 19.7% retention. Attracts engaged binge-watchers with low churn.":
        "En yüksek tamamlama oranları (%31-34), %19,7 elde tutma. Düşük kayıplı aktif seri izleyicileri çeker.",
    "Highest return-to-finish rates (31\u201334%), 19.7% retention. Attracts engaged binge-watchers with low churn.":
        "En yüksek tamamlama oranları (%31-34), %19,7 elde tutma. Düşük kayıplı aktif seri izleyicileri çeker.",
}


def translate_run(run):
    """Translate a single run's text if it matches the translation map."""
    text = run.text
    if text in TRANSLATIONS:
        run.text = TRANSLATIONS[text]
        return True
    stripped = text.strip()
    if stripped in TRANSLATIONS and stripped != text:
        leading = text[:len(text) - len(text.lstrip())]
        trailing = text[len(text.rstrip()):]
        run.text = leading + TRANSLATIONS[stripped] + trailing
        return True
    return False


def translate_cell_text(cell):
    """Translate table cell text, trying run-level first, then cell-level."""
    for para in cell.text_frame.paragraphs:
        for run in para.runs:
            text = run.text
            if text in TABLE_TRANSLATIONS:
                run.text = TABLE_TRANSLATIONS[text]
            elif text in TRANSLATIONS:
                run.text = TRANSLATIONS[text]


SPLIT_PATTERNS = {
    "Adventure": ("M", "acera"),
    "Total": ("T", "oplam"),
}


def fix_drop_caps(para):
    """Handle split-run drop-cap patterns like 'A'+'dventure' -> 'Macera'."""
    runs = para.runs
    if len(runs) < 2:
        return
    for i in range(len(runs) - 1):
        combined = runs[i].text + runs[i + 1].text
        if combined in SPLIT_PATTERNS:
            first, second = SPLIT_PATTERNS[combined]
            runs[i].text = first
            runs[i + 1].text = second


def process_shape(shape):
    """Recursively process a shape, handling groups, text frames, and tables."""
    if isinstance(shape, GroupShape):
        for child in shape.shapes:
            process_shape(child)

    if shape.has_text_frame:
        for para in shape.text_frame.paragraphs:
            fix_drop_caps(para)
            for run in para.runs:
                translate_run(run)

    if shape.has_table:
        for row in shape.table.rows:
            for cell in row.cells:
                translate_cell_text(cell)


def main():
    prs = Presentation(SRC)

    for slide in prs.slides:
        for shape in slide.shapes:
            process_shape(shape)

    prs.save(DST)
    size_kb = os.path.getsize(DST) / 1024
    print(f"Saved: {DST} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
