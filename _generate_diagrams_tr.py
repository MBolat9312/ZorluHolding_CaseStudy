import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import textwrap
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

def save(fig, name, dpi=200):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  {name} saved")


def make_canvas():
    fig, ax = plt.subplots(figsize=(26, 16))
    ax.set_xlim(0, 26)
    ax.set_ylim(0, 16)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    dark = '#1a1a2e'
    blue_bg = '#e8edf5'
    green_bg = '#e8f5e9'
    red_bg = '#fce4ec'
    grey_bg = '#f5f5f5'

    def box(x, y, w, h, title, lines, bg=grey_bg):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                              facecolor=bg, edgecolor='#888', linewidth=1)
        ax.add_patch(rect)
        ax.plot([x + 0.3, x + w - 0.3], [y + h - 0.65, y + h - 0.65],
                color='#bbb', linewidth=0.5)
        ax.text(x + 0.3, y + h - 0.35, title, fontsize=11, fontweight='bold',
                color=dark, va='top', ha='left')
        ax.text(x + 0.3, y + h - 0.85, lines, fontsize=8.5, color='#222',
                va='top', ha='left', linespacing=1.4)

    cw = 4.9
    gap = 0.2
    ch_top = 6.5
    ch_bot = 5.0
    ch_rev = 3.0

    y_top = 16 - ch_top - 0.5
    y_mid = y_top - ch_bot - gap
    y_bot = y_mid - ch_rev - gap

    box(0, y_top, cw, ch_top, "1. PROBLEM",
        "A. Yayın platformları kullanıcıların\n"
        "rakip uygulamalarda ne yaptığını\n"
        "göremiyor. Netflix, kullanıcıların\n"
        "Disney+'a geçtiğini bilmiyor.\n\n"
        "B. Kullanıcıların izlemeye başlamadan\n"
        "önce ne kadar gezindiğini kimse\n"
        "ölçmüyor — gizli bir arayüz\n"
        "kalite göstergesi.\n\n"
        "C. İçerik yatırımı tahmine dayalı:\n"
        "tüm uygulamalarda hangi türlerin\n"
        "büyüdüğü bilinmiyor.")

    box(cw+gap, y_top, cw, ch_top, "7. ÇÖZÜM",
        '"Vestel İzleyici Analizi"\n\n'
        "Vestel'in TV işletim sistemi\n"
        "30 milyon TV'den internet trafik\n"
        "kalıplarını izliyor. Uygulama\n"
        "işbirliği gerekmiyor.\n\n"
        "Beş ürün:\n"
        "1. Yolculuk Haritaları\n"
        "2. Sürtünme Puanları\n"
        "3. İzleyici Segmentleri\n"
        "4. Talep Tahminleri\n"
        "5. Ham Veri Akışları")

    box(2*(cw+gap), y_top, cw+0.8, ch_top, "5. PAZAR / SEGMENTLER",
        "BİRİNCİL: Yayın platformları\n"
        "(Netflix, Disney+, Amazon,\n"
        "YouTube, HBO, yerel platformlar)\n"
        "Alıcı: içerik strateji yöneticileri\n\n"
        "İKİNCİL: TV işletim sistemi\n"
        "sağlayıcıları (TiVo, Titan OS)\n\n"
        "ÜÇÜNCÜL: TV reklamverenler\n"
        "ve medya alıcıları\n\n"
        "Başlangıç: Türkiye + İngiltere'de\n"
        "2-3 platform. 2. Yıl genişleme.", bg=blue_bg)

    box(3*(cw+gap)+0.8, y_top, cw-0.4, ch_top, "11. TEMEL METRİKLER",
        "Farkındalık:\n"
        "  • Sektör etkinlikleri ve talepler\n\n"
        "Müşteri Kazanımı:\n"
        "  • İmzalanan ortaklar\n"
        "  • Onay veren TV'ler\n\n"
        "Gelir:\n"
        "  • Ortak başına yıllık\n"
        "    sözleşme değeri\n"
        "  • TV başına yıllık €\n\n"
        "Elde Tutma:\n"
        "  • Ortak yenileme oranı")

    box(4*(cw+gap)+0.4, y_top, cw-0.4, ch_top, "3. EKİP",
        "Vestel bünyesinde\n"
        "özel birim (8-12 kişi):\n\n"
        "  • Ürün Müdürü\n"
        "  • 4 veri mühendisi\n"
        "  • 3 veri bilimci\n"
        "  • Gizlilik hukukçusu\n"
        "  • 1-2 B2B satış\n\n"
        "CEO'ya bağlı\n"
        "(donanım ekibine değil)")

    # Row 2
    box(0, y_mid, cw, ch_bot, "2. PAZAR",
        "Toplam pazar: 12 milyar $\n"
        "bağlı TV analitiği\n"
        "2027'ye kadar\n\n"
        "Hedeflenebilir dilim: 2-3 milyar $\n"
        "çapraz platform TV verisi\n\n"
        "1-3. Yıl hedefi: 5-15 milyon €\n"
        "yıllık yinelenen gelir\n"
        "10-15 ortaktan")

    box(cw+gap, y_mid, cw, ch_bot, "8. KANALLAR",
        "• Yayın platformu veri\n"
        "  ekiplerine doğrudan satış\n"
        "• TV donanım anlaşmalarına\n"
        "  dahil edilme\n"
        "• Sektör fuarları\n"
        "• Yayınlanan pazar raporları\n"
        "• TV işletim sistemi\n"
        "  ortaklıkları\n"
        "• Reklam ortaklıkları")

    box(2*(cw+gap), y_mid, cw+0.8, ch_bot, "6. BENZERSİZ DEĞER ÖNERİSİ",
        'Kullanıcıların platformunuza\n'
        'gelmeden ÖNCE ve ayrıldıktan SONRA\n'
        'ne yaptığını gösteren tek ürün.\n\n'
        '"Kullanıcılarınızın gerçek oturma\n'
        'odası, analitik panonuz değil."\n\n'
        'Hiçbir uygulama veri toplamamızı\n'
        'engelleyemez. Tam ölçek (30M TV).\n'
        'İzleyicilerin rakibe geçişini görürüz.', bg=blue_bg)

    box(3*(cw+gap)+0.8, y_mid, cw-0.4, ch_bot, "12. ÇEKİŞ GÜCÜ",
        "Bu veri kapasitesi halihazırda\n"
        "30 milyon TV'ye yerleşik\n"
        "(bugün mevcut).\n\n"
        "Gerçek veriyle kanıtlanmış:\n"
        "tahminler gerçek değerlerin\n"
        "%4,1'i içinde, 6 izleyici\n"
        "segmenti, kayıp belirleyicileri.\n\n"
        "Samsung, LG, Vizio zaten\n"
        "TV verisi satıyor — pazarı\n"
        "doğruluyor.")

    box(4*(cw+gap)+0.4, y_mid, cw-0.4, ch_bot, "4. ZORLAYICI OLAY",
        "Haneler artık 4+ yayın\n"
        "servisine abone.\n\n"
        "TV reklam harcaması 2026'da\n"
        "30 milyar $'ı aşıyor.\n\n"
        "Parola paylaşımı kısıtlamaları\n"
        "abone kaybını artırıyor —\n"
        "elde tutma analitiği talebi\n"
        "hızla yükseliyor.\n\n"
        "Güvenli veri paylaşım\n"
        "teknolojisi artık olgun.")

    # Row 3
    total_w = 5 * cw + 4 * gap + 0.8
    rev_w = total_w * 0.55
    cost_w = total_w - rev_w - gap
    box(0, y_bot, rev_w, ch_rev, "9. GELİR PROJEKSİYONLARI",
        "1. Yıl: 3 ortak × 150.000 € = 450.000 €\n"
        "2. Yıl: 10 ortak × 250.000 € + reklamverenler = 3 milyon €\n"
        "3. Yıl: 20 ortak + reklamverenler + veri odaları = 11 milyon €\n"
        "5. Yıl: 25-30 milyon € yıllık gelir, %75+ kâr marjı", bg=green_bg)

    box(rev_w + gap, y_bot, cost_w, ch_rev, "10. MALİYET PROJEKSİYONLARI",
        "1. Yıl: 1,5 milyon € (10 kişi, bulut, hukuk)  NET: -1,0 milyon €\n"
        "2. Yıl: 2,4 milyon € (15 kişi, + içerik ID)   NET: +0,6 milyon €\n"
        "3. Yıl: 3,3 milyon € (20 kişi, çoklu pazar)   NET: +7-8 milyon €\n"
        "Başabaş: ~10-15 ortak (2. Yıl sonu)", bg=red_bg)

    fig.suptitle("Vestel İzleyici Analizi — Yalın Kanvas", fontsize=16,
                 fontweight='bold', color=dark, y=0.98)
    return fig


def make_network_stack():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')

    dark = '#1a1a2e'

    r1 = FancyBboxPatch((0.3, 0.3), 6.2, 8, boxstyle="round,pad=0.15",
                         facecolor='#e3f2fd', edgecolor='#1565c0', linewidth=1.2)
    ax.add_patch(r1)
    ax.text(3.4, 8.05, "Netflix Uygulaması", fontsize=12, fontweight='bold',
            color='#1565c0', ha='center', va='top')

    r2 = FancyBboxPatch((8.5, 0.3), 7.2, 8, boxstyle="round,pad=0.15",
                         facecolor='#fff3e0', edgecolor='#e65100', linewidth=1.2)
    ax.add_patch(r2)
    ax.text(12.1, 8.05, "Vestel TV OS — Ağ Katmanı", fontsize=12, fontweight='bold',
            color='#e65100', ha='center', va='top')

    events = [
        ("GET api.netflix.com/browse\n(katalog gezinme, ~2KB)",
         "DNS: api.netflix.com\nZaman: 20:15:03\nHacim: 2KB → GEZİNME\nSıklık: 12 istek/dk → KAYDIRMA",
         6.8),
        ("GET cdn-0.nflxvideo.net\n(video akışı, ~800MB)",
         "DNS: cdn-0.nflxvideo.net\nZaman: 20:17:41\nHacim: 800MB → İZLEME\nSıklık: sürekli akış",
         4.8),
        ("Bağlantı kapanıyor",
         "Oturum sonu: 21:55:22\nGezinme: 2dk 38sn\nİzleme: 97dk 22sn",
         2.9),
        ("Disney+ Uygulaması açılıyor\n(3 saniye sonra)",
         "DNS: disney.api.edge...\nZaman: 21:55:25\n→ DOĞRUDAN UYGULAMA GEÇİŞİ",
         1.2),
    ]

    for left, right, y in events:
        ax.text(0.8, y + 0.5, left, fontsize=8.5, color='#333', va='top', ha='left',
                fontfamily='monospace')
        ax.annotate('', xy=(8.5, y + 0.3), xytext=(6.3, y + 0.3),
                    arrowprops=dict(arrowstyle='->', color='#e65100', lw=2))
        ax.text(9.0, y + 0.5, right, fontsize=8.5, color='#333', va='top', ha='left',
                fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#fff8e1',
                          edgecolor='#ffb74d', alpha=0.9))

    fig.suptitle("§1.1 Ağ Düzeyinde Gözlemlenebilirlik: Vestel Çapraz Platform Verisini Nasıl Toplar",
                 fontsize=13, fontweight='bold', color=dark, y=0.98)
    return fig


def make_layer_hierarchy():
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    colors = ['#c8e6c9', '#e1f5fe', '#fff9c4', '#ffccbc']
    labels = [
        ("KATMAN 0: AĞ YIĞINI", "Bugün mevcut, sıfır maliyet",
         ["DNS sorguları → hangi uygulamalar, ne zaman, ne kadar",
          "Trafik hacmi → uygulama başına gezinme ve izleme",
          "Bağlantı zamanlaması → uygulama geçiş sıraları",
          "CDN akış kalıpları → çıkış tespiti, kararlı izleme"]),
        ("KATMAN 1: İŞLETİM SİSTEMİ / BAŞLATICI", "Bugün mevcut, minimum maliyet",
         ["Uygulama açma/kapama olayları → kesin oturum zaman damgaları",
          "Başlatıcı navigasyonu → ana ekranda uygulama öncesi gezinme",
          "Arama sorguları → uygulama seçimi öncesi niyet sinyalleri",
          "HDMI/giriş değiştirme → oyun, kablolu TV, cihazlar"]),
        ("KATMAN 2: ACR", "Gracenote / Samba TV lisansı gerekli",
         ["Ses/video parmak izi → belirli içerik kimliği",
          "Lineer TV eşleştirme → program düzeyinde tanımlama",
          "İçerik meta verisi birleştirme → tür, oyuncu, yayın yılı"]),
        ("KATMAN 3: ORTAK ZENGİNLEŞTİRME", "Müzakere + temiz oda gerekli",
         ["Abone katman verisi → deneme vs ücretli, plan türü",
          "Uygulama içi etkileşim → tam tıklamalar, kaydırma derinliği",
          "Öneri günlükleri → önerilen vs izlenen"]),
    ]

    for i, (title, subtitle, items) in enumerate(labels):
        y = 7.0 - i * 1.75
        rect = FancyBboxPatch((0.3, y - 0.5), 13.4, 1.55, boxstyle="round,pad=0.1",
                              facecolor=colors[i], edgecolor='#777', linewidth=0.8)
        ax.add_patch(rect)
        ax.text(0.6, y + 0.85, title, fontsize=10, fontweight='bold', color='#222')
        ax.text(7.5, y + 0.85, subtitle, fontsize=8.5, fontstyle='italic', color='#555')
        for j, item in enumerate(items):
            ax.text(0.9, y + 0.5 - j * 0.28, f"• {item}", fontsize=8, color='#333')

    ax.annotate("MVP sadece bu\niki katmanla\nbaşlıyor", xy=(13.0, 5.8), fontsize=8.5,
                color='#2e7d32', fontweight='bold', ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#e8f5e9', edgecolor='#4caf50'))
    ax.annotate('', xy=(13.0, 6.5), xytext=(13.0, 6.15),
                arrowprops=dict(arrowstyle='->', color='#4caf50', lw=1.5))
    ax.annotate('', xy=(13.0, 5.0), xytext=(13.0, 5.4),
                arrowprops=dict(arrowstyle='->', color='#4caf50', lw=1.5))

    fig.suptitle("§1.3 Veri Toplama Katman Hiyerarşisi", fontsize=13,
                 fontweight='bold', color='#1a1a2e', y=0.98)
    return fig


def make_user_journey():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')

    events = [
        ("20:15:03", "DNS: api.netflix.com",       "Netflix oturumu başlar",                        '#e3f2fd', '#1565c0'),
        ("20:15:04", "12 API çağrısı / dk",         "Gezinme (hızlı küçük istekler)",               '#e3f2fd', '#1565c0'),
        ("20:17:41", "CDN akışı başlar",            "İzleme (sürekli bant genişliği)",               '#c8e6c9', '#2e7d32'),
        ("20:18:19", "CDN akışı durur (38sn)",      "ÇIK — gezinmeye dönüş",                        '#ffcdd2', '#c62828'),
        ("20:18:45", "CDN akışı #2 (12sn)",         "ÇIK #2 — kısa izleme",                         '#ffcdd2', '#c62828'),
        ("20:19:01", "Bağlantı kapanır",            "Netflix oturumu biter",                         '#e3f2fd', '#1565c0'),
        ("20:19:04", "DNS: disney.api.edge...",     "Disney+ başlar (3sn aralık = geçiş)",           '#f3e5f5', '#6a1b9a'),
        ("20:21:12", "CDN akışı → 94 dk",           "Disney+'ta kararlı izleme",                     '#c8e6c9', '#2e7d32'),
    ]

    spacing = 0.95
    y_start = 8.0
    for i, (time, event, desc, bg, fg) in enumerate(events):
        y = y_start - i * spacing
        ax.text(0.3, y, time, fontsize=9, fontweight='bold', color='#555', fontfamily='monospace',
                va='center')
        rect = FancyBboxPatch((2.0, y - 0.25), 4.2, 0.5, boxstyle="round,pad=0.06",
                              facecolor=bg, edgecolor=fg, linewidth=0.8)
        ax.add_patch(rect)
        ax.text(2.2, y, event, fontsize=8.5, color=fg, fontweight='bold', va='center')
        ax.text(6.6, y, desc, fontsize=8, color='#444', va='center')

    ins_y_top = 8.2
    ins_y_bot = 0.5
    insights_box = FancyBboxPatch((10.0, ins_y_bot), 5.7, ins_y_top - ins_y_bot,
                                  boxstyle="round,pad=0.2",
                                  facecolor='#fff8e1', edgecolor='#f57f17', linewidth=1.5)
    ax.add_patch(insights_box)
    ax.text(10.4, ins_y_top - 0.3, "VESTEL'İN ÇIKARDIĞI İÇGÖRÜLER",
            fontsize=10, fontweight='bold', color='#e65100')
    ax.text(10.4, ins_y_top - 0.7, "(içerik kimliği gerekmez)",
            fontsize=8, fontstyle='italic', color='#888')

    insights = [
        "→ Netflix: 4dk gezinme, 2 çıkış,\n   0 kararlı izleme → ÇIKIŞ",
        "→ Disney+: 2dk gezinme, 0 çıkış,\n   1 kararlı izleme (94 dk)\n   → ELDE TUTULDU",
        "→ Gezinmeden izlemeye sürtünme:\n   Netflix 4dk38sn vs Disney+ 2dk06sn",
        "→ Uygulama geçiş tetikleyicisi:\n   çift çıkış kalıbı",
        "→ Rekabetçi kayıp:\n   Salı prime time,\n   gezinme ağırlıklı kullanıcı",
    ]
    y_ins = ins_y_top - 1.2
    for txt in insights:
        nlines = txt.count('\n') + 1
        ax.text(10.4, y_ins, txt, fontsize=8, color='#333', va='top', linespacing=1.35)
        y_ins -= nlines * 0.35 + 0.5

    fig.suptitle("§2.1 Çapraz Platform Yolculuk Analitiği — Örnek Kullanıcı Oturumu",
                 fontsize=13, fontweight='bold', color='#1a1a2e', y=0.98)
    return fig


def make_collab_model(model_num, title, left_label, right_label, left_items, right_items,
                      center_label=None, center_items=None, result_right=None):
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.5)
    ax.axis('off')

    left_h = max(len(left_items) * 0.35 + 0.8, 2.0)
    right_h = max(len(right_items) * 0.35 + 0.8, 2.0)
    box_h = max(left_h, right_h)
    box_y = 6.0 - box_h

    rect_l = FancyBboxPatch((0.3, box_y), 4.0, box_h, boxstyle="round,pad=0.12",
                             facecolor='#e3f2fd', edgecolor='#1565c0', linewidth=1.2)
    ax.add_patch(rect_l)
    ax.text(2.3, box_y + box_h - 0.25, left_label, fontsize=11, fontweight='bold',
            color='#1565c0', ha='center')
    for i, item in enumerate(left_items):
        ax.text(0.6, box_y + box_h - 0.7 - i * 0.35, f"• {item}",
                fontsize=8, color='#333')

    rect_r = FancyBboxPatch((8.7, box_y), 4.0, box_h, boxstyle="round,pad=0.12",
                             facecolor='#fce4ec', edgecolor='#c62828', linewidth=1.2)
    ax.add_patch(rect_r)
    ax.text(10.7, box_y + box_h - 0.25, right_label, fontsize=11, fontweight='bold',
            color='#c62828', ha='center')
    for i, item in enumerate(right_items):
        ax.text(9.0, box_y + box_h - 0.7 - i * 0.35, f"• {item}",
                fontsize=8, color='#333')

    mid_y = box_y + box_h / 2

    if center_label:
        ch = max(len(center_items or []) * 0.38 + 0.8, 2.5)
        rect_c = FancyBboxPatch((4.8, mid_y - ch/2), 3.4, ch, boxstyle="round,pad=0.12",
                                 facecolor='#f5f5f5', edgecolor='#666', linewidth=1.2)
        ax.add_patch(rect_c)
        ax.text(6.5, mid_y + ch/2 - 0.25, center_label, fontsize=10, fontweight='bold',
                color='#333', ha='center')
        for i, item in enumerate(center_items or []):
            ax.text(5.1, mid_y + ch/2 - 0.65 - i * 0.38, item, fontsize=7.5, color='#444')
        ax.annotate('', xy=(4.8, mid_y), xytext=(4.3, mid_y),
                    arrowprops=dict(arrowstyle='->', color='#1565c0', lw=2))
        ax.annotate('', xy=(8.2, mid_y), xytext=(8.7, mid_y),
                    arrowprops=dict(arrowstyle='->', color='#c62828', lw=2))
    else:
        ax.annotate('', xy=(8.7, mid_y), xytext=(4.3, mid_y),
                    arrowprops=dict(arrowstyle='->', color='#666', lw=2))
        ax.text(6.5, mid_y + 0.3, "Pano / Rapor", fontsize=9, ha='center',
                color='#666', fontstyle='italic')

    if result_right:
        res_h = len(result_right) * 0.32 + 0.5
        rect_res = FancyBboxPatch((4.5, 0.3), 8.2, res_h, boxstyle="round,pad=0.12",
                                   facecolor='#fff8e1', edgecolor='#f57f17', linewidth=1)
        ax.add_patch(rect_res)
        ax.text(4.8, 0.3 + res_h - 0.2, "Ortağın elde ettiği:",
                fontsize=9, fontweight='bold', color='#e65100')
        for i, item in enumerate(result_right):
            ax.text(4.8, 0.3 + res_h - 0.55 - i * 0.32, f"• {item}",
                    fontsize=7.5, color='#333')

    fig.suptitle(title, fontsize=11, fontweight='bold', color='#1a1a2e', y=0.98)
    return fig


print("Türkçe yalın kanvas diyagramları oluşturuluyor...")

save(make_canvas(), "lean_canvas_diagram_tr.png")
save(make_network_stack(), "network_stack_diagram_tr.png")
save(make_layer_hierarchy(), "layer_hierarchy_diagram_tr.png")
save(make_user_journey(), "user_journey_diagram_tr.png")

save(make_collab_model(
    1, "§3.1 Model 1: Toplu Pazar Analizi (Eşleştirme Gerekmez)",
    "VESTEL", "NETFLIX",
    ["30M TV'nin izleme verisi", "Toplu analiz", "Bireysel kullanıcı tanımlanmaz"],
    ["Veri katkısı gerekmez", "İçerik ekibi içgörüleri kullanır", "Strateji kararları"],
    result_right=[
        "Aksiyon izleme payı %41'den %33'e düştü (çeyreklik)",
        "Fantastik yarı ömrü 1,9 hafta vs pazar genelinde 2,3 hafta",
        "Aile gezinmeden izlemeye: 6,1 dk vs Disney+'ta 2,3 dk",
    ]
), "collab_model1_diagram_tr.png")

save(make_collab_model(
    2, "§3.2 Model 2: Cihaz Düzeyinde Eşleştirmeli Temiz Oda",
    "VESTEL", "NETFLIX",
    ["hash(cihaz_id)", "Çapraz platform izleme", "davranış verisi"],
    ["hash(cihaz_id)", "Abone verisi", "(plan, süre, kayıp)"],
    center_label="TEMİZ ODA",
    center_items=["Snowflake / AWS", "hash(cihaz_id) üzerinden", "şifreli birleştirme", "Taraflar birbirinin", "ham kaydını görmez"],
    result_right=[
        "Kaybedilen abonelerin uygulama geçişi 2,1x fazla",
        "'Standart' plan: zamanın %40'ı vs 'Premium' %62",
        "'İlk 10' bildirimi → geçiş oranında 0,8x düşüş",
    ]
), "collab_model2_diagram_tr.png")

save(make_collab_model(
    3, "§3.3 Model 3: Kohort Düzeyinde Segment Aktivasyonu",
    "VESTEL", "NETFLIX / REKLAMVEREN",
    ["Davranışsal kümeleme", "Çapraz platform verisi", "İzleyici segmentleri oluşturma"],
    ["Kohortları elde tutma", "kampanyaları veya reklam", "yerleşimleriyle hedefle"],
    result_right=[
        '"Kayıp riski: Aksiyon" — n=142K hane',
        '"İçerik sürtünmesi: Aile" — ortalamanın üstünde çıkış',
        '"Yüksek YDÖ, düşük etkileşim" — azalan kullanım',
        "Sadece hash cihaz ID + etiket (davranış verisi yok)",
    ]
), "collab_model3_diagram_tr.png")

print("Tüm Türkçe yalın kanvas diyagramları oluşturuldu.\n")
