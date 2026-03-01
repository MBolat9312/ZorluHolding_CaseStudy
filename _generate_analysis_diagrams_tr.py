import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

def save(fig, name, dpi=200):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  {name} saved")


def make_pipeline():
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis('off')

    steps = [
        (7, 6.2, "Ham CSV  (671.736 satır)", '#e3f2fd', 5, 0.6),
        (7, 5.0, "Aşama 1 — Veri Temizleme  →  650.002 satır", '#c8e6c9', 7, 0.6),
        (7, 3.8, "Aşama 2 — Özellik Mühendisliği  →  154.388 kullanıcı × 59 özellik", '#fff9c4', 10, 0.6),
        (7, 2.6, "Aşama 3 — Kullanıcı Kümeleme  →  İki katmanlı segmentasyon (7 segment: 1 sıradan + 6 tercih bazlı)", '#f3e5f5', 12, 0.6),
    ]

    for x, y, label, color, w, h in steps:
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.1",
                              facecolor=color, edgecolor='#555', linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=9.5, fontweight='bold', color='#222',
                ha='center', va='center')

    for i in range(3):
        ax.annotate('', xy=(7, steps[i+1][1] + 0.3), xytext=(7, steps[i][1] - 0.3),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    branches = [
        (4.5, 1.0, "Görev 1.1 — Öneri Motoru\n(dört katmanlı karma mimari)\nHR@10 = %8,60 genel, %18,60 dönen", '#e3f2fd'),
        (10, 1.0, "Görev 1.2 — İçerik Tahmini\n(aylık + haftalık + tür kombo analizi)\nEn İyi MAPE = %4,1 genel (XGBoost haftalık)", '#fff3e0'),
    ]
    for x, y, label, color in branches:
        rect = FancyBboxPatch((x - 3, y - 0.5), 6, 1.0, boxstyle="round,pad=0.1",
                              facecolor=color, edgecolor='#555', linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=8, color='#222', ha='center', va='center', linespacing=1.3)

    ax.annotate('', xy=(4.5, 1.5), xytext=(5.5, 2.0),
                arrowprops=dict(arrowstyle='->', color='#1565c0', lw=1.5))
    ax.annotate('', xy=(10, 1.5), xytext=(9, 2.0),
                arrowprops=dict(arrowstyle='->', color='#e65100', lw=1.5))

    fig.suptitle("Analiz Boru Hattı Genel Görünümü", fontsize=14, fontweight='bold',
                 color='#1a1a2e', y=0.98)
    return fig


def make_clustering_tree():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')

    def rbox(x, y, w, h, label, color, fontsize=8):
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.08",
                              facecolor=color, edgecolor='#555', linewidth=1)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=fontsize, color='#222', ha='center', va='center',
                fontweight='bold', linespacing=1.3)

    rbox(6, 5.3, 5, 0.6, "Tüm Kullanıcılar (154.388)", '#e3f2fd', 10)

    rbox(6, 4.2, 7, 0.5, "Katman 1: Deterministik Etkileşim Ayrımı (izleme_oranı eşiği 0,30)",
         '#f5f5f5', 8)
    ax.annotate('', xy=(6, 4.45), xytext=(6, 5.0),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    rbox(3, 3.0, 3.8, 0.7, "Sıradan / Çıkışçılar\n(izleme_oranı < 0,30)\n→ Küme -1", '#ffcdd2', 8)
    rbox(9, 3.0, 3.5, 0.6, "Aktif Kullanıcılar\n(izleme_oranı ≥ 0,30)", '#c8e6c9', 8)

    ax.annotate('', xy=(3, 3.35), xytext=(4.5, 3.95),
                arrowprops=dict(arrowstyle='->', color='#c62828', lw=1.5))
    ax.annotate('', xy=(9, 3.3), xytext=(7.5, 3.95),
                arrowprops=dict(arrowstyle='->', color='#2e7d32', lw=1.5))

    rbox(9, 1.9, 5, 0.5, "Katman 2: Tercih Özelliklerinde K-Means", '#fff9c4', 8)
    ax.annotate('', xy=(9, 2.15), xytext=(9, 2.7),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    colors_cl = ['#bbdefb', '#c8e6c9', '#fff9c4', '#ffccbc', '#e1bee7', '#b2dfdb']
    cluster_x_start = 6.5
    for i in range(6):
        x = cluster_x_start + i * 1.0
        rbox(x, 0.9, 0.8, 0.5, f"K{i}", colors_cl[i], 9)
        ax.annotate('', xy=(x, 1.15), xytext=(x, 1.65),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1))

    fig.suptitle("İki Katmanlı Kullanıcı Segmentasyonu", fontsize=13, fontweight='bold',
                 color='#1a1a2e', y=0.98)
    return fig


def make_rec_flow():
    fig, ax = plt.subplots(figsize=(15, 10))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 10)
    ax.axis('off')

    def rbox(x, y, w, h, label, color, fontsize=8):
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.1",
                              facecolor=color, edgecolor='#555', linewidth=1)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=fontsize, color='#222', ha='center', va='center',
                linespacing=1.35)

    rbox(7.5, 9.3, 4, 0.6, "Kullanıcı Gelir", '#e3f2fd', 11)

    rbox(7.5, 8.0, 12, 0.8,
         "Tüm geçerli katmanlardan adayları topla:\n"
         "Katman 1a (ImplicitMF)  |  Katman 1b (Kullanıcı CF)  |  Katman 2 (İçerik)  |  Katman 3 (Popülerlik)",
         '#f5f5f5', 8.5)
    ax.annotate('', xy=(7.5, 8.4), xytext=(7.5, 9.0),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    rbox(7.5, 6.8, 6, 0.55, "Yönlendirme: CF sinyali mevcut mu?", '#fff9c4', 10)
    ax.annotate('', xy=(7.5, 7.07), xytext=(7.5, 7.6),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    rbox(3, 5.5, 5, 0.8,
         "EVET (~testin %5'i) — CF Yolu\n"
         "Derinlik-uyumlu ağırlıklı karışım\n"
         "K1a + K1b + K2 + K3",
         '#c8e6c9', 8)
    ax.annotate('', xy=(3, 5.9), xytext=(5.5, 6.53),
                arrowprops=dict(arrowstyle='->', color='#2e7d32', lw=1.5))
    ax.text(4.5, 6.6, "EVET", fontsize=9, color='#2e7d32', fontweight='bold')

    rbox(11, 5.5, 6, 0.8,
         "HAYIR (~testin %95'i) — Meta-Sıralama Yolu\n"
         "Aşağıda iki aşamalı süreç",
         '#ffccbc', 8)
    ax.annotate('', xy=(11, 5.9), xytext=(9.5, 6.53),
                arrowprops=dict(arrowstyle='->', color='#e65100', lw=1.5))
    ax.text(10, 6.6, "HAYIR", fontsize=9, color='#e65100', fontweight='bold')

    rbox(11, 3.8, 6.5, 1.1,
         "AŞAMA 1 — Tür Adaylığı\n"
         "Her ~20 tür için: K2+K3'ten ilk 10'u al\n"
         "Normalleştirilmiş & ağırlıklı (K2: 0,6, K3: 0,4)\n"
         "Sonuç: ~200 çeşitli aday",
         '#fff3e0', 7.5)
    ax.annotate('', xy=(11, 4.35), xytext=(11, 5.1),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    rbox(11, 2.0, 6.5, 1.5,
         "AŞAMA 2 — Meta-Sıralama\n"
         "Her adayı dört sinyalle puanla:\n"
         "  Tür yakınlığı (%30)  |  Tür içi sıra (%20)\n"
         "  Katman puanı (%40)  |  Tazelik (%10)\n"
         "Açgözlü MMR seçimi (λ=0,08)\n"
         "Soğuk başlangıç: %88 katman-puanı + YR slot garantisi",
         '#fce4ec', 7.5)
    ax.annotate('', xy=(11, 2.75), xytext=(11, 3.25),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    rbox(7.5, 0.5, 5, 0.6, "Çıktı: İlk 10 Öneri", '#e8f5e9', 10)
    ax.annotate('', xy=(6, 0.8), xytext=(3, 5.1),
                arrowprops=dict(arrowstyle='->', color='#2e7d32', lw=1.2, linestyle='--'))
    ax.annotate('', xy=(9, 0.8), xytext=(11, 1.25),
                arrowprops=dict(arrowstyle='->', color='#e65100', lw=1.2, linestyle='--'))

    fig.suptitle("Öneri Motoru — Karma Mimari Akışı",
                 fontsize=13, fontweight='bold', color='#1a1a2e', y=0.99)
    return fig


print("Türkçe analiz diyagramları oluşturuluyor...")
save(make_pipeline(), "pipeline_overview_diagram_tr.png")
save(make_clustering_tree(), "clustering_tree_diagram_tr.png")
save(make_rec_flow(), "rec_architecture_diagram_tr.png")
print("Tüm Türkçe analiz diyagramları oluşturuldu.\n")
