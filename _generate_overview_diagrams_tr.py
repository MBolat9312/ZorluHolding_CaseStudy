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


def make_doc_structure():
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.5)
    ax.axis('off')

    parts = [
        ("Bölüm I", "Veri Boru Hattı", "Kısımlar 2-4",
         "Veri temizleme,\nözellik mühendisliği,\nkullanıcı kümeleme",
         '#c8e6c9', '#2e7d32'),
        ("Bölüm II", "Keşifsel Analiz", "Kısımlar 5-10",
         "Süre, tamamlama oranı,\ntür kuralları, kayıp ve elde tutma,\nevrim, YDÖ, yaşam döngüsü",
         '#e3f2fd', '#1565c0'),
        ("Bölüm III", "Görev Çıktıları", "Kısımlar 11-12",
         "11. Öneri motoru\n    (6 blok, 21 alt kısım)\n12. İçerik ekonomisi\n    ve tahminleme (9 alt kısım)",
         '#fff3e0', '#e65100'),
        ("Bölüm IV", "Ek", "Kısımlar 13-14",
         "Çıktı dosyası envanteri,\ntekrarlanabilirlik kılavuzu",
         '#f3e5f5', '#6a1b9a'),
    ]

    bw = 3.2
    gap = 0.25
    x_start = 0.3

    for i, (part, title, sections, desc, bg, fg) in enumerate(parts):
        x = x_start + i * (bw + gap)
        rect = FancyBboxPatch((x, 0.4), bw, 4.5, boxstyle="round,pad=0.15",
                              facecolor=bg, edgecolor=fg, linewidth=1.5)
        ax.add_patch(rect)

        ax.text(x + bw/2, 4.6, part, fontsize=12, fontweight='bold', color=fg,
                ha='center', va='top')
        ax.text(x + bw/2, 4.2, title, fontsize=10, fontweight='bold', color='#222',
                ha='center', va='top')
        ax.text(x + bw/2, 3.75, sections, fontsize=8.5, color='#555',
                ha='center', va='top', fontstyle='italic')

        ax.plot([x + 0.4, x + bw - 0.4], [3.45, 3.45], color=fg, linewidth=0.6, alpha=0.4)

        ax.text(x + bw/2, 3.2, desc, fontsize=8.5, color='#333',
                ha='center', va='top', linespacing=1.45)

        if i < 3:
            ax.annotate('', xy=(x + bw + 0.03, 2.8), xytext=(x + bw + gap - 0.03, 2.8),
                        arrowprops=dict(arrowstyle='<-', color='#888', lw=1.5))

    fig.suptitle("Belge Yapısı", fontsize=14, fontweight='bold',
                 color='#1a1a2e', y=0.99)
    return fig


def make_reproducibility():
    fig, ax = plt.subplots(figsize=(16, 8.5))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.5)
    ax.axis('off')

    groups = [
        ("Bölüm I\nVeri Boru Hattı\n(Kısımlar 2-4)", '#c8e6c9', '#2e7d32', [
            ("run_pipeline.py", "Temizleme, özellikler, kümeleme"),
            ("data_cleaning.py", "Aşama 1: Veri temizleme"),
            ("feature_engineering.py", "Aşama 2: Özellik mühendisliği"),
            ("user_clustering.py", "Aşama 3: Kullanıcı kümeleme"),
        ]),
        ("Bölüm II\nKeşifsel Analiz\n(Kısımlar 5-10)", '#e3f2fd', '#1565c0', [
            ("duration_analysis.py", "Kısım 5: Süre"),
            ("return_analysis.py", "Kısım 6: Tamamlama oranı"),
            ("enrich_profiles.py", "Kısım 4.4: Profil zenginleştirme"),
            ("genre_association.py", "Kısım 7: Tür kuralları"),
            ("advanced_analysis.py", "Kısımlar 8-10: Kayıp, YDÖ"),
        ]),
        ("Bölüm III-A\nÖneri\n(Kısım 11)", '#fff3e0', '#e65100', [
            ("recommendation_engine.py", "Ana motor"),
            ("recommendation_lenskit.py", "LensKit karşılaştırma"),
            ("ablation_study.py", "Sinyal ablasyonu"),
            ("bottom_up_analysis.py", "Boşluk analizi"),
            ("catalog_aware_eval.py", "Katalog-bilinçli değerlendirme"),
            ("_browsing_*.py", "Gezinme hunisi (3 betik)"),
            ("data_enrichment.py", "Etiket genom zenginleştirme"),
            ("sentiment_inference.py", "Duygu çıkarımı"),
        ]),
        ("Bölüm III-B\nTahminleme\n(Kısım 12)", '#fce4ec', '#c62828', [
            ("content_forecast.py", "Aylık modeller"),
            ("content_forecast_weekly.py", "Haftalık modeller + A/B"),
            ("genre_combo_analysis.py", "Tür kombo analizi + elde tutma"),
        ]),
    ]

    x_positions = [0.3, 4.1, 7.9, 12.8]
    widths = [3.5, 3.5, 4.6, 3.0]

    max_scripts = max(len(g[3]) for g in groups)
    script_h = 0.7
    group_h = 7.5

    for gi, (title, bg, fg, scripts) in enumerate(groups):
        x = x_positions[gi]
        w = widths[gi]

        rect = FancyBboxPatch((x, 0.5), w, group_h, boxstyle="round,pad=0.12",
                              facecolor=bg, edgecolor=fg, linewidth=1.5, alpha=0.4)
        ax.add_patch(rect)

        ax.text(x + w/2, 7.7, title, fontsize=9, fontweight='bold', color=fg,
                ha='center', va='top', linespacing=1.3)

        y_start = 6.5
        spacing = min(script_h, (y_start - 0.8) / max(len(scripts), 1))

        for si, (script, desc) in enumerate(scripts):
            y = y_start - si * spacing
            srect = FancyBboxPatch((x + 0.15, y - 0.15), w - 0.3, spacing * 0.85,
                                   boxstyle="round,pad=0.05",
                                   facecolor='white', edgecolor=fg, linewidth=0.6, alpha=0.9)
            ax.add_patch(srect)
            ax.text(x + 0.3, y + spacing * 0.3, script, fontsize=7, fontweight='bold',
                    color=fg, va='center', fontfamily='monospace')
            ax.text(x + 0.3, y - spacing * 0.05, desc, fontsize=6.5, color='#444', va='center')

        if gi < 3:
            ax.annotate('', xy=(x + w + 0.05, 4.0), xytext=(x_positions[gi+1] - 0.05, 4.0),
                        arrowprops=dict(arrowstyle='<-', color='#888', lw=1.5))

    ax.text(8, 0.2,
            "Bağımlılıklar: pandas, numpy, scikit-learn, scipy, statsmodels, "
            "prophet, matplotlib, seaborn, mlxtend, xgboost, lenskit",
            fontsize=7.5, color='#555', ha='center', fontstyle='italic')

    fig.suptitle("Tekrarlanabilirlik: Betik Çalıştırma Sırası", fontsize=14,
                 fontweight='bold', color='#1a1a2e', y=0.99)
    return fig


print("Türkçe genel bakış diyagramları oluşturuluyor...")
save(make_doc_structure(), "doc_structure_diagram_tr.png")
save(make_reproducibility(), "reproducibility_diagram_tr.png")
print("Tamamlandı.\n")
