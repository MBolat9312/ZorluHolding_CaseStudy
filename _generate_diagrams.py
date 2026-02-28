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


# ═══════════════════════════════════════════════════════════════
# 1. LEAN CANVAS — much larger figure, bigger fonts
# ═══════════════════════════════════════════════════════════════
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
        "A. Streaming platforms can't see\n"
        "what users do on rival apps.\n"
        "Netflix doesn't know users\n"
        "leave for Disney+.\n\n"
        "B. Nobody measures how long users\n"
        "browse before watching — a hidden\n"
        "measure of interface quality.\n\n"
        "C. Content investment is guesswork:\n"
        "no view of what genres are\n"
        "growing across all apps.")

    box(cw+gap, y_top, cw, ch_top, "7. SOLUTION",
        '"Vestel Audience Intelligence"\n\n'
        "Vestel's TV operating system\n"
        "monitors internet traffic patterns\n"
        "from 30 million TVs. No app\n"
        "cooperation needed.\n\n"
        "Five products:\n"
        "1. Journey Maps\n"
        "2. Friction Scores\n"
        "3. Viewer Segments\n"
        "4. Demand Forecasts\n"
        "5. Raw Data Feeds")

    box(2*(cw+gap), y_top, cw+0.8, ch_top, "5. MARKET / SEGMENTS",
        "PRIMARY: Streaming platforms\n"
        "(Netflix, Disney+, Amazon,\n"
        "YouTube, HBO, local platforms)\n"
        "Buyer: content strategy leads\n\n"
        "SECONDARY: TV operating system\n"
        "providers (TiVo, Titan OS)\n\n"
        "TERTIARY: TV advertisers\n"
        "& media buyers\n\n"
        "Start: 2-3 platforms in\n"
        "Turkey + UK. Expand Year 2.", bg=blue_bg)

    box(3*(cw+gap)+0.8, y_top, cw-0.4, ch_top, "11. KEY METRICS",
        "Awareness:\n"
        "  • Industry events & inquiries\n\n"
        "Acquisition:\n"
        "  • Partners signed\n"
        "  • TVs opted in\n\n"
        "Revenue:\n"
        "  • Annual contract value\n"
        "    per partner\n"
        "  • € per TV per year\n\n"
        "Retention:\n"
        "  • Partner renewal rate")

    box(4*(cw+gap)+0.4, y_top, cw-0.4, ch_top, "3. TEAM",
        "Dedicated unit within\n"
        "Vestel (8-12 people):\n\n"
        "  • Head of Product\n"
        "  • 4 data engineers\n"
        "  • 3 data scientists\n"
        "  • Privacy lawyer\n"
        "  • 1-2 B2B sales\n\n"
        "Reports to CEO\n"
        "(not hardware team)")

    # Row 2
    box(0, y_mid, cw, ch_bot, "2. MARKET",
        "Total market: $12B\n"
        "connected-TV analytics\n"
        "by 2027\n\n"
        "Addressable slice: $2-3B\n"
        "cross-platform TV data\n\n"
        "Year 1-3 target: €5-15M\n"
        "annual recurring revenue\n"
        "from 10-15 partners")

    box(cw+gap, y_mid, cw, ch_bot, "8. CHANNELS",
        "• Direct sales to streaming\n"
        "  platform data teams\n"
        "• Bundled with TV hardware\n"
        "  deals\n"
        "• Industry trade shows\n"
        "• Published market reports\n"
        "• TV operating system\n"
        "  partnerships\n"
        "• Advertising partnerships")

    box(2*(cw+gap), y_mid, cw+0.8, ch_bot, "6. UNIQUE VALUE PROP",
        'The only product showing what users\n'
        'do BEFORE arriving and AFTER leaving\n'
        'your platform.\n\n'
        '"Your users\' real living room,\n'
        'not your analytics dashboard."\n\n'
        'No app can block our data collection.\n'
        'Full scale (30M TVs), not samples.\n'
        'We see when viewers switch to rivals.', bg=blue_bg)

    box(3*(cw+gap)+0.8, y_mid, cw-0.4, ch_bot, "12. TRACTION",
        "30 million TVs already\n"
        "deployed with this data\n"
        "capability built in (today).\n\n"
        "Proven with real data:\n"
        "forecasts within 4.1% of\n"
        "actuals, 6 viewer segments,\n"
        "churn predictors identified.\n\n"
        "Samsung, LG, Vizio already\n"
        "sell TV data — validates\n"
        "the market.")

    box(4*(cw+gap)+0.4, y_mid, cw-0.4, ch_bot, "4. COMPELLING EVENT",
        "Households now subscribe to\n"
        "4+ streaming services.\n\n"
        "TV advertising spend exceeds\n"
        "$30B in 2026.\n\n"
        "Password-sharing crackdowns\n"
        "increase subscriber churn —\n"
        "retention analytics demand\n"
        "is surging.\n\n"
        "Secure data-sharing\n"
        "technology now mature.")

    # Row 3
    total_w = 5 * cw + 4 * gap + 0.8
    rev_w = total_w * 0.55
    cost_w = total_w - rev_w - gap
    box(0, y_bot, rev_w, ch_rev, "9. REVENUE PROJECTIONS",
        "Year 1: 3 partners × €150K = €450K\n"
        "Year 2: 10 partners × €250K + advertisers = €3M\n"
        "Year 3: 20 partners + advertisers + data rooms = €11M\n"
        "Year 5: €25-30M annual revenue at 75%+ margin", bg=green_bg)

    box(rev_w + gap, y_bot, cost_w, ch_rev, "10. COST PROJECTIONS",
        "Year 1: €1.5M (10 people, cloud, legal)  NET: -€1.0M\n"
        "Year 2: €2.4M (15 people, + content ID)  NET: +€0.6M\n"
        "Year 3: €3.3M (20 people, multi-market)  NET: +€7-8M\n"
        "Break-even: ~10-15 partners (end of Year 2)", bg=red_bg)

    fig.suptitle("Vestel Audience Intelligence — Lean Canvas", fontsize=16,
                 fontweight='bold', color=dark, y=0.98)
    return fig


# ═══════════════════════════════════════════════════════════════
# 2. NETWORK STACK — taller figure, better spacing
# ═══════════════════════════════════════════════════════════════
def make_network_stack():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')

    dark = '#1a1a2e'

    r1 = FancyBboxPatch((0.3, 0.3), 6.2, 8, boxstyle="round,pad=0.15",
                         facecolor='#e3f2fd', edgecolor='#1565c0', linewidth=1.2)
    ax.add_patch(r1)
    ax.text(3.4, 8.05, "Netflix App", fontsize=12, fontweight='bold',
            color='#1565c0', ha='center', va='top')

    r2 = FancyBboxPatch((8.5, 0.3), 7.2, 8, boxstyle="round,pad=0.15",
                         facecolor='#fff3e0', edgecolor='#e65100', linewidth=1.2)
    ax.add_patch(r2)
    ax.text(12.1, 8.05, "Vestel TV OS — Network Layer", fontsize=12, fontweight='bold',
            color='#e65100', ha='center', va='top')

    events = [
        ("GET api.netflix.com/browse\n(catalog browsing, ~2KB)",
         "DNS: api.netflix.com\nTiming: 20:15:03\nVolume: 2KB → BROWSING\nFreq: 12 req/min → SCROLLING",
         6.8),
        ("GET cdn-0.nflxvideo.net\n(video stream, ~800MB)",
         "DNS: cdn-0.nflxvideo.net\nTiming: 20:17:41\nVolume: 800MB → WATCHING\nFreq: sustained stream",
         4.8),
        ("Connection closes",
         "Session end: 21:55:22\nBrowse: 2m 38s\nWatch: 97m 22s",
         2.9),
        ("Disney+ App opens\n(3 seconds later)",
         "DNS: disney.api.edge...\nTiming: 21:55:25\n→ DIRECT APP SWITCH",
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

    fig.suptitle("§1.1 Network-Level Observability: How Vestel Captures Cross-Platform Data",
                 fontsize=13, fontweight='bold', color=dark, y=0.98)
    return fig


# ═══════════════════════════════════════════════════════════════
# 3. DATA LAYER HIERARCHY — more vertical space per layer
# ═══════════════════════════════════════════════════════════════
def make_layer_hierarchy():
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    colors = ['#c8e6c9', '#e1f5fe', '#fff9c4', '#ffccbc']
    labels = [
        ("LAYER 0: NETWORK STACK", "Available today, zero cost",
         ["DNS queries → which apps, when, how long",
          "Traffic volume → browse vs watch per app",
          "Connection timing → app-switching sequences",
          "CDN flow patterns → bounce detection, committed viewing"]),
        ("LAYER 1: OS / LAUNCHER", "Available today, minimal cost",
         ["App open/close events → precise session timestamps",
          "Launcher navigation → pre-app browsing on home screen",
          "Search queries → intent signals before app selection",
          "HDMI/input switching → gaming, cable TV, devices"]),
        ("LAYER 2: ACR", "Requires Gracenote / Samba TV license",
         ["Audio/video fingerprinting → specific content ID",
          "Linear TV matching → program-level identification",
          "Content metadata join → genre, cast, release year"]),
        ("LAYER 3: PARTNER ENRICHMENT", "Requires negotiation + clean room",
         ["Subscriber tier data → trial vs paid, plan type",
          "In-app engagement → exact clicks, scroll depth",
          "Recommendation logs → what was rec'd vs watched"]),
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

    ax.annotate("MVP launches\nwith these\ntwo layers only", xy=(13.0, 5.8), fontsize=8.5,
                color='#2e7d32', fontweight='bold', ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#e8f5e9', edgecolor='#4caf50'))
    ax.annotate('', xy=(13.0, 6.5), xytext=(13.0, 6.15),
                arrowprops=dict(arrowstyle='->', color='#4caf50', lw=1.5))
    ax.annotate('', xy=(13.0, 5.0), xytext=(13.0, 5.4),
                arrowprops=dict(arrowstyle='->', color='#4caf50', lw=1.5))

    fig.suptitle("§1.3 Data Collection Layer Hierarchy", fontsize=13,
                 fontweight='bold', color='#1a1a2e', y=0.98)
    return fig


# ═══════════════════════════════════════════════════════════════
# 4. USER JOURNEY — taller, wider spacing, text inside boxes
# ═══════════════════════════════════════════════════════════════
def make_user_journey():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')

    events = [
        ("20:15:03", "DNS: api.netflix.com",       "Netflix session starts",                       '#e3f2fd', '#1565c0'),
        ("20:15:04", "12 API calls / min",          "Browsing (rapid small requests)",              '#e3f2fd', '#1565c0'),
        ("20:17:41", "CDN stream begins",           "Watching (sustained bandwidth)",               '#c8e6c9', '#2e7d32'),
        ("20:18:19", "CDN stream stops (38s)",      "BOUNCE — back to browsing",                   '#ffcdd2', '#c62828'),
        ("20:18:45", "CDN stream #2 (12s)",         "BOUNCE #2 — short watch",                     '#ffcdd2', '#c62828'),
        ("20:19:01", "Connection closes",           "Netflix session ends",                         '#e3f2fd', '#1565c0'),
        ("20:19:04", "DNS: disney.api.edge...",     "Disney+ starts (3s gap = switch)",             '#f3e5f5', '#6a1b9a'),
        ("20:21:12", "CDN stream → 94 min",         "Committed viewing on Disney+",                '#c8e6c9', '#2e7d32'),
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
    ax.text(10.4, ins_y_top - 0.3, "VESTEL'S DERIVED INSIGHTS",
            fontsize=10, fontweight='bold', color='#e65100')
    ax.text(10.4, ins_y_top - 0.7, "(no content ID needed)",
            fontsize=8, fontstyle='italic', color='#888')

    insights = [
        "→ Netflix: 4m browse, 2 bounces,\n   0 committed views → EXIT",
        "→ Disney+: 2m browse, 0 bounces,\n   1 committed view (94 min)\n   → RETAINED",
        "→ Browse-to-watch friction:\n   Netflix 4m38s vs Disney+ 2m06s",
        "→ App switch trigger:\n   double-bounce pattern",
        "→ Competitive loss:\n   Tuesday primetime,\n   browsing-heavy user",
    ]
    y_ins = ins_y_top - 1.2
    for txt in insights:
        nlines = txt.count('\n') + 1
        ax.text(10.4, y_ins, txt, fontsize=8, color='#333', va='top', linespacing=1.35)
        y_ins -= nlines * 0.35 + 0.5

    fig.suptitle("§2.1 Cross-Platform Journey Analytics — Example User Session",
                 fontsize=13, fontweight='bold', color='#1a1a2e', y=0.98)
    return fig


# ═══════════════════════════════════════════════════════════════
# 5-7. COLLABORATION MODELS — bigger, better spacing
# ═══════════════════════════════════════════════════════════════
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
        ax.text(6.5, mid_y + 0.3, "Dashboard / Report", fontsize=9, ha='center',
                color='#666', fontstyle='italic')

    if result_right:
        res_h = len(result_right) * 0.32 + 0.5
        rect_res = FancyBboxPatch((4.5, 0.3), 8.2, res_h, boxstyle="round,pad=0.12",
                                   facecolor='#fff8e1', edgecolor='#f57f17', linewidth=1)
        ax.add_patch(rect_res)
        ax.text(4.8, 0.3 + res_h - 0.2, "What the partner gets:",
                fontsize=9, fontweight='bold', color='#e65100')
        for i, item in enumerate(result_right):
            ax.text(4.8, 0.3 + res_h - 0.55 - i * 0.32, f"• {item}",
                    fontsize=7.5, color='#333')

    fig.suptitle(title, fontsize=11, fontweight='bold', color='#1a1a2e', y=0.98)
    return fig


# ═══════════════════════════════════════════════════════════════
# GENERATE ALL
# ═══════════════════════════════════════════════════════════════
print("Generating lean canvas diagrams...")

save(make_canvas(), "lean_canvas_diagram.png")
save(make_network_stack(), "network_stack_diagram.png")
save(make_layer_hierarchy(), "layer_hierarchy_diagram.png")
save(make_user_journey(), "user_journey_diagram.png")

save(make_collab_model(
    1, "§3.1 Model 1: Aggregate Market Intelligence (No Matching Required)",
    "VESTEL", "NETFLIX",
    ["30M TVs' viewing data", "Aggregate analysis", "No individual user identified"],
    ["No data contribution needed", "Content team uses insights", "Strategy decisions"],
    result_right=[
        "Action viewing share dropped 41% → 33% QoQ",
        "Fantasy half-life 1.9wk vs 2.3wk market-wide",
        "Family browse-to-watch: 6.1 min vs 2.3 min on Disney+",
    ]
), "collab_model1_diagram.png")

save(make_collab_model(
    2, "§3.2 Model 2: Clean Room with Device-Level Matching",
    "VESTEL", "NETFLIX",
    ["hash(device_id)", "Cross-platform viewing", "behavior data"],
    ["hash(device_id)", "Subscriber data", "(plan, tenure, churn)"],
    center_label="CLEAN ROOM",
    center_items=["Snowflake / AWS", "Encrypted join on", "hash(device_id)", "Neither side sees", "other's raw records"],
    result_right=[
        "Churned subs had 2.1x app-switching",
        "'Standard' plan: 40% time vs 62% for 'Premium'",
        "'Top 10' notification → 0.8x switching rate",
    ]
), "collab_model2_diagram.png")

save(make_collab_model(
    3, "§3.3 Model 3: Cohort-Level Segment Activation",
    "VESTEL", "NETFLIX / ADVERTISER",
    ["Behavioral clustering", "Cross-platform data", "Create audience segments"],
    ["Target cohorts with", "retention campaigns", "or ad placements"],
    result_right=[
        '"Churn risk: Action" — n=142K households',
        '"Content friction: Family" — above-avg bounces',
        '"High LTV, low engagement" — declining usage',
        "Only hashed device IDs + label (no behavior data)",
    ]
), "collab_model3_diagram.png")

print("All lean canvas diagrams generated.\n")
