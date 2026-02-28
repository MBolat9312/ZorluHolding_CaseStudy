# -*- coding: utf-8 -*-
import pandas as pd

df = pd.read_csv('outputs/cleaned_data.csv')
df = df[df['watched'] == 1].copy()

# 1. Monthly total viewing duration (hours)
df['hours'] = df['duration'] / 3600
monthly = df.groupby('click_month')['hours'].sum()
print('=' * 60)
print('1. MONTHLY TOTAL VIEWING DURATION (hours)')
print('=' * 60)
for month in sorted(monthly.index):
    print(f'  {month}: {monthly[month]:,.2f}')

# 2. Top 10 genres by total watch-hours
genre_hours = {}
for _, row in df.iterrows():
    gs = str(row['genres']).split(', ')
    for g in gs:
        g = g.strip()
        if g:
            genre_hours[g] = genre_hours.get(g, 0) + row['hours']
top10 = sorted(genre_hours.items(), key=lambda x: -x[1])[:10]
print()
print('=' * 60)
print('2. TOP 10 GENRES BY TOTAL WATCH-HOURS')
print('=' * 60)
for i, (g, h) in enumerate(top10, 1):
    print(f'  {i:2}. {g}: {h:,.2f}')

# 3. Monthly watch-hours by top 5 genres
top5_genres = [g for g, _ in top10[:5]]
month_genre = []
for _, row in df.iterrows():
    gs = str(row['genres']).split(', ')
    for g in gs:
        g = g.strip()
        if g in top5_genres:
            month_genre.append({'click_month': row['click_month'], 'genre': g, 'hours': row['hours']})
mg_df = pd.DataFrame(month_genre)
pivot = mg_df.pivot_table(index='click_month', columns='genre', values='hours', aggfunc='sum', fill_value=0)
pivot = pivot.reindex(sorted(pivot.index))
pivot = pivot[top5_genres]
print()
print('=' * 60)
print('3. MONTHLY WATCH-HOURS BY TOP 5 GENRES')
print('=' * 60)
print(pivot.to_string())

# 4. Unique movies per genre (top 10 genres)
genre_movies = {}
for _, row in df.iterrows():
    gs = str(row['genres']).split(', ')
    mid = row['movie_id']
    for g in gs:
        g = g.strip()
        if g:
            if g not in genre_movies:
                genre_movies[g] = set()
            genre_movies[g].add(mid)
top10_unique = [(g, len(genre_movies.get(g, set()))) for g, _ in top10]
print()
print('=' * 60)
print('4. UNIQUE MOVIES PER GENRE (top 10 genres)')
print('=' * 60)
for i, (g, n) in enumerate(top10_unique, 1):
    print(f'  {i:2}. {g}: {n}')

# 5. Seasonal pattern
print()
print('=' * 60)
print('5. SEASONAL PATTERN ANALYSIS')
print('=' * 60)
monthly_sorted = monthly.reindex(sorted(monthly.index))
avg = monthly_sorted.mean()
print(f'  Average monthly hours: {avg:,.2f}')
print()
print('  Monthly hours vs average:')
for m in monthly_sorted.index:
    pct = (monthly_sorted[m] / avg - 1) * 100
    bar = '+' if pct > 0 else '-'
    print(f'    {m}: {monthly_sorted[m]:,.2f} ({bar}{abs(pct):.1f}% vs avg)')
dec_months = [m for m in monthly_sorted.index if m.endswith('-12')]
if dec_months:
    dec_avg = monthly_sorted[dec_months].mean()
    print()
    print(f'  December average: {dec_avg:,.2f} (vs overall avg {avg:,.2f})')
    print(f'  December is {((dec_avg/avg)-1)*100:.1f}% above average' if dec_avg > avg else f'  December is {(1-dec_avg/avg)*100:.1f}% below average')
