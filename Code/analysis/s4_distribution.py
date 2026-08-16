"""
S4 Score Distribution Analysis
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

SURVIVAL_DIR = Path('Results/survival_analysis')

# Load merged data
df = pd.read_csv(SURVIVAL_DIR / 'ICGC_AU_s4_survival.csv')

print('='*60)
print('S4 SCORE DISTRIBUTION')
print('='*60)
print(f'Samples: {len(df)}')
print(f'S4 score range: {df["s4_score"].min():.2f} - {df["s4_score"].max():.2f}')
print(f'S4 score median: {df["s4_score"].median():.2f}')
print(f'S4 score mean: {df["s4_score"].mean():.2f}')

print('\nQuantiles:')
for q in [0.25, 0.33, 0.50, 0.67, 0.75]:
    print(f'  {q*100:.0f}th percentile: {df["s4_score"].quantile(q):.2f}')

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
axes[0].hist(df['s4_score'], bins=20, edgecolor='black', alpha=0.7)
axes[0].axvline(df['s4_score'].median(), color='red', linestyle='--', label='Median')
axes[0].set_xlabel('S4 Score')
axes[0].set_ylabel('Count')
axes[0].set_title('S4 Score Distribution')
axes[0].legend()

# Boxplot by event
df['event_label'] = df['event'].map({0: 'Alive', 1: 'Dead'})
df.boxplot(column='s4_score', by='event_label', ax=axes[1])
axes[1].set_title('S4 Score by Survival Status')
axes[1].set_xlabel('')
axes[1].set_ylabel('S4 Score')

plt.suptitle('')
plt.tight_layout()
plt.savefig(SURVIVAL_DIR / 'figures' / 's4_score_distribution.png', dpi=300)
plt.close()

print('\n[OK] Plot saved to: Results/survival_analysis/figures/s4_score_distribution.png')

# Also show survival by quantile groups
print('\n' + '='*60)
print('SURVIVAL BY S4 QUANTILE GROUPS')
print('='*60)

quantiles = [0.25, 0.33, 0.50, 0.67, 0.75]
for q in quantiles:
    threshold = df['s4_score'].quantile(q)
    high = df[df['s4_score'] >= threshold]
    low = df[df['s4_score'] < threshold]
    
    high_death_rate = high['event'].mean()
    low_death_rate = low['event'].mean()
    high_median_surv = high['survival_months'].median()
    low_median_surv = low['survival_months'].median()
    
    print(f'\nThreshold: {q*100:.0f}th percentile ({threshold:.2f})')
    print(f'  High S4 (n={len(high)}): death rate={high_death_rate:.2%}, median survival={high_median_surv:.1f}m')
    print(f'  Low S4  (n={len(low)}): death rate={low_death_rate:.2%}, median survival={low_median_surv:.1f}m')
    print(f'  Difference: {high_death_rate - low_death_rate:+.2%}, {high_median_surv - low_median_surv:+.1f}m')