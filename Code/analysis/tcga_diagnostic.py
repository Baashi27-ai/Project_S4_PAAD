"""
TCGA-PAAD Diagnostic — Check what's wrong with the validation
"""

import pandas as pd
from pathlib import Path

tcga_dir = Path('Raw Data/TCGA-PAAD')
merged_file = Path('Results/survival_analysis/TCGA_PAAD_validation_data.csv')

print('='*60)
print('TCGA-PAAD DIAGNOSTIC')
print('='*60)

# Load merged data
df = pd.read_csv(merged_file, index_col=0)

print(f'\n[1] Data shape: {df.shape}')
print(f'Columns: {df.columns.tolist()}')

print(f'\n[2] Survival data:')
print(f'  OS_MONTHS - min: {df["OS_MONTHS"].min():.1f}')
print(f'  OS_MONTHS - max: {df["OS_MONTHS"].max():.1f}')
print(f'  OS_MONTHS - mean: {df["OS_MONTHS"].mean():.1f}')
print(f'  OS_MONTHS - median: {df["OS_MONTHS"].median():.1f}')
print(f'  OS_MONTHS - NaN count: {df["OS_MONTHS"].isna().sum()}')

print(f'\n  OS_STATUS - value counts:')
status_counts = df["OS_STATUS"].value_counts().to_dict()
for status, count in status_counts.items():
    label = "Dead" if status == 1 else "Alive"
    print(f'    {label}: {count}')

print(f'\n  Death rate: {df["OS_STATUS"].mean():.3f} ({df["OS_STATUS"].sum()} deaths)')

print(f'\n[3] S4 scores:')
print(f'  S4_score - min: {df["s4_score"].min():.4f}')
print(f'  S4_score - max: {df["s4_score"].max():.4f}')
print(f'  S4_score - mean: {df["s4_score"].mean():.4f}')
print(f'  S4_score - median: {df["s4_score"].median():.4f}')
print(f'  S4_class - value counts:')
class_counts = df["s4_class"].value_counts().to_dict()
for cls, count in class_counts.items():
    label = "S4-high" if cls == 1 else "S4-low"
    print(f'    {label}: {count}')

print(f'\n[4] S4_class vs Survival:')
high = df[df["s4_class"] == 1]
low = df[df["s4_class"] == 0]
print(f'  S4-high mean OS: {high["OS_MONTHS"].mean():.1f} months')
print(f'  S4-low mean OS:  {low["OS_MONTHS"].mean():.1f} months')
print(f'  S4-high death rate: {high["OS_STATUS"].mean():.3f} ({high["OS_STATUS"].sum()} deaths)')
print(f'  S4-low death rate:  {low["OS_STATUS"].mean():.3f} ({low["OS_STATUS"].sum()} deaths)')

# Check if there's a mismatch in sample IDs
expr_file = tcga_dir / 'data_mrna_seq_v2_rsem.txt'
expr_df = pd.read_csv(expr_file, sep='\t', index_col=0)
if 'Entrez_Gene_Id' in expr_df.columns:
    expr_df = expr_df.drop(columns=['Entrez_Gene_Id'])
expr_df.columns = expr_df.columns.str.strip()
expr_df.columns = expr_df.columns.str.replace('-01$', '', regex=True)

print(f'\n[5] Expression samples vs Clinical samples:')
print(f'  Expression samples: {len(expr_df.columns)}')
print(f'  Clinical samples: {len(df)}')
print(f'  Overlap: {len(set(expr_df.columns) & set(df.index))}')

# Check if any expression samples are missing from clinical
missing = set(expr_df.columns) - set(df.index)
if missing:
    print(f'  Missing samples in clinical: {list(missing)[:5]}...')

# Check if any clinical samples are missing from expression
missing_clinical = set(df.index) - set(expr_df.columns)
if missing_clinical:
    print(f'  Missing samples in expression: {list(missing_clinical)[:5]}...')

print('\n' + '='*60)
print('INTERPRETATION')
print('='*60)

death_rate = df["OS_STATUS"].mean()
if death_rate < 0.30:
    print(f'⚠️ Death rate is {death_rate:.1%} — LOW. Survival analysis may be underpowered.')
else:
    print(f'✅ Death rate is {death_rate:.1%} — adequate for survival analysis.')

high_death = high["OS_STATUS"].mean()
low_death = low["OS_STATUS"].mean()
diff = high_death - low_death
if abs(diff) < 0.05:
    print(f'⚠️ S4-high and S4-low have similar death rates ({high_death:.1%} vs {low_death:.1%}) — S4 does NOT stratify TCGA patients.')
else:
    print(f'✅ S4-high has {diff:.1%} higher death rate than S4-low — S4 shows a signal.')

print('\n' + '='*60)
print('VERDICT')
print('='*60)

if death_rate < 0.30:
    print('TCGA-PAAD has too few deaths for reliable survival analysis.')
    print('This is NOT a failure of S4 — it\'s an underpowered validation cohort.')
elif abs(diff) < 0.05:
    print('S4 does NOT stratify patients in TCGA-PAAD.')
    print('This suggests S4 may not generalize to all PAAD populations.')
else:
    print('S4 shows a signal in TCGA-PAAD but did not reach significance.')
    print('A larger sample size may be needed.')