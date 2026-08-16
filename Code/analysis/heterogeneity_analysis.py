"""
Calculate I² and Tau² statistics for the meta-analysis
"""

import numpy as np
import pandas as pd
from scipy import stats

# Cohort results
cohorts = {
    'ICGC_AU': {'hr': 1.405, 'hr_lower': 0.932, 'hr_upper': 2.120, 'n': 176},
    'ICGC_CA': {'hr': 2.439, 'hr_lower': 1.447, 'hr_upper': 4.111, 'n': 95},
    'GSE78229': {'hr': 2.146, 'hr_lower': 1.020, 'hr_upper': 4.517, 'n': 49},
    'E-MTAB-6134': {'hr': 1.031, 'hr_lower': 0.770, 'hr_upper': 1.382, 'n': 287}
}

# Calculate log HR and SE for each cohort
results = []
for name, data in cohorts.items():
    log_hr = np.log(data['hr'])
    se = (np.log(data['hr_upper']) - np.log(data['hr_lower'])) / (2 * 1.96)
    weight = 1 / (se ** 2)
    results.append({
        'cohort': name,
        'log_hr': log_hr,
        'se': se,
        'weight': weight,
        'n': data['n']
    })

df = pd.DataFrame(results)

# Fixed-effects meta-analysis
pooled_log_hr_fixed = np.average(df['log_hr'], weights=df['weight'])
pooled_se_fixed = np.sqrt(1 / df['weight'].sum())
pooled_hr_fixed = np.exp(pooled_log_hr_fixed)
pooled_lower_fixed = np.exp(pooled_log_hr_fixed - 1.96 * pooled_se_fixed)
pooled_upper_fixed = np.exp(pooled_log_hr_fixed + 1.96 * pooled_se_fixed)

z_fixed = pooled_log_hr_fixed / pooled_se_fixed
p_fixed = 2 * (1 - stats.norm.cdf(abs(z_fixed)))

print("=" * 60)
print("FIXED-EFFECTS META-ANALYSIS")
print("=" * 60)
print(f"Pooled HR = {pooled_hr_fixed:.3f} (95% CI: {pooled_lower_fixed:.3f} - {pooled_upper_fixed:.3f})")
print(f"p-value = {p_fixed:.6f}")

# Calculate Q, I², and Tau²
# Q statistic
Q = np.sum(df['weight'] * (df['log_hr'] - pooled_log_hr_fixed) ** 2)
df_Q = len(results) - 1  # degrees of freedom

# I²
I2 = max(0, (Q - df_Q) / Q * 100)

# Tau² (DerSimonian-Laird method)
if Q > df_Q:
    Tau2 = (Q - df_Q) / (np.sum(df['weight']) - (np.sum(df['weight'] ** 2) / np.sum(df['weight'])))
else:
    Tau2 = 0

print("\n" + "=" * 60)
print("HETEROGENEITY STATISTICS")
print("=" * 60)
print(f"Q-statistic = {Q:.3f}")
print(f"Degrees of freedom = {df_Q}")
print(f"I² = {I2:.1f}%")
print(f"Tau² = {Tau2:.4f}")

# Interpretation
print("\n" + "=" * 60)
print("INTERPRETATION")
print("=" * 60)
if I2 < 25:
    print("I² < 25%: LOW heterogeneity. Fixed-effects model is appropriate.")
elif I2 < 50:
    print("I² = 25-50%: MODERATE heterogeneity. Random-effects model is recommended.")
elif I2 < 75:
    print("I² = 50-75%: SUBSTANTIAL heterogeneity. Random-effects model is required.")
else:
    print("I² > 75%: CONSIDERABLE heterogeneity. Random-effects model is required. Consider subgroup analysis.")

print(f"\nInterpretation of the Cochrane guidelines:")
print(f"  • I² = {I2:.1f}% — {('LOW', 'MODERATE', 'SUBSTANTIAL', 'CONSIDERABLE')[min(int(I2 // 25), 3)]} heterogeneity")
print(f"  • Tau² = {Tau2:.4f} — between-study variance")

# Random-effects meta-analysis
print("\n" + "=" * 60)
print("RANDOM-EFFECTS META-ANALYSIS")
print("=" * 60)

# Calculate random-effects weights
df['weight_re'] = 1 / (df['se'] ** 2 + Tau2)
pooled_log_hr_random = np.average(df['log_hr'], weights=df['weight_re'])
pooled_se_random = np.sqrt(1 / df['weight_re'].sum())
pooled_hr_random = np.exp(pooled_log_hr_random)
pooled_lower_random = np.exp(pooled_log_hr_random - 1.96 * pooled_se_random)
pooled_upper_random = np.exp(pooled_log_hr_random + 1.96 * pooled_se_random)

z_random = pooled_log_hr_random / pooled_se_random
p_random = 2 * (1 - stats.norm.cdf(abs(z_random)))

print(f"Pooled HR = {pooled_hr_random:.3f} (95% CI: {pooled_lower_random:.3f} - {pooled_upper_random:.3f})")
print(f"p-value = {p_random:.6f}")

# Summary table
print("\n" + "=" * 60)
print("COMPARISON: FIXED vs RANDOM EFFECTS")
print("=" * 60)
print(f"{'Model':<20} {'HR':<10} {'95% CI':<25} {'p-value':<12}")
print("-" * 70)
print(f"{'Fixed-Effects':<20} {pooled_hr_fixed:.3f}     {pooled_lower_fixed:.3f} - {pooled_upper_fixed:.3f}     {p_fixed:.6f}")
print(f"{'Random-Effects':<20} {pooled_hr_random:.3f}     {pooled_lower_random:.3f} - {pooled_upper_random:.3f}     {p_random:.6f}")

print("\n" + "=" * 60)
print("VERDICT")
print("=" * 60)
if I2 >= 50:
    print("✅ Random-effects model is required (I² > 50%).")
    print(f"   The random-effects p-value is {p_random:.6f}.")
    if p_random < 0.05:
        print("   ✅ S4 remains statistically significant even with random-effects.")
    else:
        print("   ❌ S4 loses significance under random-effects model.")
else:
    print("✅ Fixed-effects model is appropriate (I² < 50%).")
    print(f"   The fixed-effects p-value is {p_fixed:.6f}.")