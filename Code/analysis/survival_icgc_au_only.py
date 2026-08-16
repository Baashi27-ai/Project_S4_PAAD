"""
Final Survival Analysis — ICGC_AU Only
This is the only cohort with usable survival data.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
RAW_DATA_DIR = PROJECT_ROOT / "Raw Data"
S4_RESULTS_DIR = PROJECT_ROOT / "Results" / "s4_classification"
SURVIVAL_DIR = PROJECT_ROOT / "Results" / "survival_analysis"
FIGS_DIR = SURVIVAL_DIR / "figures"
TABLES_DIR = SURVIVAL_DIR / "tables"

SURVIVAL_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def load_icgc_au_survival():
    """Load ICGC_AU survival data directly from raw clinical file"""
    
    clinical_file = RAW_DATA_DIR / "ICGC-PACA-AU" / "data_clinical_patient.txt"
    logger.info(f"Loading from: {clinical_file}")
    
    # Read the file
    with open(clinical_file, 'r') as f:
        lines = f.readlines()
    
    # Find the header line (starts with '#') — skip metadata rows
    # Metadata rows are 0-3, actual data starts at row 4
    header_line = lines[4].strip().lstrip('#')
    headers = header_line.split('\t')
    logger.info(f"Headers: {headers[:5]}...")
    
    # Parse data rows (starting from row 5)
    data = []
    for line in lines[5:]:
        parts = line.strip().split('\t')
        if len(parts) >= len(headers):
            data.append(parts)
    
    logger.info(f"Found {len(data)} patients")
    
    # Create DataFrame
    df = pd.DataFrame(data, columns=headers)
    
    # Find column indices
    col_map = {}
    for i, col in enumerate(df.columns):
        col_lower = str(col).lower()
        if 'patient_id' in col_lower:
            col_map['patient_id'] = i
        if 'os_status' in col_lower:
            col_map['os_status'] = i
        if 'os_months' in col_lower:
            col_map['os_months'] = i
        if 'sex' in col_lower:
            col_map['sex'] = i
        if 'age' in col_lower:
            col_map['age'] = i
    
    logger.info(f"Found columns: {list(col_map.keys())}")
    
    # Extract data
    df['patient_id'] = df.iloc[:, col_map['patient_id']].astype(str).str.strip()
    df['os_months'] = pd.to_numeric(df.iloc[:, col_map['os_months']], errors='coerce')
    
    # OS Status: 1 = DECEASED, 0 = LIVING
    status_vals = df.iloc[:, col_map['os_status']].astype(str).str.strip()
    df['os_status'] = status_vals.apply(
        lambda x: 1 if 'DECEASED' in str(x).upper() else 0
    )
    
    logger.info(f"  Survival data: {df['os_months'].notna().sum()} patients")
    logger.info(f"  Deaths: {df['os_status'].sum()}")
    
    return df

def load_s4_labels():
    """Load S4 labels for ICGC_AU"""
    s4_file = S4_RESULTS_DIR / "ICGC_AU_s4_labels.csv"
    s4_df = pd.read_csv(s4_file)
    s4_df['sample_id'] = s4_df['sample_id'].astype(str)
    # Extract patient ID (remove -01 suffix)
    s4_df['patient_id'] = s4_df['sample_id'].str.replace('-01$', '', regex=True)
    logger.info(f"S4 labels: {len(s4_df)} samples")
    return s4_df

def main():
    logger.info("=" * 60)
    logger.info("FINAL SURVIVAL ANALYSIS — ICGC_AU ONLY")
    logger.info("=" * 60)
    
    # Load data
    clinical_df = load_icgc_au_survival()
    s4_df = load_s4_labels()
    
    # Merge
    merged_df = clinical_df.merge(s4_df, on='patient_id', how='inner')
    logger.info(f"Merged: {len(merged_df)} samples with S4 and survival data")
    
    if len(merged_df) < 10:
        logger.error("Insufficient merged data!")
        return
    
    # Clean survival data
    merged_df['survival_time'] = merged_df['os_months']
    merged_df['survival_status'] = merged_df['os_status']
    merged_df = merged_df.dropna(subset=['survival_time', 'survival_status'])
    merged_df = merged_df[merged_df['survival_time'] > 0]
    
    logger.info(f"Final: {len(merged_df)} samples with valid survival data")
    
    # Split by S4 class
    high = merged_df[merged_df['s4_class'] == 1]
    low = merged_df[merged_df['s4_class'] == 0]
    
    logger.info(f"\nS4-high: {len(high)} samples")
    logger.info(f"S4-low: {len(low)} samples")
    
    if len(high) < 5 or len(low) < 5:
        logger.error("Insufficient samples in one or both groups!")
        return
    
    # Kaplan-Meier
    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()
    kmf_high.fit(high['survival_time'], event_observed=high['survival_status'], label='S4-high')
    kmf_low.fit(low['survival_time'], event_observed=low['survival_status'], label='S4-low')
    
    # Log-rank test
    results = logrank_test(
        high['survival_time'], low['survival_time'],
        high['survival_status'], low['survival_status']
    )
    
    # Median survival
    med_high = kmf_high.median_survival_time_
    med_low = kmf_low.median_survival_time_
    
    logger.info(f"\nMedian survival:")
    logger.info(f"  S4-high: {med_high:.1f} months")
    logger.info(f"  S4-low: {med_low:.1f} months")
    logger.info(f"  Log-rank p-value: {results.p_value:.6f}")
    
    # Cox regression
    cox_df = merged_df[['survival_time', 'survival_status', 's4_class']].dropna()
    cph = CoxPHFitter()
    cph.fit(cox_df, duration_col='survival_time', event_col='survival_status')
    s = cph.summary
    
    hr = s['exp(coef)']['s4_class']
    hr_lower = s['exp(coef) lower 95%']['s4_class']
    hr_upper = s['exp(coef) upper 95%']['s4_class']
    
    logger.info(f"\nCox regression:")
    logger.info(f"  HR = {hr:.3f} (95% CI: {hr_lower:.3f} - {hr_upper:.3f})")
    logger.info(f"  p-value = {s['p']['s4_class']:.6f}")
    
    # Save results
    km_result = {
        'cohort': 'ICGC_AU',
        'n_total': len(merged_df),
        'n_high': len(high),
        'n_low': len(low),
        'median_high': med_high,
        'median_low': med_low,
        'logrank_p': results.p_value
    }
    
    cox_result = {
        'cohort': 'ICGC_AU',
        'hr': hr,
        'hr_lower': hr_lower,
        'hr_upper': hr_upper,
        'p_value': s['p']['s4_class'],
        'n_samples': len(cox_df)
    }
    
    pd.DataFrame([km_result]).to_csv(TABLES_DIR / "km_summary.csv", index=False)
    pd.DataFrame([cox_result]).to_csv(TABLES_DIR / "cox_summary.csv", index=False)
    
    # KM Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    kmf_high.plot_survival_function(ax=ax, linewidth=2, color='red')
    kmf_low.plot_survival_function(ax=ax, linewidth=2, color='blue')
    ax.set_title('ICGC_AU: S4 Signature and Overall Survival', fontsize=16, fontweight='bold')
    ax.set_xlabel('Time (months)', fontsize=14)
    ax.set_ylabel('Survival Probability', fontsize=14)
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3)
    
    p_text = f'p = {results.p_value:.4f}' if results.p_value >= 0.0001 else 'p < 0.0001'
    ax.text(0.7, 0.9, f'Log-rank {p_text}', transform=ax.transAxes, fontsize=14,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    ax.text(0.02, 0.02, f'N={len(merged_df)}\nS4-high: n={len(high)}, S4-low: n={len(low)}',
            transform=ax.transAxes, fontsize=11, verticalalignment='bottom')
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'ICGC_AU_KM_plot.png', dpi=300)
    plt.savefig(FIGS_DIR / 'ICGC_AU_KM_plot.pdf')
    plt.close()
    
    logger.info(f"\n[OK] Results saved to: {SURVIVAL_DIR}")
    logger.info("\nSummary:")
    logger.info(f"  Cohort: ICGC_AU")
    logger.info(f"  Samples: {len(merged_df)}")
    logger.info(f"  S4-high: {len(high)}, S4-low: {len(low)}")
    logger.info(f"  Median survival: S4-high = {med_high:.1f}m, S4-low = {med_low:.1f}m")
    logger.info(f"  HR = {hr:.3f} (95% CI: {hr_lower:.3f} - {hr_upper:.3f})")
    logger.info(f"  p = {results.p_value:.6f}")

if __name__ == "__main__":
    main()