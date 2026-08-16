"""
Gap 1: Survival Analysis — Multi-Cohort Validation (FIXED)
Author: Baashi & Bro
Date: 15th August 2026
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
PROCESSED_DATA_DIR = PROJECT_ROOT / "Results" / "processed_data"
S4_RESULTS_DIR = PROJECT_ROOT / "Results" / "s4_classification"
SURVIVAL_DIR = PROJECT_ROOT / "Results" / "survival_analysis"
FIGS_DIR = SURVIVAL_DIR / "figures"
TABLES_DIR = SURVIVAL_DIR / "tables"

SURVIVAL_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(SURVIVAL_DIR / "survival_analysis.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================
# LOAD COHORT DATA (FIXED)
# ============================================

def load_cohort_data(cohort_name):
    """Load expression, clinical, and S4 labels for a cohort"""
    logger.info(f"Loading data for {cohort_name}...")
    
    # Load S4 labels
    s4_file = S4_RESULTS_DIR / f"{cohort_name}_s4_labels.csv"
    if not s4_file.exists():
        logger.warning(f"  S4 labels not found: {s4_file}")
        return None
    
    s4_df = pd.read_csv(s4_file)
    logger.info(f"  S4 labels: {len(s4_df)} samples")
    
    # Load clinical data
    clinical_file = PROCESSED_DATA_DIR / f"{cohort_name}_clinical.parquet"
    if not clinical_file.exists():
        logger.warning(f"  Clinical data not found: {clinical_file}")
        return None
    
    clinical_df = pd.read_parquet(clinical_file)
    logger.info(f"  Clinical data: {len(clinical_df)} samples, {clinical_df.shape[1]} features")
    
    # FIX: Standardize sample IDs to string
    s4_df['sample_id'] = s4_df['sample_id'].astype(str)
    
    if cohort_name.startswith('ICGC'):
        # ICGC uses donor_id
        if 'donor_id' in clinical_df.columns:
            clinical_df['donor_id'] = clinical_df['donor_id'].astype(str)
            merged_df = clinical_df.merge(s4_df, left_on='donor_id', right_on='sample_id', how='inner')
        else:
            # Use index
            clinical_df['sample_id'] = clinical_df.index.astype(str)
            merged_df = clinical_df.merge(s4_df, on='sample_id', how='inner')
    else:
        # GEO cohorts
        if 'SampleID' in clinical_df.columns:
            clinical_df['SampleID'] = clinical_df['SampleID'].astype(str)
            merged_df = clinical_df.merge(s4_df, left_on='SampleID', right_on='sample_id', how='inner')
        else:
            # Try to use index
            clinical_df['sample_id'] = clinical_df.index.astype(str)
            merged_df = clinical_df.merge(s4_df, on='sample_id', how='inner')
    
    logger.info(f"  Merged: {len(merged_df)} samples with both S4 and clinical data")
    
    # Extract survival data
    if cohort_name.startswith('ICGC'):
        if 'OS_time' in merged_df.columns and 'OS_status' in merged_df.columns:
            merged_df['survival_time'] = merged_df['OS_time']
            merged_df['survival_status'] = merged_df['OS_status']
        elif 'donor_survival_time' in merged_df.columns:
            merged_df['survival_time'] = merged_df['donor_survival_time']
            merged_df['survival_status'] = merged_df['donor_vital_status'].apply(
                lambda x: 1 if 'dead' in str(x).lower() else 0
            )
    else:
        if 'Survival_Months' in merged_df.columns and 'Death_Event' in merged_df.columns:
            merged_df['survival_time'] = merged_df['Survival_Months']
            merged_df['survival_status'] = merged_df['Death_Event']
        elif 'survival_time' in merged_df.columns and 'survival_status' in merged_df.columns:
            pass
        else:
            survival_cols = [c for c in merged_df.columns if 'survival' in c.lower() or 'os_' in c.lower()]
            if survival_cols:
                logger.warning(f"  Found potential survival columns: {survival_cols[:5]}")
                # Try to use them
                time_col = None
                status_col = None
                for col in survival_cols:
                    if 'time' in col.lower() or 'month' in col.lower():
                        time_col = col
                    if 'status' in col.lower() or 'event' in col.lower():
                        status_col = col
                if time_col and status_col:
                    merged_df['survival_time'] = merged_df[time_col]
                    merged_df['survival_status'] = merged_df[status_col]
    
    # Check if survival data exists
    if 'survival_time' not in merged_df.columns or 'survival_status' not in merged_df.columns:
        logger.warning(f"  No survival data found in {cohort_name}")
        return None
    
    # Convert to numeric and drop NA
    merged_df['survival_time'] = pd.to_numeric(merged_df['survival_time'], errors='coerce')
    merged_df['survival_status'] = pd.to_numeric(merged_df['survival_status'], errors='coerce')
    merged_df = merged_df.dropna(subset=['survival_time', 'survival_status'])
    
    # Filter out invalid survival times
    merged_df = merged_df[merged_df['survival_time'] > 0]
    
    logger.info(f"  Survival data: {len(merged_df)} samples with valid survival data")
    
    return merged_df

# ============================================
# KAPLAN-MEIER ANALYSIS
# ============================================

def run_km_analysis(merged_df, cohort_name):
    """Run Kaplan-Meier analysis and generate KM plot"""
    logger.info(f"\n{'='*50}")
    logger.info(f"KM Analysis: {cohort_name}")
    logger.info(f"{'='*50}")
    
    # Split by S4 class
    s4_high = merged_df[merged_df['s4_class'] == 1]
    s4_low = merged_df[merged_df['s4_class'] == 0]
    
    logger.info(f"  S4-high: {len(s4_high)} samples")
    logger.info(f"  S4-low: {len(s4_low)} samples")
    
    if len(s4_high) < 5 or len(s4_low) < 5:
        logger.warning(f"  Insufficient samples for KM analysis")
        return None
    
    # Log-rank test
    try:
        results = logrank_test(
            s4_high['survival_time'], 
            s4_low['survival_time'],
            s4_high['survival_status'], 
            s4_low['survival_status']
        )
        logger.info(f"  Log-rank test p-value: {results.p_value:.6f}")
    except Exception as e:
        logger.warning(f"  Log-rank test failed: {e}")
        results = None
    
    # Kaplan-Meier fitter
    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()
    
    try:
        kmf_high.fit(s4_high['survival_time'], event_observed=s4_high['survival_status'], label='S4-high')
        kmf_low.fit(s4_low['survival_time'], event_observed=s4_low['survival_status'], label='S4-low')
    except Exception as e:
        logger.error(f"  KM fit failed: {e}")
        return None
    
    # Calculate median survival
    median_high = kmf_high.median_survival_time_
    median_low = kmf_low.median_survival_time_
    
    logger.info(f"  Median survival: S4-high = {median_high:.1f} months, S4-low = {median_low:.1f} months")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    kmf_high.plot_survival_function(ax=ax, linewidth=2, color='red')
    kmf_low.plot_survival_function(ax=ax, linewidth=2, color='blue')
    
    ax.set_title(f'{cohort_name}: S4 Signature and Overall Survival', fontsize=16, fontweight='bold')
    ax.set_xlabel('Time (months)', fontsize=14)
    ax.set_ylabel('Survival Probability', fontsize=14)
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3)
    
    if results:
        p_text = f'p = {results.p_value:.4f}' if results.p_value >= 0.0001 else f'p < 0.0001'
        ax.text(0.7, 0.9, f'Log-rank {p_text}', transform=ax.transAxes, fontsize=14, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    ax.text(0.02, 0.02, f'N = {len(merged_df)} samples\nS4-high: n={len(s4_high)}, S4-low: n={len(s4_low)}', 
            transform=ax.transAxes, fontsize=11, verticalalignment='bottom')
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / f'{cohort_name}_KM_plot.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGS_DIR / f'{cohort_name}_KM_plot.pdf', bbox_inches='tight')
    plt.close()
    
    logger.info(f"  KM plot saved to: {FIGS_DIR / f'{cohort_name}_KM_plot.png'}")
    
    return {
        'cohort': cohort_name,
        'n_total': len(merged_df),
        'n_high': len(s4_high),
        'n_low': len(s4_low),
        'median_high': median_high,
        'median_low': median_low,
        'logrank_p': results.p_value if results else None
    }

# ============================================
# COX REGRESSION
# ============================================

def run_cox_analysis(merged_df, cohort_name):
    """Run Cox proportional hazards regression"""
    logger.info(f"\nCox Regression: {cohort_name}")
    
    # Prepare data for Cox model
    cox_df = merged_df[['survival_time', 'survival_status', 's4_class']].copy()
    cox_df = cox_df.dropna()
    
    if len(cox_df) < 10:
        logger.warning(f"  Insufficient samples for Cox regression")
        return None
    
    # Create Cox model
    cph = CoxPHFitter()
    
    try:
        cph.fit(cox_df, duration_col='survival_time', event_col='survival_status')
        
        summary = cph.summary
        hr = summary['exp(coef)']['s4_class']
        hr_lower = summary['exp(coef) lower 95%']['s4_class']
        hr_upper = summary['exp(coef) upper 95%']['s4_class']
        p_value = summary['p']['s4_class']
        
        logger.info(f"  HR = {hr:.3f} (95% CI: {hr_lower:.3f} - {hr_upper:.3f}), p = {p_value:.6f}")
        
        return {
            'cohort': cohort_name,
            'hr': hr,
            'hr_lower': hr_lower,
            'hr_upper': hr_upper,
            'p_value': p_value,
            'n_samples': len(cox_df)
        }
    except Exception as e:
        logger.error(f"  Cox regression failed: {e}")
        return None

# ============================================
# MAIN
# ============================================

def run_all_survival_analysis():
    logger.info("=" * 60)
    logger.info("SURVIVAL ANALYSIS — MULTI-COHORT VALIDATION")
    logger.info("=" * 60)
    
    cohorts = ['ICGC_AU', 'ICGC_CA', 'GSE71729']
    
    km_results = []
    cox_results = []
    
    for cohort in cohorts:
        logger.info(f"\n{'#'*60}")
        logger.info(f"COHORT: {cohort}")
        logger.info(f"{'#'*60}")
        
        merged_df = load_cohort_data(cohort)
        if merged_df is None or len(merged_df) < 10:
            logger.warning(f"  Skipping {cohort} - insufficient data")
            continue
        
        km_result = run_km_analysis(merged_df, cohort)
        if km_result:
            km_results.append(km_result)
        
        cox_result = run_cox_analysis(merged_df, cohort)
        if cox_result:
            cox_results.append(cox_result)
    
    # Summary tables
    logger.info("\n" + "=" * 60)
    logger.info("SURVIVAL ANALYSIS COMPLETE — SUMMARY")
    logger.info("=" * 60)
    
    if km_results:
        km_df = pd.DataFrame(km_results)
        km_df.to_csv(TABLES_DIR / "km_summary.csv", index=False)
        logger.info("\nKM Summary:")
        logger.info(km_df.to_string(index=False))
    
    if cox_results:
        cox_df = pd.DataFrame(cox_results)
        cox_df.to_csv(TABLES_DIR / "cox_summary.csv", index=False)
        logger.info("\nCox Regression Summary:")
        logger.info(cox_df.to_string(index=False))
    
    logger.info(f"\n[OK] Results saved to: {SURVIVAL_DIR}")
    logger.info("[OK] Gap 1 — Survival Analysis COMPLETE")
    
    return km_results, cox_results

if __name__ == "__main__":
    run_all_survival_analysis()