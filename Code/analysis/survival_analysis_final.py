"""
Gap 1: Survival Analysis — FINAL VERSION
Handles malformed ICGC clinical data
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
        logging.FileHandler(SURVIVAL_DIR / "survival_analysis_final.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================
# LOAD ICGC CLINICAL DATA (FIXED)
# ============================================

def load_icgc_clinical_fixed(cohort_name):
    """Load ICGC clinical data, handling the malformed header"""
    clinical_file = PROCESSED_DATA_DIR / f"{cohort_name}_clinical.parquet"
    clinical_df = pd.read_parquet(clinical_file)
    
    # Skip the first 4 rows (metadata)
    # The actual data starts at row 4
    clinical_df = clinical_df.iloc[4:].reset_index(drop=True)
    
    # Find the patient ID column
    patient_col = None
    for col in clinical_df.columns:
        if 'patient' in col.lower() or 'sample' in col.lower() or 'identifier' in col.lower():
            if '#' in col:
                patient_col = col
                break
    
    if patient_col is None:
        # Try to use the first column
        patient_col = clinical_df.columns[0]
    
    logger.info(f"  Using patient column: {patient_col}")
    logger.info(f"  Clinical data: {len(clinical_df)} rows")
    
    # Rename columns for clarity
    # The actual column names are in row 0 after skipping metadata
    # But we need to use the actual data
    
    return clinical_df, patient_col

def load_icgc_au_survival():
    """Load ICGC_AU with survival data"""
    logger.info("\n" + "="*60)
    logger.info("Loading ICGC_AU...")
    logger.info("="*60)
    
    # Load S4 labels
    s4_df = pd.read_csv(S4_RESULTS_DIR / "ICGC_AU_s4_labels.csv")
    s4_df['patient_id'] = s4_df['sample_id'].str.replace('-01$', '', regex=True)
    logger.info(f"  S4 labels: {len(s4_df)} samples")
    
    # Load clinical data (with proper parsing)
    clinical_file = PROCESSED_DATA_DIR / "ICGC_AU_clinical.parquet"
    clinical_df = pd.read_parquet(clinical_file)
    
    # Skip first 4 rows (metadata), take rows 4+
    clinical_df = clinical_df.iloc[4:].reset_index(drop=True)
    
    # The columns are in row 0, data starts row 1
    # Let's reconstruct properly
    clinical_raw = pd.read_parquet(clinical_file)
    clinical_raw = clinical_raw.iloc[4:].reset_index(drop=True)
    
    # Find the patient ID column and survival columns
    patient_col = None
    survival_col = None
    status_col = None
    
    for col in clinical_raw.columns:
        col_lower = str(col).lower()
        if 'patient' in col_lower or 'identifier' in col_lower:
            if '#' in col or 'patient' in col_lower:
                patient_col = col
        if 'overall survival' in col_lower or 'survival (months)' in col_lower:
            if 'status' not in col_lower:
                survival_col = col
        if 'overall survival status' in col_lower or 'vital' in col_lower:
            status_col = col
    
    # If not found, try column names from the first row
    if patient_col is None or survival_col is None or status_col is None:
        # The actual column names are in row 0 of the cleaned data
        col_names = clinical_raw.iloc[0].tolist()
        clinical_raw.columns = [str(x).strip() for x in col_names]
        clinical_raw = clinical_raw.iloc[1:].reset_index(drop=True)
        
        # Now find columns
        for col in clinical_raw.columns:
            col_lower = str(col).lower()
            if 'patient' in col_lower or 'identifier' in col_lower:
                if '#' not in col:
                    patient_col = col
            if 'overall survival' in col_lower and 'status' not in col_lower:
                survival_col = col
            if 'overall survival status' in col_lower:
                status_col = col
    
    # If still not found, try common names
    if patient_col is None:
        for col in clinical_raw.columns:
            if 'patient' in str(col).lower() and '#' not in str(col):
                patient_col = col
                break
    
    if survival_col is None:
        for col in clinical_raw.columns:
            if 'survival' in str(col).lower() and 'status' not in str(col).lower():
                survival_col = col
                break
    
    if status_col is None:
        for col in clinical_raw.columns:
            if 'status' in str(col).lower() and 'survival' in str(col).lower():
                status_col = col
                break
    
    logger.info(f"  Patient column: {patient_col}")
    logger.info(f"  Survival column: {survival_col}")
    logger.info(f"  Status column: {status_col}")
    
    # Clean the data
    clinical_df = clinical_raw.copy()
    
    # Convert to numeric where needed
    clinical_df[survival_col] = pd.to_numeric(clinical_df[survival_col], errors='coerce')
    
    # Status: 1 = dead, 0 = alive
    if status_col:
        clinical_df[status_col] = clinical_df[status_col].apply(
            lambda x: 1 if str(x).lower() in ['dead', 'deceased', '1'] else 0
        )
    
    # Extract patient IDs
    if patient_col:
        clinical_df['patient_id'] = clinical_df[patient_col].astype(str).str.strip()
    
    # Merge with S4 labels
    merged_df = clinical_df.merge(s4_df, on='patient_id', how='inner')
    logger.info(f"  Merged: {len(merged_df)} samples with S4 labels")
    
    # Create survival columns
    if survival_col and status_col:
        merged_df['survival_time'] = merged_df[survival_col]
        merged_df['survival_status'] = merged_df[status_col]
    else:
        logger.warning("  Survival columns not found!")
        return None
    
    # Clean
    merged_df['survival_time'] = pd.to_numeric(merged_df['survival_time'], errors='coerce')
    merged_df['survival_status'] = pd.to_numeric(merged_df['survival_status'], errors='coerce')
    merged_df = merged_df.dropna(subset=['survival_time', 'survival_status'])
    merged_df = merged_df[merged_df['survival_time'] > 0]
    
    logger.info(f"  Final: {len(merged_df)} samples with survival data")
    
    return merged_df

def load_icgc_ca_survival():
    """Load ICGC_CA with survival data"""
    logger.info("\n" + "="*60)
    logger.info("Loading ICGC_CA...")
    logger.info("="*60)
    
    # Load S4 labels
    s4_df = pd.read_csv(S4_RESULTS_DIR / "ICGC_CA_s4_labels.csv")
    s4_df['patient_id'] = s4_df['sample_id'].str.replace('-01$', '', regex=True)
    logger.info(f"  S4 labels: {len(s4_df)} samples")
    
    # Load clinical data
    clinical_file = PROCESSED_DATA_DIR / "ICGC_CA_clinical.parquet"
    clinical_df = pd.read_parquet(clinical_file)
    
    # Similar fixing for ICGC_CA
    # Look for patient and survival columns
    patient_col = None
    survival_col = None
    status_col = None
    
    for col in clinical_df.columns:
        col_lower = str(col).lower()
        if 'patient' in col_lower or 'donor' in col_lower:
            if '#' not in str(col):
                patient_col = col
        if 'survival' in col_lower and 'status' not in col_lower:
            survival_col = col
        if 'status' in col_lower and 'vital' in col_lower:
            status_col = col
        if 'vital' in col_lower:
            status_col = col
    
    logger.info(f"  Patient column: {patient_col}")
    logger.info(f"  Survival column: {survival_col}")
    logger.info(f"  Status column: {status_col}")
    
    if patient_col:
        clinical_df['patient_id'] = clinical_df[patient_col].astype(str).str.strip()
    
    if survival_col:
        clinical_df['survival_time'] = pd.to_numeric(clinical_df[survival_col], errors='coerce')
    
    if status_col:
        clinical_df['survival_status'] = clinical_df[status_col].apply(
            lambda x: 1 if str(x).lower() in ['dead', 'deceased', '1'] else 0
        )
    
    # Merge
    merged_df = clinical_df.merge(s4_df, on='patient_id', how='inner')
    logger.info(f"  Merged: {len(merged_df)} samples with S4 labels")
    
    merged_df = merged_df.dropna(subset=['survival_time', 'survival_status'])
    merged_df = merged_df[merged_df['survival_time'] > 0]
    
    logger.info(f"  Final: {len(merged_df)} samples with survival data")
    
    return merged_df

# ============================================
# ANALYSIS
# ============================================

def run_km_analysis(df, cohort_name):
    """Run KM analysis"""
    logger.info(f"\n{'='*50}")
    logger.info(f"KM: {cohort_name}")
    logger.info(f"{'='*50}")
    
    high = df[df['s4_class'] == 1]
    low = df[df['s4_class'] == 0]
    
    logger.info(f"  S4-high: {len(high)}, S4-low: {len(low)}")
    
    if len(high) < 5 or len(low) < 5:
        logger.warning("  Insufficient samples")
        return None
    
    try:
        results = logrank_test(
            high['survival_time'], low['survival_time'],
            high['survival_status'], low['survival_status']
        )
        logger.info(f"  Log-rank p: {results.p_value:.6f}")
    except:
        results = None
    
    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()
    kmf_high.fit(high['survival_time'], event_observed=high['survival_status'], label='S4-high')
    kmf_low.fit(low['survival_time'], event_observed=low['survival_status'], label='S4-low')
    
    med_high = kmf_high.median_survival_time_
    med_low = kmf_low.median_survival_time_
    logger.info(f"  Median: S4-high={med_high:.1f}m, S4-low={med_low:.1f}m")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    kmf_high.plot_survival_function(ax=ax, linewidth=2, color='red')
    kmf_low.plot_survival_function(ax=ax, linewidth=2, color='blue')
    ax.set_title(f'{cohort_name}: S4 Signature and Overall Survival', fontsize=16, fontweight='bold')
    ax.set_xlabel('Time (months)', fontsize=14)
    ax.set_ylabel('Survival Probability', fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    if results:
        p_text = f'p = {results.p_value:.4f}' if results.p_value >= 0.0001 else 'p < 0.0001'
        ax.text(0.7, 0.9, f'Log-rank {p_text}', transform=ax.transAxes, fontsize=14,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    ax.text(0.02, 0.02, f'N={len(df)}\nS4-high: n={len(high)}, S4-low: n={len(low)}',
            transform=ax.transAxes, fontsize=11, verticalalignment='bottom')
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / f'{cohort_name}_KM_plot.png', dpi=300)
    plt.savefig(FIGS_DIR / f'{cohort_name}_KM_plot.pdf')
    plt.close()
    
    return {
        'cohort': cohort_name,
        'n_total': len(df),
        'n_high': len(high),
        'n_low': len(low),
        'median_high': med_high,
        'median_low': med_low,
        'logrank_p': results.p_value if results else None
    }

def run_cox_analysis(df, cohort_name):
    """Run Cox regression"""
    logger.info(f"\nCox: {cohort_name}")
    
    cox_df = df[['survival_time', 'survival_status', 's4_class']].dropna()
    if len(cox_df) < 10:
        logger.warning("  Insufficient samples")
        return None
    
    cph = CoxPHFitter()
    try:
        cph.fit(cox_df, duration_col='survival_time', event_col='survival_status')
        s = cph.summary
        return {
            'cohort': cohort_name,
            'hr': s['exp(coef)']['s4_class'],
            'hr_lower': s['exp(coef) lower 95%']['s4_class'],
            'hr_upper': s['exp(coef) upper 95%']['s4_class'],
            'p_value': s['p']['s4_class'],
            'n_samples': len(cox_df)
        }
    except Exception as e:
        logger.error(f"  Cox failed: {e}")
        return None

# ============================================
# MAIN
# ============================================

def main():
    logger.info("=" * 60)
    logger.info("SURVIVAL ANALYSIS — FINAL VERSION")
    logger.info("Processing ICGC_AU and ICGC_CA")
    logger.info("=" * 60)
    
    km_results = []
    cox_results = []
    
    # Load ICGC_AU
    df_au = load_icgc_au_survival()
    if df_au is not None and len(df_au) >= 10:
        km = run_km_analysis(df_au, 'ICGC_AU')
        if km:
            km_results.append(km)
        cox = run_cox_analysis(df_au, 'ICGC_AU')
        if cox:
            cox_results.append(cox)
    
    # Load ICGC_CA
    df_ca = load_icgc_ca_survival()
    if df_ca is not None and len(df_ca) >= 10:
        km = run_km_analysis(df_ca, 'ICGC_CA')
        if km:
            km_results.append(km)
        cox = run_cox_analysis(df_ca, 'ICGC_CA')
        if cox:
            cox_results.append(cox)
    
    # Save
    if km_results:
        pd.DataFrame(km_results).to_csv(TABLES_DIR / "km_summary.csv", index=False)
        logger.info("\nKM Summary:")
        logger.info(pd.DataFrame(km_results).to_string(index=False))
    
    if cox_results:
        pd.DataFrame(cox_results).to_csv(TABLES_DIR / "cox_summary.csv", index=False)
        logger.info("\nCox Summary:")
        logger.info(pd.DataFrame(cox_results).to_string(index=False))
    
    logger.info(f"\n[OK] Results saved to: {SURVIVAL_DIR}")

if __name__ == "__main__":
    main()	