"""
TCGA-PAAD External Validation — FINAL FIXED
Properly parses OS_STATUS values like '1:DECEASED' and '0:LIVING'
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
TCGA_DIR = PROJECT_ROOT / "Raw Data" / "TCGA-PAAD"
SURVIVAL_DIR = PROJECT_ROOT / "Results" / "survival_analysis"
FIGS_DIR = SURVIVAL_DIR / "figures"
TABLES_DIR = SURVIVAL_DIR / "tables"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

S4_GENES = ['KRT14', 'KRT6A', 'TP63', 'KRT5', 'KRT17']

def load_tcga_expression():
    """Load TCGA expression data"""
    expr_file = TCGA_DIR / "data_mrna_seq_v2_rsem.txt"
    logger.info(f"Loading expression: {expr_file}")
    expr_df = pd.read_csv(expr_file, sep='\t', index_col=0)
    
    if 'Entrez_Gene_Id' in expr_df.columns:
        expr_df = expr_df.drop(columns=['Entrez_Gene_Id'])
    
    expr_df.columns = expr_df.columns.str.strip()
    expr_df.columns = expr_df.columns.str.replace('-01$', '', regex=True)
    logger.info(f"  Expression: {expr_df.shape}")
    return expr_df

def load_tcga_sample_clinical():
    """Load sample-level clinical data"""
    sample_file = TCGA_DIR / "data_clinical_sample.txt"
    df = pd.read_csv(sample_file, sep='\t')
    
    sample_id_col = None
    for col in df.columns:
        if 'SAMPLE_ID' in col.upper():
            sample_id_col = col
            break
    
    if sample_id_col is None:
        sample_id_col = df.columns[0]
    
    df = df[~df[sample_id_col].astype(str).str.startswith('#')]
    df = df.set_index(sample_id_col)
    df.index = df.index.str.strip()
    df['patient_id'] = df.index.str.split('-').str[:3].str.join('-')
    
    logger.info(f"  Sample clinical: {df.shape}")
    return df

def load_tcga_patient_clinical():
    """Load patient-level clinical data with survival"""
    patient_file = TCGA_DIR / "data_clinical_patient.txt"
    df = pd.read_csv(patient_file, sep='\t')
    
    patient_id_col = None
    for col in df.columns:
        if 'OTHER_PATIENT_ID' in col or 'Patient Identifier' in col:
            patient_id_col = col
            break
    
    if patient_id_col is None:
        patient_id_col = df.columns[0]
    
    df = df[~df[patient_id_col].astype(str).str.startswith('#')]
    
    # Extract survival columns
    os_status_col = None
    os_months_col = None
    
    for col in df.columns:
        if 'Overall Survival Status' in col:
            os_status_col = col
        if 'Overall Survival (Months)' in col:
            os_months_col = col
    
    if os_status_col is None or os_months_col is None:
        logger.error("Survival columns not found")
        return None
    
    # FIX: Parse OS_STATUS values like '1:DECEASED' and '0:LIVING'
    df['OS_STATUS'] = df[os_status_col].apply(
        lambda x: int(str(x).split(':')[0]) if ':' in str(x) else 0
    )
    df['OS_MONTHS'] = pd.to_numeric(df[os_months_col], errors='coerce')
    
    # Set index to patient ID
    df['patient_id'] = df[patient_id_col].astype(str).str.strip()
    df = df.set_index('patient_id')
    
    logger.info(f"  Patient clinical: {df.shape}")
    logger.info(f"  Deaths: {df['OS_STATUS'].sum()}")
    logger.info(f"  Alive: {len(df) - df['OS_STATUS'].sum()}")
    
    return df

def compute_s4_score(expr_df):
    """Compute S4 score using z-score normalization"""
    
    logger.info("\n" + "=" * 60)
    logger.info("COMPUTING S4 SCORES")
    logger.info("=" * 60)
    
    found_genes = []
    gene_expr = {}
    
    for gene in S4_GENES:
        if gene in expr_df.index:
            found_genes.append(gene)
            gene_expr[gene] = expr_df.loc[gene]
            logger.info(f"  {gene}: FOUND")
        else:
            logger.warning(f"  {gene}: NOT FOUND")
    
    if len(found_genes) < 3:
        logger.error(f"Only {len(found_genes)}/5 genes found")
        return None
    
    s4_df = pd.DataFrame(gene_expr)
    s4_df_z = (s4_df - s4_df.mean()) / s4_df.std()
    s4_score = s4_df_z.mean(axis=1)
    s4_score.index = s4_score.index.str.replace('-01$', '', regex=True)
    
    logger.info(f"\nS4 score computed for {len(s4_score)} samples")
    logger.info(f"  Median: {s4_score.median():.4f}")
    
    return s4_score

def run_survival_analysis(merged_df):
    """Run survival analysis on TCGA-PAAD"""
    
    logger.info("\n" + "=" * 60)
    logger.info("TCGA-PAAD SURVIVAL ANALYSIS")
    logger.info("=" * 60)
    
    merged_df = merged_df.dropna(subset=['OS_MONTHS', 'OS_STATUS', 's4_score'])
    merged_df = merged_df[merged_df['OS_MONTHS'] > 0]
    
    logger.info(f"  Final samples: {len(merged_df)}")
    logger.info(f"  Deaths: {merged_df['OS_STATUS'].sum()}")
    logger.info(f"  Alive: {len(merged_df) - merged_df['OS_STATUS'].sum()}")
    
    if len(merged_df) < 20:
        logger.error("Insufficient samples")
        return None
    
    high = merged_df[merged_df['s4_class'] == 1]
    low = merged_df[merged_df['s4_class'] == 0]
    
    logger.info(f"  S4-high: {len(high)}")
    logger.info(f"  S4-low: {len(low)}")
    
    if len(high) < 5 or len(low) < 5:
        logger.error("Insufficient samples in groups")
        return None
    
    # KM
    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()
    kmf_high.fit(high['OS_MONTHS'], event_observed=high['OS_STATUS'], label='S4-high')
    kmf_low.fit(low['OS_MONTHS'], event_observed=low['OS_STATUS'], label='S4-low')
    
    # Log-rank
    try:
        results = logrank_test(
            high['OS_MONTHS'], low['OS_MONTHS'],
            high['OS_STATUS'], low['OS_STATUS']
        )
        p_val = results.p_value
        logger.info(f"  Log-rank p = {p_val:.6f}")
    except:
        p_val = 1.0
    
    # Median survival
    med_high = kmf_high.median_survival_time_
    med_low = kmf_low.median_survival_time_
    logger.info(f"  Median: S4-high={med_high:.1f}m, S4-low={med_low:.1f}m")
    
    # Cox
    cox_df = merged_df[['OS_MONTHS', 'OS_STATUS', 's4_class']].dropna()
    cox_df.columns = ['time', 'event', 's4_class']
    cph = CoxPHFitter()
    try:
        cph.fit(cox_df, duration_col='time', event_col='event')
        s = cph.summary
        hr = s['exp(coef)']['s4_class']
        hr_lower = s['exp(coef) lower 95%']['s4_class']
        hr_upper = s['exp(coef) upper 95%']['s4_class']
        p_cox = s['p']['s4_class']
        logger.info(f"  HR = {hr:.3f} (95% CI: {hr_lower:.3f} - {hr_upper:.3f})")
        logger.info(f"  p = {p_cox:.6f}")
    except Exception as e:
        logger.error(f"  Cox failed: {e}")
        hr = hr_lower = hr_upper = p_cox = None
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    kmf_high.plot_survival_function(ax=ax, linewidth=2, color='red')
    kmf_low.plot_survival_function(ax=ax, linewidth=2, color='blue')
    ax.set_title('TCGA-PAAD: S4 Signature and Overall Survival (External Validation)', 
                 fontsize=16, fontweight='bold')
    ax.set_xlabel('Time (months)', fontsize=14)
    ax.set_ylabel('Survival Probability', fontsize=14)
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3)
    
    if p_val is not None and p_val < 1:
        p_text = f'p = {p_val:.4f}' if p_val >= 0.0001 else 'p < 0.0001'
        ax.text(0.7, 0.9, f'Log-rank {p_text}', transform=ax.transAxes, fontsize=14,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    ax.text(0.02, 0.02, f'N={len(merged_df)}\nS4-high: n={len(high)}, S4-low: n={len(low)}',
            transform=ax.transAxes, fontsize=11, verticalalignment='bottom')
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'TCGA_PAAD_external_validation_KM.png', dpi=300)
    plt.savefig(FIGS_DIR / 'TCGA_PAAD_external_validation_KM.pdf')
    plt.close()
    
    logger.info(f"  KM plot saved to: {FIGS_DIR / 'TCGA_PAAD_external_validation_KM.png'}")
    
    return {'hr': hr, 'hr_lower': hr_lower, 'hr_upper': hr_upper, 'p': p_cox, 
            'n': len(merged_df), 'med_high': med_high, 'med_low': med_low, 
            'logrank_p': p_val}

def main():
    logger.info("=" * 60)
    logger.info("TCGA-PAAD EXTERNAL VALIDATION (FIXED OS_STATUS)")
    logger.info("=" * 60)
    
    expr_df = load_tcga_expression()
    sample_df = load_tcga_sample_clinical()
    patient_df = load_tcga_patient_clinical()
    
    if expr_df is None or sample_df is None or patient_df is None:
        return
    
    s4_score = compute_s4_score(expr_df)
    if s4_score is None:
        return
    
    merged_df = sample_df.merge(
        patient_df[['OS_STATUS', 'OS_MONTHS']], 
        left_on='patient_id', 
        right_index=True, 
        how='inner'
    )
    
    logger.info(f"\nMerged clinical: {merged_df.shape}")
    
    merged_df['s4_score'] = merged_df.index.map(s4_score.to_dict())
    merged_df = merged_df.dropna(subset=['s4_score'])
    merged_df['s4_class'] = (merged_df['s4_score'] > merged_df['s4_score'].median()).astype(int)
    
    logger.info(f"  S4-high: {merged_df['s4_class'].sum()}")
    logger.info(f"  S4-low: {len(merged_df) - merged_df['s4_class'].sum()}")
    
    result = run_survival_analysis(merged_df)
    if result is None:
        return
    
    logger.info("\n" + "=" * 60)
    logger.info("EXTERNAL VALIDATION — VERDICT")
    logger.info("=" * 60)
    
    if result['p'] is not None:
        if result['hr'] > 1.2 and result['p'] < 0.05:
            logger.info("🔥🔥🔥 EXTERNAL VALIDATION SUCCESS!")
            logger.info(f"  TCGA-PAAD: HR = {result['hr']:.3f} (95% CI: {result['hr_lower']:.3f} - {result['hr_upper']:.3f})")
            logger.info(f"  p = {result['p']:.6f}")
        elif result['hr'] > 1.0 and result['p'] < 0.10:
            logger.info("🟡 EXTERNAL VALIDATION: BORDERLINE")
            logger.info(f"  TCGA-PAAD: HR = {result['hr']:.3f} (95% CI: {result['hr_lower']:.3f} - {result['hr_upper']:.3f})")
            logger.info(f"  p = {result['p']:.6f}")
        else:
            logger.info("❌ EXTERNAL VALIDATION: NOT SIGNIFICANT")
            logger.info(f"  TCGA-PAAD: HR = {result['hr']:.3f} (95% CI: {result['hr_lower']:.3f} - {result['hr_upper']:.3f})")
            logger.info(f"  p = {result['p']:.6f}")
    
    merged_df.to_csv(SURVIVAL_DIR / "TCGA_PAAD_validation_data.csv", index=True)
    logger.info(f"\n[OK] Results saved to: {SURVIVAL_DIR}")

if __name__ == "__main__":
    main()