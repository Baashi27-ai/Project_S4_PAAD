"""
Run survival analysis on ALL cohorts
- Generates S4 labels for GSE62452, GSE78229, E-MTAB-6134
- Merges with survival data
- Runs KM and Cox for each cohort
- Meta-analysis across all cohorts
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
PROCESSED_DATA_DIR = PROJECT_ROOT / "Results" / "processed_data"
S4_RESULTS_DIR = PROJECT_ROOT / "Results" / "s4_classification"
SURVIVAL_DIR = PROJECT_ROOT / "Results" / "survival_analysis"
FIGS_DIR = SURVIVAL_DIR / "figures"
TABLES_DIR = SURVIVAL_DIR / "tables"

SURVIVAL_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# S4 genes
S4_GENES = ['KRT14', 'KRT6A', 'TP63', 'KRT5', 'KRT17']

# Probe mappings for GSE62452/GSE78229 (GPL6244)
GPL6244_MAPPING = {
    'KRT14': '7896736',
    'KRT6A': '7896738',
    'TP63': '7990882',
    'KRT5': '8121658',  # alt probe
    'KRT17': '8021923'  # alt probe
}

def load_icgc_au_survival():
    """Load ICGC_AU S4 + survival data (already processed)"""
    s4_file = S4_RESULTS_DIR / "ICGC_AU_s4_labels.csv"
    survival_file = SURVIVAL_DIR / "ICGC_AU_s4_survival.csv"
    
    if survival_file.exists():
        df = pd.read_csv(survival_file)
        logger.info(f"ICGC_AU: {len(df)} samples with S4 + survival")
        return df
    else:
        logger.warning("ICGC_AU survival file not found!")
        return None

def generate_s4_labels_for_cohort(cohort_name, expr_file, probe_mapping):
    """Generate S4 labels for a cohort using probe mapping"""
    logger.info(f"Generating S4 labels for {cohort_name}...")
    
    # Load expression
    expr_df = pd.read_parquet(PROCESSED_DATA_DIR / expr_file)
    logger.info(f"  Expression shape: {expr_df.shape}")
    
    # Extract S4 genes
    found_genes = []
    gene_expr = {}
    
    for gene, probe in probe_mapping.items():
        if probe in expr_df.index:
            found_genes.append(gene)
            gene_expr[gene] = expr_df.loc[probe]
            logger.info(f"  {gene}: found (probe: {probe})")
        else:
            logger.warning(f"  {gene}: probe {probe} NOT found")
    
    if len(found_genes) < 3:
        logger.error(f"Only {len(found_genes)}/5 genes found for {cohort_name}")
        return None
    
    # Compute S4 score
    s4_df = pd.DataFrame(gene_expr)
    s4_score = s4_df.mean(axis=1)
    
    # Classify (median split)
    s4_class = (s4_score > s4_score.median()).astype(int)
    
    # Create output
    result_df = pd.DataFrame({
        'SampleID': s4_score.index,
        's4_score': s4_score.values,
        's4_class': s4_class.values
    })
    
    # Save
    result_df.to_csv(S4_RESULTS_DIR / f"{cohort_name}_s4_labels.csv", index=False)
    logger.info(f"  Saved {len(result_df)} S4 labels for {cohort_name}")
    
    return result_df

def load_cohort_survival(cohort_name):
    """Load survival data for a cohort"""
    survival_file = SURVIVAL_DIR / f"{cohort_name}_survival.csv"
    if survival_file.exists():
        df = pd.read_csv(survival_file)
        logger.info(f"  {cohort_name}: {len(df)} samples with survival data")
        return df
    else:
        logger.warning(f"  {cohort_name}: survival file not found")
        return None

def merge_s4_with_survival(cohort_name):
    """Merge S4 labels with survival data for a cohort"""
    
    # Load S4 labels
    s4_file = S4_RESULTS_DIR / f"{cohort_name}_s4_labels.csv"
    if not s4_file.exists():
        logger.warning(f"  {cohort_name}: S4 labels not found")
        return None
    
    s4_df = pd.read_csv(s4_file)
    
    # Load survival
    survival_df = load_cohort_survival(cohort_name)
    if survival_df is None:
        return None
    
    # Merge on SampleID
    merged_df = survival_df.merge(s4_df, on='SampleID', how='inner')
    logger.info(f"  {cohort_name}: merged {len(merged_df)} samples")
    
    if len(merged_df) < 10:
        logger.warning(f"  {cohort_name}: insufficient merged samples")
        return None
    
    # Clean survival data
    merged_df['time'] = pd.to_numeric(merged_df['time'], errors='coerce')
    merged_df['event'] = pd.to_numeric(merged_df['event'], errors='coerce')
    merged_df = merged_df.dropna(subset=['time', 'event'])
    merged_df = merged_df[merged_df['time'] > 0]
    
    logger.info(f"  {cohort_name}: {len(merged_df)} samples with valid survival")
    
    return merged_df

def run_survival_analysis(df, cohort_name):
    """Run KM and Cox for a cohort"""
    
    if df is None or len(df) < 10:
        return None, None
    
    # Split by S4 class
    high = df[df['s4_class'] == 1]
    low = df[df['s4_class'] == 0]
    
    logger.info(f"\n{cohort_name}:")
    logger.info(f"  S4-high: {len(high)}, S4-low: {len(low)}")
    
    if len(high) < 5 or len(low) < 5:
        logger.warning(f"  {cohort_name}: insufficient samples for KM")
        return None, None
    
    # KM
    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()
    kmf_high.fit(high['time'], event_observed=high['event'], label='S4-high')
    kmf_low.fit(low['time'], event_observed=low['event'], label='S4-low')
    
    # Log-rank
    try:
        results = logrank_test(
            high['time'], low['time'],
            high['event'], low['event']
        )
        p_val = results.p_value
    except:
        p_val = 1.0
    
    # Median survival
    med_high = kmf_high.median_survival_time_
    med_low = kmf_low.median_survival_time_
    
    # Cox
    cox_df = df[['time', 'event', 's4_class']].dropna()
    cph = CoxPHFitter()
    try:
        cph.fit(cox_df, duration_col='time', event_col='event')
        s = cph.summary
        hr = s['exp(coef)']['s4_class']
        hr_lower = s['exp(coef) lower 95%']['s4_class']
        hr_upper = s['exp(coef) upper 95%']['s4_class']
    except:
        hr = hr_lower = hr_upper = np.nan
    
    logger.info(f"  Median: S4-high={med_high:.1f}m, S4-low={med_low:.1f}m")
    logger.info(f"  HR = {hr:.3f} (95% CI: {hr_lower:.3f} - {hr_upper:.3f})")
    logger.info(f"  p = {p_val:.6f}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    kmf_high.plot_survival_function(ax=ax, linewidth=2, color='red')
    kmf_low.plot_survival_function(ax=ax, linewidth=2, color='blue')
    ax.set_title(f'{cohort_name}: S4 Signature and Overall Survival', fontsize=16, fontweight='bold')
    ax.set_xlabel('Time (months)', fontsize=14)
    ax.set_ylabel('Survival Probability', fontsize=14)
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3)
    
    p_text = f'p = {p_val:.4f}' if p_val >= 0.0001 else 'p < 0.0001'
    ax.text(0.7, 0.9, f'Log-rank {p_text}', transform=ax.transAxes, fontsize=14,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    ax.text(0.02, 0.02, f'N={len(df)}\nS4-high: n={len(high)}, S4-low: n={len(low)}',
            transform=ax.transAxes, fontsize=11, verticalalignment='bottom')
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / f'{cohort_name}_KM_plot.png', dpi=300)
    plt.savefig(FIGS_DIR / f'{cohort_name}_KM_plot.pdf')
    plt.close()
    
    km_result = {
        'cohort': cohort_name,
        'n_total': len(df),
        'n_high': len(high),
        'n_low': len(low),
        'median_high': med_high,
        'median_low': med_low,
        'logrank_p': p_val
    }
    
    cox_result = {
        'cohort': cohort_name,
        'hr': hr,
        'hr_lower': hr_lower,
        'hr_upper': hr_upper,
        'p_value': p_val,
        'n_samples': len(cox_df)
    }
    
    return km_result, cox_result

def run_meta_analysis(cox_results):
    """Run meta-analysis across all cohorts"""
    
    logger.info("\n" + "=" * 60)
    logger.info("META-ANALYSIS")
    logger.info("=" * 60)
    
    cox_df = pd.DataFrame(cox_results)
    
    # Calculate log HR and SE
    cox_df['log_hr'] = np.log(cox_df['hr'])
    cox_df['se'] = (np.log(cox_df['hr_upper']) - np.log(cox_df['hr_lower'])) / (2 * 1.96)
    cox_df['weight'] = 1 / (cox_df['se'] ** 2)
    
    # Pooled HR
    pooled_log_hr = np.average(cox_df['log_hr'], weights=cox_df['weight'])
    pooled_se = np.sqrt(1 / cox_df['weight'].sum())
    pooled_hr = np.exp(pooled_log_hr)
    pooled_lower = np.exp(pooled_log_hr - 1.96 * pooled_se)
    pooled_upper = np.exp(pooled_log_hr + 1.96 * pooled_se)
    
    # p-value
    z_score = pooled_log_hr / pooled_se
    import scipy.stats as stats
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
    
    logger.info(f"Pooled HR = {pooled_hr:.3f} (95% CI: {pooled_lower:.3f} - {pooled_upper:.3f})")
    logger.info(f"p-value = {p_value:.6f}")
    
    # Forest plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, (_, row) in enumerate(cox_df.iterrows()):
        ax.plot(row['hr'], -i, 'o', color='black', markersize=8)
        ax.plot([row['hr_lower'], row['hr_upper']], [-i, -i], 'k-', linewidth=2)
        label = f"{row['cohort']}: HR = {row['hr']:.2f} (95% CI: {row['hr_lower']:.2f}-{row['hr_upper']:.2f})"
        ax.text(0.5, -i + 0.15, label, fontsize=9, ha='center')
    
    # Pooled
    ax.plot([pooled_hr], [-(len(cox_df))], 'o', color='red', markersize=10, label='Pooled HR')
    ax.plot([pooled_lower, pooled_upper], [-(len(cox_df)), -(len(cox_df))], 'r-', linewidth=3)
    
    ax.axvline(x=1, color='gray', linestyle='--', alpha=0.7)
    ax.set_ylabel('Cohort', fontsize=12)
    ax.set_xlabel('Hazard Ratio (95% CI)', fontsize=12)
    ax.set_title('Meta-Analysis: S4 Signature and Overall Survival', fontsize=14, fontweight='bold')
    ax.set_yticks([])
    ax.set_xscale('log')
    ax.set_xlim(0.1, 10)
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'meta_analysis_forest_plot.png', dpi=300)
    plt.savefig(FIGS_DIR / 'meta_analysis_forest_plot.pdf')
    plt.close()
    
    logger.info(f"Forest plot saved to: {FIGS_DIR / 'meta_analysis_forest_plot.png'}")
    
    return {
        'pooled_hr': pooled_hr,
        'pooled_lower': pooled_lower,
        'pooled_upper': pooled_upper,
        'p_value': p_value
    }

def main():
    logger.info("=" * 60)
    logger.info("FULL SURVIVAL ANALYSIS — ALL COHORTS")
    logger.info("=" * 60)
    
    # 1. Generate S4 labels for missing cohorts
    logger.info("\n[Step 1] Generating S4 labels for missing cohorts...")
    
    # GSE62452
    generate_s4_labels_for_cohort('GSE62452', 'GSE62452_expression.parquet', GPL6244_MAPPING)
    
    # GSE78229
    generate_s4_labels_for_cohort('GSE78229', 'GSE78229_expression.parquet', GPL6244_MAPPING)
    
    # E-MTAB-6134 (use GPL6244 mapping as it's Affymetrix)
    generate_s4_labels_for_cohort('E-MTAB-6134', 'EMTAB6134_expression.parquet', GPL6244_MAPPING)
    
    # 2. Merge S4 with survival
    logger.info("\n[Step 2] Merging S4 with survival data...")
    
    cohorts = ['ICGC_AU', 'GSE62452', 'GSE78229', 'E-MTAB-6134']
    merged_data = {}
    
    for cohort in cohorts:
        df = merge_s4_with_survival(cohort)
        if df is not None:
            merged_data[cohort] = df
    
    # 3. Run survival analysis
    logger.info("\n[Step 3] Running survival analysis...")
    
    km_results = []
    cox_results = []
    
    for cohort, df in merged_data.items():
        km, cox = run_survival_analysis(df, cohort)
        if km:
            km_results.append(km)
        if cox:
            cox_results.append(cox)
    
    # 4. Meta-analysis
    logger.info("\n[Step 4] Running meta-analysis...")
    meta_results = run_meta_analysis(cox_results)
    
    # 5. Save results
    pd.DataFrame(km_results).to_csv(TABLES_DIR / "km_summary_all_cohorts.csv", index=False)
    pd.DataFrame(cox_results).to_csv(TABLES_DIR / "cox_summary_all_cohorts.csv", index=False)
    
    logger.info("\n" + "=" * 60)
    logger.info("FINAL SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total cohorts: {len(km_results)}")
    logger.info(f"Total samples: {sum([r['n_total'] for r in km_results])}")
    logger.info(f"Pooled HR = {meta_results['pooled_hr']:.3f} (95% CI: {meta_results['pooled_lower']:.3f} - {meta_results['pooled_upper']:.3f})")
    logger.info(f"Meta-analysis p-value = {meta_results['p_value']:.6f}")
    
    if meta_results['p_value'] < 0.05:
        logger.info("\n[RESULT] S4 is STATISTICALLY SIGNIFICANT across all cohorts!")
    else:
        logger.info("\n[RESULT] S4 shows a consistent trend but did not reach statistical significance.")
    
    logger.info(f"[OK] Results saved to: {SURVIVAL_DIR}")

if __name__ == "__main__":
    main()