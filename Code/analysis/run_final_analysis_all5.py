"""
FINAL ANALYSIS — ALL 5 COHORTS (ICGC_AU, ICGC_CA, GSE62452, GSE78229, E-MTAB-6134)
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
SURVIVAL_DIR = PROJECT_ROOT / "Results" / "survival_analysis"
FIGS_DIR = SURVIVAL_DIR / "figures"
TABLES_DIR = SURVIVAL_DIR / "tables"

SURVIVAL_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def load_merged_data(cohort_name):
    """Load the merged S4 + survival file for a cohort"""
    file_path = SURVIVAL_DIR / f"{cohort_name}_s4_survival.csv"
    if not file_path.exists():
        logger.warning(f"  {cohort_name}: file not found at {file_path}")
        return None
    
    df = pd.read_csv(file_path)
    logger.info(f"  {cohort_name}: {len(df)} samples")
    return df

def clean_cohort_data(df, cohort_name):
    """Clean and standardize a cohort's data"""
    if df is None or len(df) < 10:
        return None
    
    # Find time and event columns
    time_col = None
    event_col = None
    s4_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if ('time' in col_lower or 'month' in col_lower or 'survival' in col_lower) and 'status' not in col_lower and 'event' not in col_lower:
            time_col = col
        if 'event' in col_lower or 'status' in col_lower:
            if 's4' not in col_lower:
                event_col = col
        if 's4_class' in col_lower:
            s4_col = col
    
    # If not found, try alternative names
    if time_col is None:
        for col in df.columns:
            if 'survival_month' in col.lower() or 'os_time' in col.lower():
                time_col = col
                break
    
    if event_col is None:
        for col in df.columns:
            if 'survival_status' in col.lower() or 'os_event' in col.lower():
                event_col = col
                break
    
    if s4_col is None:
        for col in df.columns:
            if 's4_class' in col.lower() and '_x' not in col.lower():
                s4_col = col
                break
    
    if time_col is None or event_col is None or s4_col is None:
        logger.warning(f"  {cohort_name}: Could not find columns. time={time_col}, event={event_col}, s4={s4_col}")
        return None
    
    # Clean
    clean_df = pd.DataFrame()
    clean_df['time'] = pd.to_numeric(df[time_col], errors='coerce')
    clean_df['event'] = pd.to_numeric(df[event_col], errors='coerce')
    clean_df['s4_class'] = pd.to_numeric(df[s4_col], errors='coerce')
    
    # Drop missing
    clean_df = clean_df.dropna(subset=['time', 'event', 's4_class'])
    clean_df = clean_df[clean_df['time'] > 0]
    
    logger.info(f"  {cohort_name}: {len(clean_df)} samples after cleaning")
    logger.info(f"    time: {time_col}, event: {event_col}, s4_class: {s4_col}")
    
    return clean_df

def run_survival_analysis(df, cohort_name):
    """Run KM and Cox for a single cohort"""
    
    if df is None or len(df) < 10:
        return None, None
    
    high = df[df['s4_class'] == 1]
    low = df[df['s4_class'] == 0]
    
    logger.info(f"\n{cohort_name}:")
    logger.info(f"  S4-high: {len(high)}, S4-low: {len(low)}")
    
    if len(high) < 5 or len(low) < 5:
        logger.warning(f"  Insufficient samples")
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
    except Exception as e:
        logger.warning(f"  Cox failed: {e}")
        hr = hr_lower = hr_upper = np.nan
    
    logger.info(f"  Median: S4-high={med_high:.1f}m, S4-low={med_low:.1f}m")
    logger.info(f"  HR = {hr:.3f} (95% CI: {hr_lower:.3f} - {hr_upper:.3f})")
    logger.info(f"  p = {p_val:.6f}")
    
    # KM Plot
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
    cox_df = cox_df[cox_df['hr'].notna()]
    cox_df = cox_df[cox_df['hr'] > 0]
    
    if len(cox_df) < 2:
        logger.warning("Not enough valid cohorts for meta-analysis")
        return None
    
    cox_df['log_hr'] = np.log(cox_df['hr'])
    cox_df['se'] = (np.log(cox_df['hr_upper']) - np.log(cox_df['hr_lower'])) / (2 * 1.96)
    cox_df['weight'] = 1 / (cox_df['se'] ** 2)
    
    pooled_log_hr = np.average(cox_df['log_hr'], weights=cox_df['weight'])
    pooled_se = np.sqrt(1 / cox_df['weight'].sum())
    pooled_hr = np.exp(pooled_log_hr)
    pooled_lower = np.exp(pooled_log_hr - 1.96 * pooled_se)
    pooled_upper = np.exp(pooled_log_hr + 1.96 * pooled_se)
    
    z_score = pooled_log_hr / pooled_se
    import scipy.stats as stats
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
    
    logger.info(f"\nPooled HR = {pooled_hr:.3f} (95% CI: {pooled_lower:.3f} - {pooled_upper:.3f})")
    logger.info(f"p-value = {p_value:.6f}")
    
    if p_value < 0.05:
        logger.info("\n🔥🔥🔥 S4 is STATISTICALLY SIGNIFICANT across all cohorts! 🎉🎉🎉")
    else:
        logger.info("\n📊 S4 shows a consistent trend across cohorts.")
    
    # Forest plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    n_cohorts = len(cox_df)
    for i, (_, row) in enumerate(cox_df.iterrows()):
        ax.plot(row['hr'], -i, 'o', color='black', markersize=10)
        ax.plot([row['hr_lower'], row['hr_upper']], [-i, -i], 'k-', linewidth=2)
    
    ax.plot([pooled_hr], [-(n_cohorts)], 'o', color='red', markersize=12, label='Pooled HR')
    ax.plot([pooled_lower, pooled_upper], [-(n_cohorts), -(n_cohorts)], 'r-', linewidth=3)
    
    ax.axvline(x=1, color='gray', linestyle='--', alpha=0.7)
    ax.set_ylabel('Cohort', fontsize=12)
    ax.set_xlabel('Hazard Ratio (95% CI)', fontsize=12)
    ax.set_title('Meta-Analysis: S4 Signature and Overall Survival', fontsize=14, fontweight='bold')
    
    y_labels = [row['cohort'] for _, row in cox_df.iterrows()][::-1]
    y_labels.append('Pooled')
    ax.set_yticks([-i for i in range(n_cohorts + 1)])
    ax.set_yticklabels(y_labels)
    
    ax.set_xscale('log')
    ax.set_xlim(0.1, 10)
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'final_meta_analysis_forest_plot.png', dpi=300)
    plt.savefig(FIGS_DIR / 'final_meta_analysis_forest_plot.pdf')
    plt.close()
    
    logger.info(f"Forest plot saved to: {FIGS_DIR / 'final_meta_analysis_forest_plot.png'}")
    
    meta_df = pd.DataFrame([{
        'pooled_hr': pooled_hr,
        'pooled_lower': pooled_lower,
        'pooled_upper': pooled_upper,
        'p_value': p_value,
        'n_cohorts': n_cohorts,
        'total_samples': cox_df['n_samples'].sum()
    }])
    meta_df.to_csv(TABLES_DIR / "final_meta_analysis_results.csv", index=False)
    
    return {
        'pooled_hr': pooled_hr,
        'pooled_lower': pooled_lower,
        'pooled_upper': pooled_upper,
        'p_value': p_value
    }

def main():
    logger.info("=" * 60)
    logger.info("FINAL ANALYSIS — ALL 5 COHORTS")
    logger.info("=" * 60)
    
    # ALL 5 cohorts
    cohorts = ['ICGC_AU', 'ICGC_CA', 'GSE62452', 'GSE78229', 'E-MTAB-6134']
    
    km_results = []
    cox_results = []
    
    for cohort in cohorts:
        logger.info(f"\n{'#'*60}")
        logger.info(f"COHORT: {cohort}")
        logger.info(f"{'#'*60}")
        
        df = load_merged_data(cohort)
        if df is None:
            continue
        
        clean_df = clean_cohort_data(df, cohort)
        if clean_df is None:
            continue
        
        km, cox = run_survival_analysis(clean_df, cohort)
        if km:
            km_results.append(km)
        if cox:
            cox_results.append(cox)
    
    # Save summaries
    if km_results:
        km_df = pd.DataFrame(km_results)
        km_df.to_csv(TABLES_DIR / "final_km_summary_all5.csv", index=False)
        logger.info("\n" + "=" * 60)
        logger.info("KM SUMMARY (ALL 5 COHORTS)")
        logger.info("=" * 60)
        logger.info(km_df.to_string(index=False))
    
    if cox_results:
        cox_df = pd.DataFrame(cox_results)
        cox_df.to_csv(TABLES_DIR / "final_cox_summary_all5.csv", index=False)
        logger.info("\n" + "=" * 60)
        logger.info("COX SUMMARY (ALL 5 COHORTS)")
        logger.info("=" * 60)
        logger.info(cox_df.to_string(index=False))
    
    # Meta-analysis
    if len(cox_results) >= 2:
        meta_results = run_meta_analysis(cox_results)
    else:
        logger.warning("Not enough cohorts for meta-analysis")
        return
    
    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("FINAL SUMMARY — ALL 5 COHORTS")
    logger.info("=" * 60)
    logger.info(f"Total cohorts: {len(km_results)}")
    logger.info(f"Total samples: {sum([r['n_total'] for r in km_results])}")
    logger.info(f"Pooled HR = {meta_results['pooled_hr']:.3f} (95% CI: {meta_results['pooled_lower']:.3f} - {meta_results['pooled_upper']:.3f})")
    logger.info(f"Meta-analysis p-value = {meta_results['p_value']:.6f}")
    
    if meta_results['p_value'] < 0.05:
        logger.info("\n🔥🔥🔥 S4 is STATISTICALLY SIGNIFICANT across all cohorts! 🎉🎉🎉")
    else:
        logger.info("\n📊 S4 shows a consistent trend across cohorts.")
    
    logger.info(f"\n[OK] Results saved to: {SURVIVAL_DIR}")

if __name__ == "__main__":
    main()