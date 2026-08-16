"""
Continuous S4 Analysis — Treat S4 as a continuous variable
Report HR per 1-unit increase and per 1-SD increase
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
SURVIVAL_DIR = PROJECT_ROOT / "Results" / "survival_analysis"
FIGS_DIR = SURVIVAL_DIR / "figures"
TABLES_DIR = SURVIVAL_DIR / "tables"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def load_cohort_data(cohort_name):
    """Load merged S4 + survival data"""
    file_path = SURVIVAL_DIR / f"{cohort_name}_s4_survival.csv"
    if not file_path.exists():
        logger.warning(f"  {cohort_name}: file not found")
        return None
    
    df = pd.read_csv(file_path)
    
    # Identify columns
    time_col = None
    event_col = None
    s4_col = None
    s4_score_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if 'time' in col_lower and 'status' not in col_lower and 'event' not in col_lower:
            time_col = col
        if 'event' in col_lower or 'status' in col_lower:
            if 's4' not in col_lower:
                event_col = col
        if 's4_class' in col_lower:
            s4_col = col
        if 's4_score' in col_lower:
            s4_score_col = col
    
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
    
    # Clean the data
    clean_df = pd.DataFrame()
    clean_df['time'] = pd.to_numeric(df[time_col], errors='coerce') if time_col else None
    clean_df['event'] = pd.to_numeric(df[event_col], errors='coerce') if event_col else None
    clean_df['s4_score'] = pd.to_numeric(df[s4_score_col], errors='coerce') if s4_score_col else None
    clean_df['s4_class'] = pd.to_numeric(df[s4_col], errors='coerce') if s4_col else None
    
    # Drop rows with missing data
    clean_df = clean_df.dropna(subset=['time', 'event', 's4_score'])
    clean_df = clean_df[clean_df['time'] > 0]
    
    logger.info(f"  {cohort_name}: {len(clean_df)} samples with continuous S4")
    
    return clean_df

def run_continuous_cox(df, cohort_name):
    """Run Cox regression with S4 as continuous variable"""
    
    if df is None or len(df) < 20:
        return None
    
    # Z-score transform for interpretability
    s4_mean = df['s4_score'].mean()
    s4_std = df['s4_score'].std()
    df['s4_zscore'] = (df['s4_score'] - s4_mean) / s4_std
    
    logger.info(f"\n{cohort_name}:")
    logger.info(f"  S4 score range: {df['s4_score'].min():.2f} - {df['s4_score'].max():.2f}")
    logger.info(f"  S4 score mean: {s4_mean:.2f}, SD: {s4_std:.2f}")
    
    # Model 1: Continuous S4 (raw score)
    cph_raw = CoxPHFitter()
    cox_df_raw = df[['time', 'event', 's4_score']].dropna()
    
    try:
        cph_raw.fit(cox_df_raw, duration_col='time', event_col='event')
        summary_raw = cph_raw.summary
        
        hr_raw = summary_raw.loc['s4_score', 'exp(coef)']
        hr_raw_lower = summary_raw.loc['s4_score', 'exp(coef) lower 95%']
        hr_raw_upper = summary_raw.loc['s4_score', 'exp(coef) upper 95%']
        p_raw = summary_raw.loc['s4_score', 'p']
        
        logger.info(f"  Continuous S4 (per 1-unit): HR = {hr_raw:.3f} (95% CI: {hr_raw_lower:.3f} - {hr_raw_upper:.3f})")
        logger.info(f"  p = {p_raw:.6f}")
    except Exception as e:
        logger.error(f"  Raw Cox failed: {e}")
        hr_raw = hr_raw_lower = hr_raw_upper = p_raw = None
    
    # Model 2: Z-score transformed S4 (per 1-SD increase)
    cph_z = CoxPHFitter()
    cox_df_z = df[['time', 'event', 's4_zscore']].dropna()
    
    try:
        cph_z.fit(cox_df_z, duration_col='time', event_col='event')
        summary_z = cph_z.summary
        
        hr_z = summary_z.loc['s4_zscore', 'exp(coef)']
        hr_z_lower = summary_z.loc['s4_zscore', 'exp(coef) lower 95%']
        hr_z_upper = summary_z.loc['s4_zscore', 'exp(coef) upper 95%']
        p_z = summary_z.loc['s4_zscore', 'p']
        
        logger.info(f"  Continuous S4 (per 1-SD increase): HR = {hr_z:.3f} (95% CI: {hr_z_lower:.3f} - {hr_z_upper:.3f})")
        logger.info(f"  p = {p_z:.6f}")
    except Exception as e:
        logger.error(f"  Z-score Cox failed: {e}")
        hr_z = hr_z_lower = hr_z_upper = p_z = None
    
    # Model 3: S4 as categorical (for comparison)
    if 's4_class' in df.columns:
        cph_cat = CoxPHFitter()
        cox_df_cat = df[['time', 'event', 's4_class']].dropna()
        
        try:
            cph_cat.fit(cox_df_cat, duration_col='time', event_col='event')
            summary_cat = cph_cat.summary
            
            hr_cat = summary_cat.loc['s4_class', 'exp(coef)']
            hr_cat_lower = summary_cat.loc['s4_class', 'exp(coef) lower 95%']
            hr_cat_upper = summary_cat.loc['s4_class', 'exp(coef) upper 95%']
            p_cat = summary_cat.loc['s4_class', 'p']
            
            logger.info(f"  Categorical S4 (median split): HR = {hr_cat:.3f} (95% CI: {hr_cat_lower:.3f} - {hr_cat_upper:.3f})")
            logger.info(f"  p = {p_cat:.6f}")
        except:
            hr_cat = hr_cat_lower = hr_cat_upper = p_cat = None
    else:
        hr_cat = hr_cat_lower = hr_cat_upper = p_cat = None
    
    return {
        'cohort': cohort_name,
        'n': len(df),
        's4_mean': s4_mean,
        's4_std': s4_std,
        'hr_raw': hr_raw,
        'hr_raw_lower': hr_raw_lower,
        'hr_raw_upper': hr_raw_upper,
        'p_raw': p_raw,
        'hr_z': hr_z,
        'hr_z_lower': hr_z_lower,
        'hr_z_upper': hr_z_upper,
        'p_z': p_z,
        'hr_cat': hr_cat,
        'hr_cat_lower': hr_cat_lower,
        'hr_cat_upper': hr_cat_upper,
        'p_cat': p_cat
    }

def main():
    logger.info("=" * 60)
    logger.info("CONTINUOUS S4 ANALYSIS — ALL COHORTS")
    logger.info("=" * 60)
    
    cohorts = ['ICGC_AU', 'ICGC_CA', 'GSE78229', 'E-MTAB-6134']
    
    results = []
    
    for cohort in cohorts:
        logger.info(f"\n{'#'*60}")
        logger.info(f"COHORT: {cohort}")
        logger.info(f"{'#'*60}")
        
        df = load_cohort_data(cohort)
        if df is None:
            continue
        
        result = run_continuous_cox(df, cohort)
        if result:
            results.append(result)
    
    # Summary table
    logger.info("\n" + "=" * 60)
    logger.info("CONTINUOUS S4 — SUMMARY")
    logger.info("=" * 60)
    
    if results:
        summary_df = pd.DataFrame(results)
        
        # Create a clean summary table
        clean_summary = summary_df[['cohort', 'n', 's4_mean', 's4_std', 
                                    'hr_z', 'hr_z_lower', 'hr_z_upper', 'p_z',
                                    'hr_cat', 'hr_cat_lower', 'hr_cat_upper', 'p_cat']].copy()
        
        logger.info("\n" + clean_summary.to_string(index=False))
        
        # Save
        clean_summary.to_csv(TABLES_DIR / "continuous_s4_summary.csv", index=False)
        
        # Interpretation
        logger.info("\n" + "=" * 60)
        logger.info("INTERPRETATION")
        logger.info("=" * 60)
        
        for _, row in clean_summary.iterrows():
            if row['p_z'] is not None and row['p_z'] < 0.05:
                logger.info(f"  ✅ {row['cohort']}: S4 is SIGNIFICANT as continuous variable (HR per 1-SD = {row['hr_z']:.3f}, p = {row['p_z']:.6f})")
            else:
                logger.info(f"  ⚠️ {row['cohort']}: S4 NOT significant as continuous variable (p = {row['p_z']:.6f})")
        
        # Overall verdict
        sig_cohorts = [r for r in results if r['p_z'] is not None and r['p_z'] < 0.05]
        if len(sig_cohorts) >= 2:
            logger.info("\n🔥 S4 shows consistent dose-response relationship across multiple cohorts.")
        elif len(sig_cohorts) == 1:
            logger.info("\n🟡 S4 shows dose-response relationship in some cohorts but not all.")
        else:
            logger.info("\n❌ S4 does NOT show a consistent dose-response relationship.")
    
    logger.info(f"\n[OK] Results saved to: {TABLES_DIR / 'continuous_s4_summary.csv'}")

if __name__ == "__main__":
    main()