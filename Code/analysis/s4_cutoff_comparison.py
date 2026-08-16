"""
Try different S4 cutoffs to find optimal classification
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
S4_RESULTS_DIR = PROJECT_ROOT / "Results" / "s4_classification"
SURVIVAL_DIR = PROJECT_ROOT / "Results" / "survival_analysis"
TABLES_DIR = SURVIVAL_DIR / "tables"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("=" * 60)
    logger.info("TESTING DIFFERENT S4 CUTOFFS")
    logger.info("=" * 60)
    
    # Load S4 scores
    s4_df = pd.read_csv(S4_RESULTS_DIR / "ICGC_AU_s4_scores.csv")
    s4_df['patient_id'] = s4_df['sample_id'].astype(str).str.replace('-01$', '', regex=True)
    s4_df.columns = ['sample_id', 's4_score', 'patient_id']
    
    # Load clinical data
    clinical_file = PROJECT_ROOT / "Raw Data" / "ICGC-PACA-AU" / "data_clinical_patient.txt"
    with open(clinical_file, 'r') as f:
        lines = f.readlines()
    
    header_line = lines[4].strip().lstrip('#')
    headers = header_line.split('\t')
    
    data = []
    for line in lines[5:]:
        parts = line.strip().split('\t')
        if len(parts) >= len(headers):
            data.append(parts)
    
    clinical_df = pd.DataFrame(data, columns=headers)
    clinical_df['patient_id'] = clinical_df['PATIENT_ID'].astype(str).str.strip()
    clinical_df['os_months'] = pd.to_numeric(clinical_df['OS_MONTHS'], errors='coerce')
    clinical_df['os_status'] = clinical_df['OS_STATUS'].astype(str).str.strip().apply(
        lambda x: 1 if 'DECEASED' in str(x).upper() else 0
    )
    
    # Merge
    merged_df = clinical_df.merge(s4_df, on='patient_id', how='inner')
    merged_df = merged_df.dropna(subset=['os_months', 'os_status', 's4_score'])
    merged_df = merged_df[merged_df['os_months'] > 0]
    
    logger.info(f"Samples: {len(merged_df)}")
    
    # Test different cutoffs
    cutoffs = {
        'median': 0.5,
        'upper_quartile': 0.75,
        'lower_quartile': 0.25,
        'top_tertile': 0.667,
        'bottom_tertile': 0.333
    }
    
    results = []
    
    for name, quantile in cutoffs.items():
        if name == 'median':
            threshold = merged_df['s4_score'].median()
        else:
            threshold = merged_df['s4_score'].quantile(quantile)
        
        # For high groups (top quantile)
        if quantile >= 0.5:
            merged_df['s4_class'] = (merged_df['s4_score'] >= threshold).astype(int)
            label = f"{name}_high"
        else:
            # For low groups (bottom quantile)
            merged_df['s4_class'] = (merged_df['s4_score'] <= threshold).astype(int)
            label = f"{name}_low"
        
        high = merged_df[merged_df['s4_class'] == 1]
        low = merged_df[merged_df['s4_class'] == 0]
        
        if len(high) < 10 or len(low) < 10:
            logger.warning(f"Skipping {label}: n_high={len(high)}, n_low={len(low)}")
            continue
        
        # Log-rank test
        try:
            results_test = logrank_test(
                high['os_months'], low['os_months'],
                high['os_status'], low['os_status']
            )
            p_val = results_test.p_value
        except:
            p_val = np.nan
        
        # Cox regression
        cox_df = merged_df[['os_months', 'os_status', 's4_class']].dropna()
        cph = CoxPHFitter()
        try:
            cph.fit(cox_df, duration_col='os_months', event_col='os_status')
            s = cph.summary
            hr = s['exp(coef)']['s4_class']
            hr_lower = s['exp(coef) lower 95%']['s4_class']
            hr_upper = s['exp(coef) upper 95%']['s4_class']
        except:
            hr = hr_lower = hr_upper = np.nan
        
        logger.info(f"\n{label}:")
        logger.info(f"  n_high={len(high)}, n_low={len(low)}")
        logger.info(f"  HR = {hr:.3f} (95% CI: {hr_lower:.3f} - {hr_upper:.3f})")
        logger.info(f"  p = {p_val:.6f}")
        
        results.append({
            'cutoff': label,
            'n_high': len(high),
            'n_low': len(low),
            'hr': hr,
            'hr_lower': hr_lower,
            'hr_upper': hr_upper,
            'p_value': p_val
        })
    
    # Save results
    pd.DataFrame(results).to_csv(TABLES_DIR / "s4_cutoff_comparison.csv", index=False)
    logger.info("\n[OK] Results saved to: " + str(TABLES_DIR / "s4_cutoff_comparison.csv"))

if __name__ == "__main__":
    main()