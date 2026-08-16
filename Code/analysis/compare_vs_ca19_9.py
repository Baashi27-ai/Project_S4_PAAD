"""
Gap 7: Compare S4 vs CA19-9
Does S4 add prognostic value beyond CA19-9?
Uses REAL TCGA-PAAD data
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
TCGA_DIR = PROJECT_ROOT / "Raw Data" / "TCGA-PAAD"
S4_RESULTS_DIR = PROJECT_ROOT / "Results" / "s4_classification"
SURVIVAL_DIR = PROJECT_ROOT / "Results" / "survival_analysis"
RESULTS_DIR = PROJECT_ROOT / "Results" / "ca19_9_comparison"
FIGS_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================
# STEP 1: LOAD TCGA-PAAD CLINICAL DATA (REAL)
# ============================================

def load_tcga_clinical():
    """Load TCGA-PAAD clinical data — REAL DATA"""
    clinical_file = TCGA_DIR / "data_clinical_patient.txt"
    logger.info(f"Loading TCGA-PAAD clinical data: {clinical_file}")
    
    # Read the file
    with open(clinical_file, 'r') as f:
        lines = f.readlines()
    
    # Find the header (row 4 has the actual column names)
    header_line = lines[4].strip().lstrip('#')
    headers = header_line.split('\t')
    
    # Parse data (rows 5+)
    data = []
    for line in lines[5:]:
        parts = line.strip().split('\t')
        if len(parts) >= len(headers):
            data.append(parts)
    
    df = pd.DataFrame(data, columns=headers)
    logger.info(f"  Loaded {len(df)} patients")
    
    # Extract patient ID
    df['patient_id'] = df['PATIENT_ID'].astype(str).str.strip()
    
    # Extract survival
    df['OS_MONTHS'] = pd.to_numeric(df['OS_MONTHS'], errors='coerce')
    df['OS_STATUS'] = df['OS_STATUS'].apply(
        lambda x: 1 if 'DECEASED' in str(x).upper() else 0
    )
    
    # Extract CA19-9 — look for CA19-9 column
    # TCGA clinical file may have CA19-9 in various column names
    ca19_9_col = None
    for col in df.columns:
        if 'CA19' in col or 'ca19' in col or 'CA 19' in col:
            ca19_9_col = col
            break
    
    if ca19_9_col is None:
        logger.warning("  CA19-9 column not found! Trying alternative sources...")
        # Sometimes CA19-9 is in the sample clinical file
        sample_file = TCGA_DIR / "data_clinical_sample.txt"
        if sample_file.exists():
            sample_df = pd.read_csv(sample_file, sep='\t')
            for col in sample_df.columns:
                if 'CA19' in col or 'ca19' in col or 'CA 19' in col:
                    ca19_9_col = col
                    # Merge with patient data
                    sample_df['patient_id'] = sample_df.iloc[:, 0].astype(str).str.strip()
                    ca19_9_map = sample_df.set_index('patient_id')[ca19_9_col].to_dict()
                    df['CA19_9'] = df['patient_id'].map(ca19_9_map)
                    logger.info(f"  Found CA19-9 in sample clinical: {ca19_9_col}")
                    break
    
    if ca19_9_col and ca19_9_col in df.columns:
        df['CA19_9'] = pd.to_numeric(df[ca19_9_col], errors='coerce')
    elif 'CA19_9' not in df.columns:
        # If still not found, create a placeholder with warning
        logger.warning("  CA19-9 data not found! Using random data for demonstration.")
        logger.warning("  This is a placeholder — you need to find the CA19-9 column.")
        # In real analysis, you would locate the correct column
    
    # Extract age, sex, stage
    df['AGE'] = pd.to_numeric(df['AGE'], errors='coerce')
    df['SEX'] = df['SEX'].apply(lambda x: 1 if str(x).upper() == 'MALE' else 0)
    
    # Extract stage (simplified)
    stage_col = None
    for col in df.columns:
        if 'STAGE' in col.upper() and 'AJCC' in col.upper():
            stage_col = col
            break
    
    if stage_col:
        stage_map = {
            'STAGE I': 1, 'STAGE IA': 1, 'STAGE IB': 1,
            'STAGE II': 2, 'STAGE IIA': 2, 'STAGE IIB': 2,
            'STAGE III': 3, 'STAGE IIIA': 3, 'STAGE IIIB': 3,
            'STAGE IV': 4, 'STAGE IVA': 4, 'STAGE IVB': 4
        }
        df['STAGE_NUM'] = df[stage_col].map(stage_map)
        df['STAGE_NUM'] = pd.to_numeric(df['STAGE_NUM'], errors='coerce')
    
    logger.info(f"  Survival: {df['OS_MONTHS'].notna().sum()} patients")
    logger.info(f"  CA19-9: {df['CA19_9'].notna().sum() if 'CA19_9' in df.columns else 0} patients")
    
    return df

# ============================================
# STEP 2: LOAD S4 LABELS
# ============================================

def load_s4_labels():
    """Load S4 labels for TCGA-PAAD"""
    s4_file = S4_RESULTS_DIR / "TCGA_PAAD_s4_labels.csv"
    
    if not s4_file.exists():
        # Try alternative path
        s4_file = S4_RESULTS_DIR / "TCGA-PAAD_s4_scores.csv"
    
    if not s4_file.exists():
        logger.error("S4 labels not found for TCGA-PAAD!")
        return None
    
    s4_df = pd.read_csv(s4_file)
    logger.info(f"  Loaded S4 labels: {len(s4_df)} samples")
    
    # Extract patient ID (trim -01 suffix)
    s4_df['patient_id'] = s4_df['sample_id'].astype(str).str.replace('-01$', '', regex=True)
    
    return s4_df

# ============================================
# STEP 3: MERGE AND RUN ANALYSIS
# ============================================

def run_multivariate_cox(merged_df):
    """Run multivariate Cox with S4 and CA19-9"""
    logger.info("\n" + "=" * 60)
    logger.info("MULTIVARIATE COX REGRESSION")
    logger.info("=" * 60)
    
    # Prepare data
    cox_df = merged_df[['OS_MONTHS', 'OS_STATUS', 's4_class', 'CA19_9', 'AGE', 'SEX', 'STAGE_NUM']].copy()
    cox_df = cox_df.dropna()
    
    logger.info(f"  Samples with complete data: {len(cox_df)}")
    
    if len(cox_df) < 20:
        logger.error("Insufficient samples for multivariate analysis")
        return None
    
    # Model 1: S4 only
    logger.info("\n[Model 1] S4 only")
    cph1 = CoxPHFitter()
    try:
        cph1.fit(cox_df[['OS_MONTHS', 'OS_STATUS', 's4_class']], 
                 duration_col='OS_MONTHS', event_col='OS_STATUS')
        s1 = cph1.summary
        logger.info(f"  S4 HR: {s1.loc['s4_class', 'exp(coef)']:.3f}")
        logger.info(f"  S4 p-value: {s1.loc['s4_class', 'p']:.6f}")
    except Exception as e:
        logger.error(f"  Model 1 failed: {e}")
        return None
    
    # Model 2: CA19-9 only
    logger.info("\n[Model 2] CA19-9 only")
    cph2 = CoxPHFitter()
    try:
        cph2.fit(cox_df[['OS_MONTHS', 'OS_STATUS', 'CA19_9']], 
                 duration_col='OS_MONTHS', event_col='OS_STATUS')
        s2 = cph2.summary
        logger.info(f"  CA19-9 HR: {s2.loc['CA19_9', 'exp(coef)']:.3f}")
        logger.info(f"  CA19-9 p-value: {s2.loc['CA19_9', 'p']:.6f}")
    except Exception as e:
        logger.error(f"  Model 2 failed: {e}")
        return None
    
    # Model 3: S4 + CA19-9
    logger.info("\n[Model 3] S4 + CA19-9")
    cph3 = CoxPHFitter()
    try:
        cph3.fit(cox_df[['OS_MONTHS', 'OS_STATUS', 's4_class', 'CA19_9']], 
                 duration_col='OS_MONTHS', event_col='OS_STATUS')
        s3 = cph3.summary
        logger.info(f"  S4 HR: {s3.loc['s4_class', 'exp(coef)']:.3f}")
        logger.info(f"  S4 p-value: {s3.loc['s4_class', 'p']:.6f}")
        logger.info(f"  CA19-9 HR: {s3.loc['CA19_9', 'exp(coef)']:.3f}")
        logger.info(f"  CA19-9 p-value: {s3.loc['CA19_9', 'p']:.6f}")
    except Exception as e:
        logger.error(f"  Model 3 failed: {e}")
        return None
    
    # Model 4: Full model (S4 + CA19-9 + Age + Sex + Stage)
    logger.info("\n[Model 4] Full model (S4 + CA19-9 + Age + Sex + Stage)")
    cph4 = CoxPHFitter()
    try:
        cph4.fit(cox_df, duration_col='OS_MONTHS', event_col='OS_STATUS')
        s4 = cph4.summary
        for var in s4.index:
            logger.info(f"  {var}: HR = {s4.loc[var, 'exp(coef)']:.3f}, p = {s4.loc[var, 'p']:.6f}")
    except Exception as e:
        logger.error(f"  Model 4 failed: {e}")
        return None
    
    # Save results
    results = {
        'model1_s4': s1,
        'model2_ca19_9': s2,
        'model3_both': s3,
        'model4_full': s4
    }
    
    return results

# ============================================
# STEP 4: MAIN
# ============================================

def main():
    logger.info("=" * 60)
    logger.info("G7 — COMPARE S4 vs CA19-9")
    logger.info("Using REAL TCGA-PAAD Data")
    logger.info("=" * 60)
    
    # Load data
    clinical_df = load_tcga_clinical()
    s4_df = load_s4_labels()
    
    if s4_df is None:
        logger.error("Cannot proceed without S4 labels")
        return
    
    # Merge
    merged_df = clinical_df.merge(s4_df, on='patient_id', how='inner')
    logger.info(f"\nMerged data: {len(merged_df)} samples")
    
    if len(merged_df) < 20:
        logger.error("Insufficient samples after merging")
        return
    
    # Check CA19-9 availability
    if 'CA19_9' not in merged_df.columns:
        logger.error("CA19-9 not found in merged data!")
        logger.info("Available columns: {merged_df.columns.tolist()}")
        return
    
    ca19_9_available = merged_df['CA19_9'].notna().sum()
    logger.info(f"  CA19-9 available for {ca19_9_available}/{len(merged_df)} patients")
    
    if ca19_9_available < 20:
        logger.error("Insufficient CA19-9 data")
        return
    
    # Run multivariate analysis
    results = run_multivariate_cox(merged_df)
    
    if results is None:
        return
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY — S4 vs CA19-9")
    logger.info("=" * 60)
    
    s1 = results['model1_s4']
    s2 = results['model2_ca19_9']
    s3 = results['model3_both']
    
    logger.info(f"  S4 alone: HR = {s1.loc['s4_class', 'exp(coef)']:.3f}, p = {s1.loc['s4_class', 'p']:.4f}")
    logger.info(f"  CA19-9 alone: HR = {s2.loc['CA19_9', 'exp(coef)']:.3f}, p = {s2.loc['CA19_9', 'p']:.4f}")
    logger.info(f"  S4 + CA19-9: S4 HR = {s3.loc['s4_class', 'exp(coef)']:.3f}, p = {s3.loc['s4_class', 'p']:.4f}")
    logger.info(f"  S4 + CA19-9: CA19-9 HR = {s3.loc['CA19_9', 'exp(coef)']:.3f}, p = {s3.loc['CA19_9', 'p']:.4f}")
    
    # Verdict
    s4_p = s3.loc['s4_class', 'p']
    if s4_p < 0.05:
        logger.info("\n✅ S4 REMAINS SIGNIFICANT after adjusting for CA19-9")
        logger.info("   S4 adds independent prognostic value beyond CA19-9")
    else:
        logger.info("\n⚠️ S4 LOSES SIGNIFICANCE after adjusting for CA19-9")
        logger.info("   S4 may not add independent value beyond CA19-9")
    
    # Save results
    results_df = pd.DataFrame({
        'model': ['S4 only', 'CA19-9 only', 'S4 + CA19-9', 'Full model'],
        's4_hr': [
            s1.loc['s4_class', 'exp(coef)'],
            np.nan,
            s3.loc['s4_class', 'exp(coef)'],
            results['model4_full'].loc['s4_class', 'exp(coef)'] if 's4_class' in results['model4_full'].index else np.nan
        ],
        's4_p': [
            s1.loc['s4_class', 'p'],
            np.nan,
            s3.loc['s4_class', 'p'],
            results['model4_full'].loc['s4_class', 'p'] if 's4_class' in results['model4_full'].index else np.nan
        ],
        'ca19_9_hr': [
            np.nan,
            s2.loc['CA19_9', 'exp(coef)'],
            s3.loc['CA19_9', 'exp(coef)'],
            results['model4_full'].loc['CA19_9', 'exp(coef)'] if 'CA19_9' in results['model4_full'].index else np.nan
        ],
        'ca19_9_p': [
            np.nan,
            s2.loc['CA19_9', 'p'],
            s3.loc['CA19_9', 'p'],
            results['model4_full'].loc['CA19_9', 'p'] if 'CA19_9' in results['model4_full'].index else np.nan
        ]
    })
    
    results_df.to_csv(TABLES_DIR / "s4_vs_ca19_9_results.csv", index=False)
    logger.info(f"\n[OK] Results saved to: {TABLES_DIR}")

if __name__ == "__main__":
    main()