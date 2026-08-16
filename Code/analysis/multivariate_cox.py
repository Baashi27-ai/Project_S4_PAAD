"""
Multivariate Cox Regression — Adjusting for Age, Sex, Stage, Grade
Across all cohorts where data is available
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
    """Load merged S4 + survival + clinical data"""
    file_path = SURVIVAL_DIR / f"{cohort_name}_s4_survival.csv"
    if not file_path.exists():
        logger.warning(f"  {cohort_name}: file not found")
        return None
    
    df = pd.read_csv(file_path)
    logger.info(f"  {cohort_name}: {len(df)} samples loaded")
    
    # Identify columns
    time_col = None
    event_col = None
    s4_col = None
    age_col = None
    sex_col = None
    stage_col = None
    grade_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if 'time' in col_lower and 'status' not in col_lower and 'event' not in col_lower:
            time_col = col
        if 'event' in col_lower or 'status' in col_lower:
            if 's4' not in col_lower:
                event_col = col
        if 's4_class' in col_lower:
            s4_col = col
        if 'age' in col_lower and 'stage' not in col_lower:
            age_col = col
        if 'sex' in col_lower or 'gender' in col_lower:
            sex_col = col
        if 'stage' in col_lower and 'age' not in col_lower:
            stage_col = col
        if 'grade' in col_lower or 'tumor_grade' in col_lower:
            grade_col = col
    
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
    clean_df['s4_class'] = pd.to_numeric(df[s4_col], errors='coerce') if s4_col else None
    
    if age_col:
        clean_df['age'] = pd.to_numeric(df[age_col], errors='coerce')
    
    if sex_col:
        clean_df['sex'] = df[sex_col].astype(str).str.strip()
        clean_df['sex'] = clean_df['sex'].apply(lambda x: 1 if str(x).upper() in ['MALE', 'M', '1'] else 0)
    
    if stage_col:
        clean_df['stage'] = df[stage_col].astype(str).str.strip()
        # Convert to numeric stage (1-4)
        stage_map = {
            'STAGE I': 1, 'STAGE IA': 1, 'STAGE IB': 1, 'I': 1, '1': 1,
            'STAGE II': 2, 'STAGE IIA': 2, 'STAGE IIB': 2, 'II': 2, '2': 2,
            'STAGE III': 3, 'STAGE IIIA': 3, 'STAGE IIIB': 3, 'III': 3, '3': 3,
            'STAGE IV': 4, 'IV': 4, '4': 4
        }
        clean_df['stage'] = clean_df['stage'].map(stage_map)
        # If mapping fails, try extracting number
        clean_df['stage'] = clean_df['stage'].fillna(
            clean_df['stage'].astype(str).str.extract(r'(\d+)')[0]
        )
        clean_df['stage'] = pd.to_numeric(clean_df['stage'], errors='coerce')
    
    if grade_col:
        clean_df['grade'] = df[grade_col].astype(str).str.strip()
        grade_map = {
            'G1': 1, 'G2': 2, 'G3': 3, 'G4': 4,
            '1': 1, '2': 2, '3': 3, '4': 4,
            'WELL': 1, 'MODERATE': 2, 'POOR': 3
        }
        clean_df['grade'] = clean_df['grade'].map(grade_map)
        clean_df['grade'] = pd.to_numeric(clean_df['grade'], errors='coerce')
    
    # Drop rows with missing survival data
    clean_df = clean_df.dropna(subset=['time', 'event', 's4_class'])
    clean_df = clean_df[clean_df['time'] > 0]
    
    logger.info(f"  {cohort_name}: {len(clean_df)} samples after cleaning")
    logger.info(f"    Variables available: {[c for c in clean_df.columns if c not in ['time', 'event']]}")
    
    return clean_df

def run_multivariate_cox(df, cohort_name):
    """Run multivariate Cox regression with available variables"""
    
    if df is None or len(df) < 20:
        return None
    
    # Select variables with sufficient non-missing values
    variables = ['s4_class']
    var_labels = ['S4_class']
    
    if 'age' in df.columns and df['age'].notna().sum() > 10:
        variables.append('age')
        var_labels.append('Age')
    
    if 'sex' in df.columns and df['sex'].notna().sum() > 10:
        variables.append('sex')
        var_labels.append('Sex')
    
    if 'stage' in df.columns and df['stage'].notna().sum() > 10:
        variables.append('stage')
        var_labels.append('Stage')
    
    if 'grade' in df.columns and df['grade'].notna().sum() > 10:
        variables.append('grade')
        var_labels.append('Grade')
    
    # Subset to complete cases
    cox_df = df[['time', 'event'] + variables].dropna()
    
    if len(cox_df) < 20:
        logger.warning(f"  {cohort_name}: insufficient complete cases ({len(cox_df)})")
        return None
    
    logger.info(f"\n{cohort_name}: Multivariate Cox")
    logger.info(f"  n = {len(cox_df)}")
    logger.info(f"  Variables: {var_labels}")
    
    # Fit Cox model
    cph = CoxPHFitter()
    try:
        cph.fit(cox_df, duration_col='time', event_col='event')
        summary = cph.summary
        
        # Extract S4 results
        s4_hr = summary.loc['s4_class', 'exp(coef)']
        s4_hr_lower = summary.loc['s4_class', 'exp(coef) lower 95%']
        s4_hr_upper = summary.loc['s4_class', 'exp(coef) upper 95%']
        s4_p = summary.loc['s4_class', 'p']
        
        logger.info(f"  S4_class: HR = {s4_hr:.3f} (95% CI: {s4_hr_lower:.3f} - {s4_hr_upper:.3f})")
        logger.info(f"  p = {s4_p:.6f}")
        
        # Check other variables
        for var in variables:
            if var != 's4_class':
                hr = summary.loc[var, 'exp(coef)']
                p = summary.loc[var, 'p']
                logger.info(f"  {var}: HR = {hr:.3f}, p = {p:.6f}")
        
        return {
            'cohort': cohort_name,
            'n': len(cox_df),
            's4_hr': s4_hr,
            's4_hr_lower': s4_hr_lower,
            's4_hr_upper': s4_hr_upper,
            's4_p': s4_p,
            'variables': var_labels
        }
        
    except Exception as e:
        logger.error(f"  Cox regression failed: {e}")
        return None

def main():
    logger.info("=" * 60)
    logger.info("MULTIVARIATE COX REGRESSION — ALL COHORTS")
    logger.info("=" * 60)
    
    # Cohorts with clinical data
    cohorts = ['ICGC_AU', 'ICGC_CA', 'GSE78229', 'E-MTAB-6134']
    
    results = []
    
    for cohort in cohorts:
        logger.info(f"\n{'#'*60}")
        logger.info(f"COHORT: {cohort}")
        logger.info(f"{'#'*60}")
        
        df = load_cohort_data(cohort)
        if df is None:
            continue
        
        result = run_multivariate_cox(df, cohort)
        if result:
            results.append(result)
    
    # Summary table
    logger.info("\n" + "=" * 60)
    logger.info("MULTIVARIATE COX — SUMMARY")
    logger.info("=" * 60)
    
    if results:
        summary_df = pd.DataFrame(results)
        summary_df = summary_df[['cohort', 'n', 's4_hr', 's4_hr_lower', 's4_hr_upper', 's4_p']]
        logger.info("\n" + summary_df.to_string(index=False))
        
        # Save
        summary_df.to_csv(TABLES_DIR / "multivariate_cox_summary.csv", index=False)
        
        # Interpret
        logger.info("\n" + "=" * 60)
        logger.info("INTERPRETATION")
        logger.info("=" * 60)
        
        for _, row in summary_df.iterrows():
            if row['s4_p'] < 0.05:
                logger.info(f"  ✅ {row['cohort']}: S4 is INDEPENDENT (adjusted HR = {row['s4_hr']:.3f}, p = {row['s4_p']:.6f})")
            else:
                logger.info(f"  ⚠️ {row['cohort']}: S4 loses significance after adjustment (p = {row['s4_p']:.6f})")
        
        # Overall verdict
        significant = [r for r in results if r['s4_p'] < 0.05]
        if len(significant) >= 2:
            logger.info("\n🔥 S4 is CONSISTENTLY independent across multiple cohorts.")
        elif len(significant) == 1:
            logger.info("\n🟡 S4 is independent in some cohorts but not all.")
        else:
            logger.info("\n❌ S4 does NOT survive multivariate adjustment.")
    
    logger.info(f"\n[OK] Results saved to: {TABLES_DIR / 'multivariate_cox_summary.csv'}")

if __name__ == "__main__":
    main()