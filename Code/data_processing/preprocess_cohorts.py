"""
Gap 1: Multi-Cohort Validation - Data Preprocessing (FIXED v3)
Author: Baashi & Bro
Date: 15th August 2026
"""

import os
import pandas as pd
import numpy as np
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
RAW_DATA_DIR = PROJECT_ROOT / "Raw Data"
PROCESSED_DATA_DIR = PROJECT_ROOT / "Results" / "processed_data"

# Create output directory if it doesn't exist
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Set up logging - Use ASCII only
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(PROCESSED_DATA_DIR / "preprocessing.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# S4 5-gene panel
S4_GENES = ['KRT14', 'KRT6A', 'TP63', 'KRT5', 'KRT17']

# ============================================
# HELPER FUNCTIONS
# ============================================

def load_icgc_expression(file_path):
    """Load ICGC expression file (tab-separated with Hugo_Symbol and Entrez_Gene_Id)"""
    logger.info(f"Loading ICGC expression: {file_path}")
    df = pd.read_csv(file_path, sep='\t', index_col=0)
    # Remove Entrez_Gene_Id column if it exists
    if 'Entrez_Gene_Id' in df.columns:
        df = df.drop(columns=['Entrez_Gene_Id'])
    # Convert to numeric (coerce errors to NaN)
    df = df.apply(pd.to_numeric, errors='coerce')
    return df

def load_icgc_clinical(file_path):
    """Load ICGC clinical file"""
    logger.info(f"Loading ICGC clinical: {file_path}")
    df = pd.read_csv(file_path, sep='\t')
    return df

def load_geo_expression(file_path):
    """
    Load GEO expression file - FIXED to handle ID_REF as index
    """
    logger.info(f"Loading GEO expression: {file_path}")
    file_path_str = str(file_path)
    
    if file_path_str.endswith('.csv'):
        # Try reading with first column as index
        df = pd.read_csv(file_path_str, index_col=0)
        # If index column is numeric, convert
        if df.index.name == 'ID_REF' or df.index.name is None:
            # Ensure index is string (some are numeric)
            df.index = df.index.astype(str)
    else:
        df = pd.read_csv(file_path_str, sep='\t', index_col=0)
    
    # Convert all values to numeric, coercing errors
    df = df.apply(pd.to_numeric, errors='coerce')
    
    return df

def load_geo_clinical(file_path):
    """Load GEO clinical file"""
    logger.info(f"Loading GEO clinical: {file_path}")
    df = pd.read_csv(file_path)
    return df

def load_arrayexpress_expression(file_path):
    """Load ArrayExpress expression file (Affymetrix probes as rows)"""
    logger.info(f"Loading ArrayExpress expression: {file_path}")
    file_path_str = str(file_path)
    
    if file_path_str.endswith('.csv'):
        df = pd.read_csv(file_path_str, index_col=0)
        df.index = df.index.astype(str)
    else:
        df = pd.read_csv(file_path_str, sep='\t', index_col=0)
    
    # Convert all values to numeric
    df = df.apply(pd.to_numeric, errors='coerce')
    
    return df

def load_arrayexpress_clinical(file_path):
    """Load ArrayExpress SDRF clinical file"""
    logger.info(f"Loading ArrayExpress clinical: {file_path}")
    df = pd.read_csv(file_path, sep='\t')
    return df

def extract_survival_icgc(clinical_df):
    """Extract OS time and status from ICGC clinical data"""
    if 'donor_survival_time' in clinical_df.columns:
        clinical_df['OS_time'] = clinical_df['donor_survival_time']
        clinical_df['OS_status'] = clinical_df['donor_vital_status'].apply(
            lambda x: 1 if 'dead' in str(x).lower() else 0
        )
    return clinical_df

def extract_survival_geo(clinical_df, sample_col=None):
    """Extract survival from GEO clinical data"""
    # Look for survival columns
    survival_cols = ['OS_time', 'os_time', 'survival_time', 'days_to_death', 'days_to_last_followup']
    status_cols = ['OS_status', 'os_status', 'vital_status', 'status', 'death']
    
    found_time = None
    found_status = None
    
    for col in clinical_df.columns:
        col_lower = col.lower()
        if any(x in col_lower for x in survival_cols):
            found_time = col
        if any(x in col_lower for x in status_cols):
            found_status = col
    
    if found_time and found_status:
        clinical_df['OS_time'] = clinical_df[found_time]
        clinical_df['OS_status'] = clinical_df[found_status].apply(
            lambda x: 1 if 'dead' in str(x).lower() or 'deceased' in str(x).lower() or str(x) == '1' else 0
        )
    else:
        logger.warning(f"  Could not find survival columns in clinical data. Available: {list(clinical_df.columns)}")
    
    return clinical_df

# ============================================
# MAIN PREPROCESSING FUNCTION
# ============================================

def preprocess_all_cohorts():
    """Main function to preprocess all 6 cohorts"""
    
    logger.info("=" * 60)
    logger.info("STARTING GAP 1: MULTI-COHORT PREPROCESSING")
    logger.info("=" * 60)
    
    # Dictionary to store processed data
    processed_cohorts = {}
    summary_data = []
    
    # --------------------------------------------
    # 1. ICGC-PACA-AU
    # --------------------------------------------
    logger.info("\n[1/6] Processing ICGC-PACA-AU...")
    
    icgc_au_dir = RAW_DATA_DIR / "ICGC-PACA-AU"
    
    expr_file = icgc_au_dir / "data_mrna_seq_v2_rsem.txt"
    expr_df = load_icgc_expression(expr_file)
    logger.info(f"  Expression shape: {expr_df.shape}")
    
    clinical_file = icgc_au_dir / "data_clinical_patient.txt"
    clinical_df = load_icgc_clinical(clinical_file)
    logger.info(f"  Clinical shape: {clinical_df.shape}")
    
    clinical_df = extract_survival_icgc(clinical_df)
    
    expr_df.to_parquet(PROCESSED_DATA_DIR / "ICGC_AU_expression.parquet")
    clinical_df.to_parquet(PROCESSED_DATA_DIR / "ICGC_AU_clinical.parquet")
    
    processed_cohorts['ICGC_AU'] = {
        'expression': expr_df,
        'clinical': clinical_df,
        'n_samples': expr_df.shape[1]
    }
    summary_data.append({
        'Cohort': 'ICGC_AU',
        'Samples': expr_df.shape[1],
        'Genes': expr_df.shape[0],
        'Clinical_Features': clinical_df.shape[1]
    })
    logger.info(f"  [OK] ICGC-AU: {expr_df.shape[1]} samples, {expr_df.shape[0]} genes")
    
    # --------------------------------------------
    # 2. ICGC-PACA-CA
    # --------------------------------------------
    logger.info("\n[2/6] Processing ICGC-PACA-CA...")
    
    icgc_ca_dir = RAW_DATA_DIR / "ICGC-PACA-CA"
    
    expr_file = icgc_ca_dir / "data_mrna_seq_v2_rsem.txt"
    expr_df = load_icgc_expression(expr_file)
    logger.info(f"  Expression shape: {expr_df.shape}")
    
    clinical_file = icgc_ca_dir / "data_clinical_patient.txt"
    clinical_df = load_icgc_clinical(clinical_file)
    clinical_df = extract_survival_icgc(clinical_df)
    
    expr_df.to_parquet(PROCESSED_DATA_DIR / "ICGC_CA_expression.parquet")
    clinical_df.to_parquet(PROCESSED_DATA_DIR / "ICGC_CA_clinical.parquet")
    
    processed_cohorts['ICGC_CA'] = {
        'expression': expr_df,
        'clinical': clinical_df,
        'n_samples': expr_df.shape[1]
    }
    summary_data.append({
        'Cohort': 'ICGC_CA',
        'Samples': expr_df.shape[1],
        'Genes': expr_df.shape[0],
        'Clinical_Features': clinical_df.shape[1]
    })
    logger.info(f"  [OK] ICGC-CA: {expr_df.shape[1]} samples, {expr_df.shape[0]} genes")
    
    # --------------------------------------------
    # 3. GSE71729
    # --------------------------------------------
    logger.info("\n[3/6] Processing GSE71729...")
    
    gse71729_dir = RAW_DATA_DIR / "GSE71729"
    
    expr_file = gse71729_dir / "GSE71729_expression_data.csv"
    expr_df = load_geo_expression(expr_file)
    logger.info(f"  Expression shape: {expr_df.shape}")
    
    clinical_file = gse71729_dir / "GSE71729_clinical_full.csv"
    try:
        clinical_df = load_geo_clinical(clinical_file)
        logger.info(f"  Clinical shape: {clinical_df.shape}")
        clinical_df = extract_survival_geo(clinical_df)
    except Exception as e:
        logger.warning(f"  Clinical file warning: {e}")
        clinical_df = pd.DataFrame()
    
    expr_df.to_parquet(PROCESSED_DATA_DIR / "GSE71729_expression.parquet")
    if not clinical_df.empty:
        clinical_df.to_parquet(PROCESSED_DATA_DIR / "GSE71729_clinical.parquet")
    
    processed_cohorts['GSE71729'] = {
        'expression': expr_df,
        'clinical': clinical_df,
        'n_samples': expr_df.shape[1]
    }
    summary_data.append({
        'Cohort': 'GSE71729',
        'Samples': expr_df.shape[1],
        'Genes/Probes': expr_df.shape[0],
        'Clinical_Features': clinical_df.shape[1] if not clinical_df.empty else 0
    })
    logger.info(f"  [OK] GSE71729: {expr_df.shape[1]} samples, {expr_df.shape[0]} probes")
    
    # --------------------------------------------
    # 4. GSE62452 - FIXED
    # --------------------------------------------
    logger.info("\n[4/6] Processing GSE62452...")
    
    gse62452_dir = RAW_DATA_DIR / "GSE62452"
    
    expr_file = gse62452_dir / "GSE62452_expression_data.csv"
    expr_df = load_geo_expression(expr_file)
    logger.info(f"  Expression shape: {expr_df.shape}")
    
    clinical_file = gse62452_dir / "GSE62452_clinical_full.csv"
    try:
        clinical_df = load_geo_clinical(clinical_file)
        logger.info(f"  Clinical shape: {clinical_df.shape}")
        clinical_df = extract_survival_geo(clinical_df)
    except Exception as e:
        logger.warning(f"  Clinical file warning: {e}")
        clinical_df = pd.DataFrame()
    
    # Save - FIXED: ensure no mixed types
    expr_df = expr_df.astype(float)
    expr_df.to_parquet(PROCESSED_DATA_DIR / "GSE62452_expression.parquet")
    if not clinical_df.empty:
        clinical_df.to_parquet(PROCESSED_DATA_DIR / "GSE62452_clinical.parquet")
    
    processed_cohorts['GSE62452'] = {
        'expression': expr_df,
        'clinical': clinical_df,
        'n_samples': expr_df.shape[1]
    }
    summary_data.append({
        'Cohort': 'GSE62452',
        'Samples': expr_df.shape[1],
        'Genes/Probes': expr_df.shape[0],
        'Clinical_Features': clinical_df.shape[1] if not clinical_df.empty else 0
    })
    logger.info(f"  [OK] GSE62452: {expr_df.shape[1]} samples, {expr_df.shape[0]} probes")
    
    # --------------------------------------------
    # 5. GSE78229
    # --------------------------------------------
    logger.info("\n[5/6] Processing GSE78229...")
    
    gse78229_dir = RAW_DATA_DIR / "GSE78229"
    
    expr_file = gse78229_dir / "GSE78229_expression_data.csv"
    expr_df = load_geo_expression(expr_file)
    logger.info(f"  Expression shape: {expr_df.shape}")
    
    clinical_file = gse78229_dir / "GSE78229_clinical_full.csv"
    try:
        clinical_df = load_geo_clinical(clinical_file)
        logger.info(f"  Clinical shape: {clinical_df.shape}")
        clinical_df = extract_survival_geo(clinical_df)
    except Exception as e:
        logger.warning(f"  Clinical file warning: {e}")
        clinical_df = pd.DataFrame()
    
    expr_df = expr_df.astype(float)
    expr_df.to_parquet(PROCESSED_DATA_DIR / "GSE78229_expression.parquet")
    if not clinical_df.empty:
        clinical_df.to_parquet(PROCESSED_DATA_DIR / "GSE78229_clinical.parquet")
    
    processed_cohorts['GSE78229'] = {
        'expression': expr_df,
        'clinical': clinical_df,
        'n_samples': expr_df.shape[1]
    }
    summary_data.append({
        'Cohort': 'GSE78229',
        'Samples': expr_df.shape[1],
        'Genes/Probes': expr_df.shape[0],
        'Clinical_Features': clinical_df.shape[1] if not clinical_df.empty else 0
    })
    logger.info(f"  [OK] GSE78229: {expr_df.shape[1]} samples, {expr_df.shape[0]} probes")
    
    # --------------------------------------------
    # 6. E-MTAB-6134 (ArrayExpress)
    # --------------------------------------------
    logger.info("\n[6/6] Processing E-MTAB-6134...")
    
    emtab_dir = RAW_DATA_DIR / "E-MTAB-6134"
    
    expr_file = emtab_dir / "E-MTAB-6134_expression_data.csv"
    expr_df = load_arrayexpress_expression(expr_file)
    logger.info(f"  Expression shape: {expr_df.shape}")
    
    clinical_file = emtab_dir / "E-MTAB-6134_clinical_data.csv"
    try:
        clinical_df = load_arrayexpress_clinical(clinical_file)
        logger.info(f"  Clinical shape: {clinical_df.shape}")
    except Exception as e:
        logger.warning(f"  Clinical file warning: {e}")
        clinical_df = pd.DataFrame()
    
    expr_df = expr_df.astype(float)
    expr_df.to_parquet(PROCESSED_DATA_DIR / "EMTAB6134_expression.parquet")
    if not clinical_df.empty:
        clinical_df.to_parquet(PROCESSED_DATA_DIR / "EMTAB6134_clinical.parquet")
    
    processed_cohorts['EMTAB6134'] = {
        'expression': expr_df,
        'clinical': clinical_df,
        'n_samples': expr_df.shape[1]
    }
    summary_data.append({
        'Cohort': 'EMTAB6134',
        'Samples': expr_df.shape[1],
        'Genes/Probes': expr_df.shape[0],
        'Clinical_Features': clinical_df.shape[1] if not clinical_df.empty else 0
    })
    logger.info(f"  [OK] E-MTAB-6134: {expr_df.shape[1]} samples, {expr_df.shape[0]} probes")
    
    # --------------------------------------------
    # SUMMARY
    # --------------------------------------------
    logger.info("\n" + "=" * 60)
    logger.info("PREPROCESSING COMPLETE - SUMMARY")
    logger.info("=" * 60)
    
    summary_df = pd.DataFrame(summary_data)
    logger.info("\n" + summary_df.to_string(index=False))
    
    # Save summary
    summary_df.to_csv(PROCESSED_DATA_DIR / "cohort_summary.csv", index=False)
    
    total_samples = summary_df['Samples'].sum()
    logger.info(f"\n[OK] TOTAL SAMPLES ACROSS ALL COHORTS: {total_samples}")
    logger.info(f"[OK] All data saved to: {PROCESSED_DATA_DIR}")
    logger.info("[OK] Gap 1 - Step 1 (Data Preprocessing) COMPLETE")
    
    return processed_cohorts

# ============================================
# RUN THE SCRIPT
# ============================================

if __name__ == "__main__":
    preprocess_all_cohorts()