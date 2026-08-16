"""
Gap 1: S4 Classifier - Multi-Cohort Validation
Author: Baashi & Bro
Date: 15th August 2026

Purpose: Apply 5-gene S4 panel to all 6 cohorts.
S4 Genes: KRT14, KRT6A, TP63, KRT5, KRT17
"""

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
PROCESSED_DATA_DIR = PROJECT_ROOT / "Results" / "processed_data"
MAPPINGS_DIR = PROJECT_ROOT / "Code" / "mappings"
RESULTS_DIR = PROJECT_ROOT / "Results" / "s4_classification"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# S4 5-gene panel
S4_GENES = ['KRT14', 'KRT6A', 'TP63', 'KRT5', 'KRT17']

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(RESULTS_DIR / "s4_classifier.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================
# LOAD MAPPINGS
# ============================================

def load_cohort_mapping(cohort_name):
    """Load S4 gene-to-probe mapping for a cohort"""
    mapping_file = MAPPINGS_DIR / f"{cohort_name}_s4_mapping.csv"
    if not mapping_file.exists():
        logger.warning(f"Mapping file not found: {mapping_file}")
        return None
    
    df = pd.read_csv(mapping_file)
    mapping = dict(zip(df['gene'], df['probe']))
    return mapping

# ============================================
# S4 CLASSIFIER
# ============================================

def compute_s4_score(expr_df, gene_to_probe):
    """
    Compute S4 score for each sample.
    S4 score = average expression of the 5 genes
    """
    logger.info("Computing S4 scores...")
    
    # Check which genes are found in expression data
    found_genes = []
    gene_expr = {}
    
    for gene, probe in gene_to_probe.items():
        if probe in expr_df.index:
            found_genes.append(gene)
            gene_expr[gene] = expr_df.loc[probe]
            logger.info(f"  {gene}: found (probe: {probe})")
        else:
            logger.warning(f"  {gene}: probe {probe} NOT found in expression data!")
    
    if len(found_genes) < 3:
        logger.error(f"Only {len(found_genes)}/5 S4 genes found. Results may be unreliable.")
        return None, []
    
    # Compute S4 score as average of available genes
    s4_df = pd.DataFrame(gene_expr)
    s4_score = s4_df.mean(axis=1)
    
    return s4_score, found_genes

def classify_s4(s4_score, method='median'):
    """
    Classify patients as S4-high vs S4-low.
    method: 'median' or 'quantile'
    """
    if method == 'median':
        threshold = s4_score.median()
    elif method == 'quantile':
        threshold = s4_score.quantile(0.5)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    s4_class = (s4_score > threshold).astype(int)
    s4_class.name = 'S4_class'
    
    return s4_class, threshold

# ============================================
# MAIN PROCESSING
# ============================================

def process_all_cohorts():
    """Main function to process all cohorts with S4 classifier"""
    
    logger.info("=" * 60)
    logger.info("S4 CLASSIFIER - MULTI-COHORT VALIDATION")
    logger.info("=" * 60)
    
    # Define cohorts
    cohorts = [
        'ICGC_AU', 'ICGC_CA', 'GSE71729', 
        'GSE62452', 'GSE78229', 'EMTAB6134'
    ]
    
    results = {}
    summary_data = []
    
    for cohort_name in cohorts:
        logger.info(f"\n{'='*50}")
        logger.info(f"Processing: {cohort_name}")
        logger.info(f"{'='*50}")
        
        # Load expression data
        expr_file = PROCESSED_DATA_DIR / f"{cohort_name}_expression.parquet"
        if not expr_file.exists():
            logger.warning(f"  Expression file not found: {expr_file}")
            continue
        
        expr_df = pd.read_parquet(expr_file)
        logger.info(f"  Expression shape: {expr_df.shape}")
        
        # Load S4 mapping
        gene_to_probe = load_cohort_mapping(cohort_name)
        if gene_to_probe is None:
            logger.warning(f"  No mapping found for {cohort_name}")
            continue
        
        # Compute S4 score
        s4_score, found_genes = compute_s4_score(expr_df, gene_to_probe)
        
        if s4_score is None:
            logger.warning(f"  Skipping {cohort_name} - S4 genes not found")
            continue
        
        # Classify
        s4_class, threshold = classify_s4(s4_score)
        logger.info(f"  S4 threshold: {threshold:.4f}")
        logger.info(f"  S4-high: {(s4_class == 1).sum()} samples")
        logger.info(f"  S4-low: {(s4_class == 0).sum()} samples")
        
        # Save results
        cohort_results = pd.DataFrame({
            'sample_id': s4_score.index,
            's4_score': s4_score.values,
            's4_class': s4_class.values
        })
        cohort_results.to_csv(RESULTS_DIR / f"{cohort_name}_s4_labels.csv", index=False)
        
        # Save S4 scores separately
        s4_score.to_csv(RESULTS_DIR / f"{cohort_name}_s4_scores.csv")
        
        results[cohort_name] = {
            's4_score': s4_score,
            's4_class': s4_class,
            'threshold': threshold,
            'found_genes': found_genes,
            'n_samples': len(s4_score)
        }
        
        summary_data.append({
            'Cohort': cohort_name,
            'Samples': len(s4_score),
            'Found_Genes': len(found_genes),
            'S4_High': (s4_class == 1).sum(),
            'S4_Low': (s4_class == 0).sum(),
            'Threshold': round(threshold, 4)
        })
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("S4 CLASSIFICATION COMPLETE - SUMMARY")
    logger.info("=" * 60)
    
    summary_df = pd.DataFrame(summary_data)
    logger.info("\n" + summary_df.to_string(index=False))
    
    summary_df.to_csv(RESULTS_DIR / "s4_classification_summary.csv", index=False)
    
    total_samples = summary_df['Samples'].sum()
    logger.info(f"\n[OK] TOTAL SAMPLES CLASSIFIED: {total_samples}")
    logger.info(f"[OK] Results saved to: {RESULTS_DIR}")
    logger.info("[OK] Gap 1 - Step 2 (S4 Classification) COMPLETE")
    
    return results

# ============================================
# RUN THE SCRIPT
# ============================================

if __name__ == "__main__":
    process_all_cohorts()