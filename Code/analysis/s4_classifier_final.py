"""
Gap 1: S4 Classifier - FINAL VERSION
Uses direct gene symbols for all cohorts where available.
For cohorts with probe IDs, we skip them (or use alternative approach).
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
PROCESSED_DATA_DIR = PROJECT_ROOT / "Results" / "processed_data"
RESULTS_DIR = PROJECT_ROOT / "Results" / "s4_classification"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

S4_GENES = ['KRT14', 'KRT6A', 'TP63', 'KRT5', 'KRT17']

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(RESULTS_DIR / "s4_classifier_final.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def compute_s4_score_from_genes(expr_df, cohort_name):
    """Compute S4 score when genes are directly in the index"""
    found_genes = []
    gene_expr = {}
    
    for gene in S4_GENES:
        if gene in expr_df.index:
            found_genes.append(gene)
            gene_expr[gene] = expr_df.loc[gene]
            logger.info(f"  {gene}: found as gene symbol")
        else:
            logger.warning(f"  {gene}: NOT found")
    
    if len(found_genes) < 3:
        logger.error(f"Only {len(found_genes)}/5 genes found")
        return None, []
    
    s4_df = pd.DataFrame(gene_expr)
    s4_score = s4_df.mean(axis=1)
    return s4_score, found_genes

def process_all_cohorts():
    logger.info("=" * 60)
    logger.info("S4 CLASSIFIER - FINAL VERSION")
    logger.info("Using direct gene symbols for all cohorts")
    logger.info("=" * 60)
    
    results = {}
    summary_data = []
    
    # Only process cohorts where we can find gene symbols
    # For GSE62452, GSE78229, EMTAB6134 - we need to check if gene symbols exist
    
    cohorts_to_process = []
    
    # Check each cohort for gene symbols
    for cohort in ['ICGC_AU', 'ICGC_CA', 'GSE71729', 'GSE62452', 'GSE78229', 'EMTAB6134']:
        expr_file = PROCESSED_DATA_DIR / f"{cohort}_expression.parquet"
        if expr_file.exists():
            expr_df = pd.read_parquet(expr_file)
            # Check if any S4 genes are in the index
            found = [g for g in S4_GENES if g in expr_df.index]
            if len(found) >= 3:
                cohorts_to_process.append(cohort)
                logger.info(f"{cohort}: {len(found)}/5 S4 genes found")
            else:
                logger.warning(f"{cohort}: Only {len(found)}/5 S4 genes found - skipping")
        else:
            logger.warning(f"{cohort}: Expression file not found")
    
    logger.info(f"\nProcessing {len(cohorts_to_process)} cohorts: {cohorts_to_process}")
    
    for cohort_name in cohorts_to_process:
        logger.info(f"\n{'='*50}")
        logger.info(f"Processing: {cohort_name}")
        logger.info(f"{'='*50}")
        
        expr_file = PROCESSED_DATA_DIR / f"{cohort_name}_expression.parquet"
        expr_df = pd.read_parquet(expr_file)
        logger.info(f"  Expression shape: {expr_df.shape}")
        
        s4_score, found_genes = compute_s4_score_from_genes(expr_df, cohort_name)
        
        if s4_score is None:
            logger.warning(f"  Skipping {cohort_name} - S4 genes not found")
            continue
        
        # Classify
        s4_class = (s4_score > s4_score.median()).astype(int)
        
        logger.info(f"  S4-high: {(s4_class == 1).sum()} samples")
        logger.info(f"  S4-low: {(s4_class == 0).sum()} samples")
        
        # Save results
        cohort_results = pd.DataFrame({
            'sample_id': s4_score.index,
            's4_score': s4_score.values,
            's4_class': s4_class.values
        })
        cohort_results.to_csv(RESULTS_DIR / f"{cohort_name}_s4_labels.csv", index=False)
        s4_score.to_csv(RESULTS_DIR / f"{cohort_name}_s4_scores.csv")
        
        results[cohort_name] = {
            's4_score': s4_score,
            's4_class': s4_class,
            'found_genes': found_genes,
            'n_samples': len(s4_score)
        }
        
        summary_data.append({
            'Cohort': cohort_name,
            'Samples': len(s4_score),
            'Found_Genes': len(found_genes),
            'S4_High': (s4_class == 1).sum(),
            'S4_Low': (s4_class == 0).sum()
        })
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("S4 CLASSIFICATION COMPLETE")
    logger.info("=" * 60)
    
    summary_df = pd.DataFrame(summary_data)
    if not summary_df.empty:
        logger.info("\n" + summary_df.to_string(index=False))
        total_samples = summary_df['Samples'].sum()
        logger.info(f"\n[OK] TOTAL SAMPLES CLASSIFIED: {total_samples}")
    else:
        logger.warning("No cohorts classified!")
    
    logger.info(f"[OK] Results saved to: {RESULTS_DIR}")

if __name__ == "__main__":
    process_all_cohorts()