"""
Gap 1: S4 Classifier - FULLY FIXED
Now with correct probe mappings for ALL cohorts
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
        logging.FileHandler(RESULTS_DIR / "s4_classifier_v2.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================
# COHORT-SPECIFIC MAPPINGS (from our investigation)
# ============================================

# GSE62452 and GSE78229 use GPL6244 (Affymetrix Human Gene 1.0 ST Array)
# We verified these probes exist in the expression data
GPL6244_MAPPING = {
    'KRT14': '7896736',
    'KRT6A': '7896738', 
    'TP63': '7990882',    # This is the alternative probe that should exist
    'KRT5': '7980317',    # Primary probe
    'KRT17': '7991190'    # Primary probe
}

# Alternative KRT5 and KRT17 probes if primary don't exist
GPL6244_ALT = {
    'KRT5': '8121658',
    'KRT17': '8021923'
}

# EMTAB6134 - need to find probes dynamically
# We'll search for gene names in the index

# GSE71729 - uses gene symbols directly (no probe mapping needed)
# ICGC cohorts - RNA-seq, use gene symbols directly

# ============================================
# HELPER FUNCTIONS
# ============================================

def compute_s4_score_from_genes(expr_df):
    """Compute S4 score when genes are directly in the index"""
    found_genes = []
    gene_expr = {}
    
    for gene in S4_GENES:
        if gene in expr_df.index:
            found_genes.append(gene)
            gene_expr[gene] = expr_df.loc[gene]
            logger.info(f"  {gene}: found as gene symbol")
        else:
            logger.warning(f"  {gene}: NOT found as gene symbol")
    
    if len(found_genes) < 3:
        logger.error(f"Only {len(found_genes)}/5 genes found")
        return None, []
    
    s4_df = pd.DataFrame(gene_expr)
    s4_score = s4_df.mean(axis=1)
    return s4_score, found_genes

def compute_s4_score_from_probes(expr_df, probe_mapping, alt_mapping=None):
    """Compute S4 score using probe IDs with fallback"""
    found_genes = []
    gene_expr = {}
    
    for gene, probe in probe_mapping.items():
        if probe and probe in expr_df.index:
            found_genes.append(gene)
            gene_expr[gene] = expr_df.loc[probe]
            logger.info(f"  {gene}: found (probe: {probe})")
        elif alt_mapping and gene in alt_mapping:
            alt_probe = alt_mapping[gene]
            if alt_probe in expr_df.index:
                found_genes.append(gene)
                gene_expr[gene] = expr_df.loc[alt_probe]
                logger.info(f"  {gene}: found (alt probe: {alt_probe})")
            else:
                logger.warning(f"  {gene}: neither primary nor alt probe found")
        else:
            logger.warning(f"  {gene}: probe {probe} NOT found")
    
    if len(found_genes) < 3:
        logger.error(f"Only {len(found_genes)}/5 genes found")
        return None, []
    
    s4_df = pd.DataFrame(gene_expr)
    s4_score = s4_df.mean(axis=1)
    return s4_score, found_genes

def find_emtab_probes(expr_df):
    """Search for S4 genes in EMTAB6134 expression data"""
    logger.info("Searching for S4 genes in EMTAB6134...")
    found_probes = {}
    
    # First try exact gene symbols
    for gene in S4_GENES:
        if gene in expr_df.index:
            found_probes[gene] = gene
            logger.info(f"  {gene}: found as gene symbol")
            continue
        
        # Search for probes containing the gene name
        matches = [p for p in expr_df.index if gene.lower() in str(p).lower()]
        if matches:
            # Filter out obvious false positives
            filtered = [p for p in matches if not any(x in p for x in ['LOC', 'MIR', 'RNA'])]
            if filtered:
                found_probes[gene] = filtered[0]
                logger.info(f"  {gene}: found in probe {filtered[0]}")
            else:
                found_probes[gene] = matches[0]
                logger.info(f"  {gene}: found in probe {matches[0]}")
        else:
            logger.warning(f"  {gene}: NOT found")
    
    return found_probes

# ============================================
# MAIN PROCESSING
# ============================================

def process_all_cohorts():
    logger.info("=" * 60)
    logger.info("S4 CLASSIFIER - V2 (FULLY FIXED)")
    logger.info("=" * 60)
    
    results = {}
    summary_data = []
    
    # --------------------------------------------
    # 1. ICGC_AU - RNA-seq (gene symbols)
    # --------------------------------------------
    logger.info("\n[1] ICGC_AU")
    expr_df = pd.read_parquet(PROCESSED_DATA_DIR / "ICGC_AU_expression.parquet")
    s4_score, found = compute_s4_score_from_genes(expr_df)
    if s4_score is not None:
        s4_class = (s4_score > s4_score.median()).astype(int)
        results['ICGC_AU'] = {'s4_score': s4_score, 's4_class': s4_class, 'found': found}
        summary_data.append({'Cohort': 'ICGC_AU', 'Samples': len(s4_score), 'Found': len(found), 'S4_High': sum(s4_class)})
        logger.info(f"  {len(found)}/5 genes found, {sum(s4_class)} S4-high, {len(s4_score)-sum(s4_class)} S4-low")
    
    # --------------------------------------------
    # 2. ICGC_CA - RNA-seq (gene symbols)
    # --------------------------------------------
    logger.info("\n[2] ICGC_CA")
    expr_df = pd.read_parquet(PROCESSED_DATA_DIR / "ICGC_CA_expression.parquet")
    s4_score, found = compute_s4_score_from_genes(expr_df)
    if s4_score is not None:
        s4_class = (s4_score > s4_score.median()).astype(int)
        results['ICGC_CA'] = {'s4_score': s4_score, 's4_class': s4_class, 'found': found}
        summary_data.append({'Cohort': 'ICGC_CA', 'Samples': len(s4_score), 'Found': len(found), 'S4_High': sum(s4_class)})
        logger.info(f"  {len(found)}/5 genes found, {sum(s4_class)} S4-high, {len(s4_score)-sum(s4_class)} S4-low")
    
    # --------------------------------------------
    # 3. GSE71729 - Gene symbols (confirmed)
    # --------------------------------------------
    logger.info("\n[3] GSE71729")
    expr_df = pd.read_parquet(PROCESSED_DATA_DIR / "GSE71729_expression.parquet")
    s4_score, found = compute_s4_score_from_genes(expr_df)
    if s4_score is not None:
        s4_class = (s4_score > s4_score.median()).astype(int)
        results['GSE71729'] = {'s4_score': s4_score, 's4_class': s4_class, 'found': found}
        summary_data.append({'Cohort': 'GSE71729', 'Samples': len(s4_score), 'Found': len(found), 'S4_High': sum(s4_class)})
        logger.info(f"  {len(found)}/5 genes found, {sum(s4_class)} S4-high, {len(s4_score)-sum(s4_class)} S4-low")
    
    # --------------------------------------------
    # 4. GSE62452 - GPL6244 probes (with alt fallback)
    # --------------------------------------------
    logger.info("\n[4] GSE62452")
    expr_df = pd.read_parquet(PROCESSED_DATA_DIR / "GSE62452_expression.parquet")
    s4_score, found = compute_s4_score_from_probes(expr_df, GPL6244_MAPPING, GPL6244_ALT)
    if s4_score is not None:
        s4_class = (s4_score > s4_score.median()).astype(int)
        results['GSE62452'] = {'s4_score': s4_score, 's4_class': s4_class, 'found': found}
        summary_data.append({'Cohort': 'GSE62452', 'Samples': len(s4_score), 'Found': len(found), 'S4_High': sum(s4_class)})
        logger.info(f"  {len(found)}/5 genes found, {sum(s4_class)} S4-high, {len(s4_score)-sum(s4_class)} S4-low")
    
    # --------------------------------------------
    # 5. GSE78229 - GPL6244 probes (with alt fallback)
    # --------------------------------------------
    logger.info("\n[5] GSE78229")
    expr_df = pd.read_parquet(PROCESSED_DATA_DIR / "GSE78229_expression.parquet")
    s4_score, found = compute_s4_score_from_probes(expr_df, GPL6244_MAPPING, GPL6244_ALT)
    if s4_score is not None:
        s4_class = (s4_score > s4_score.median()).astype(int)
        results['GSE78229'] = {'s4_score': s4_score, 's4_class': s4_class, 'found': found}
        summary_data.append({'Cohort': 'GSE78229', 'Samples': len(s4_score), 'Found': len(found), 'S4_High': sum(s4_class)})
        logger.info(f"  {len(found)}/5 genes found, {sum(s4_class)} S4-high, {len(s4_score)-sum(s4_class)} S4-low")
    
    # --------------------------------------------
    # 6. EMTAB6134 - Dynamic search
    # --------------------------------------------
    logger.info("\n[6] EMTAB6134")
    expr_df = pd.read_parquet(PROCESSED_DATA_DIR / "EMTAB6134_expression.parquet")
    
    # Search for probes
    emtab_probes = find_emtab_probes(expr_df)
    
    if emtab_probes:
        s4_score, found = compute_s4_score_from_probes(expr_df, emtab_probes)
        if s4_score is not None:
            s4_class = (s4_score > s4_score.median()).astype(int)
            results['EMTAB6134'] = {'s4_score': s4_score, 's4_class': s4_class, 'found': found}
            summary_data.append({'Cohort': 'EMTAB6134', 'Samples': len(s4_score), 'Found': len(found), 'S4_High': sum(s4_class)})
            logger.info(f"  {len(found)}/5 genes found, {sum(s4_class)} S4-high, {len(s4_score)-sum(s4_class)} S4-low")
        else:
            logger.warning("  Could not compute S4 score for EMTAB6134")
    else:
        logger.warning("  No S4 genes found in EMTAB6134")
    
    # --------------------------------------------
    # Save results
    # --------------------------------------------
    for cohort, data in results.items():
        df = pd.DataFrame({
            'sample_id': data['s4_score'].index,
            's4_score': data['s4_score'].values,
            's4_class': data['s4_class'].values
        })
        df.to_csv(RESULTS_DIR / f"{cohort}_s4_labels.csv", index=False)
        data['s4_score'].to_csv(RESULTS_DIR / f"{cohort}_s4_scores.csv")
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("S4 CLASSIFICATION COMPLETE")
    logger.info("=" * 60)
    
    summary_df = pd.DataFrame(summary_data)
    if not summary_df.empty:
        logger.info("\n" + summary_df.to_string(index=False))
        total = summary_df['Samples'].sum()
        logger.info(f"\n[OK] TOTAL SAMPLES CLASSIFIED: {total}")
    else:
        logger.warning("No cohorts were successfully classified")
    
    logger.info(f"[OK] Results saved to: {RESULTS_DIR}")

if __name__ == "__main__":
    process_all_cohorts()