"""
Drug Response Prediction Using DepMap/PRISM Data — FINAL WORKING VERSION
Correctly parses gene symbols from row 1
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
RAW_DATA_DIR = PROJECT_ROOT / "Raw Data" / "GDSC2"
RESULTS_DIR = PROJECT_ROOT / "Results" / "drug_response"
TABLES_DIR = RESULTS_DIR / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

S4_GENES = ['KRT14', 'KRT6A', 'TP63', 'KRT5', 'KRT17']

def load_depmap_expression():
    """Load DepMap expression data"""
    expr_file = RAW_DATA_DIR / "depmap_expression_tpm_clean.csv"
    logger.info(f"Loading expression: {expr_file}")
    
    # Read all rows
    df = pd.read_csv(expr_file)
    
    # Row 1 contains gene symbols (index 1)
    gene_symbols = df.iloc[1, 5:].tolist()
    
    # Clean gene symbols (remove parentheses and extra info)
    gene_symbols = [str(g).split(' (')[0] if '(' in str(g) else str(g) for g in gene_symbols]
    
    # Data starts at row 2
    cell_line_ids = df.iloc[2:, 0].tolist()  # Column 0 has cell line IDs (CDS-...)
    
    # Extract expression matrix (rows: cell lines, columns: genes)
    expr_matrix = df.iloc[2:, 5:].values
    expr_matrix = pd.DataFrame(expr_matrix, index=cell_line_ids, columns=gene_symbols)
    expr_matrix = expr_matrix.apply(pd.to_numeric, errors='coerce')
    
    # Transpose so genes are rows, cell lines are columns
    expr_matrix = expr_matrix.T
    
    logger.info(f"  Final shape: {expr_matrix.shape}")
    logger.info(f"  Genes: {expr_matrix.shape[0]}, Cell lines: {expr_matrix.shape[1]}")
    
    # Check S4 genes
    logger.info("\n  Checking S4 genes:")
    for gene in S4_GENES:
        if gene in expr_matrix.index:
            logger.info(f"    {gene}: FOUND")
        else:
            logger.warning(f"    {gene}: NOT FOUND")
    
    return expr_matrix

def load_prism_data():
    """Load PRISM drug sensitivity data"""
    prism_file = RAW_DATA_DIR / "depmap_prism_auc.csv"
    logger.info(f"\nLoading PRISM: {prism_file}")
    
    df = pd.read_csv(prism_file)
    logger.info(f"  Raw shape: {df.shape}")
    
    # Set drug IDs as index, cell lines as columns
    df = df.set_index('Unnamed: 0')
    logger.info(f"  Drugs: {df.shape[0]}, Cell lines: {df.shape[1]}")
    
    return df

def compute_s4_scores(expr_df):
    """Compute S4 scores for cell lines"""
    logger.info("\nComputing S4 scores for cell lines...")
    
    found_genes = []
    gene_expr = {}
    
    for gene in S4_GENES:
        if gene in expr_df.index:
            found_genes.append(gene)
            gene_expr[gene] = expr_df.loc[gene]
            logger.info(f"  {gene}: FOUND")
        else:
            logger.warning(f"  {gene}: NOT FOUND")
    
    if len(found_genes) < 3:
        logger.error(f"Only {len(found_genes)}/5 genes found")
        return None
    
    s4_df = pd.DataFrame(gene_expr)
    s4_df = s4_df.astype(float)
    
    # Z-score normalize
    s4_z = (s4_df - s4_df.mean(axis=0)) / s4_df.std(axis=0)
    s4_score = s4_z.mean(axis=1)
    
    logger.info(f"\nS4 scores for {len(s4_score)} cell lines")
    logger.info(f"  Range: {s4_score.min():.4f} - {s4_score.max():.4f}")
    logger.info(f"  Median: {s4_score.median():.4f}")
    
    return s4_score

def correlate_s4_with_drugs(s4_score, prism_df):
    """Correlate S4 score with drug sensitivity"""
    logger.info("\n" + "=" * 60)
    logger.info("CORRELATING S4 WITH DRUG RESPONSE")
    logger.info("=" * 60)
    
    s4_cells = set(s4_score.index)
    prism_cells = set(prism_df.columns)
    common_cells = s4_cells & prism_cells
    
    logger.info(f"  S4 cell lines: {len(s4_cells)}")
    logger.info(f"  PRISM cell lines: {len(prism_cells)}")
    logger.info(f"  Common cell lines: {len(common_cells)}")
    
    if len(common_cells) < 10:
        logger.error("Insufficient common cell lines")
        return None
    
    s4_aligned = s4_score.loc[list(common_cells)]
    prism_aligned = prism_df[list(common_cells)]
    
    results = []
    for drug in prism_aligned.index:
        drug_data = prism_aligned.loc[drug].dropna()
        if len(drug_data) < 5:
            continue
        
        common = s4_aligned.index.intersection(drug_data.index)
        if len(common) < 5:
            continue
        
        try:
            corr, p_val = spearmanr(s4_aligned.loc[common], drug_data.loc[common])
            results.append({
                'drug': drug,
                'n': len(common),
                'correlation': corr,
                'p_value': p_val
            })
        except:
            continue
    
    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        results_df = results_df.sort_values('p_value')
        logger.info(f"\n  Tested {len(results_df)} drugs")
        logger.info(f"  Significant (p < 0.05): {(results_df['p_value'] < 0.05).sum()}")
    
    return results_df

def main():
    logger.info("=" * 60)
    logger.info("DRUG RESPONSE PREDICTION")
    logger.info("=" * 60)
    
    expr_df = load_depmap_expression()
    prism_df = load_prism_data()
    
    s4_score = compute_s4_scores(expr_df)
    if s4_score is None:
        return
    
    results_df = correlate_s4_with_drugs(s4_score, prism_df)
    if results_df is None or len(results_df) == 0:
        logger.warning("No results")
        return
    
    results_df.to_csv(TABLES_DIR / "all_drug_correlations.csv", index=False)
    
    top_drugs = results_df.head(10)
    logger.info("\n" + "=" * 60)
    logger.info("TOP 10 DRUGS (MOST SIGNIFICANT)")
    logger.info("=" * 60)
    for _, row in top_drugs.iterrows():
        logger.info(f"  {row['drug']}: r = {row['correlation']:.3f}, p = {row['p_value']:.6f}")

if __name__ == "__main__":
    main()