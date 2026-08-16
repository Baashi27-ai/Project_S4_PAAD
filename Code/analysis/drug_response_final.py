"""
Drug Response Prediction — FINAL WORKING VERSION
Uses S4 scores (already computed) + PRISM drug data
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
RAW_DATA_DIR = PROJECT_ROOT / "Raw Data" / "GDSC2"
RESULTS_DIR = PROJECT_ROOT / "Results" / "drug_response"
TABLES_DIR = RESULTS_DIR / "tables"
FIGS_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def load_s4_scores():
    """Load pre-computed S4 scores from DepMap"""
    s4_file = PROJECT_ROOT / "Results" / "depmap_s4_scores" / "depmap_s4_scores.csv"
    logger.info(f"Loading S4 scores: {s4_file}")
    
    df = pd.read_csv(s4_file)
    logger.info(f"  {len(df)} cell lines")
    logger.info(f"  Columns: {df.columns.tolist()}")
    return df

def load_prism_data():
    """Load PRISM drug sensitivity data"""
    prism_file = RAW_DATA_DIR / "depmap_prism_auc.csv"
    logger.info(f"Loading PRISM data: {prism_file}")
    
    df = pd.read_csv(prism_file)
    logger.info(f"  Raw shape: {df.shape}")
    
    # Set drug IDs as index
    df = df.set_index('Unnamed: 0')
    logger.info(f"  Drugs: {df.shape[0]}, Cell lines: {df.shape[1]}")
    
    # Clean column names (ACH-XXXXXX)
    df.columns = df.columns.str.strip()
    
    return df

def load_ach_to_model_mapping():
    """Map ACH IDs (PRISM) to ModelID (S4 scores)"""
    # The S4 scores use ModelID (ACH-001113)
    # PRISM uses ACH-001113 directly (same format)
    # So we can match directly if we strip any prefix
    
    # Load expression file to get mapping
    expr_file = RAW_DATA_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
    logger.info(f"Loading mapping from: {expr_file}")
    
    df = pd.read_csv(expr_file, usecols=['ModelID', 'SequencingID'])
    df = df.drop_duplicates()
    df = df.set_index('ModelID')
    
    # PRISM uses ACH-XXXXXX format, same as ModelID
    # Create mapping: ModelID -> ModelID (direct match)
    mapping = df.index.tolist()
    
    logger.info(f"  {len(mapping)} cell lines mapped")
    return mapping

def correlate_s4_with_drugs(s4_df, prism_df):
    """Correlate S4 score with drug sensitivity"""
    logger.info("\n" + "=" * 60)
    logger.info("CORRELATING S4 WITH DRUG RESPONSE")
    logger.info("=" * 60)
    
    # S4 scores: ModelID and s4_score
    s4_dict = dict(zip(s4_df['ModelID'], s4_df['s4_score']))
    
    # PRISM columns are ACH IDs
    prism_cells = set(prism_df.columns)
    s4_cells = set(s4_df['ModelID'])
    
    common_cells = prism_cells & s4_cells
    logger.info(f"  PRISM cell lines: {len(prism_cells)}")
    logger.info(f"  S4 cell lines: {len(s4_cells)}")
    logger.info(f"  Common cell lines: {len(common_cells)}")
    
    if len(common_cells) < 10:
        logger.error("Insufficient common cell lines")
        return None
    
    # Align data
    s4_aligned = {cell: s4_dict[cell] for cell in common_cells}
    s4_series = pd.Series(s4_aligned)
    
    # Correlate with each drug
    results = []
    drug_count = 0
    
    for drug in prism_df.index:
        drug_data = prism_df.loc[drug]
        # Keep only common cells with non-NA values
        common_vals = {cell: drug_data[cell] for cell in common_cells if pd.notna(drug_data.get(cell))}
        
        if len(common_vals) < 5:
            continue
        
        drug_count += 1
        s4_vals = [s4_dict[cell] for cell in common_vals.keys()]
        drug_vals = list(common_vals.values())
        
        try:
            corr, p_val = spearmanr(s4_vals, drug_vals)
            results.append({
                'drug': drug,
                'n': len(common_vals),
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
    else:
        logger.warning("  No drugs correlated")
    
    return results_df

def filter_fda_paad_drugs(results_df):
    """Filter to FDA-approved PAAD drugs"""
    logger.info("\n" + "=" * 60)
    logger.info("FDA-APPROVED PAAD DRUGS")
    logger.info("=" * 60)
    
    # Known FDA-approved drugs for PAAD
    paad_drugs = [
        'gemcitabine', 'nab-paclitaxel', 'abraxane', 
        'oxaliplatin', 'irinotecan', '5-fluorouracil', 'leucovorin',
        'folfirinox', 'capecitabine', 'erlotinib', 'tarceva',
        'olaparib', 'lymparza', 'pembrolizumab', 'keytruda',
        's-1', 'tegafur', 'gimeracil', 'oteracil'
    ]
    
    fda_results = []
    for drug in paad_drugs:
        matches = results_df[results_df['drug'].str.lower().str.contains(drug, case=False, na=False)]
        for _, row in matches.iterrows():
            fda_results.append(row)
    
    fda_df = pd.DataFrame(fda_results)
    if len(fda_df) > 0:
        fda_df = fda_df.sort_values('p_value')
        logger.info(f"  Found {len(fda_df)} FDA-approved PAAD drugs")
        for _, row in fda_df.iterrows():
            logger.info(f"    {row['drug']}: r = {row['correlation']:.3f}, p = {row['p_value']:.6f}")
    else:
        logger.warning("  No FDA-approved PAAD drugs found")
    
    return fda_df

def main():
    logger.info("=" * 60)
    logger.info("DRUG RESPONSE PREDICTION — FINAL")
    logger.info("=" * 60)
    
    # Load data
    s4_df = load_s4_scores()
    prism_df = load_prism_data()
    
    # Correlate
    results_df = correlate_s4_with_drugs(s4_df, prism_df)
    if results_df is None or len(results_df) == 0:
        logger.warning("No results to display")
        return
    
    # Save all results
    results_df.to_csv(TABLES_DIR / "all_drug_correlations.csv", index=False)
    
    # Top 10 drugs
    top_drugs = results_df.head(10)
    logger.info("\n" + "=" * 60)
    logger.info("TOP 10 DRUGS (MOST SIGNIFICANT CORRELATIONS)")
    logger.info("=" * 60)
    for _, row in top_drugs.iterrows():
        direction = "S4-high = MORE sensitive" if row['correlation'] > 0 else "S4-high = LESS sensitive"
        logger.info(f"  {row['drug']}: r = {row['correlation']:.3f}, p = {row['p_value']:.6f} ({direction})")
    
    # FDA-approved PAAD drugs
    fda_df = filter_fda_paad_drugs(results_df)
    if len(fda_df) > 0:
        fda_df.to_csv(TABLES_DIR / "fda_paad_drug_correlations.csv", index=False)
    
    logger.info(f"\n[OK] Results saved to: {TABLES_DIR}")

if __name__ == "__main__":
    main()