"""
Gap 7: Compare S4 with Clinical Biomarkers — FINAL
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
SURVIVAL_DIR = PROJECT_ROOT / "Results" / "survival_analysis"
RESULTS_DIR = PROJECT_ROOT / "Results" / "biomarker_comparison"
FIGS_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def load_s4_labels():
    """Load S4 labels for TCGA-PAAD"""
    s4_file = SURVIVAL_DIR / "TCGA_PAAD_validation_data.csv"
    
    if not s4_file.exists():
        logger.error(f"S4 file not found: {s4_file}")
        return None
    
    df = pd.read_csv(s4_file)
    logger.info(f"Loaded S4 labels: {len(df)} samples")
    
    # Extract patient ID from '#Patient Identifier' column
    if '#Patient Identifier' in df.columns:
        df['patient_id'] = df['#Patient Identifier'].astype(str).str.strip()
    else:
        logger.error("'#Patient Identifier' column not found!")
        return None
    
    return df

def load_biomarkers():
    """Load clinical biomarkers from the CSV"""
    bio_file = PROJECT_ROOT / "Results" / "clinical_biomarkers_tcga.csv"
    
    if not bio_file.exists():
        logger.error(f"Biomarker file not found: {bio_file}")
        return None
    
    df = pd.read_csv(bio_file)
    logger.info(f"Loaded biomarkers: {len(df)} samples")
    
    # Rename patientId to patient_id
    if 'patientId' in df.columns:
        df = df.rename(columns={'patientId': 'patient_id'})
    
    return df

def analyze_biomarkers(merged_df):
    """Analyze S4-high vs S4-low across numeric biomarkers only"""
    
    logger.info("\n" + "=" * 60)
    logger.info("BIOMARKER ANALYSIS — S4-HIGH vs S4-LOW")
    logger.info("=" * 60)
    
    # Identify numeric biomarker columns
    exclude_cols = ['patient_id', 'CANCER_TYPE', 'CANCER_TYPE_DETAILED', 
                    'ONCOTREE_CODE', 'SAMPLE_TYPE', 'SOMATIC_STATUS', 
                    'TISSUE_SOURCE_SITE', 'TUMOR_TISSUE_SITE', 'TUMOR_TYPE',
                    's4_class', 's4_score']
    
    # Get all columns and check if they are numeric
    all_cols = [col for col in merged_df.columns if col not in exclude_cols]
    bio_cols = []
    
    for col in all_cols:
        # Try to convert to numeric
        test_series = pd.to_numeric(merged_df[col], errors='coerce')
        if test_series.notna().sum() > 5:
            bio_cols.append(col)
            merged_df[col] = test_series
    
    if len(bio_cols) == 0:
        logger.warning("No numeric biomarker columns found!")
        return pd.DataFrame()
    
    logger.info(f"  Analyzing {len(bio_cols)} numeric biomarkers")
    
    results = []
    
    for bio in bio_cols:
        high = merged_df[merged_df['s4_class'] == 1][bio].dropna()
        low = merged_df[merged_df['s4_class'] == 0][bio].dropna()
        
        if len(high) < 3 or len(low) < 3:
            continue
        
        try:
            stat, p_val = mannwhitneyu(high, low, alternative='two-sided')
        except:
            p_val = 1.0
        
        mean_diff = high.mean() - low.mean()
        pooled_std = np.sqrt((high.std()**2 + low.std()**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        results.append({
            'biomarker': bio,
            'n_high': len(high),
            'n_low': len(low),
            'high_mean': high.mean(),
            'low_mean': low.mean(),
            'mean_diff': mean_diff,
            'cohens_d': cohens_d,
            'p_value': p_val,
            'significant': p_val < 0.05
        })
    
    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        results_df = results_df.sort_values('p_value')
    
    return results_df

def create_visualizations(merged_df, results_df):
    """Create publication-ready visualizations"""
    
    exclude_cols = ['patient_id', 'CANCER_TYPE', 'CANCER_TYPE_DETAILED', 
                    'ONCOTREE_CODE', 'SAMPLE_TYPE', 'SOMATIC_STATUS', 
                    'TISSUE_SOURCE_SITE', 'TUMOR_TISSUE_SITE', 'TUMOR_TYPE',
                    's4_class', 's4_score']
    
    bio_cols = []
    for col in merged_df.columns:
        if col not in exclude_cols:
            test_series = pd.to_numeric(merged_df[col], errors='coerce')
            if test_series.notna().sum() > 10:
                bio_cols.append(col)
                merged_df[col] = test_series
    
    if len(bio_cols) == 0:
        logger.warning("No biomarker columns for visualization")
        return
    
    # Boxplot
    n_cols = min(len(bio_cols), 6)
    n_rows = (n_cols + 2) // 3
    
    fig, axes = plt.subplots(n_rows, 3, figsize=(18, 6*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes]
    
    for i, bio in enumerate(bio_cols[:6]):
        ax = axes[i]
        high_vals = merged_df[merged_df['s4_class'] == 1][bio].dropna()
        low_vals = merged_df[merged_df['s4_class'] == 0][bio].dropna()
        
        if len(high_vals) > 0 and len(low_vals) > 0:
            bp = ax.boxplot([high_vals, low_vals], patch_artist=True)
            bp['boxes'][0].set_facecolor('red')
            bp['boxes'][1].set_facecolor('blue')
            ax.set_title(bio, fontsize=12, fontweight='bold')
            ax.set_ylabel('Value')
            ax.set_xticklabels(['S4-high', 'S4-low'])
            ax.grid(True, alpha=0.3)
    
    for j in range(len(bio_cols[:6]), len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'biomarker_boxplots.png', dpi=300)
    plt.savefig(FIGS_DIR / 'biomarker_boxplots.pdf')
    plt.close()
    logger.info(f"  Boxplots saved to: {FIGS_DIR / 'biomarker_boxplots.png'}")

def main():
    logger.info("=" * 60)
    logger.info("G7 — COMPARE S4 WITH CLINICAL BIOMARKERS")
    logger.info("=" * 60)
    
    # Load data
    s4_df = load_s4_labels()
    if s4_df is None:
        return
    
    bio_df = load_biomarkers()
    if bio_df is None:
        return
    
    # Merge
    merged_df = bio_df.merge(s4_df, on='patient_id', how='inner')
    logger.info(f"\nMerged data: {len(merged_df)} samples")
    
    if len(merged_df) < 20:
        logger.error("Insufficient samples after merging")
        return
    
    # Analyze
    results_df = analyze_biomarkers(merged_df)
    
    if len(results_df) == 0:
        logger.warning("No biomarkers could be analyzed")
        return
    
    # Save results
    results_df.to_csv(TABLES_DIR / "s4_biomarker_comparison.csv", index=False)
    logger.info(f"\n[OK] Results saved to: {TABLES_DIR}")
    
    # Create visualizations
    create_visualizations(merged_df, results_df)
    
    # Final summary
    sig_count = results_df['significant'].sum()
    logger.info("\n" + "=" * 60)
    logger.info("FINAL SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Biomarkers analyzed: {len(results_df)}")
    logger.info(f"  Significant differences: {sig_count}")
    
    if sig_count > 0:
        logger.info("\n  Significant biomarkers:")
        for _, row in results_df[results_df['significant']].iterrows():
            direction = "HIGHER" if row['mean_diff'] > 0 else "LOWER"
            logger.info(f"    {row['biomarker']}: S4-high {direction} (p = {row['p_value']:.4f})")
    else:
        logger.info("\n  No significant differences found between S4-high and S4-low")

if __name__ == "__main__":
    main()