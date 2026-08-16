"""
Meta-Analysis: Pooled HR across all cohorts
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
SURVIVAL_DIR = PROJECT_ROOT / "Results" / "survival_analysis"
TABLES_DIR = SURVIVAL_DIR / "tables"
FIGS_DIR = SURVIVAL_DIR / "figures"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def perform_meta_analysis(cox_df):
    """Perform fixed-effects meta-analysis"""
    logger.info("\n" + "=" * 60)
    logger.info("META-ANALYSIS")
    logger.info("=" * 60)
    
    # Calculate log HR and standard error
    cox_df['log_hr'] = np.log(cox_df['hr'])
    cox_df['se'] = (np.log(cox_df['hr_upper']) - np.log(cox_df['hr_lower'])) / (2 * 1.96)
    cox_df['weight'] = 1 / (cox_df['se'] ** 2)
    
    # Fixed-effects meta-analysis
    pooled_log_hr = np.average(cox_df['log_hr'], weights=cox_df['weight'])
    pooled_se = np.sqrt(1 / cox_df['weight'].sum())
    pooled_hr = np.exp(pooled_log_hr)
    pooled_hr_lower = np.exp(pooled_log_hr - 1.96 * pooled_se)
    pooled_hr_upper = np.exp(pooled_log_hr + 1.96 * pooled_se)
    
    # Calculate p-value
    z_score = pooled_log_hr / pooled_se
    import scipy.stats as stats
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
    
    logger.info(f"Pooled HR = {pooled_hr:.3f} (95% CI: {pooled_hr_lower:.3f} - {pooled_hr_upper:.3f})")
    logger.info(f"p-value = {p_value:.6f}")
    
    return {
        'pooled_hr': pooled_hr,
        'pooled_hr_lower': pooled_hr_lower,
        'pooled_hr_upper': pooled_hr_upper,
        'p_value': p_value,
        'z_score': z_score
    }

def create_forest_plot(cox_df, meta_results):
    """Create forest plot"""
    logger.info("\nCreating forest plot...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot each cohort
    n_cohorts = len(cox_df)
    y_positions = np.arange(n_cohorts)
    
    for i, (_, row) in enumerate(cox_df.iterrows()):
        # Plot HR point
        ax.plot(row['hr'], n_cohorts - i - 1, 'o', color='black', markersize=8)
        # Plot confidence interval
        ax.plot([row['hr_lower'], row['hr_upper']], [n_cohorts - i - 1, n_cohorts - i - 1], 
                'k-', linewidth=2)
        
        # Add text annotation
        label = f"{row['cohort']}: HR = {row['hr']:.2f} (95% CI: {row['hr_lower']:.2f}-{row['hr_upper']:.2f})"
        ax.text(0.5, n_cohorts - i - 1 + 0.15, label, fontsize=9, ha='center')
    
    # Add pooled result
    ax.plot([meta_results['pooled_hr']], [-1], 'o', color='red', markersize=10, label='Pooled HR')
    ax.plot([meta_results['pooled_hr_lower'], meta_results['pooled_hr_upper']], [-1, -1], 
            'r-', linewidth=3)
    
    # Vertical line at HR=1
    ax.axvline(x=1, color='gray', linestyle='--', alpha=0.7)
    
    # Labels
    ax.set_ylabel('Cohort', fontsize=12)
    ax.set_xlabel('Hazard Ratio (95% CI)', fontsize=12)
    ax.set_title('Meta-Analysis: S4 Signature and Overall Survival', fontsize=14, fontweight='bold')
    
    # Set y-ticks
    cohort_names = [row['cohort'] for _, row in cox_df.iterrows()]
    ax.set_yticks(np.arange(n_cohorts))
    ax.set_yticklabels(cohort_names[::-1])
    
    # Add pooled label
    ax.text(0.02, -0.9, 'Pooled', fontsize=10, fontweight='bold', transform=ax.transAxes)
    
    # Set x-axis to log scale
    ax.set_xscale('log')
    ax.set_xlim(0.1, 10)
    
    # Add legend
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'meta_analysis_forest_plot.png', dpi=300, bbox_inches='tight')
    plt.savefig(FIGS_DIR / 'meta_analysis_forest_plot.pdf', bbox_inches='tight')
    plt.close()
    
    logger.info(f"Forest plot saved to: {FIGS_DIR / 'meta_analysis_forest_plot.png'}")

def run_meta_analysis():
    """Main meta-analysis function"""
    
    # Load Cox results
    cox_file = TABLES_DIR / "cox_summary.csv"
    if not cox_file.exists():
        logger.error(f"Cox summary not found: {cox_file}")
        return
    
    cox_df = pd.read_csv(cox_file)
    logger.info(f"Loaded Cox results from {len(cox_df)} cohorts:")
    logger.info(cox_df.to_string(index=False))
    
    # Perform meta-analysis
    meta_results = perform_meta_analysis(cox_df)
    
    # Create forest plot
    create_forest_plot(cox_df, meta_results)
    
    # Save meta results
    meta_df = pd.DataFrame([meta_results])
    meta_df.to_csv(TABLES_DIR / "meta_analysis_summary.csv", index=False)
    
    logger.info("\n[OK] Meta-analysis complete!")
    logger.info(f"[OK] Results saved to: {TABLES_DIR}")

if __name__ == "__main__":
    run_meta_analysis()