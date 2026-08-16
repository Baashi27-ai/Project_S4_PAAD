import pandas as pd
from pathlib import Path

S4_DIR = Path('Results/s4_classification')
SURVIVAL_DIR = Path('Results/survival_analysis')

def merge_and_save(cohort_name, s4_file, survival_file):
    print(f'Processing {cohort_name}...')
    
    # Load S4 labels
    s4_path = S4_DIR / s4_file
    if not s4_path.exists():
        print(f'  S4 file not found: {s4_path}')
        return
    
    s4_df = pd.read_csv(s4_path)
    print(f'  S4: {len(s4_df)} samples, columns: {s4_df.columns.tolist()}')
    
    # Load survival data
    surv_path = SURVIVAL_DIR / survival_file
    if not surv_path.exists():
        print(f'  Survival file not found: {surv_path}')
        return
    
    surv_df = pd.read_csv(surv_path)
    print(f'  Survival: {len(surv_df)} samples, columns: {surv_df.columns.tolist()}')
    
    # Merge on SampleID
    merged = surv_df.merge(s4_df, on='SampleID', how='inner')
    print(f'  Merged: {len(merged)} samples')
    
    if len(merged) > 0:
        # Save
        output_path = SURVIVAL_DIR / f'{cohort_name}_s4_survival.csv'
        merged.to_csv(output_path, index=False)
        print(f'  Saved to: {output_path}')
    else:
        print('  WARNING: No samples merged!')

# Process all cohorts
merge_and_save('ICGC_AU', 'ICGC_AU_s4_labels.csv', 'ICGC_AU_s4_survival.csv')
merge_and_save('GSE62452', 'GSE62452_s4_labels.csv', 'GSE62452_survival.csv')
merge_and_save('GSE78229', 'GSE78229_s4_labels.csv', 'GSE78229_survival.csv')
merge_and_save('E-MTAB-6134', 'E-MTAB-6134_s4_labels.csv', 'E-MTAB-6134_survival.csv')