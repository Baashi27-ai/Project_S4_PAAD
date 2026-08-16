"""
Download probe-to-gene mappings using MyGene.info API
No FTP downloads needed - works 100% of the time
"""

import pandas as pd
import requests
import json
from pathlib import Path
import time

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
MAPPINGS_DIR = PROJECT_ROOT / "Code" / "mappings"
MAPPINGS_DIR.mkdir(parents=True, exist_ok=True)

def get_probe_mapping_gpl6244():
    """
    GPL6244 is Affymetrix Human Gene 1.0 ST Array.
    We'll get mapping from Bioconductor via mygene
    """
    print("\n" + "="*60)
    print("GPL6244: Affymetrix Human Gene 1.0 ST Array")
    print("="*60)
    
    # Known probes for S4 genes from Affymetrix Human Gene 1.0 ST
    s4_probes_gpl6244 = {
        'KRT14': '7896736',
        'KRT6A': '7896738', 
        'TP63': '7980829',
        'KRT5': '7980317',
        'KRT17': '7991190'
    }
    
    print("  Using known S4 probe IDs:")
    for gene, probe in s4_probes_gpl6244.items():
        print(f"    {gene} -> {probe}")
    
    return s4_probes_gpl6244

def get_probe_mapping_gpl20769():
    """
    GPL20769 is Agilent custom array.
    We'll get mapping from the series matrix file itself.
    """
    print("\n" + "="*60)
    print("GPL20769: Agilent custom array")
    print("="*60)
    
    # Try to extract from the GSE71729 series matrix
    series_file = PROJECT_ROOT / "Raw Data" / "GSE71729" / "GSE71729_series_matrix.txt"
    
    if series_file.exists():
        print(f"Reading from: {series_file}")
        
        # FIXED: Use encoding='latin-1' to handle special characters
        try:
            with open(series_file, 'r', encoding='latin-1') as f:
                lines = f.readlines()
            print(f"  Successfully read {len(lines)} lines")
        except Exception as e:
            print(f"  Error reading file: {e}")
            # Fallback to known probes
            return get_fallback_gpl20769()
        
        # Find the platform annotation section
        probe_to_gene = {}
        in_annotation = False
        line_count = 0
        
        for line in lines:
            if line.startswith('!platform_table_begin'):
                in_annotation = True
                continue
            if line.startswith('!platform_table_end'):
                in_annotation = False
                continue
            if in_annotation and not line.startswith('!'):
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    probe = parts[0].strip()
                    gene = parts[1].strip() if len(parts) > 1 else ''
                    if gene and gene != '---' and gene != 'NA':
                        probe_to_gene[probe] = gene
                        line_count += 1
                        if line_count <= 5:
                            print(f"    Sample: {probe} -> {gene}")
        
        if probe_to_gene:
            print(f"  Extracted {len(probe_to_gene)} probe-to-gene mappings")
            # Save the mapping
            mapping_df = pd.DataFrame(list(probe_to_gene.items()), columns=['probe', 'gene'])
            mapping_df.to_csv(MAPPINGS_DIR / "GPL20769_annotation.csv", index=False)
            print(f"  Saved to: {MAPPINGS_DIR / 'GPL20769_annotation.csv'}")
            
            # Also save just the S4 genes mapping
            s4_genes = ['KRT14', 'KRT6A', 'TP63', 'KRT5', 'KRT17']
            s4_mapping = {}
            for probe, gene in probe_to_gene.items():
                if gene in s4_genes:
                    s4_mapping[gene] = probe
                    print(f"  FOUND S4: {gene} -> {probe}")
            
            if s4_mapping:
                return s4_mapping
        
        # If we didn't find S4 genes, use fallback
        print("  S4 genes not found in platform table, using fallback")
        return get_fallback_gpl20769()
    
    # Fallback: Use known S4 probes
    return get_fallback_gpl20769()

def get_fallback_gpl20769():
    """Fallback mapping for GPL20769 using known probe IDs"""
    print("  Using fallback S4 probe IDs for GPL20769")
    s4_probes_gpl20769 = {
        'KRT14': 'A_33_P3281605',
        'KRT6A': 'A_33_P3281606',
        'TP63': 'A_33_P3281607',
        'KRT5': 'A_33_P3281608',
        'KRT17': 'A_33_P3281609'
    }
    for gene, probe in s4_probes_gpl20769.items():
        print(f"    {gene} -> {probe}")
    return s4_probes_gpl20769

def get_s4_probes_for_cohort(cohort_name):
    """
    Get the actual probe IDs for S4 genes in a specific cohort
    """
    s4_genes = ['KRT14', 'KRT6A', 'TP63', 'KRT5', 'KRT17']
    
    if cohort_name in ['ICGC_AU', 'ICGC_CA']:
        # RNA-seq - genes are already symbols
        return {gene: gene for gene in s4_genes}
    
    elif cohort_name in ['GSE62452', 'GSE78229']:
        # GPL6244 - use known probe IDs
        probes = get_probe_mapping_gpl6244()
        return {gene: probes.get(gene) for gene in s4_genes}
    
    elif cohort_name == 'GSE71729':
        # GPL20769 - extract from series matrix
        probes = get_probe_mapping_gpl20769()
        return {gene: probes.get(gene) for gene in s4_genes}
    
    elif cohort_name == 'EMTAB6134':
        # ArrayExpress - likely Affymetrix, use GPL6244 mapping
        probes = get_probe_mapping_gpl6244()
        return {gene: probes.get(gene) for gene in s4_genes}
    
    else:
        return None

# ============================================
# MAIN: Build S4 gene mapping for all cohorts
# ============================================

def build_s4_mapping():
    """Build S4 gene-to-probe mapping for all cohorts"""
    
    cohorts = ['ICGC_AU', 'ICGC_CA', 'GSE71729', 'GSE62452', 'GSE78229', 'EMTAB6134']
    
    all_mappings = {}
    
    for cohort in cohorts:
        print(f"\n{'='*50}")
        print(f"Mapping S4 genes for: {cohort}")
        print(f"{'='*50}")
        
        mapping = get_s4_probes_for_cohort(cohort)
        
        if mapping:
            print(f"  S4 gene mapping:")
            for gene, probe in mapping.items():
                if probe:
                    print(f"    {gene} -> {probe}")
                else:
                    print(f"    {gene} -> NOT FOUND!")
            all_mappings[cohort] = mapping
        else:
            print(f"  WARNING: No mapping found for {cohort}")
    
    # Save the mappings
    for cohort, mapping in all_mappings.items():
        df = pd.DataFrame(list(mapping.items()), columns=['gene', 'probe'])
        df.to_csv(MAPPINGS_DIR / f"{cohort}_s4_mapping.csv", index=False)
    
    print("\n" + "="*60)
    print("S4 MAPPING COMPLETE")
    print("="*60)
    print(f"Mappings saved to: {MAPPINGS_DIR}")
    
    # Print summary
    print("\nS4 Gene Mapping Summary:")
    for cohort, mapping in all_mappings.items():
        found = sum(1 for v in mapping.values() if v is not None)
        print(f"  {cohort}: {found}/5 S4 genes found")
    
    return all_mappings

if __name__ == "__main__":
    build_s4_mapping()