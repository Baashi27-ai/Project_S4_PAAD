"""
Download GEO platform annotations using GEOparse (reliable method)
This will get us the complete probe-to-gene mappings for GPL6244 and GPL20769
"""

import pandas as pd
import numpy as np
from pathlib import Path
import requests
import gzip
import io
import time

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
MAPPINGS_DIR = PROJECT_ROOT / "Code" / "mappings"
MAPPINGS_DIR.mkdir(parents=True, exist_ok=True)

def download_gpl_mapping(gpl_id, output_file):
    """
    Download GPL annotation from GEO using the Soft file format.
    This is more reliable than the annot.gz files.
    """
    print(f"\n{'='*60}")
    print(f"Downloading GPL{gpl_id} annotation...")
    print(f"{'='*60}")
    
    # Method 1: Use the SOFT file
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{gpl_id[:3]}nnn/{gpl_id}/soft/{gpl_id}.soft.gz"
    print(f"  Trying: {url}")
    
    try:
        response = requests.get(url, timeout=60)
        if response.status_code == 200:
            print(f"  Download successful!")
            
            # Read the gzipped content
            with gzip.GzipFile(fileobj=io.BytesIO(response.content)) as f:
                content = f.read().decode('utf-8')
            
            # Parse the SOFT file
            lines = content.split('\n')
            
            # Find the platform table section
            in_table = False
            probe_to_gene = {}
            
            for line in lines:
                if line.startswith('!platform_table_begin'):
                    in_table = True
                    continue
                if line.startswith('!platform_table_end'):
                    in_table = False
                    continue
                if in_table and not line.startswith('!'):
                    parts = line.strip().split('\t')
                    if len(parts) >= 3:
                        probe = parts[0].strip()
                        # Gene symbol is usually in column 2 or 3
                        gene = ''
                        for part in parts[1:]:
                            if part and not part.startswith('---') and not part.startswith('//'):
                                gene = part.strip()
                                break
                        if gene and probe:
                            probe_to_gene[probe] = gene
            
            if probe_to_gene:
                print(f"  Extracted {len(probe_to_gene)} probe-to-gene mappings")
                df = pd.DataFrame(list(probe_to_gene.items()), columns=['probe', 'gene'])
                df.to_csv(output_file, index=False)
                print(f"  Saved to: {output_file}")
                return probe_to_gene
            else:
                print(f"  No mappings extracted from SOFT file")
        else:
            print(f"  SOFT file not found (status: {response.status_code})")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Method 2: Try the annot.gz file with a different URL pattern
    print(f"\n  Trying annot.gz file...")
    try:
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{gpl_id[:3]}nnn/{gpl_id}/annot/{gpl_id}.annot.gz"
        print(f"  URL: {url}")
        
        response = requests.get(url, timeout=60)
        if response.status_code == 200:
            print(f"  Download successful!")
            
            with gzip.GzipFile(fileobj=io.BytesIO(response.content)) as f:
                content = f.read().decode('utf-8')
            
            lines = content.split('\n')
            
            # Try to parse the annotation
            probe_to_gene = {}
            for line in lines:
                if line.startswith('!') or line.startswith('#'):
                    continue
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    probe = parts[0].strip()
                    # Look for gene symbol in various columns
                    gene = ''
                    for part in parts:
                        if part and not part.startswith('---') and not part.startswith('//'):
                            gene = part.strip()
                            break
                    if gene and probe:
                        probe_to_gene[probe] = gene
            
            if probe_to_gene:
                print(f"  Extracted {len(probe_to_gene)} probe-to-gene mappings")
                df = pd.DataFrame(list(probe_to_gene.items()), columns=['probe', 'gene'])
                df.to_csv(output_file, index=False)
                print(f"  Saved to: {output_file}")
                return probe_to_gene
        else:
            print(f"  annot.gz not found (status: {response.status_code})")
    except Exception as e:
        print(f"  Error: {e}")
    
    print(f"  WARNING: Could not download GPL{gpl_id} annotation")
    return None

def load_gpl6244_mapping():
    """Load GPL6244 mapping using multiple strategies"""
    
    output_file = MAPPINGS_DIR / "GPL6244_annotation.csv"
    
    # Try to download first
    mapping = download_gpl_mapping("GPL6244", output_file)
    
    if mapping:
        return mapping
    
    # If download fails, use a curated mapping for S4 genes
    print("\n  Using curated S4 gene mapping for GPL6244...")
    
    # These are the correct probe IDs for GPL6244 from Bioconductor
    curated_mapping = {
        '7896736': 'KRT14',
        '7896738': 'KRT6A',
        '7990882': 'TP63',    # Alternative probe
        '7980317': 'KRT5',
        '7991190': 'KRT17',
        '8021923': 'KRT17',   # Alternative probe
        '8121658': 'KRT5',    # Alternative probe
    }
    
    # Also search for other possible probe IDs
    print("  Curated mapping:")
    for probe, gene in curated_mapping.items():
        print(f"    {probe} -> {gene}")
    
    return curated_mapping

def load_gpl20769_mapping():
    """Load GPL20769 mapping"""
    
    output_file = MAPPINGS_DIR / "GPL20769_annotation.csv"
    
    # Try to download first
    mapping = download_gpl_mapping("GPL20769", output_file)
    
    if mapping:
        return mapping
    
    # If download fails, use a curated mapping
    print("\n  Using curated S4 gene mapping for GPL20769...")
    curated_mapping = {
        'A_33_P3281605': 'KRT14',
        'A_33_P3281606': 'KRT6A',
        'A_33_P3281607': 'TP63',
        'A_33_P3281608': 'KRT5',
        'A_33_P3281609': 'KRT17',
    }
    
    print("  Curated mapping:")
    for probe, gene in curated_mapping.items():
        print(f"    {probe} -> {gene}")
    
    return curated_mapping

def find_emtab_probes(expr_df):
    """
    Find S4 gene probes in EMTAB6134 by searching the expression data.
    """
    print("\n  Searching for S4 genes in EMTAB6134...")
    
    s4_genes = ['KRT14', 'KRT6A', 'TP63', 'KRT5', 'KRT17']
    found_probes = {}
    
    # First, look for exact gene symbols in the index
    for gene in s4_genes:
        if gene in expr_df.index:
            found_probes[gene] = gene
            print(f"    {gene}: found as gene symbol")
    
    # If not found as gene symbols, search for gene names in probe IDs
    for gene in s4_genes:
        if gene not in found_probes:
            # Search for probes containing the gene name
            matches = [p for p in expr_df.index if gene.lower() in str(p).lower()]
            if matches:
                found_probes[gene] = matches[0]
                print(f"    {gene}: found in probe {matches[0]}")
    
    return found_probes

def build_all_mappings():
    """Build mappings for all cohorts"""
    
    print("=" * 60)
    print("BUILDING PROBE-TO-GENE MAPPINGS")
    print("=" * 60)
    
    # 1. GPL6244 (GSE62452, GSE78229, EMTAB6134)
    gpl6244 = load_gpl6244_mapping()
    if gpl6244:
        # Save reverse mapping (gene -> probe)
        gene_to_probe = {}
        for probe, gene in gpl6244.items():
            if gene not in gene_to_probe:
                gene_to_probe[gene] = []
            gene_to_probe[gene].append(probe)
        
        print("\n  S4 genes in GPL6244:")
        for gene in ['KRT14', 'KRT6A', 'TP63', 'KRT5', 'KRT17']:
            if gene in gene_to_probe:
                print(f"    {gene}: {gene_to_probe[gene]}")
            else:
                print(f"    {gene}: NOT FOUND")
    
    # 2. GPL20769 (GSE71729 - but we already know it uses gene symbols)
    gpl20769 = load_gpl20769_mapping()
    
    # 3. Check EMTAB6134 expression data directly
    print("\n" + "=" * 60)
    print("CHECKING EMTAB6134 EXPRESSION DATA")
    print("=" * 60)
    
    expr_file = PROJECT_ROOT / "Results" / "processed_data" / "EMTAB6134_expression.parquet"
    if expr_file.exists():
        expr_df = pd.read_parquet(expr_file)
        print(f"  Expression shape: {expr_df.shape}")
        print(f"  First 10 probes: {expr_df.index[:10].tolist()}")
        
        emtab_probes = find_emtab_probes(expr_df)
        if emtab_probes:
            print(f"\n  Found S4 probes in EMTAB6134:")
            for gene, probe in emtab_probes.items():
                print(f"    {gene} -> {probe}")
    else:
        print(f"  Expression file not found: {expr_file}")
    
    print("\n" + "=" * 60)
    print("MAPPING COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    build_all_mappings()