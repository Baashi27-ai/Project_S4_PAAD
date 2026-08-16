"""
Diagnostic: Find S4 genes in microarray expression data
This script will show us what probe IDs exist and help us find the correct mappings
"""

import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
PROCESSED_DATA_DIR = PROJECT_ROOT / "Results" / "processed_data"

print("=" * 60)
print("DIAGNOSTIC: FINDING S4 GENES IN EXPRESSION DATA")
print("=" * 60)

# Define S4 genes
S4_GENES = ['KRT14', 'KRT6A', 'TP63', 'KRT5', 'KRT17']

# ------------------------------------------------------------
# 1. Check GSE71729 expression data
# ------------------------------------------------------------
print("\n[1] GSE71729 - Expression Data Sample")
print("-" * 50)

gse71729_expr = pd.read_parquet(PROCESSED_DATA_DIR / "GSE71729_expression.parquet")
print(f"  Shape: {gse71729_expr.shape}")
print(f"  First 10 probe IDs: {gse71729_expr.index[:10].tolist()}")

# Look for any probes that might contain KRT or similar
print("\n  Searching for probes containing 'KRT'...")
krt_probes = [p for p in gse71729_expr.index if 'KRT' in str(p).upper()]
if krt_probes:
    print(f"  Found {len(krt_probes)} probes with 'KRT':")
    for p in krt_probes[:10]:
        print(f"    {p}")
else:
    print("  No probes containing 'KRT' found")

# Look for the fallback probes we tried
fallback_probes = ['A_33_P3281605', 'A_33_P3281606', 'A_33_P3281607', 'A_33_P3281608', 'A_33_P3281609']
print("\n  Checking fallback probes...")
for probe in fallback_probes:
    if probe in gse71729_expr.index:
        print(f"    FOUND: {probe}")
    else:
        print(f"    NOT FOUND: {probe}")

# ------------------------------------------------------------
# 2. Check GSE62452 expression data
# ------------------------------------------------------------
print("\n[2] GSE62452 - Expression Data Sample")
print("-" * 50)

gse62452_expr = pd.read_parquet(PROCESSED_DATA_DIR / "GSE62452_expression.parquet")
print(f"  Shape: {gse62452_expr.shape}")
print(f"  First 10 probe IDs: {gse62452_expr.index[:10].tolist()}")

# Look for any probes that might contain KRT
print("\n  Searching for probes containing 'KRT'...")
krt_probes = [p for p in gse62452_expr.index if 'KRT' in str(p).upper()]
if krt_probes:
    print(f"  Found {len(krt_probes)} probes with 'KRT':")
    for p in krt_probes[:10]:
        print(f"    {p}")
else:
    print("  No probes containing 'KRT' found")

# Check numeric probes we tried
numeric_probes = ['7896736', '7896738', '7980829', '7980317', '7991190']
print("\n  Checking numeric probes...")
for probe in numeric_probes:
    if probe in gse62452_expr.index:
        print(f"    FOUND: {probe}")
    else:
        print(f"    NOT FOUND: {probe}")

# ------------------------------------------------------------
# 3. Check GSE78229 expression data
# ------------------------------------------------------------
print("\n[3] GSE78229 - Expression Data Sample")
print("-" * 50)

gse78229_expr = pd.read_parquet(PROCESSED_DATA_DIR / "GSE78229_expression.parquet")
print(f"  Shape: {gse78229_expr.shape}")
print(f"  First 10 probe IDs: {gse78229_expr.index[:10].tolist()}")

# ------------------------------------------------------------
# 4. Check EMTAB6134 expression data
# ------------------------------------------------------------
print("\n[4] EMTAB6134 - Expression Data Sample")
print("-" * 50)

emtab6134_expr = pd.read_parquet(PROCESSED_DATA_DIR / "EMTAB6134_expression.parquet")
print(f"  Shape: {emtab6134_expr.shape}")
print(f"  First 10 probe IDs: {emtab6134_expr.index[:10].tolist()}")

# Look for any probes that might contain KRT
print("\n  Searching for probes containing 'KRT'...")
krt_probes = [p for p in emtab6134_expr.index if 'KRT' in str(p).upper()]
if krt_probes:
    print(f"  Found {len(krt_probes)} probes with 'KRT':")
    for p in krt_probes[:10]:
        print(f"    {p}")
else:
    print("  No probes containing 'KRT' found")

# ------------------------------------------------------------
# 5. Check if any gene symbols are directly in the index
# ------------------------------------------------------------
print("\n[5] Checking for direct gene symbols in index")
print("-" * 50)

for cohort in ['GSE71729', 'GSE62452', 'GSE78229', 'EMTAB6134']:
    expr_file = PROCESSED_DATA_DIR / f"{cohort}_expression.parquet"
    if expr_file.exists():
        expr_df = pd.read_parquet(expr_file)
        print(f"\n  {cohort}:")
        for gene in S4_GENES:
            if gene in expr_df.index:
                print(f"    {gene}: FOUND as direct gene symbol")
            else:
                # Check if any index value contains the gene name
                matches = [p for p in expr_df.index if gene in str(p).upper()]
                if matches:
                    print(f"    {gene}: found in {len(matches)} probes (e.g., {matches[0]})")
                else:
                    print(f"    {gene}: NOT FOUND")

print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)