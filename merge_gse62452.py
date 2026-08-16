"""
Merge GSE62452 S4 labels with survival data
Uses mapping from series matrix with abbreviated GSM IDs
"""

import pandas as pd
import re
from pathlib import Path

PROJECT_ROOT = Path(r"D:\Baashi\PAAD_Physics_Layer\PAAD FINAL FIX")
S4_DIR = PROJECT_ROOT / "Results" / "s4_classification"
SURVIVAL_DIR = PROJECT_ROOT / "Results" / "survival_analysis"

print("=" * 60)
print("GSE62452 — FINAL MERGE WITH MAPPING (FIXED)")
print("=" * 60)

# Load S4 labels
s4_df = pd.read_csv(S4_DIR / "GSE62452_s4_labels.csv")
print(f"S4: {len(s4_df)} samples")
print(f"S4 columns: {s4_df.columns.tolist()}")

# Load survival data
surv_df = pd.read_csv(SURVIVAL_DIR / "GSE62452_survival.csv")
print(f"Survival: {len(surv_df)} samples")
print(f"Survival columns: {surv_df.columns.tolist()}")
print(f"Survival SampleID sample: {surv_df['SampleID'].head(10).tolist()}")

# Extract mapping from series matrix
series_file = PROJECT_ROOT / "Raw Data" / "GSE62452" / "GSE62452_series_matrix.txt"
print(f"\nReading series matrix: {series_file}")

with open(series_file, "r", encoding="latin-1") as f:
    lines = f.readlines()

# Find the sample title line and geo accession line
title_line = None
accession_line = None
for line in lines:
    if "!Sample_title" in line:
        title_line = line
    if "!Sample_geo_accession" in line:
        accession_line = line

if title_line and accession_line:
    # Parse titles (values in quotes)
    titles = re.findall(r'"([^"]*)"', title_line)
    # Parse accessions (values in quotes)
    accessions = re.findall(r'"([^"]*)"', accession_line)
    
    # Create mapping with abbreviated GSM IDs
    # Survival uses "GSM1", "GSM2", etc.
    # Accessions are "GSM1527105", "GSM1527106", etc.
    # Extract numeric part: GSM1527105 -> GSM1 (by index position)
    mapping = {}
    for i, accession in enumerate(accessions):
        if i < len(titles):
            # Use the index-based short ID (matches survival data order)
            short_id = f"GSM{i+1}"  # GSM1, GSM2, GSM3, ...
            mapping[short_id] = titles[i].strip()
    
    print(f"\nFound mapping for {len(mapping)} samples")
    
    # Show examples
    print("Sample mapping (short ID -> title):")
    for gsm, title in list(mapping.items())[:5]:
        print(f"  {gsm} -> {title}")
    
    # Add mapping to survival data
    surv_df["sample_title"] = surv_df["SampleID"].map(mapping)
    
    # Check how many got mapped
    mapped_count = surv_df["sample_title"].notna().sum()
    print(f"\nSurvival samples with mapped titles: {mapped_count} / {len(surv_df)}")
    
    surv_df = surv_df.dropna(subset=["sample_title"])
    print(f"Survival with titles: {len(surv_df)} samples")
    
    if len(surv_df) > 0:
        # Merge with S4
        merged = surv_df.merge(s4_df, on="sample_title", how="inner")
        print(f"Merged: {len(merged)} samples")
        
        if len(merged) > 0:
            # Clean up columns
            keep_cols = ["SampleID", "time", "event", "sample_title", "s4_score", "s4_class"]
            final_cols = [c for c in keep_cols if c in merged.columns]
            merged = merged[final_cols]
            
            # Save
            output_path = SURVIVAL_DIR / "GSE62452_s4_survival.csv"
            merged.to_csv(output_path, index=False)
            print(f"\n✅ Saved to: {output_path}")
            print(f"   Samples: {len(merged)}")
            print(f"   Columns: {merged.columns.tolist()}")
        else:
            print("\n❌ No samples merged!")
            print(f"Survival sample_title sample: {surv_df['sample_title'].head(5).tolist()}")
            print(f"S4 sample_title sample: {s4_df['sample_title'].head(5).tolist()}")
    else:
        print("\n❌ No survival samples could be mapped!")
else:
    print("Could not find title or accession lines in series matrix")