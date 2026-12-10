"""Count ARC-MOF rows with a CO2 working-capacity label (post-combustion-vsa) in overall_process.csv."""
import pandas as pd
p = "/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline/after_break/ablation_29_arc_moformer_jepa/data_arc/overall_process.csv"
op = pd.read_csv(p, usecols=["filename", "process", "mmol/g_working_capacity"])
print("processes:", op.process.value_counts().to_dict())
v = op[op.process == "post-combustion-vsa"].dropna(subset=["mmol/g_working_capacity"]).drop_duplicates("filename")
print("post-combustion-vsa labelled unique filenames:", len(v))
print("of which DB0-*:", v.filename.astype(str).str.startswith("DB0-").sum())
