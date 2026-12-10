# Full-ARC recipe novelty: `assemble_bridge_co2_wc_ms3all_n64`

- de novo query rows: **4331**
- distinct recipes as written (order-sensitive): 1200
- **distinct canonical recipes** (linker order ignored): **1167**
- `novel_vs_train_40k` (exact string, pipeline definition): 1167 (100.0% of distinct; 4331 rows = 100.0% of de novo rows)
- `novel_vs_full_arc` (exact string vs train+val+test+zip names): 881 (75.5% of distinct; 2279 rows = 52.6% of de novo rows)
- **`novel_vs_full_arc_strict`** (linker-order-insensitive): 524 (44.9% of distinct; 1682 rows = 38.8% of de novo rows)
- consistency check (novel_vs_train_40k == distinct): **True**

ARC reference: train recipes 4926 (4893 canonical); all ARC recipes seen 12767 (12574 canonical); sources: train=4926, val=2352, test=2406, mofid_arc_co2_wc=5447, arc_zip_names=12752
Zip: {"used": true, "n_cifs": 279118, "n_parsed_to_recipe": 203024, "zip_unparsed": 76094, "zip_unparsed_by_family_top": {"DB1": 23262, "DB5": 22366, "DB6": 9092, "DB12": 7150, "DB7": 6955, "DB13": 5165, "DB15": 1774, "DB3": 184}, "n_distinct_recipes_from_names": 12752, "parser_agrees_with_label_csv": {"n_parseable": 50000, "n_agree": 49985, "frac": 0.9997}}
Overlap breakdown (distinct de novo recipes): {"exact_in_train40k_only_by_reordering": 377, "strict_in_val_not_train": 10, "strict_in_test_not_train": 16, "strict_in_arc_zip_names_not_labelled": 242, "strict_in_full_arc_but_not_train40k": 266}

Not checked: MOFs outside ARC-MOF (CoRE, hMOF, ...); ARC CIFs of families other than DB0 (different naming scheme; counted in zip_unparsed); structural (3D) novelty - only the (metal, linker set, net) recipe.
