# Property screen ranking (family-disjoint, unseen test)

## Energy-start (stress test: can flow move y?)

| property | headroom | median\|dy\| | frac≤ε | comp R² | suggest |
|---|---:|---:|---:|---:|:---:|
| `co2_h2o_log_ratio` | 0.6130268199233717 | 0.13729300659568233 | 0.38697318007662834 | 0.14547580819023598 | True |
| `h2o_up_mean` | 0.5964912280701755 | 0.14688342728137838 | 0.40350877192982454 | 0.17047693334690428 | True |
| `co2_wc_5_50` | 0.44545454545454544 | 0.08128536633644451 | 0.5545454545454546 | 0.36919386567499646 | True |
| `co2_up_20k` | 0.357429718875502 | 0.05857460522033264 | 0.642570281124498 | 0.423814520716156 | True |
| `eads_co2_min` | 0.3281733746130031 | 0.029305619999977495 | 0.6718266253869969 | 0.12711969887090324 | True |

## Property-start (deployment; hard-subset = headroom)

| property | hard-subset frac | median\|dy\| | frac≤ε | suggest |
|---|---:|---:|---:|:---:|
| `eads_co2_min` | 0.024767801857585092 | 0.0014481599999633943 | 0.9752321981424149 | False |
| `co2_h2o_log_ratio` | 0.05747126436781613 | 0.009843942025914876 | 0.9425287356321839 | False |
| `co2_wc_5_50` | 0.050000000000000044 | 0.004985986875765458 | 0.95 | False |
| `co2_up_20k` | 0.06425702811244982 | 0.004899339886170306 | 0.9357429718875502 | False |
| `h2o_up_mean` | 0.024561403508771895 | 0.009769883437026894 | 0.9754385964912281 | False |

## Recommended next RetFlow target

**`co2_h2o_log_ratio`** (energy-start headroom=0.6130268199233717, comp R²=0.14547580819023598)

```bash
ABL20_PROP=co2_h2o_log_ratio ABL20_FD=1 ABL20_LABELS=after_break/ablation_20_property_flow/labels/mof_labels_ext.csv \
  bash after_break/ablation_20_property_flow/pragya/submit.sh dual_beats
```
