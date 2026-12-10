# Pore / crystal realism audit (Sprint 2)

OK counts: `{'arc': 500, 'as_assembled': 524, 'shcf': 9}`

| Metric | Cohort | Median | IQR | P05 | P95 | KS vs ARC | Wasserstein |
|---|---|---:|---:|---:|---:|---:|---:|
| `density_g_cm3` | arc | 0.655 | 0.37 | 0.2762 | 1.182 | nan | nan |
| `density_g_cm3` | as_assembled | 0.3694 | 0.2542 | 0.1282 | 0.8975 | 0.4824 | 0.2772 |
| `density_g_cm3` | shcf | 0.3494 | 0.1316 | 0.2002 | 0.6452 | 0.5998 | 0.3058 |
| `n_atoms` | arc | 98.5 | 92.75 | 52.95 | 452 | nan | nan |
| `n_atoms` | as_assembled | 156 | 140 | 54.15 | 377.1 | 0.2816 | 38.66 |
| `n_atoms` | shcf | 158 | 74 | 82 | 278.4 | 0.3598 | 52.18 |
| `void_frac_he` | arc | 0.4127 | 0.2446 | 0.1324 | 0.7231 | nan | nan |
| `void_frac_he` | as_assembled | 0.6335 | 0.2262 | 0.2655 | 0.8544 | 0.4692 | 0.1963 |
| `void_frac_he` | shcf | 0.6615 | 0.0815 | 0.4103 | 0.7997 | 0.6438 | 0.2155 |
| `void_frac_co2` | arc | 0.3077 | 0.2557 | 0.0539 | 0.6525 | nan | nan |
| `void_frac_co2` | as_assembled | 0.5485 | 0.2644 | 0.1528 | 0.8222 | 0.4585 | 0.2077 |
| `void_frac_co2` | shcf | 0.5835 | 0.1025 | 0.2882 | 0.7425 | 0.6378 | 0.2249 |
| `lcd_proxy_A` | arc | 9.545 | 5.45 | 5.194 | 17.81 | nan | nan |
| `lcd_proxy_A` | as_assembled | 13.72 | 8.346 | 6.477 | 29.9 | 0.3524 | 4.897 |
| `lcd_proxy_A` | shcf | 14.58 | 4.246 | 8.208 | 21.97 | 0.4938 | 4.375 |
| `dmin_A` | arc | 1.071 | 0.05156 | 0.9468 | 1.11 | nan | nan |
| `dmin_A` | as_assembled | 1.072 | 0.2298 | 0.849 | 1.081 | 0.3161 | 0.05398 |
| `dmin_A` | shcf | 0.9991 | 0.1627 | 0.6314 | 1.081 | 0.4284 | 0.1051 |
