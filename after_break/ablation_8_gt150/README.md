# Ablation 8: N>150, same method as ablation 7

Separate from the running ablation 6 and 7 jobs. No new UMA forward: every frame already has a per-file embedding under `odac25_uma/data/uma_nodes_l012`.

The set is frames with 151 to 794 atoms whose `mof_name` is not in the N≤150 MOF map (seed 42, 60/20/20 by MOF). That drops 437 frames from 190 MOFs that also have a small cell.

| split | frames | MOFs |
| --- | ---: | ---: |
| train | 58291 | 3112 |
| val | 19484 | 1037 |
| test | 19413 | 1037 |

Train total-energy mean / std are −1873.321 / 633.976. Median N is 253. Of the training frames, 58289 have another training crystal with the same N, so the property-cloud start still has a partner.

Stage 2 is the ablation-7 prior (50 Gaussians of total energy concatenated with z, atom-count cost 0, head frozen), trained from scratch with this set's energy statistics. Stage 3 copies N from the neighbor, starts from the property cloud, and fine-tunes the last two UMA blocks. Batch size is 1 on one GPU because the largest cell has 794 atoms.

Submit `prepare` first. It writes `data/odac_gt150/{train,val,test}.csv` and `outputs/uma_embeddings/odac_gt150/{split}_uma_l012.pt`. Stage 2 only after `prepare.log` says `Ablation-8 prepare done`.
