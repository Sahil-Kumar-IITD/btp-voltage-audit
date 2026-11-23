# Embedding audit — were the withheld elements ever learned?

‖ΔW‖ = L2 distance between an element's trained embedding row and its random initial row (same seed). 0 means the vector was never updated.

## M2_cgcnn

| Split | Li | O | P | Fe | V | Mn | Ni | Co | min ‖ΔW‖ (seen) | max ‖ΔW‖ (unseen) |
|---|---|---|---|---|---|---|---|---|---|---|
| ood_mnnico_s42 | 0.229 | 0.307 | 0.223 | 0.192 | 0.275 | 0 (unseen) | 0 (unseen) | 0 (unseen) | 0.167 | 0 |
| ood_mnnico_s43 | 0.256 | 0.339 | 0.259 | 0.262 | 0.276 | 0 (unseen) | 0 (unseen) | 0 (unseen) | 0.199 | 0 |
| ood_mnnico_s44 | 0.218 | 0.354 | 0.226 | 0.18 | 0.278 | 0 (unseen) | 0 (unseen) | 0 (unseen) | 0.16 | 0 |
| ood_mnnico_s45 | 0.33 | 0.481 | 0.301 | 0.297 | 0.377 | 0 (unseen) | 0 (unseen) | 0 (unseen) | 0.249 | 0 |
| ood_mnnico_s46 | 0.251 | 0.338 | 0.196 | 0.218 | 0.253 | 0 (unseen) | 0 (unseen) | 0 (unseen) | 0.177 | 0 |

**Verdict:** in every ood_mnnico model, all elements absent from training (including Mn, Ni, Co) have embeddings **bit-identical to their random initialisation** (‖ΔW‖ = 0), while every element present in training moved. At test time the model reads untrained random vectors for exactly the withheld chemistries.

## M3_siamese_cgcnn

| Split | Li | O | P | Fe | V | Mn | Ni | Co | min ‖ΔW‖ (seen) | max ‖ΔW‖ (unseen) |
|---|---|---|---|---|---|---|---|---|---|---|
| ood_mnnico_s42 | 0.375 | 0.428 | 0.289 | 0.247 | 0.255 | 0 (unseen) | 0 (unseen) | 0 (unseen) | 0.202 | 0 |
| ood_mnnico_s43 | 0.402 | 0.455 | 0.297 | 0.265 | 0.285 | 0 (unseen) | 0 (unseen) | 0 (unseen) | 0.194 | 0 |
| ood_mnnico_s44 | 0.539 | 0.662 | 0.441 | 0.288 | 0.371 | 0 (unseen) | 0 (unseen) | 0 (unseen) | 0.235 | 0 |
| ood_mnnico_s45 | 0.413 | 0.43 | 0.277 | 0.231 | 0.346 | 0 (unseen) | 0 (unseen) | 0 (unseen) | 0.231 | 0 |
| ood_mnnico_s46 | 0.481 | 0.42 | 0.268 | 0.246 | 0.289 | 0 (unseen) | 0 (unseen) | 0 (unseen) | 0.244 | 0 |

**Verdict:** in every ood_mnnico model, all elements absent from training (including Mn, Ni, Co) have embeddings **bit-identical to their random initialisation** (‖ΔW‖ = 0), while every element present in training moved. At test time the model reads untrained random vectors for exactly the withheld chemistries.

