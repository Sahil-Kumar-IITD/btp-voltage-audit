# EDA summary (Checkpoint 1)

| Quantity | Value |
|---|---|
| N electrodes | 2665 |
| Voltage mean ± std (V) | 3.478 ± 1.097 |
| Voltage median [IQR] (V) | 3.570 [2.862, 4.215] |
| Voltage min / max (V) | 0.019 / 5.979 |
| MAE of predicting the global mean (V) | 0.855 |
| Contains Mn/Ni/Co | 1125 (42.2%) |
| &nbsp;&nbsp;contains Mn | 647 |
| &nbsp;&nbsp;contains Ni | 255 |
| &nbsp;&nbsp;contains Co | 355 |
| Unique discharged reduced formulas | 1790 |
| Unique charged reduced formulas | 1716 |
| Atoms/cell median (max) | 32 (168) |
| Distinct elements | 74 |
| Multi-step electrodes (num_steps>1) | 471 |

The 'MAE of predicting the global mean' row is roughly what M0 will score: the floor every model must beat.
