| selector | protocol | n_features | acc | acc_sd | auc | auc_sd | bacc | f1 | gap_acc | gap_auc | p_corrected_t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| None (all 36,864) | 10-fold CV | 36864.0000 | 0.9394 | 0.0038 | 0.9856 | 0.0003 | 0.9395 | 0.9393 | nan | nan | nan |
| INCA | selection outside CV (published) | 180.0000 | 0.9391 | 0.0021 | 0.9849 | 0.0010 | 0.9391 | 0.9390 | nan | nan | nan |
| INCA | selection inside CV (nested) | 257.2500 | 0.9060 | 0.0034 | 0.9614 | 0.0025 | 0.9060 | 0.9059 | 0.0331 | 0.0236 | 0.0013 |
| mRMR | selection outside CV (published) | 500.0000 | 0.9105 | 0.0036 | 0.9707 | 0.0008 | 0.9105 | 0.9103 | nan | nan | nan |
| mRMR | selection inside CV (nested) | 500.0000 | 0.8930 | 0.0069 | 0.9586 | 0.0003 | 0.8930 | 0.8929 | 0.0176 | 0.0121 | 0.0295 |
| ReliefF | selection outside CV (published) | 500.0000 | 0.9022 | 0.0026 | 0.9657 | 0.0019 | 0.9022 | 0.9024 | nan | nan | nan |
| ReliefF | selection inside CV (nested) | 500.0000 | 0.8862 | 0.0119 | 0.9551 | 0.0020 | 0.8862 | 0.8864 | 0.0160 | 0.0106 | 0.1227 |
| LASSO | selection outside CV (published) | 229.0000 | 0.9894 | 0.0016 | 0.9997 | 0.0000 | 0.9894 | 0.9894 | nan | nan | nan |
| LASSO | selection inside CV (nested) | 213.7667 | 0.9090 | 0.0018 | 0.9704 | 0.0006 | 0.9090 | 0.9085 | 0.0804 | 0.0293 | 0.0000 |
| Chi-square | selection outside CV (published) | 500.0000 | 0.8970 | 0.0054 | 0.9629 | 0.0002 | 0.8970 | 0.8968 | nan | nan | nan |
| Chi-square | selection inside CV (nested) | 500.0000 | 0.8827 | 0.0058 | 0.9525 | 0.0022 | 0.8827 | 0.8830 | 0.0143 | 0.0105 | 0.1468 |
| ANOVA F | selection outside CV (published) | 500.0000 | 0.9068 | 0.0029 | 0.9679 | 0.0012 | 0.9069 | 0.9072 | nan | nan | nan |
| ANOVA F | selection inside CV (nested) | 500.0000 | 0.8914 | 0.0025 | 0.9584 | 0.0015 | 0.8914 | 0.8918 | 0.0155 | 0.0094 | 0.0120 |
