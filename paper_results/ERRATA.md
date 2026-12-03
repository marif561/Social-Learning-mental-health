# Inconsistencies in the paper (arXiv:2207.01012v1)

These came up while turning the paper's tables into tests. The tables in this folder keep the
values as printed.

| Where | Printed | Issue |
|---|---|---|
| Table 4, depression F1 | 0.70 | Precision 0.76 and recall 0.83 give F1 = 2PR/(P+R) = 0.79. The other five rows match within rounding. |
| Table 2, class counts | total 16,930 | The six class counts add up to 16,933. The split sizes (13,726 + 1,716 + 1,488) do add up to 16,930. "Depression 3.004" also uses a decimal point instead of a comma. |
| Section 5, RoBERTa accuracy | 0.80 | Table 3 and the conclusion both say 0.83. |
| Section 5, best classical result | accuracy 0.78, F1 0.67 | Table 3 gives Linear SVC and LR 0.79 accuracy and 0.80 F1. |
| Section 4.2, CNN loss | "sigmoid" | Sigmoid is an activation, not a loss. For six exclusive classes this code uses softmax cross-entropy. |
| Section 4.2 | "Scikit-learn implementation of deep learning models" | The RNN and CNN models are not scikit-learn models. This code uses PyTorch. |
| Section 5 | "GNN, Bi-GNN" | Table 3 and Section 4.2 call these GRU and Bi-GRU. |
| Tables 2 and 4 | "ADHA" | Should be ADHD. The loader accepts both. |
