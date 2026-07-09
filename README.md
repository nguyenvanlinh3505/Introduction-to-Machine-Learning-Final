# Seed2Scale: Self-Improving Vision-Language-Action Policy

This repository contains the implementation of our Seed2Scale pipeline, including:

- Seed trajectory collection (`D_seed`)
- Synthetic trajectory generation (`D_silver`)
- VLM-based trajectory evaluation
- SmolVLA fine-tuning on the combined dataset
- Evaluation on LeRobot benchmark tasks

---

## Repository Structure

```
.
├── seed2scale-final.ipynb
├── README.md
└── ...
```

---

## Reproducibility

To ensure full reproducibility, we provide the exact Kaggle Notebook version used to generate all reported results.

### Kaggle Notebook (Exact Execution Version)

**Notebook:**
https://www.kaggle.com/code/nvlinh1010/seed2scale-final

**Executed Version:**
https://www.kaggle.com/code/nvlinh1010/seed2scale-final?scriptVersionId=333649998

> **Important:** Please use the **Version** link above rather than the editable notebook. The version corresponds exactly to the execution used for the experiments reported in this repository.

---

## Pretrained Weights

The trained model checkpoints are saved on Kaggle Notebook Link above.


## Datasets

Experiments were conducted on the following LeRobot datasets:

- PushT
- Xarm Lift Medium
- Aloha Sim Insertion Human

Please download the datasets following the official LeRobot documentation.

---

## Notes

- The provided Kaggle Notebook Version is the exact execution used for the reported experiments.
- The released checkpoints are generated from that execution.
- If you modify the notebook, your results may differ.
