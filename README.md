# RFC_PancCa_Open

This repository contains the script `RFC_PancCa_Open.py`, which implements a Random Forest Classifier pipeline for analyzing pancreatic cancer pathology image data.

## Requirements
- Python 3.8+
- Dependencies: `numpy`, `pandas`, `scikit-learn`, `imblearn`, `matplotlib`, `seaborn`, `pydotplus`, `Pillow`, `opencv-python`

Install with:
```bash
pip install -r requirements.txt


Usage:
Edit the script to specify your input directories:
root_dir, root_dir2
masterfile, masterfile2
cluster and image folders

Run the script:
python RFC_PancCa_Open.py

Output:
Random Forest classification with AUC/ROC evaluation.
Feature importance plots.
Cluster analysis and scatter plots.
CSV summaries for training, testing, and validation sets.
