# 20252R0136DATA30400

# Weakly Supervised Hierarchical Multi-Label Text Classification

This repository implements a **weakly supervised hierarchical multi-label text classification (HMTC)** framework.
The goal is to assign multiple labels organized in a hierarchy to each document **without relying on large-scale human annotations**.

Our approach focuses on **robust core-class extraction**, motivated by the observation that humans first identify the most salient categories before assigning ancestor labels.

---

## 🔍 Task Overview

- **Input**: Document text
- **Output**: Multiple labels that follow a predefined hierarchy (parent–child consistency preserved)
- **Setting**: Weakly supervised / No gold document-level labels

Challenges:
- Lexical methods (e.g., keyword matching) are brittle and biased
- Semantic methods (e.g., LM-based inference) are noisy and over-generalized

---

## 💡 Method Overview

Our framework jointly leverages **lexical and semantic signals**:

1. **Lexical Signal**
   - Keyword-based matching (e.g., BM25 / TF-IDF–style priors)
   - Provides high-precision but sparse supervision

2. **Semantic Signal**
   - Entailment-based scoring using pretrained language models
   - Provides generalization but may introduce noise

3. **Core-Class Extraction**
   - Integrates lexical and semantic scores
   - Extracts high-confidence *core classes* for each document

4. **Hierarchical Classification**
   - Core classes guide hierarchical multi-label learning
   - Explicitly enforces parent–child consistency

This design mitigates the weaknesses of individual signals and leads to more stable learning in large label spaces.

---

## 📁 Project Structure

```text
.
├── preprocessing.sh        # Data preprocessing & weak supervision generation
├── train.sh                # Model training
├── submission.sh           # Inference & submission file generation
├── Amazon_products/        # 📌 Dataset directory (must follow the structure below)
│   ├── train/
│   ├── test/
│   ├── classes.txt
│   ├── class_hierarchy.txt
│   └── class_related_keywords.txt
├── checkpoints/            # Saved model checkpoints
├── data_preprocessing/     # Intermediate preprocessing outputs
├── src/                    # Source code
├── environment.yml         # Conda environment specification
└── README.md
```

## Setting

Download Data from [here](https://drive.google.com/file/d/1h4EE-EnmhqevDqqL2TZRPrWLO_6JKW9O/view)
Setting your conda environment using environment.yml

---

## Code

1. Data preprocessing (Core-Class Extraction)

```
bash preprocessing.sh
```

2. Training

```
bash train.sh
```

3. Submission
```
bash submission.sh
```
