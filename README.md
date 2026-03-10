# Geopolitical Event Classifier

Automated classification of open-source geopolitical news events into PMESII domains
(Political, Military, Economic, Social, Infrastructure, Information) using a fine-tuned
multilingual transformer model.

Intelligence analysts manually categorize thousands of daily news events into PMESII
domains to support operational decision-making. This pipeline automates that process
across 10+ languages at scale, reducing analyst burden and enabling real-time
classification of open-source intelligence (OSINT) feeds.

---

## Results

| Metric | Value |
|---|---|
| **Final Accuracy** | 73.18% |
| **Macro F1** | 0.73 |
| **Training Samples** | 199,998 (stratified) |
| **Test Samples** | 40,000 |
| **Languages** | 10+ |
| **Classes** | 6 PMESII domains |

### Per-Class Performance

| Domain | Precision | Recall | F1 |
|---|---|---|---|
| Information | 0.81 | 0.82 | **0.81** |
| Political | 0.77 | 0.85 | **0.81** |
| Infrastructure | 0.74 | 0.74 | 0.74 |
| Economic | 0.71 | 0.73 | 0.72 |
| Military | 0.71 | 0.73 | 0.72 |
| Social | 0.62 | 0.52 | 0.57 |

> Social scores lower due to conceptual overlap with other domains — a known limitation
> of single-label PMESII classification. Multi-label modeling is a planned extension.

![Confusion Matrix](results/confusion_matrix.png)
![Training Curves](results/training_curves.png)
![F1 Scores](results/f1_scores.png)

---

## Model

**[distilbert-base-multilingual-cased](https://huggingface.co/distilbert-base-multilingual-cased)**
fine-tuned for 6-class sequence classification.

Chosen for:
- Native support for 104 languages — critical given 46% non-English training data
- 40% smaller and 60% faster than BERT-base with ~97% of its performance
- Strong out-of-the-box representations for short news text

### Training Configuration

| Parameter | Value |
|---|---|
| Max sequence length | 128 tokens |
| Batch size | 64 |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Scheduler | Linear warmup + decay (10% warmup) |
| Optimizer | AdamW (weight decay 0.01) |
| Loss | Weighted cross-entropy |
| Hardware | NVIDIA RTX 4090 (WSL2) |

---

## Repository Structure
```
geopolitical-event-classifier/
├── notebooks/
│   └── pmesii_classifier.ipynb   # Full pipeline: EDA → training → evaluation
├── results/
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   ├── f1_scores.png
│   ├── eda_overview.png
│   ├── geographic_distribution.png
│   ├── classification_report.txt
│   └── label_map.json
└── requirements.txt
```

---

## Quickstart
```bash
git clone https://github.com/AlexRbc77/geopolitical-event-classifier
cd geopolitical-event-classifier
pip install -r requirements.txt
```

### Run inference on new text
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch, json

model_path = "models/"
tokenizer  = AutoTokenizer.from_pretrained(model_path)
model      = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

with open("results/label_map.json") as f:
    label_map = {int(k): v for k, v in json.load(f).items()}

def predict(text):
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**enc).logits
    return label_map[torch.argmax(logits, dim=1).item()]

print(predict("US military conducts airstrikes targeting insurgent positions."))
# → military

print(predict("Federal Reserve raises interest rates amid inflation concerns."))
# → economic

print(predict("شنّت القوات المسلحة عملية عسكرية واسعة النطاق في المنطقة الشمالية."))
# → military
```

---

## Limitations & Future Work

- **Language imbalance:** 46% English in training data — performance may degrade on
  lower-resource languages such as Ukrainian and Indonesian
- **Label noise:** PMESII labels were algorithmically assigned; human validation of a
  sample subset would improve ground truth quality
- **Multi-label potential:** Many events span multiple PMESII domains simultaneously;
  a multi-label formulation would better capture real-world complexity
- **Temporal generalization:** Training data covers a single month; retraining on a
  broader time window would improve robustness
- **Adversarial robustness:** LLM-generated synthetic content designed to evade
  classifiers is a known and growing threat vector; adversarial fine-tuning is a
  direct extension of this work

---

## Author

**Alexandre Robic**
MCS (Cybersecurity) + MIA (Cyber Policy & Intelligence), Texas A&M University

[LinkedIn](https://linkedin.com/in/alexrbc77) · [GitHub](https://github.com/AlexRbc77)
