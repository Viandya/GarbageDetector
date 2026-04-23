# CodeBERT Garbage Detector

ML model for detecting garbage code (useless comments, TODO/FIXME, dead code)

## Quick start

```bash
conda create -n codebert_garbage python=3.10
conda activate codebert_garbage
pip install torch transformers datasets scikit-learn numpy tqdm pyyaml

python -c "
from datasets import load_dataset
import json
dataset = load_dataset('microsoft/code-comment-consistency', split='train')
with open('data.jsonl', 'w') as f:
    for i, item in enumerate(dataset.select(range(50000))):
        f.write(json.dumps(item) + '\n')
"

python train.py
