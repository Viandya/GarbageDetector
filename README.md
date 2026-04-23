# CodeBERT Garbage Detector

ML model for detecting garbage code (useless comments, TODO/FIXME, dead code)

## Quick Start

```bash
# Installation
conda create -n codebert_garbage python=3.10
conda activate codebert_garbage
pip install -r requirements.txt

# Training
chmod +x scripts/run_training.sh
./scripts/run_training.sh

# Usage
python -c "from src.models.predict import GarbageCodeDetector; \
    d = GarbageCodeDetector(); \
    print(d.predict('// TODO: fix this', 'some comment'))"
