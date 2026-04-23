#!/bin/bash

echo "Downloading dataset..."
python src/data/download_dataset.py

echo "Preprocessing data..."
python src/data/preprocess.py

echo "Training model..."
python src/models/train.py

echo "Training complete! Model saved to data/models/codebert_garbage"
