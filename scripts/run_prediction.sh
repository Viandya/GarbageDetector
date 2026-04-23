#!/bin/bash

if [ -z "$1" ]; then
    echo "Usage: ./scripts/run_prediction.sh <file_path>"
    exit 1
fi

python -c "
from src.models.predict import GarbageCodeDetector
detector = GarbageCodeDetector()
garbage = detector.scan_codebase('$1')
print('\nFound garbage:')
for item in garbage:
    print(f\"  Line {item['line']}: {item['content'][:80]} (confidence: {item['confidence']:.2f})\")
print(f'\nTotal: {len(garbage)} garbage items')
"
