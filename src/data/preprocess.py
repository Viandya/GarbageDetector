import json
import random
from pathlib import Path
from transformers import AutoTokenizer

class DataPreprocessor:
    def __init__(self, model_name="microsoft/codebert-base", max_length=256):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        
    def preprocess_dataset(self, input_file="data/raw/code_comments.json", output_dir="data/processed"):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        with open(input_file, "r") as f:
            lines = f.readlines()
        
        random.shuffle(lines)
        
        train_size = int(0.8 * len(lines))
        val_size = int(0.1 * len(lines))
        
        for split, indices in [("train", range(train_size)), 
                                ("val", range(train_size, train_size + val_size)),
                                ("test", range(train_size + val_size, len(lines)))]:
            data = []
            for i in indices:
                example = json.loads(lines[i])
                code = example.get("code", "")
                comment = example.get("comment", "")
                label = 1 if example.get("label") == "inconsistent" else 0
                
                text = f"{code} [SEP] {comment}"
                tokens = self.tokenizer(text, truncation=True, max_length=self.max_length, padding="max_length")
                
                data.append({
                    "input_ids": tokens["input_ids"],
                    "attention_mask": tokens["attention_mask"],
                    "label": label
                })
            
            output_file = f"{output_dir}/{split}.jsonl"
            with open(output_file, "w") as f:
                for item in data:
                    f.write(json.dumps(item) + "\n")
            print(f"{split}: {len(data)} examples -> {output_file}")

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    preprocessor.preprocess_dataset()
