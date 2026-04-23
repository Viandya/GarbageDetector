import json
from pathlib import Path
from datasets import load_dataset

def download_code_comment_dataset(num_samples=50000):
    print(f"Downloading {num_samples} samples from HuggingFace...")
    
    dataset = load_dataset("microsoft/code-comment-consistency", split="train")
    
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    
    output_file = "data/raw/code_comments.json"
    with open(output_file, "w") as f:
        for i, example in enumerate(dataset.select(range(min(num_samples, len(dataset))))):
            f.write(json.dumps(example) + "\n")
    
    print(f"Saved to {output_file}")
    return output_file

if __name__ == "__main__":
    download_code_comment_dataset()
