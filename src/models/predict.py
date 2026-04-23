import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

class GarbageCodeDetector:
    def __init__(self, model_path="data/models/codebert_garbage"):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
    
    def predict(self, code_snippet: str, comment: str = "") -> dict:
        text = f"{code_snippet} [SEP] {comment}" if comment else code_snippet
        
        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=256,
            padding=True,
            return_tensors="pt"
        )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            pred = torch.argmax(probs, dim=1)
        
        confidence = probs[0][pred].item()
        is_garbage = bool(pred.item())
        
        return {
            "is_garbage": is_garbage,
            "confidence": confidence,
            "label": "GARBAGE" if is_garbage else "USEFUL"
        }
    
    def scan_codebase(self, file_path: str):
        with open(file_path, "r") as f:
            lines = f.readlines()
        
        garbage_lines = []
        for i, line in enumerate(lines, 1):
            if line.strip() and (line.strip().startswith("//") or "TODO" in line):
                result = self.predict(line.strip())
                if result["is_garbage"] and result["confidence"] > 0.7:
                    garbage_lines.append({
                        "line": i,
                        "content": line.strip(),
                        "confidence": result["confidence"]
                    })
        
        return garbage_lines

if __name__ == "__main__":
    detector = GarbageCodeDetector()
    
    test_cases = [
        ("func add(a: Int, b: Int) -> Int { return a + b }", "// Adds two numbers"),
        ("var x = 5", "// TODO: fix this later"),
        ("func old() {}", "// FIXME: this is deprecated"),
    ]
    
    for code, comment in test_cases:
        result = detector.predict(code, comment)
        print(f"\nCode: {code}")
        print(f"Comment: {comment}")
        print(f"Prediction: {result}")
