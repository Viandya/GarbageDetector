import os
import json
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    AdamW,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

class CodeDataset(Dataset):
    def __init__(self, data_file):
        self.data = []
        with open(data_file, "r") as f:
            for line in f:
                item = json.loads(line)
                self.data.append({
                    "input_ids": torch.tensor(item["input_ids"]),
                    "attention_mask": torch.tensor(item["attention_mask"]),
                    "label": torch.tensor(item["label"])
                })
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

class CodeBERTTrainer:
    def __init__(self, config_path="config/training_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        if self.config["device"]["use_mps"] and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif self.config["device"]["use_cuda"] and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.config["model"]["name"],
            num_labels=self.config["model"]["num_labels"],
            hidden_dropout_prob=self.config["model"]["dropout"]
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.config["model"]["name"])
        self.model.to(self.device)
        
        self.train_loader = self._create_dataloader(self.config["data"]["train_file"], shuffle=True)
        self.val_loader = self._create_dataloader(self.config["data"]["val_file"], shuffle=False)
        self.test_loader = self._create_dataloader(self.config["data"]["test_file"], shuffle=False)
        
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config["training"]["learning_rate"],
            weight_decay=self.config["training"]["weight_decay"]
        )
        
        total_steps = len(self.train_loader) * self.config["training"]["num_epochs"]
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config["training"]["warmup_steps"],
            num_training_steps=total_steps
        )
        
        self.criterion = torch.nn.CrossEntropyLoss()
    
    def _create_dataloader(self, data_file, shuffle=False):
        dataset = CodeDataset(data_file)
        return DataLoader(
            dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=shuffle,
            num_workers=0
        )
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        predictions = []
        true_labels = []
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        for batch in progress_bar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            total_loss += loss.item()
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            preds = torch.argmax(outputs.logits, dim=1)
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({"loss": loss.item()})
        
        accuracy = accuracy_score(true_labels, predictions)
        f1 = f1_score(true_labels, predictions, average="binary")
        
        return total_loss / len(self.train_loader), accuracy, f1
    
    def evaluate(self, data_loader, name="Validation"):
        self.model.eval()
        total_loss = 0
        predictions = []
        true_labels = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc=name):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["label"].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                total_loss += outputs.loss.item()
                preds = torch.argmax(outputs.logits, dim=1)
                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
        
        accuracy = accuracy_score(true_labels, predictions)
        f1 = f1_score(true_labels, predictions, average="binary")
        
        print(f"\n{name} Results:")
        print(classification_report(true_labels, predictions, target_names=["Useful", "Garbage"]))
        
        return total_loss / len(data_loader), accuracy, f1
    
    def train(self):
        best_f1 = 0
        
        for epoch in range(self.config["training"]["num_epochs"]):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch + 1}/{self.config['training']['num_epochs']}")
            print(f"{'='*50}")
            
            train_loss, train_acc, train_f1 = self.train_epoch()
            print(f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
            
            val_loss, val_acc, val_f1 = self.evaluate(self.val_loader, "Validation")
            print(f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")
            
            if val_f1 > best_f1:
                best_f1 = val_f1
                self.save_model()
        
        test_loss, test_acc, test_f1 = self.evaluate(self.test_loader, "Test")
        print(f"\nTest Results - Acc: {test_acc:.4f}, F1: {test_f1:.4f}")
    
    def save_model(self):
        output_dir = self.config["output"]["model_dir"]
        os.makedirs(output_dir, exist_ok=True)
        
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        with open(f"{output_dir}/training_config.yaml", "w") as f:
            yaml.dump(self.config, f)
	print(f"model saved to {output_dir}")

if __name__ == "__main__":
    trainer = CodeBERTTrainer()
    trainer.train()
