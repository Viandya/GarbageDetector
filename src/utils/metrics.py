from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report

def compute_metrics(predictions, labels):
    preds = predictions.argmax(-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="binary"),
        "precision": precision_score(labels, preds, average="binary"),
        "recall": recall_score(labels, preds, average="binary"),
    }

def print_classification_report(labels, predictions, target_names=["USEFUL", "GARBAGE"]):
    print(classification_report(labels, predictions, target_names=target_names))
