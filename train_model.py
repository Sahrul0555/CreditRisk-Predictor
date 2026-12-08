from src.model_training import train_and_evaluate


if __name__ == "__main__":
    metrics = train_and_evaluate()
    print(
        "Training selesai. "
        f"Accuracy={metrics['accuracy']:.3f}, "
        f"Recall bad={metrics['recall_bad']:.3f}, "
        f"ROC-AUC={metrics['roc_auc']:.3f}"
    )
