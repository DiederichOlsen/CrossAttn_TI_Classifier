from config import patience, use_early_stop, save_path
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# train
def train(model, train_dataloader, val_dataloader, optimizer, criterion, device, epochs=3):

    model.train()
    best_acc = 0.0
    patience_counter = 0

    for epoch in range(epochs):
        total, correct = 0, 0
        for batch in train_dataloader:
            labels = batch.pop('labels').to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        print(f"Epoch {epoch + 1}: Train Accuracy={train_acc:.4f}")
        val_acc, val_precision, val_recall, val_f1 = evaluate(model, val_dataloader, device)

        # ✅ 保存最好模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"✅ Best model saved at epoch {epoch + 1} with val_acc {val_acc:.4f}")
            patience_counter = 0

        elif use_early_stop:
            patience_counter += 1
            print(f"<!> No improvement. Patience {patience_counter}/{patience}")

            if patience_counter >= patience:
                print("Early stopping triggered!")
                break


# evaluate
def evaluate(model, dataloader, device):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch.pop('labels').to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch)
            preds = logits.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    # 计算指标
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    # print(f"Accuracy: {acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")
    return acc, precision, recall, f1


# load
def load_model(model, path, device):
    print("Start loading...")
    state_dict = torch.load(save_path, map_location=device)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    print(f"Missing keys: {missing_keys[:10]}  Unexpected keys: {unexpected_keys[:10]}")

    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    print(f"Model loaded from {path}")
    return model
