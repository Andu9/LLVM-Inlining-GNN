import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from rich.console import Console
from rich.table import Table
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader

from .dataset import CallGraphDataset
from .models import buildModel

console = Console()

def parseArgs() -> argparse.Namespace:
    p = argparse.ArgumentParser(description = 'Train GNN inliner on LLVM test-suite graphs')
    p.add_argument('--config', required = True)
    p.add_argument('--seed', type = int, default = 42)
    return p.parse_args()

def loadConfiguration(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

def setSeed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def metricsFromLogits(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    preds = (probs >= 0.5).astype(int)
    y = labels.detach().cpu().numpy().astype(int)

    return {
        'accuracy': accuracy_score(y, preds),
        'precision': precision_score(y, preds, zero_division = 0),
        'recall': recall_score(y, preds, zero_division = 0),
        'f1': f1_score(y, preds, zero_division = 0),
    }

def runEpoch(model, loader, criterion, device, optimizer = None):
    training = optimizer is not None
    model.train(training)

    totalLoss = 0.0
    allLogits = []
    allLabels = []

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            labels = batch.y
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm = 1.0)
                optimizer.step()

            totalLoss += float(loss.item()) * labels.numel()
            allLogits.append(logits.detach().cpu())
            allLabels.append(labels.detach().cpu())

    logits = torch.cat(allLogits)
    labels = torch.cat(allLabels)
    metrics = metricsFromLogits(logits, labels)
    return totalLoss / labels.numel(), metrics

def main() -> None:
    args = parseArgs()
    configuration = loadConfiguration(args.config)
    setSeed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataRoot = configuration['data_dir']

    trainDataset = CallGraphDataset(dataRoot, split = 'train', normalize = True)
    validationDataset = CallGraphDataset(dataRoot, split = 'val', normalize = True)
    testDataset = CallGraphDataset(dataRoot, split = 'test', normalize = True)

    trainLoader = DataLoader(trainDataset, batch_size = configuration.get('batch_size', 8), shuffle = True)
    validationLoader = DataLoader(validationDataset, batch_size = configuration.get('batch_size', 8), shuffle = False)
    testLoader = DataLoader(testDataset, batch_size = configuration.get('batch_size', 8), shuffle = False)

    model = buildModel(configuration).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = Adam(model.parameters(), lr = configuration.get('lr', 1e-3), weight_decay = configuration.get('weight_decay', 1e-4))
    scheduler = ReduceLROnPlateau(optimizer, mode = 'max', factor = 0.5, patience = 5)

    runDirectory = Path(configuration.get('run_dir', 'runs/default'))
    runDirectory.mkdir(parents = True, exist_ok = True)
    bestPath = runDirectory / 'best.pt'
    history = []
    best_F1 = -1.0

    epochs = int(configuration.get('epochs', 30))
    for epoch in range(1, epochs + 1):
        trainLoss, trainMetrics = runEpoch(model, trainLoader, criterion, device, optimizer)
        validationLoss, validationMetrics = runEpoch(model, validationLoader, criterion, device)
        scheduler.step(validationMetrics['f1'])

        row = {
            'epoch': epoch,
            'train_loss': trainLoss,
            'val_loss': validationLoss,
            **{f'train_{k}': v for k, v in trainMetrics.items()},
            **{f'val_{k}': v for k, v in validationMetrics.items()},
        }
        history.append(row)

        if validationMetrics['f1'] > best_F1:
            best_F1 = validationMetrics['f1']
            torch.save({'model_state': model.state_dict(), 'config': configuration}, bestPath)

        table = Table(title = f'Epoch {epoch}')
        table.add_column('split')
        table.add_column('loss')
        table.add_column('acc')
        table.add_column('prec')
        table.add_column('rec')
        table.add_column('f1')
        table.add_row('train', f"{trainLoss:.4f}", f"{trainMetrics['accuracy']:.3f}", f"{trainMetrics['precision']:.3f}", f"{trainMetrics['recall']:.3f}", f"{trainMetrics['f1']:.3f}")
        table.add_row('val', f"{validationLoss:.4f}", f"{validationMetrics['accuracy']:.3f}", f"{validationMetrics['precision']:.3f}", f"{validationMetrics['recall']:.3f}", f"{validationMetrics['f1']:.3f}")
        console.print(table)

    checkpoint = torch.load(bestPath, map_location = device)
    model.load_state_dict(checkpoint['model_state'])

    testLoss, testMetrics = runEpoch(model, testLoader, criterion, device)
    console.print({'test_loss': testLoss, **testMetrics})

    (runDirectory / 'history.json').write_text(json.dumps(history, indent = 2))
    (runDirectory / 'test_metrics.json').write_text(json.dumps({'test_loss': testLoss, **testMetrics}, indent = 2))
    console.print(f'Saved best checkpoint to {bestPath}')

if __name__ == '__main__':
    main()
