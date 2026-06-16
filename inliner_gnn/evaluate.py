import json
import argparse

import yaml
import torch
from torch_geometric.loader import DataLoader

from .dataset import CallGraphDataset
from .models import buildModel
from .train import runEpoch

def parseArgs() -> argparse.Namespace:
    p = argparse.ArgumentParser(description = 'Evaluate a saved GNN inliner checkpoint')
    p.add_argument('--checkpoint', required = True)
    p.add_argument('--config', required = True)
    return p.parse_args()

def main() -> None:
    args = parseArgs()
    with open(args.config) as f:
        configs = yaml.safe_load(f)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    testDataset = CallGraphDataset(configs['data_dir'], split = 'test', normalize = True)
    testLoader = DataLoader(testDataset, batch_size = configs.get('batch_size', 8), shuffle = False)

    model = buildModel(configs).to(device)
    checkpoint = torch.load(args.checkpoint, map_location = device)
    model.load_state_dict(checkpoint['model_state'])

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight = testDataset.positiveWeight().to(device))
    loss, metrics = runEpoch(model, testLoader, criterion, device)

    result = {'loss': loss, **metrics}
    print(json.dumps(result, indent = 2))

if __name__ == '__main__':
    main()
