import argparse
import json
from pathlib import Path
import statistics


def get_label(edge):
    for key in ['was_inlined', 'label', 'y']:
        if key in edge:
            return edge[key]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph-dir', required = True)
    args = parser.parse_args()

    graph_dir = Path(args.graph_dir)
    files = sorted(graph_dir.glob('*_callgraph.json'))

    graph_count = 0
    node_counts = []
    edge_counts = []
    positives = 0
    negatives = 0
    missing = 0

    for path in files:
        graph = json.loads(path.read_text(encoding = 'utf-8'))
        nodes = graph.get('nodes', [])
        edges = graph.get('edges', [])

        graph_count += 1
        node_counts.append(len(nodes))
        edge_counts.append(len(edges))

        for edge in edges:
            label = get_label(edge)
            if label is None:
                missing += 1
            elif int(label) == 1:
                positives += 1
            else:
                negatives += 1

    print('graph_dir:', graph_dir)
    print('graphs:', graph_count)
    print('total_nodes:', sum(node_counts))
    print('total_edges:', sum(edge_counts))

    if node_counts:
        print('mean_nodes:', statistics.mean(node_counts))
        print('median_nodes:', statistics.median(node_counts))
        print('max_nodes:', max(node_counts))

    if edge_counts:
        print('mean_edges:', statistics.mean(edge_counts))
        print('median_edges:', statistics.median(edge_counts))
        print('max_edges:', max(edge_counts))

    print('positive_labels:', positives)
    print('negative_labels:', negatives)
    print('missing_labels:', missing)

    total_labeled = positives + negatives
    if total_labeled > 0:
        print('positive_ratio:', positives / total_labeled)

if __name__ == '__main__':
    main()