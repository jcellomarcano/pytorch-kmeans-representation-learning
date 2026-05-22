import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def calculate_purity(
    assignments: torch.Tensor | np.ndarray, 
    true_labels: torch.Tensor | np.ndarray, 
    num_classes: int
) -> float:
    """
    Calculate the purity metric for clustering.
    purity = (1 / N) * sum_{k} (max_{c} |cluster_k \cap class_c|)
    """
    if isinstance(assignments, torch.Tensor):
        assignments = assignments.cpu().numpy()
    if isinstance(true_labels, torch.Tensor):
        true_labels = true_labels.cpu().numpy()

    total_correct = 0
    k_clusters = len(np.unique(assignments))

    for k in range(k_clusters):
        cluster_mask = (assignments == k)
        if not np.any(cluster_mask):
            continue
        
        # Count classes in this cluster
        labels_in_cluster = true_labels[cluster_mask]
        unique_labels, counts = np.unique(labels_in_cluster, return_counts=True)
        majority_count = np.max(counts)
        total_correct += majority_count

    return float(total_correct / len(true_labels))


def calculate_clustering_metrics(
    assignments: torch.Tensor | np.ndarray, 
    true_labels: torch.Tensor | np.ndarray, 
    num_classes: int
) -> dict[str, float | np.ndarray]:
    """
    Map each cluster to its majority true label and compute standard classification metrics:
    accuracy, precision, recall, f1-score, and purity.
    """
    if isinstance(assignments, torch.Tensor):
        assignments = assignments.cpu().numpy()
    if isinstance(true_labels, torch.Tensor):
        true_labels = true_labels.cpu().numpy()

    n_samples = len(true_labels)
    k_clusters = len(np.unique(assignments))

    # Map each cluster to the majority class label
    cluster_to_class = {}
    for k in range(k_clusters):
        cluster_mask = (assignments == k)
        if not np.any(cluster_mask):
            cluster_to_class[k] = 0  # Default mapping if cluster is empty
            continue
        
        labels_in_cluster = true_labels[cluster_mask]
        unique_labels, counts = np.unique(labels_in_cluster, return_counts=True)
        majority_class = unique_labels[np.argmax(counts)]
        cluster_to_class[k] = majority_class

    # Generate mapped predictions
    predictions = np.array([cluster_to_class[c] for c in assignments])

    # Compute metrics
    acc = accuracy_score(true_labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predictions, average='macro', zero_division=0
    )
    purity = calculate_purity(assignments, true_labels, num_classes)

    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "purity": purity,
        "predictions": predictions
    }


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count the number of trainable parameters in a PyTorch model.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_kmeans_flops(num_samples: int, k_clusters: int, num_features: int) -> int:
    """
    Estimate the number of Floating Point Operations (FLOPs) for a single K-Means iteration:
    - Distance calculation (CDist): 3 * N * K * D
    - Assignment (ArgMin): N * K
    - Centroid Update (Mean): N * D
    """
    distance_flops = 3 * num_samples * k_clusters * num_features
    assignment_flops = num_samples * k_clusters
    update_flops = num_samples * num_features
    return distance_flops + assignment_flops + update_flops
