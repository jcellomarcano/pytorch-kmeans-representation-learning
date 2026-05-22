import argparse
import os
import torch
import numpy as np

from models.kmeans_pytorch import PyTorchKMeans, IrisEmbedder
from data.iris_dataset import IrisDataset
from data.image_dataset import ImageDataset
from utils.metrics import calculate_clustering_metrics
from utils.logging import print_confusion_matrix


def get_default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained K-Means models.")
    parser.add_argument("--task", type=str, required=True, choices=["iris", "image"],
                        help="Task: 'iris' or 'image'")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint model file")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to custom data file")
    parser.add_argument("--device", type=str, default=get_default_device(),
                        help="Device to run evaluation on")
    args = parser.parse_args()

    device = torch.device(args.device)

    if args.task == "iris":
        checkpoint_path = args.checkpoint or "outputs/iris_kmeans_centroids.pt"
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Please train a model first.")

        # Load checkpoint
        ckpt = torch.load(checkpoint_path, map_location=device)
        k_clusters = ckpt["k_clusters"]
        num_features = ckpt["num_features"]
        centroids = ckpt["centroids"].to(device)
        features_mode = ckpt.get("features_mode", "raw")

        # Load dataset
        data_path = args.data_path or "iris.data.csv"
        dataset = IrisDataset(csv_path=data_path)
        X_raw = dataset.features.to(device)
        true_labels = dataset.labels.numpy()

        if features_mode == "petal_only":
            X = X_raw[:, 2:4]
        elif features_mode == "mlp_embeddings":
            # Scale features
            mean_scaled = ckpt["mean_scaled"].to(device)
            std_scaled = ckpt["std_scaled"].to(device)
            X_scaled = (X_raw - mean_scaled) / std_scaled

            # Load MLP embedder
            embedder = IrisEmbedder().to(device)
            embedder.load_state_dict(ckpt["embedder_state_dict"])
            embedder.eval()
            with torch.no_grad():
                X, _ = embedder(X_scaled)
                X = X.detach()
        else:
            X = X_raw

        # Initialize model
        model = PyTorchKMeans(k_clusters=k_clusters, num_features=num_features, device=args.device)
        model.centroids.data = centroids
        model.initialized = True

        # Disable gradient calculations during evaluation
        with torch.no_grad():
            assignments, distances = model(X)
            assignments = assignments.cpu().numpy()

        # Compute metrics
        metrics = calculate_clustering_metrics(assignments, true_labels, num_classes=3)

        print("\n" + "=" * 50)
        print("                 IRIS EVALUATION RESULTS")
        print("=" * 50)
        print(f"Features Mode:       {features_mode}")
        print(f"Clusters (K):        {k_clusters}")
        print(f"Accuracy:            {metrics['accuracy']:.4f}")
        print(f"Precision (Macro):   {metrics['precision']:.4f}")
        print(f"Recall (Macro):      {metrics['recall']:.4f}")
        print(f"F1-Score (Macro):    {metrics['f1_score']:.4f}")
        print(f"Purity:              {metrics['purity']:.4f}")
        print("=" * 50)

        # Confusion Matrix
        class_names = [IrisDataset.INV_LABEL_MAP[i] for i in range(3)]
        print_confusion_matrix(true_labels, metrics["predictions"], class_names=class_names)

    elif args.task == "image":
        checkpoint_path = args.checkpoint
        if checkpoint_path is None:
            # Look for default checkpoint in images/ directory
            for k in [2, 4, 8, 16, 32, 64, 128]:
                p = f"images/image_kmeans_K{k}.pt"
                if os.path.exists(p):
                    checkpoint_path = p
                    break
            
            if checkpoint_path is None:
                raise FileNotFoundError("No image K-Means checkpoints found in 'images/'. Please run train.py first.")

        # Load checkpoint
        ckpt = torch.load(checkpoint_path, map_location=device)
        k_clusters = ckpt["k_clusters"]
        num_features = ckpt["num_features"]
        centroids = ckpt["centroids"].to(device)

        # Load dataset
        data_path = args.data_path or "imagen.png"
        dataset = ImageDataset(image_path=data_path)
        X = dataset.pixels.to(device)

        # Initialize model
        model = PyTorchKMeans(k_clusters=k_clusters, num_features=num_features, device=args.device)
        model.centroids.data = centroids
        model.initialized = True

        # Run forward pass
        with torch.no_grad():
            assignments, distances = model(X)
            closest_distances = distances[torch.arange(X.size(0)), assignments]
            mse = torch.mean(closest_distances ** 2).item()

        if mse > 0:
            psnr = 20 * np.log10(255.0 / np.sqrt(mse))
        else:
            psnr = float('inf')

        bits_per_pixel_original = 24
        bits_per_pixel_compressed = int(np.ceil(np.log2(k_clusters)))
        compression_ratio = bits_per_pixel_original / bits_per_pixel_compressed

        print("\n" + "=" * 50)
        print("                IMAGE COMPRESSION EVALUATION")
        print("=" * 50)
        print(f"Checkpoint:           {checkpoint_path}")
        print(f"Colors (K):           {k_clusters}")
        print(f"Mean Squared Error:   {mse:.4f}")
        print(f"PSNR (dB):            {psnr:.2f} dB")
        print(f"Original Bit Depth:   {bits_per_pixel_original} bits/pixel")
        print(f"Quantized Bit Depth:  {bits_per_pixel_compressed} bits/pixel")
        print(f"Compression Ratio:    {compression_ratio:.2f}x")
        print("=" * 50 + "\n")

if __name__ == "__main__":
    main()
