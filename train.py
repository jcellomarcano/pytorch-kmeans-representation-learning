import argparse
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


from models.kmeans_pytorch import PyTorchKMeans, IrisEmbedder
from data.iris_dataset import IrisDataset
from data.image_dataset import ImageDataset
from utils.metrics import estimate_kmeans_flops, count_parameters
from utils.logging import TerminalLogger

def get_default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def main() -> None:
    parser = argparse.ArgumentParser(description="Train vectorized K-Means clustering in PyTorch.")
    parser.add_argument("--task", type=str, required=True, choices=["iris", "image"],
                        help="Task to run: 'iris' or 'image'")
    parser.add_argument("--features", type=str, default="raw", choices=["raw", "petal_only", "mlp_embeddings"],
                        help="Feature representation mode for Iris task: 'raw', 'petal_only', or 'mlp_embeddings' (default: raw)")
    parser.add_argument("-k", "--k_clusters", type=int, default=3,
                        help="Number of clusters (default: 3)")

    parser.add_argument("--device", type=str, default=get_default_device(),
                        help="Device to run on (cpu, cuda, mps)")
    parser.add_argument("--amp", action="store_true", default=False,
                        help="Use mixed precision (FP16 autocasting)")
    parser.add_argument("--max_iter", type=int, default=100,
                        help="Maximum clustering iterations")
    parser.add_argument("--tol", type=float, default=1e-4,
                        help="Convergence tolerance")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to custom data file")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Directory to save output checkpoints and images")
    args = parser.parse_args()

    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    logger = TerminalLogger(task_name=f"K-Means Clustering ({args.task.upper()}, K={args.k_clusters})")
    logger.start_run()

    if args.task == "iris":
        data_path = args.data_path or "iris.data.csv"
        dataset = IrisDataset(csv_path=data_path)
        X_raw = dataset.features.to(args.device)
        y = dataset.labels.to(args.device)

        embedder = None
        mean_scaled = None
        std_scaled = None

        if args.features == "petal_only":
            X = X_raw[:, 2:4]  # Petal Length & Petal Width
        elif args.features == "mlp_embeddings":
            # Scale features
            mean_scaled = X_raw.mean(dim=0, keepdim=True)
            std_scaled = X_raw.std(dim=0, keepdim=True)
            std_scaled[std_scaled == 0] = 1.0
            X_scaled = (X_raw - mean_scaled) / std_scaled

            # Train MLP embedder
            print("Training IrisEmbedder network for supervised representation learning...")
            embedder = IrisEmbedder().to(args.device)
            optimizer = torch.optim.Adam(embedder.parameters(), lr=0.01)
            criterion = nn.CrossEntropyLoss()

            embedder.train()
            for mlp_epoch in range(200):
                optimizer.zero_grad()
                embs, logits = embedder(X_scaled)
                loss_mlp = criterion(logits, y)
                loss_mlp.backward()
                optimizer.step()

            embedder.eval()
            with torch.no_grad():
                X, _ = embedder(X_scaled)
                X = X.detach()
        else:
            X = X_raw

        num_features = X.size(1)
        
        # Load entire dataset into memory for training
        model = PyTorchKMeans(
            k_clusters=args.k_clusters,
            num_features=num_features,
            device=args.device,
            tolerance=args.tol,
            max_iterations=args.max_iter
        )
        
        # Optimize dynamically using JIT compiler if available
        if hasattr(torch, "compile"):
            try:
                # We skip compiling on MPS because compilation is only mature for CPU/CUDA
                if args.device != "mps":
                    model = torch.compile(model)
                    print("PyTorch model JIT compilation enabled.")
            except Exception:
                pass  # Fallback to standard eager execution
        
        # Estimate operations
        flops = estimate_kmeans_flops(X.size(0), args.k_clusters, num_features)
        params = count_parameters(model)
        
        print(f"Dataset: Iris (Samples: {X.size(0)}, Features: {num_features})")
        print(f"Device:  {args.device}")
        print(f"Params:  {params} (Centroid coordinates)")
        print(f"FLOPs:   {flops:,} per iteration\n")

        start_time = time.time()
        # Custom logging during fitting
        # If compiled, the model object might be a wrapper, access base parameter
        base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        base_model.initialize_centroids(X)
        prev_centroids = base_model.centroids.clone().detach()
        
        for epoch in range(args.max_iter):
            # Run one iteration update
            assignments, loss = model.fit(X, use_amp=args.amp)
            
            # Check shift
            centroids_ref = base_model.centroids.data
            centroid_shift = torch.norm(centroids_ref - prev_centroids).item()
            prev_centroids = centroids_ref.clone().detach()
            
            elapsed = time.time() - start_time
            throughput = X.size(0) / max(elapsed, 1e-6)
            
            logger.log_epoch(epoch, args.max_iter, loss.item(), throughput, centroid_shift)
            
            if centroid_shift < args.tol:
                break
                
        total_time = time.time() - start_time
        
        # Save model checkpoint
        ckpt_path = os.path.join(args.output_dir, "iris_kmeans_centroids.pt")
        torch.save({
            "k_clusters": args.k_clusters,
            "num_features": num_features,
            "centroids": base_model.centroids.data.cpu(),
            "loss": loss.item(),
            "features_mode": args.features,
            "embedder_state_dict": embedder.state_dict() if embedder is not None else None,
            "mean_scaled": mean_scaled.cpu() if mean_scaled is not None else None,
            "std_scaled": std_scaled.cpu() if std_scaled is not None else None
        }, ckpt_path)
        
        logger.end_run(loss.item(), total_time, extra_info={
            "Saved Checkpoint": ckpt_path
        })

    elif args.task == "image":
        data_path = args.data_path or "imagen.png"
        dataset = ImageDataset(image_path=data_path)
        X = dataset.pixels.to(args.device)
        num_features = X.size(1)
        
        model = PyTorchKMeans(
            k_clusters=args.k_clusters,
            num_features=num_features,
            device=args.device,
            tolerance=args.tol,
            max_iterations=args.max_iter
        )
        
        # Optimize dynamically using JIT compiler if available
        if hasattr(torch, "compile"):
            try:
                if args.device != "mps":
                    model = torch.compile(model)
                    print("PyTorch model JIT compilation enabled.")
            except Exception:
                pass
        
        # Estimate operations
        flops = estimate_kmeans_flops(X.size(0), args.k_clusters, num_features)
        params = count_parameters(model)
        
        print(f"Dataset: Image Pixels (Pixels: {X.size(0)}, Features: {num_features})")
        print(f"Device:  {args.device}")
        print(f"Params:  {params} (Centroid RGBs)")
        print(f"FLOPs:   {flops:,} per iteration\n")

        start_time = time.time()
        base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        base_model.initialize_centroids(X)
        prev_centroids = base_model.centroids.clone().detach()
        
        for epoch in range(args.max_iter):
            assignments, loss = model.fit(X, use_amp=args.amp)
            
            centroids_ref = base_model.centroids.data
            centroid_shift = torch.norm(centroids_ref - prev_centroids).item()
            prev_centroids = centroids_ref.clone().detach()
            
            elapsed = time.time() - start_time
            throughput = X.size(0) / max(elapsed, 1e-6)
            
            logger.log_epoch(epoch, args.max_iter, loss.item(), throughput, centroid_shift)
            
            if centroid_shift < args.tol:
                break
                
        total_time = time.time() - start_time
        
        # Color quantization: map each pixel to its assigned centroid color
        with torch.no_grad():
            quantized_pixels = base_model.centroids[assignments].cpu()
            
        # Reconstruct image
        compressed_image = dataset.reconstruct_image(quantized_pixels)
        
        # Save image
        img_name = f"imagen_K{args.k_clusters}.png"
        img_output_path = os.path.join(args.output_dir, img_name)
        compressed_image.save(img_output_path)
        
        # Save checkpoint
        ckpt_path = os.path.join(args.output_dir, f"image_kmeans_K{args.k_clusters}.pt")
        torch.save({
            "k_clusters": args.k_clusters,
            "num_features": num_features,
            "centroids": base_model.centroids.data.cpu(),
            "loss": loss.item()
        }, ckpt_path)
        
        logger.end_run(loss.item(), total_time, extra_info={
            "Saved Checkpoint": ckpt_path,
            "Saved Image": img_output_path
        })

if __name__ == "__main__":
    main()
