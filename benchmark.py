import argparse
import os
import time
import torch
import pandas as pd
import numpy as np
import gc

from models.kmeans_pytorch import PyTorchKMeans
import math
import random as rd
from sklearn.metrics import pairwise_distances_argmin

def legacy_euclidean_distance(a, b):
    distance = 0
    for i in range(len(a)):
        distance += (a[i] - b[i]) ** 2
    return math.sqrt(distance)

def legacy_assign_cluster(values, cluster_centers):
    cluster = 0
    better_found_distance = legacy_euclidean_distance(values, cluster_centers[0])
    for i in range(1, len(cluster_centers)):
        new_distance = legacy_euclidean_distance(values, cluster_centers[i])
        if new_distance < better_found_distance:
            cluster = i
            better_found_distance = new_distance
    return cluster

def legacy_average_center(cluster, prev_center):
    cluster_centers = []
    if len(cluster) > 0:
        for i in range(len(cluster[0])):
            center = 0
            for j in range(len(cluster)):
                center += cluster[j][i]
            center = center / len(cluster)
            cluster_centers.append(center)
        return cluster_centers
    else:
        return prev_center

def legacy_k_means(data, k_clusters):
    cluster_centers = [np.ndarray.tolist(data.iloc[rd.randint(0, len(data) - 1)].values) for _ in range(k_clusters)]
    clusters = []
    keep_exploring = 1
    while keep_exploring:
        clusters = [[] for _ in range(k_clusters)]
        for row in range(len(data)):
            cluster = legacy_assign_cluster(data.iloc[row], cluster_centers)
            clusters[cluster].append(data.iloc[row])
        new_cluster_centers = []
        for cluster in range(k_clusters):
            new_cluster_centers.append(legacy_average_center(clusters[cluster], cluster_centers[cluster]))
        if new_cluster_centers != cluster_centers:
            cluster_centers = new_cluster_centers
        else:
            keep_exploring = 0
    return clusters, cluster_centers

def legacy_initialize_kmeans_plus_plus(data, k_clusters):
    centroids = []
    centroids.append(data[np.random.randint(data.shape[0]), :])
    for _ in range(1, k_clusters):
        squared_distances = np.array([min([np.inner(c - x, c - x) for c in centroids]) for x in data])
        probabilities = squared_distances / squared_distances.sum()
        new_centroid = data[np.random.choice(data.shape[0], 1, p=probabilities)]
        centroids.append(new_centroid[0])
    return np.array(centroids)

def legacy_optimized_k_means(data, k_clusters, max_iterations=100, tolerance=1e-4):
    data = np.array(data)
    centroids = legacy_initialize_kmeans_plus_plus(data, k_clusters)
    prev_centroids = np.zeros(centroids.shape)
    clusters = np.zeros(data.shape[0])
    iteration = 0
    while np.linalg.norm(centroids - prev_centroids) > tolerance and iteration < max_iterations:
        iteration += 1
        prev_centroids = centroids.copy()
        clusters = pairwise_distances_argmin(data, centroids)
        centroids = np.array([data[clusters == i].mean(axis=0) for i in range(k_clusters)])
    return clusters, centroids


def run_legacy_benchmark(X_np, k, max_iter=5):
    """
    Run legacy k_means (which expects pandas DataFrame and uses Python loops).
    We limit iterations to max_iter (default 5) because it's very slow.
    """
    df = pd.DataFrame(X_np)
    start_time = time.time()
    # legacy_k_means returns (clusters, cluster_centers)
    # It loops until convergence, so we run a small slice of data to avoid hanging
    try:
        legacy_k_means(df, k_clusters=k)
    except Exception as e:
        print(f"Error running legacy K-Means: {e}")
    end_time = time.time()
    return end_time - start_time


def run_legacy_opt_benchmark(X_np, k, max_iter=5):
    """
    Run sklearn-based legacy_optimized_k_means.
    """
    start_time = time.time()
    try:
        legacy_optimized_k_means(X_np, k_clusters=k, max_iterations=max_iter)
    except Exception as e:
        print(f"Error running legacy optimized K-Means: {e}")
    end_time = time.time()
    return end_time - start_time


def run_pytorch_benchmark(X_tensor, k, device, use_amp=False, max_iter=5):
    """
    Run new vectorized PyTorch implementation.
    """
    num_features = X_tensor.size(1)
    model = PyTorchKMeans(k_clusters=k, num_features=num_features, device=device, max_iterations=max_iter)
    
    # Warmup
    model.fit(X_tensor, use_amp=use_amp)
    
    # Measure memory
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        
    start_time = time.time()
    model.fit(X_tensor, use_amp=use_amp)
    end_time = time.time()
    
    elapsed = end_time - start_time
    
    peak_mem = 0
    if device == 'cuda':
        peak_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)  # MB
    elif device == 'mps':
        # Fallback approximation for MPS/CPU based on tensor sizes
        peak_mem = (X_tensor.element_size() * X_tensor.nelement() + 
                    model.centroids.element_size() * model.centroids.nelement()) / (1024 * 1024)  # MB
    else:
        peak_mem = (X_tensor.element_size() * X_tensor.nelement()) / (1024 * 1024)  # MB

    return elapsed, peak_mem


def main():
    parser = argparse.ArgumentParser(description="Benchmark K-Means implementations.")
    parser.add_argument("--num_samples", type=int, default=10000,
                        help="Number of samples to generate for benchmark (default: 10000)")
    parser.add_argument("--num_features", type=int, default=3,
                        help="Number of features (default: 3)")
    parser.add_argument("-k", "--k_clusters", type=int, default=8,
                        help="Number of clusters (default: 8)")
    parser.add_argument("--max_iter", type=int, default=5,
                        help="Iterations for benchmark run (default: 5)")
    args = parser.parse_args()

    print("=" * 60)
    print("                 BENCHMARKING SUITE")
    print("=" * 60)
    print(f"Config: Samples={args.num_samples}, Features={args.num_features}, K={args.k_clusters}, Iterations={args.max_iter}")
    print("=" * 60)

    # Generate synthetic mock data
    X_np = np.random.randn(args.num_samples, args.num_features).astype(np.float32)
    
    # 1. Benchmark Legacy Python Loop implementation (on a small subset)
    legacy_samples = min(args.num_samples, 500)  # Caps legacy loop to 500 samples
    print(f"\n1. Running Legacy Loop K-Means (capped at {legacy_samples} samples due to O(N) Python loops)...")
    legacy_time = run_legacy_benchmark(X_np[:legacy_samples], args.k_clusters, max_iter=args.max_iter)
    legacy_throughput = legacy_samples / legacy_time
    print(f"   Legacy Time:       {legacy_time:.4f} seconds")
    print(f"   Legacy Throughput: {legacy_throughput:.1f} samples/sec")

    # 2. Benchmark Legacy SciKit-Learn / NumPy implementation
    print(f"\n2. Running Legacy Optimized (sklearn/pairwise_distances) K-Means on full {args.num_samples} samples...")
    legacy_opt_time = run_legacy_opt_benchmark(X_np, args.k_clusters, max_iter=args.max_iter)
    legacy_opt_throughput = args.num_samples / legacy_opt_time
    print(f"   Sklearn/NP Time:       {legacy_opt_time:.4f} seconds")
    print(f"   Sklearn/NP Throughput: {legacy_opt_throughput:.1f} samples/sec")

    # 3. Benchmark PyTorch CPU implementation
    print(f"\n3. Running PyTorch Vectorized (CPU) on full {args.num_samples} samples...")
    X_tensor_cpu = torch.from_numpy(X_np)
    torch_cpu_time, cpu_mem = run_pytorch_benchmark(X_tensor_cpu, args.k_clusters, device="cpu", max_iter=args.max_iter)
    torch_cpu_throughput = args.num_samples / torch_cpu_time
    print(f"   PyTorch CPU Time:       {torch_cpu_time:.4f} seconds")
    print(f"   PyTorch CPU Throughput: {torch_cpu_throughput:.1f} samples/sec")
    print(f"   Est. Memory Footprint:  {cpu_mem:.4f} MB")

    # 4. Benchmark PyTorch MPS (Metal Performance Shaders for Mac)
    mps_available = torch.backends.mps.is_available()
    if mps_available:
        print(f"\n4. Running PyTorch Vectorized (MPS) on full {args.num_samples} samples...")
        try:
            X_tensor_mps = torch.from_numpy(X_np).to("mps")
            torch_mps_time, mps_mem = run_pytorch_benchmark(X_tensor_mps, args.k_clusters, device="mps", max_iter=args.max_iter)
            torch_mps_throughput = args.num_samples / torch_mps_time
            print(f"   PyTorch MPS Time:       {torch_mps_time:.4f} seconds")
            print(f"   PyTorch MPS Throughput: {torch_mps_throughput:.1f} samples/sec")
            print(f"   Est. Memory Footprint:  {mps_mem:.4f} MB")
        except Exception as e:
            print(f"   Error running MPS benchmark: {e}")
            torch_mps_time = None
    else:
        print("\n4. PyTorch Vectorized (MPS) is not available on this platform.")
        torch_mps_time = None

    # 5. Benchmark PyTorch CUDA
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        print(f"\n5. Running PyTorch Vectorized (CUDA) on full {args.num_samples} samples...")
        X_tensor_cuda = torch.from_numpy(X_np).to("cuda")
        torch_cuda_time, cuda_mem = run_pytorch_benchmark(X_tensor_cuda, args.k_clusters, device="cuda", max_iter=args.max_iter)
        torch_cuda_throughput = args.num_samples / torch_cuda_time
        print(f"   PyTorch CUDA Time:       {torch_cuda_time:.4f} seconds")
        print(f"   PyTorch CUDA Throughput: {torch_cuda_throughput:.1f} samples/sec")
        print(f"   Peak GPU Memory:        {cuda_mem:.4f} MB")
        
        # Mixed Precision
        print(f"   Running PyTorch Vectorized (CUDA + AMP Mixed Precision)...")
        amp_time, amp_mem = run_pytorch_benchmark(X_tensor_cuda, args.k_clusters, device="cuda", use_amp=True, max_iter=args.max_iter)
        amp_throughput = args.num_samples / amp_time
        print(f"   PyTorch CUDA AMP Time:   {amp_time:.4f} seconds")
        print(f"   Throughput (AMP):        {amp_throughput:.1f} samples/sec")
    else:
        torch_cuda_time = None

    print("\n" + "=" * 60)
    print("                 BENCHMARK SUMMARY REPORT")
    print("=" * 60)
    
    # Calculate speedup
    # Legacy loop speedup needs to account for subset scaling:
    # legacy_time scaled to full samples: legacy_time * (args.num_samples / legacy_samples)
    scaled_legacy_time = legacy_time * (args.num_samples / legacy_samples)
    
    print(f"Legacy Python Loops (Scaled): {scaled_legacy_time:10.4f}s (Throughput: {legacy_throughput:12.1f} samples/s)")
    print(f"Legacy Sklearn / NumPy:      {legacy_opt_time:10.4f}s (Throughput: {legacy_opt_throughput:12.1f} samples/s)")
    print(f"PyTorch CPU (Vectorized):    {torch_cpu_time:10.4f}s (Throughput: {torch_cpu_throughput:12.1f} samples/s)")
    
    if mps_available and torch_mps_time is not None:
        speedup_vs_legacy = scaled_legacy_time / torch_mps_time
        speedup_vs_sklearn = legacy_opt_time / torch_mps_time
        print(f"PyTorch MPS (Vectorized):    {torch_mps_time:10.4f}s (Throughput: {torch_mps_throughput:12.1f} samples/s)")
        print(f"  -> Speedup vs Legacy Loop: {speedup_vs_legacy:.2f}x")
        print(f"  -> Speedup vs NumPy/Sk:    {speedup_vs_sklearn:.2f}x")
    else:
        speedup_vs_legacy = scaled_legacy_time / torch_cpu_time
        speedup_vs_sklearn = legacy_opt_time / torch_cpu_time
        print(f"  -> PyTorch CPU vs Legacy:  {speedup_vs_legacy:.2f}x")
        print(f"  -> PyTorch CPU vs NumPy/Sk:{speedup_vs_sklearn:.2f}x")
        
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
