import torch
import torch.nn as nn

class PyTorchKMeans(nn.Module):
    """
    A fully vectorized PyTorch implementation of the K-Means clustering algorithm.
    Inherits from nn.Module to integrate seamlessly into PyTorch workflows,
    enable device placement (CPU/CUDA/MPS), support mixed-precision, and allow
    backpropagation/gradient checks on cluster centers.
    """
    def __init__(
        self, 
        k_clusters: int, 
        num_features: int, 
        device: str | torch.device = 'cpu', 
        tolerance: float = 1e-4, 
        max_iterations: int = 100
    ):
        super().__init__()
        self.k_clusters = k_clusters
        self.num_features = num_features
        self.device = torch.device(device)
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        
        # Initialize cluster centroids as nn.Parameter to support gradient calculation.
        self.centroids = nn.Parameter(torch.zeros(k_clusters, num_features, device=self.device))
        self.initialized = False

    @torch.no_grad()
    def initialize_centroids(self, X: torch.Tensor) -> None:
        """
        Initialize cluster centroids using the K-Means++ algorithm on the target device.
        X: Tensor of shape (num_samples, num_features)
        """
        X = X.to(device=self.device, dtype=self.centroids.dtype)
        num_samples = X.size(0)
        
        if num_samples < self.k_clusters:
            raise ValueError(f"Number of samples ({num_samples}) cannot be less than k_clusters ({self.k_clusters})")

        # Choose the first centroid randomly from the data points
        first_idx = torch.randint(0, num_samples, (1,), device=self.device).item()
        centroids = [X[first_idx].unsqueeze(0)]

        for _ in range(1, self.k_clusters):
            # Compute distance of all points to the centroids selected so far
            centroids_tensor = torch.cat(centroids, dim=0)
            distances = torch.cdist(X, centroids_tensor)
            min_dist, _ = torch.min(distances, dim=-1)
            min_dist_sq = min_dist ** 2

            # Avoid division by zero if all points coincide with centroids
            sum_dist = torch.sum(min_dist_sq)
            if sum_dist == 0:
                probabilities = torch.ones(num_samples, device=self.device) / num_samples
            else:
                probabilities = min_dist_sq / sum_dist

            next_idx = torch.multinomial(probabilities, 1).item()
            centroids.append(X[next_idx].unsqueeze(0))

        self.centroids.data = torch.cat(centroids, dim=0)
        self.initialized = True

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Perform a vectorized forward pass to assign each input sample to the closest centroid.
        X: Tensor of shape (batch_size, num_features)
        Returns:
            assignments: Tensor of shape (batch_size,) with cluster assignments
            distances: Tensor of shape (batch_size, k_clusters) with distance to each centroid
        """
        X = X.to(device=self.device, dtype=self.centroids.dtype)
        distances = torch.cdist(X, self.centroids)
        assignments = torch.argmin(distances, dim=-1)
        return assignments, distances

    def fit(self, X: torch.Tensor, use_amp: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Fit the K-Means model to the dataset using expectation-maximization.
        X: Tensor of shape (num_samples, num_features)
        use_amp: Bool, if True run operations under mixed precision context
        Returns:
            assignments: Tensor of shape (num_samples,) containing the final cluster assignments
            loss: Tensor representing the final reconstruction loss (average squared distance)
        """
        X = X.to(device=self.device, dtype=torch.float32)
        
        if not self.initialized:
            self.initialize_centroids(X)

        prev_centroids = self.centroids.clone().detach()
        loss = torch.tensor(0.0, device=self.device)

        device_type = 'cuda' if self.device.type == 'cuda' else 'cpu'
        enabled_amp = use_amp and device_type == 'cuda'

        for iteration in range(self.max_iterations):
            with torch.amp.autocast(device_type=device_type, enabled=enabled_amp):
                # E-step: Vectorized assignment
                assignments, distances = self.forward(X)
                
                # Compute loss
                closest_distances = distances[torch.arange(X.size(0)), assignments]
                loss = torch.mean(closest_distances ** 2)

            # M-step: Vectorized centroid update
            new_centroids = torch.zeros_like(self.centroids.data)
            
            for k in range(self.k_clusters):
                mask = (assignments == k)
                if mask.any():
                    new_centroids[k] = X[mask].mean(dim=0)
                else:
                    new_centroids[k] = self.centroids.data[k]

            # Calculate change in centroids to evaluate convergence
            centroid_shift = torch.norm(new_centroids - self.centroids.data)
            self.centroids.data = new_centroids

            if centroid_shift < self.tolerance:
                break

        # Final assignment and distance calculation
        assignments, distances = self.forward(X)
        closest_distances = distances[torch.arange(X.size(0)), assignments]
        loss = torch.mean(closest_distances ** 2)
        
        return assignments, loss

    def soft_clustering_loss(self, X: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        """
        Differentiable soft clustering loss for gradient check.
        Uses softmax over negative squared distances to calculate soft assignments.
        X: Tensor of shape (batch_size, num_features)
        beta: float, temperature parameter (inverse variance)
        Returns:
            loss: scalar Tensor representing differentiable loss
        """
        X = X.to(device=self.device, dtype=self.centroids.dtype)
        distances = torch.cdist(X, self.centroids)
        sq_distances = distances ** 2
        
        # Softmax over negative squared distances
        soft_assignments = torch.softmax(-beta * sq_distances, dim=-1)
        
        loss = torch.sum(soft_assignments * sq_distances) / X.size(0)
        return loss


class IrisEmbedder(nn.Module):
    """
    A simple Multi-Layer Perceptron to project the 4D Iris features
    into a highly separable 3D embedding space for K-Means clustering.
    """
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3)  # 3D embedding space
        )
        self.classifier = nn.Linear(3, 3)  # 3 classes in Iris

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.encoder(x)
        logits = self.classifier(embeddings)
        return embeddings, logits

