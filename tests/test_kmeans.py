import os
import torch
import numpy as np
import pytest

from models.kmeans_pytorch import PyTorchKMeans
from data.iris_dataset import IrisDataset
from data.image_dataset import ImageDataset

def test_shape_consistency():
    """
    Validate that the forward pass of PyTorchKMeans outputs assignments 
    and distances with correct dimensions.
    """
    batch_size = 32
    num_features = 4
    k_clusters = 3
    
    X = torch.randn(batch_size, num_features)
    model = PyTorchKMeans(k_clusters=k_clusters, num_features=num_features, device="cpu")
    model.initialize_centroids(X)
    
    assignments, distances = model(X)
    
    assert assignments.shape == (batch_size,)
    assert distances.shape == (batch_size, k_clusters)
    assert assignments.dtype == torch.long
    assert distances.dtype == torch.float32


def test_gradient_checks():
    """
    Verify that gradients propagate to centroids without NaN or inf values
    under the soft clustering loss.
    """
    batch_size = 64
    num_features = 8
    k_clusters = 5
    
    X = torch.randn(batch_size, num_features)
    model = PyTorchKMeans(k_clusters=k_clusters, num_features=num_features, device="cpu")
    model.initialize_centroids(X)
    
    # Ensure centroids requires gradient tracking
    model.centroids.requires_grad_(True)
    
    # Compute soft clustering loss (temperature beta=1.5)
    loss = model.soft_clustering_loss(X, beta=1.5)
    
    # Check that loss is a scalar and requires grad
    assert loss.dim() == 0
    assert loss.requires_grad is True
    
    # Backpropagation
    loss.backward()
    
    # Verify gradient existence and properties
    assert model.centroids.grad is not None
    assert model.centroids.grad.shape == model.centroids.shape
    
    # Verify no NaN or Inf values in the gradient
    assert not torch.isnan(model.centroids.grad).any(), "NaN found in centroids gradient"
    assert not torch.isinf(model.centroids.grad).any(), "Inf found in centroids gradient"


def test_convergence_mock_dataset():
    """
    Verify that PyTorchKMeans reduces loss and converges when fitting.
    """
    # Create two clear clusters in 2D space
    cluster1 = torch.randn(50, 2) + torch.tensor([5.0, 5.0])
    cluster2 = torch.randn(50, 2) - torch.tensor([5.0, 5.0])
    X = torch.cat([cluster1, cluster2], dim=0)
    
    model = PyTorchKMeans(k_clusters=2, num_features=2, device="cpu", tolerance=1e-5, max_iterations=50)
    
    # Run fit
    assignments, loss = model.fit(X)
    
    # Verify that centroids separate the groups (centroids should be close to [5, 5] and [-5, -5])
    c1, c2 = model.centroids.data[0], model.centroids.data[1]
    
    # Sort centroids for deterministic evaluation
    if c1[0] < c2[0]:
        c1, c2 = c2, c1
        
    assert torch.allclose(c1, torch.tensor([5.0, 5.0]), atol=1.0)
    assert torch.allclose(c2, torch.tensor([-5.0, -5.0]), atol=1.0)
    
    # Check loss is low
    assert loss.item() < 3.0


def test_iris_dataset():
    """
    Verify that the IrisDataset loads properly from CSV.
    """
    if os.path.exists("iris.data.csv"):
        dataset = IrisDataset(csv_path="iris.data.csv")
        assert len(dataset) == 150
        features, label = dataset[0]
        assert features.shape == (4,)
        assert label.item() in [0, 1, 2]
    else:
        pytest.skip("iris.data.csv not found, skipping dataset test")


def test_image_dataset():
    """
    Verify that the ImageDataset loads and handles image data.
    """
    if os.path.exists("imagen.png"):
        dataset = ImageDataset(image_path="imagen.png")
        assert len(dataset) > 0
        assert dataset.pixels.shape[1] == 3
        
        # Test reconstruct
        mock_pixels = torch.zeros_like(dataset.pixels)
        img = dataset.reconstruct_image(mock_pixels)
        assert img.size == (dataset.original_shape[1], dataset.original_shape[0])
    else:
        pytest.skip("imagen.png not found, skipping image test")
