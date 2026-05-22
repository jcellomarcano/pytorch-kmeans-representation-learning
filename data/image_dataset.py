import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

class ImageDataset(Dataset):
    """
    PyTorch Dataset for loading and processing an image for color quantization / compression.
    Flattens RGB pixels into feature vectors of size 3.
    """
    def __init__(self, image_path="imagen.png"):
        super().__init__()
        self.image = Image.open(image_path).convert("RGB")
        self.image_np = np.array(self.image)
        self.original_shape = self.image_np.shape  # (height, width, channels)
        
        # Flatten pixels to (num_pixels, 3)
        self.pixels = torch.tensor(self.image_np.reshape(-1, 3), dtype=torch.float32)

    def __len__(self):
        return len(self.pixels)

    def __getitem__(self, idx):
        return self.pixels[idx]

    def reconstruct_image(self, pixel_values):
        """
        Reconstruct a PIL Image from a 2D tensor of pixel values.
        pixel_values: Numpy array or PyTorch Tensor of shape (num_pixels, 3)
        """
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = pixel_values.cpu().numpy()
            
        reshaped = pixel_values.reshape(self.original_shape).astype(np.uint8)
        return Image.fromarray(reshaped, 'RGB')
