import pandas as pd
import torch
from torch.utils.data import Dataset

class IrisDataset(Dataset):
    """
    PyTorch Dataset for loading the Iris CSV dataset.
    Extracts features and maps string labels to integer classes.
    """
    LABEL_MAP = {
        "Iris-setosa": 0,
        "Iris-versicolor": 1,
        "Iris-virginica": 2
    }
    INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

    def __init__(self, csv_path="iris.data.csv"):
        super().__init__()
        # Load the CSV, filtering out empty rows
        df = pd.read_csv(csv_path, header=None).dropna()
        
        # Extract features (first 4 columns) and labels (last column)
        self.features = torch.tensor(df.iloc[:, 0:4].values, dtype=torch.float32)
        
        raw_labels = df.iloc[:, -1].astype(str).str.strip().values
        self.labels = torch.tensor([self.LABEL_MAP[label] for label in raw_labels], dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
