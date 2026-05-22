import sys
import time
import numpy as np
from sklearn.metrics import confusion_matrix

class TerminalLogger:
    """
    Console visualizer for displaying ML/Clustering execution progress, 
    convergence rates, throughput, and summary results.
    """
    def __init__(self, task_name="K-Means Clustering"):
        self.task_name = task_name
        self.start_time = None

    def start_run(self):
        self.start_time = time.time()
        print("=" * 60)
        print(f"| Starting: {self.task_name:<46} |")
        print("=" * 60)

    def log_epoch(self, epoch, max_epochs, loss, throughput, centroid_shift=None):
        """
        Prints an epoch-level update with a progress bar and throughput stats.
        """
        progress = int(30 * (epoch + 1) / max_epochs)
        bar = "[" + "=" * progress + " " * (30 - progress) + "]"
        shift_str = f" | Shift: {centroid_shift:.5f}" if centroid_shift is not None else ""
        sys.stdout.write(
            f"\rEpoch {epoch+1:02d}/{max_epochs:02d} {bar} | Loss: {loss:.4f}{shift_str} | Speed: {throughput:.1f} samples/sec"
        )
        sys.stdout.flush()

    def end_run(self, final_loss, total_time, extra_info=None):
        print("\n" + "=" * 60)
        print("Run Completed successfully!")
        print(f"  - Total Elapsed Time: {total_time:.2f} seconds")
        print(f"  - Final Loss:         {final_loss:.4f}")
        if extra_info:
            for k, v in extra_info.items():
                print(f"  - {k:<20}: {v}")
        print("=" * 60 + "\n")


def print_confusion_matrix(true_labels, predicted_labels, class_names=None):
    """
    Generate and print a clean text-based confusion matrix representation to stdout.
    """
    if isinstance(true_labels, (list, np.ndarray)) is False:
        true_labels = np.array(true_labels)
    if isinstance(predicted_labels, (list, np.ndarray)) is False:
        predicted_labels = np.array(predicted_labels)

    unique_labels = np.unique(np.concatenate([true_labels, predicted_labels]))
    cm = confusion_matrix(true_labels, predicted_labels, labels=unique_labels)
    
    if class_names is None:
        class_names = [f"Class {i}" for i in unique_labels]
    else:
        # Match class names to unique labels index
        class_names = [class_names[i] if i < len(class_names) else f"Class {i}" for i in unique_labels]

    # Calculate padding based on longest class name
    max_len = max(len(name) for name in class_names)
    col_width = max(max_len + 2, 8)
    
    # Print Header
    print("\nConfusion Matrix:")
    print(" " * (col_width + 3) + "Predicted")
    header_row = f"{'Actual':<{col_width}} | " + " | ".join(f"{name:^{col_width}}" for name in class_names)
    print(header_row)
    print("-" * len(header_row))
    
    # Print Rows
    for i, class_name in enumerate(class_names):
        row_str = f"{class_name:<{col_width}} | " + " | ".join(f"{cm[i, j]:^{col_width}}" for j in range(len(class_names)))
        print(row_str)
    print("-" * len(header_row) + "\n")
