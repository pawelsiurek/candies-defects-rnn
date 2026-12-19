"""Data generation, padding, train/val/test split and DataLoaders."""

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader


def create_row(length, classes):
    """Copy of createRow from ProjectData.ipynb that also returns defect positions.

    The random calls are made in the same order as in the original, so with the
    same seed the generated data is identical.
    positions[d] is [start, end) of defect d in time steps, or None if the candy
    does not have defect d. Positions are used only to evaluate explanations,
    never for training.
    """
    positions = [None, None, None, None, None]
    base = np.sin(np.linspace(np.random.rand(3), np.random.rand(3) + np.array([10, 15, 7]), length))
    if classes[0] > 0:
        x = np.random.randint(0, length)
        base[x, 0] += 2
        positions[0] = [x, x + 1]
    if classes[1] > 0:
        x = np.random.randint(0, length)
        base[x, 1] -= 2
        positions[1] = [x, x + 1]
    if classes[2] > 0:
        x = np.random.randint(0, length - 5)
        base[x:x + 4, 2] = 0
        positions[2] = [x, x + 4]
    if classes[3] > 0:
        x = np.random.randint(0, length - 10)
        base[x:x + 8, 1] += 1.5
        positions[3] = [x, x + 8]
    if classes[4] > 0:
        x = np.random.randint(0, length - 7)
        base[x:x + 6, 0] += 1.5
        base[x:x + 6, 2] -= 1.5
        positions[4] = [x, x + 6]
    base += np.random.rand(*base.shape) * 0.2
    return base, positions


def generate_dataset(n_candies, seed):
    """Generate candies exactly like ProjectData.ipynb.

    Returns a list of series (each of shape (length, 3)), a float32 label array
    of shape (n_candies, 5) and a list of defect positions per candy.
    """
    np.random.seed(seed)
    series_list = []
    labels_list = []
    positions_list = []
    for i in range(n_candies):
        classes = np.random.rand(5) < 0.25
        length = np.random.randint(40, 60)
        series, positions = create_row(length, classes)
        series_list.append(series)
        labels_list.append(classes)
        positions_list.append(positions)
    labels = np.array(labels_list, dtype=np.float32)
    return series_list, labels, positions_list


def pad_series(series_list):
    """Pad all series with zeros to the length of the longest one.

    Returns a float32 array (n_candies, max_length, n_sensors) and an int64
    array with the true length of every candy.
    """
    n_candies = len(series_list)
    n_sensors = series_list[0].shape[1]
    lengths = np.zeros(n_candies, dtype=np.int64)
    for i in range(n_candies):
        lengths[i] = len(series_list[i])
    max_length = lengths.max()
    padded = np.zeros((n_candies, max_length, n_sensors), dtype=np.float32)
    for i in range(n_candies):
        padded[i, :lengths[i], :] = series_list[i]
    return padded, lengths


def split_indices(n_candies, train_fraction, val_fraction, seed):
    """Randomly split candy indices into train, validation and test parts."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_candies)
    n_train = int(n_candies * train_fraction)
    n_val = int(n_candies * val_fraction)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    return train_indices, val_indices, test_indices


def make_loader(padded, lengths, labels, indices, batch_size, shuffle):
    """Build a DataLoader that yields batches of (series, lengths, labels)."""
    dataset = TensorDataset(
        torch.from_numpy(padded[indices]),
        torch.from_numpy(lengths[indices]),
        torch.from_numpy(labels[indices]),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
