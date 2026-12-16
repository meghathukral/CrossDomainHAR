import numpy as np
from torch.utils.data import Dataset
from cba.har.utils.sliding_window import sliding_window
from joblib import load
import copy
from cba.har.transformations import *


class MyDataset(Dataset):
    def __init__(
        self,
        filepath,
        phase,
        sliding_window_length=50,
        sliding_window_step_size=25,
    ):

        self.sliding_window_length = sliding_window_length
        self.sliding_window_step_size = sliding_window_step_size
        self.phase = phase
        unsegmented_X, unsegmented_y, fold = self.load_datafiles(filepath)
        self.fold = fold

        self.X = self.app_sliding_window(
            unsegmented_X, self.sliding_window_length, self.sliding_window_step_size
        )
        self.y = self.app_sliding_window(
            unsegmented_y, self.sliding_window_length, self.sliding_window_step_size
        )

        self.y = self.y[:, -1]

    def load_datafiles(self, filepath):

        # code for joblib file
        data = load(filepath)

        X = data[self.phase]["data"]
        y = data[self.phase]["labels"]
        fold = data["fold"]
        return X, y, fold

    def app_sliding_window(self, arr, window_size, step_size):
        if len(arr.shape) == 1:
            arr = arr.reshape(arr.shape[0], -1)
        return sliding_window(arr, (window_size, arr.shape[1]), (step_size, 1))

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        data_x = self.X[i]
        data_y = self.y[i]

        return (data_x, data_y)


def apply_augmentations(dataset):

    aug_list = [
        "noise_transform_vectorized",
        "scaling_transform_vectorized",
        "rotation_transform_vectorized",
        "negate_transform_vectorized",
        "time_flip_transform_vectorized",
        "channel_shuffle_transform_vectorized",
        "time_segment_permutation_transform_improved",
        "time_warp_transform_improved",
    ]

    return_X = copy.deepcopy(dataset.X)

    for fn in aug_list:

        cur_X = copy.deepcopy(dataset.X)

        aug_X = eval(fn)(cur_X)

        return_X = np.append(return_X, aug_X, axis=0)

    return_y = np.tile(dataset.y, len(aug_list) + 1)

    return return_X, return_y


if __name__ == "__main__":
    pass
