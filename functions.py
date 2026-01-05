import numpy as np

def train_val_split(x, t, split_ratio):
    full_idx = np.arange(x.shape[0])
    train_idx = np.random.choice(a=x.shape[0], size=int(split_ratio*x.shape[0]), replace=False)
    val_idx = np.setdiff1d(full_idx, train_idx)
    x_train = x[train_idx]
    t_train = t[train_idx]
    x_val = x[val_idx]
    t_val = t[val_idx]
    return x_train, t_train, x_val, t_val

def downsample(x_train, t_train, x_val, t_val, train_size, val_size):
    x_train = x_train[:train_size]
    t_train = t_train[:train_size]
    x_val = x_val[:val_size]
    t_val = t_val[:val_size]
    return x_train, t_train, x_val, t_val

if __name__ == "__main__":
    pass