def open_tarfiles(file_path):
    import tarfile
    tar = tarfile.open(file_path)
    tar.extractall(filter='data')
    tar.close()

def unpickle(file):
    import pickle
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

def data_consolidation():
    import numpy as np
    x_train = np.array([])
    t_train = np.array([])
    x_test = np.array([])
    t_test = np.array([])
    for i in range(1, 6):
        x_train = np.append(x_train, unpickle(f'cifar-10-batches-py/data_batch_{i}')[b'data'])
        t_train = np.append(t_train, unpickle(f'cifar-10-batches-py/data_batch_{i}')[b'labels'])
    x_train = x_train.reshape(50000, 3072)
    t_train = np.array(t_train)
    x_test = np.append(x_test, unpickle(f'cifar-10-batches-py/test_batch')[b'data'])
    x_test = x_test.reshape(10000, 3072)
    t_test = np.append(t_test, unpickle(f'cifar-10-batches-py/test_batch')[b'labels'])
    return x_train, t_train, x_test, t_test

if __name__ == "__main__":
    pass