import os
import pickle


def maybe_mkdir_p(path):
    if path:
        os.makedirs(path, exist_ok=True)


def join(*args):
    return os.path.join(*args)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def subfiles(folder, suffix=None, join=True):
    names = sorted(os.listdir(folder))
    if suffix is not None:
        names = [n for n in names if n.endswith(suffix)]
    if join:
        names = [os.path.join(folder, n) for n in names]
    return names
