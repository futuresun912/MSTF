"""Prepare raw two-view arrays for MSTF. Leave PCA and scaling to training.

Use a directory containing the three extracted FOX MAT files, or the
NUS-WIDE-OBJECT/SCENE directory with ground truth and low level features.
Only official Train files enter the NUS benchmark pool.

python -m experiments.data.prepare fox /path/to/FOX --output data
python -m experiments.data.prepare nus-object /path/to/NUS-WIDE-OBJECT --output data
python -m experiments.data.prepare nus-scene /path/to/NUS-WIDE-SCENE --output data

FOX (Qian and Zhai)
https://drive.google.com/file/d/0B6PIPLNXk0o1Z18zYzQ3YjZkZnc/view
ZIP SHA256 cb46b2a068d4e97600763cdb110b71442bdee54331a7caabc9f749f2fd4b3b2c

NUS-WIDE (Chua et al.) Object and Scene mirrors
https://drive.google.com/drive/folders/1WDunEa59MOiKXcbDKNDwoD0sOSB6bAPe
https://drive.google.com/file/d/19ZGAlwOWxXxW-mQQCBtr-haGtcp1KaUm/view
Scene RAR SHA256 7b138362fa25a04a74ae762a699fc9425367d2dbe72b7b88f757d1e17cab71c4

Population reconstruction follows the task lists and eligibility rule in
https://github.com/futuresun912/SPLIT/blob/master/utils/split_dataset.m
and the corresponding load_nus_scene.m. This defines a conditional benchmark
on images positive for at least one specified label. Do not extrapolate the
results to all images. Neither task choice nor membership is tuned using
validation or test performance. The public Scene Train files yield 16,404
rows, two fewer than Table 2. The supplement lists 634 native features and
Table 2 lists smaller widths. We use all 634 before train-only PCA.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.sparse import issparse


OBJECT = "birds boats flowers rocks sun tree vehicle".split()
SCENE = ("beach buildings clouds grass lake mountain ocean plants reflection "
         "road sky snow sunset water window").split()


def dense(x):
    return x.toarray() if issparse(x) else np.asarray(x)


def fox(root):
    """Freeze the descriptor vocabulary using unlabeled corpus counts."""
    image = dense(loadmat(root / "FOX_ImageFeatureNormalizedMat.mat")
                  ["imageFeatureNormalizedMat"]).T
    tfidf = loadmat(root / "FOX_TFIDF_Normalized.mat")["TFIDF_Normalized"].T
    labels = dense(loadmat(root / "FOX_LabelMat.mat")["labelMat"])
    image = image[:, np.ptp(image, axis=0) > 0]
    keep = np.asarray((tfidf > 0).sum(axis=0)).ravel() >= .01 * tfidf.shape[0]
    text = dense(tfidf[:, keep])
    if text.shape != (1523, 2711) or image.shape != (1523, 747):
        raise ValueError("Unexpected FOX feature layout")
    return text, image, labels


def nus(root, scene):
    """Reconstruct CH/CORR/EDH and WT/CM views as in Supplement §8."""
    tasks = SCENE if scene else OBJECT
    rows = 17463 if scene else 17928
    template = "Train_Labels_{}.txt" if scene else "{}Train.txt"
    labels = np.column_stack([
        np.loadtxt(root / "ground truth" / template.format(t)) for t in tasks
    ])
    if labels.shape != (rows, len(tasks)):
        raise ValueError("Unexpected NUS Train label layout")
    keep = labels.any(axis=1)
    features = []
    for kind, width in [("CH", 64), ("CORR", 144), ("EDH", 73), ("WT", 128),
                        ("CM" if scene else "CM55", 225)]:
        x = np.loadtxt(root / "low level features" / f"Train_{kind}.txt")
        if x.shape == (rows, width + 1) and np.all(x[:, -1] == 0):
            x = x[:, :-1]
        if x.shape != (rows, width):
            raise ValueError(f"Unexpected NUS Train layout for {kind}")
        features.append(x[keep])
    return np.hstack(features[:3]), np.hstack(features[3:]), labels[keep]


def prepare(name, root, output):
    a, b, y = fox(root) if name == "fox" else nus(root, name == "nus-scene")
    size = {"fox": (1523, 4), "nus-object": (10370, 7), "nus-scene": (16404, 15)}
    if y.shape != size[name] or not np.isin(y, [0, 1]).all():
        raise ValueError("Unexpected binary targets")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Invalid descriptors")
    output.mkdir(parents=True, exist_ok=True)
    path = output / (name + ".mat")
    with path.open("xb") as f:
        savemat(f, dict(data=np.hstack((a, b)), target=y.T,
                        viewdims=[a.shape[1], b.shape[1]]), do_compression=True)
    print(path, a.shape, b.shape, y.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=["fox", "nus-object", "nus-scene"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare(args.name, args.root, args.output)
