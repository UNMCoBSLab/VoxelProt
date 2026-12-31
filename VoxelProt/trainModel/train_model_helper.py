"""Training and ten-view validation for the original VoxelProt data layout."""
import csv
import os
import random
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from .pickleoctree import readOctree, saveOctree
from .ResNet import ResNet
from .SE_ResNet import SE_ResNet
from .vgg import VGG_net

MODELS = {"ResNet": ResNet, "SE_ResNet": SE_ResNet, "vgg": VGG_net}
DATASET = Path(__file__).resolve().parents[1] / "dataset"
VALIDATION_MODES = ("legacy", "eval")


def get_validation_list_joined(dataset_dir=None):
    file = Path(dataset_dir or DATASET) / "joined-prt2lig.csv"
    with file.open(newline="") as stream:
        return [row[0] for row in csv.reader(stream) if row]


def get_list(n_fold, train_test_val, dataset_dir=None):
    folder = Path(dataset_dir or DATASET) / "cross_val_splits" / f"fold_{n_fold}"
    with (folder / f"{train_test_val}.txt").open() as stream:
        return [line.strip()[:4] for line in stream if line.strip()]


def get_train_set(bindingoctree_add, nonbindingoctree_add, proteins_train):
    # Preserve the two directory orders and the single shuffle before training.
    proteins = set(proteins_train) if proteins_train is not None else None
    samples = []
    for folder, label in ((bindingoctree_add, 1), (nonbindingoctree_add, 0)):
        for name in os.listdir(folder):
            if name.endswith(".pkl") and (proteins is None or name[:4] in proteins):
                samples.append({"octree": os.path.join(folder, name), "label": label})
    random.shuffle(samples)
    return samples


def get_train_set_chen11(bindingoctree_add, nonbindingoctree_add):
    return get_train_set(bindingoctree_add, nonbindingoctree_add, None)


def train_step(model, optimizer, tree, labels):
    """Perform one update per tree with the original two-stage loss."""
    optimizer.zero_grad()
    logits = model(tree, batch_size=labels.shape[0])
    loss = F.nll_loss(F.log_softmax(logits, dim=1), labels)
    loss.backward()
    optimizer.step()
    return logits.detach(), loss.detach()


def train_one_epoch(train_set, model, optimizer, device):
    model.train()
    targets = [torch.tensor([i], dtype=torch.long, device=device) for i in (0, 1)]
    for item in tqdm(train_set, desc="Train"):
        try:
            tree = readOctree(item["octree"], device=device)
            train_step(model, optimizer, tree, targets[item["label"]])
        except Exception as exc:
            raise RuntimeError(f"Training failed on {item['octree']}") from exc
    return model, optimizer


@contextmanager
def _validation(model, mode):
    if mode not in VALIDATION_MODES:
        raise ValueError(f"Use one of {VALIDATION_MODES} for validation_mode.")
    previous = model.training
    try:
        # The archived training loop runs no_grad() while still in training
        # mode. Preserve that behavior by default for existing experiments.
        if mode == "eval":
            model.eval()
        with torch.no_grad():
            yield
    finally:
        if model.training != previous:
            model.train(previous)


@torch.no_grad()
def evaluation_point(model, dataset_cg, label, dataset_v=None, device="cuda"):
    """Classify one box by majority vote. A tie is positive as in the archive."""
    if not dataset_cg or (dataset_v is not None and len(dataset_v) != len(dataset_cg)):
        raise ValueError("Supply a non-empty list of aligned views.")
    votes = []
    for index, file in enumerate(dataset_cg):
        inputs = [readOctree(file, device=device)]
        if dataset_v is not None:
            inputs.append(readOctree(dataset_v[index], device=device))
        votes.append(model(*inputs, batch_size=1).argmax(dim=1))
    positive = 2 * torch.cat(votes).ne(0).sum() >= len(votes)
    return positive.eq(bool(label)).float()


def _view_groups(folder, proteins, label, candidates):
    folder = Path(folder)
    names = {name for name in os.listdir(folder) if name.endswith(".pkl")}
    available = {name[:-5] for name in names}
    for protein in proteins:
        if label == 0:
            prefixes = (f"{protein}{i}{j}" for i in range(candidates) for j in range(10))
        else:
            prefixes = (f"{protein}{i}" for i in range(1500))
        for prefix in prefixes:
            if prefix not in available:
                continue
            paths = [folder / f"{prefix}{view}.pkl" for view in range(10)]
            for path in paths:
                if path.name not in names:
                    raise FileNotFoundError(f"Incomplete ten-view box, missing {path}")
            yield paths


def eval(protein_list, model, bindingoctree_add, nonbindingoctree_add, candidate_number=11,
         *, validation_mode="legacy", device=None):
    device = device or next(model.parameters()).device
    scores = {}
    with _validation(model, validation_mode):
        for label, name, folder in ((0, "negative", nonbindingoctree_add),
                                    (1, "positive", bindingoctree_add)):
            groups = _view_groups(folder, protein_list, label, candidate_number)
            count = 0
            correct = torch.zeros((), device=device)
            for group in tqdm(groups, desc=f"Validation {name}"):
                correct += evaluation_point(model, group, label, device=device)
                count += 1
            if count == 0:
                raise ValueError(f"No {name} validation boxes matched the split in {folder}")
            scores[name] = (correct / count).item()
            print(f"{name} box accuracy {scores[name]:.6f} ({count} boxes)")
    return scores


def load_checkpoint(filepath, model, optimizer=None, device="cuda"):
    """Strictly load all network entries, including BatchNorm running statistics."""
    ckpt = torch.load(filepath, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device)
    if optimizer is not None:
        if "optimizer_state" not in ckpt:
            raise KeyError("Resuming training requires optimizer_state.")
        # Let Adam place its step counters and moment tensors on the correct devices.
        optimizer.load_state_dict(ckpt["optimizer_state"])
        for param, state in optimizer.state.items():
            for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if field in state and state[field].shape != param.shape:
                    raise ValueError(f"Wrong shape for Adam {field} on {tuple(param.shape)}.")
    return model, optimizer, int(ckpt.get("epoch", -1)) + 1


def load_resnet(checkpoint_path, device="cuda"):
    """Return a ResNet in evaluation mode with the saved running statistics."""
    model = ResNet(channel_in=16, num_classes=2)
    load_checkpoint(checkpoint_path, model, device=device)
    return model.eval()


def _fit(model_type, epoches, train_set, val_ids, positive, negative, tag, lr,
         candidate_number, checkpoint_path, device, output_dir, validation_mode, additional):
    if not train_set:
        raise ValueError("No training octrees matched. Check the split and .pkl folders.")
    if not val_ids:
        raise ValueError("The validation split is empty.")
    if validation_mode not in VALIDATION_MODES:
        raise ValueError(f"Expected validation_mode in {VALIDATION_MODES}.")
    if model_type not in MODELS:
        raise ValueError(f"Unknown model {model_type}. Choose from {tuple(MODELS)}.")
    model = MODELS[model_type](channel_in=16, num_classes=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    start_epoch = 0
    if checkpoint_path is not None:
        model, optimizer, start_epoch = load_checkpoint(checkpoint_path, model, optimizer, device)
    stop_epoch = start_epoch + epoches if additional else epoches
    if stop_epoch <= start_epoch:
        raise ValueError(f"No epochs to run. Use epoches > {start_epoch} or additional=True.")
    directory = Path(output_dir or (Path.home() / "candidate")).expanduser()
    output = directory / datetime.now().strftime("training_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print(f"{model_type} on {device}, {len(train_set)} trees, validation mode {validation_mode}")
    print(f"Epoch indices {start_epoch} through {stop_epoch - 1}. Output {output}")
    for epoch in range(start_epoch, stop_epoch):
        print(f"Epoch {epoch}")
        train_one_epoch(train_set, model, optimizer, device)
        # The archived loop also saves immediately before validation.
        file = output / f"{model_type}_{epoch}_{tag}.pth"
        with file.open("xb") as stream:
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict()}, stream)
        print("Saved", file)
        eval(val_ids, model, positive, negative, candidate_number,
             validation_mode=validation_mode, device=device)
    return output


def train_model(model_type, epoches, n_fold, bindingoctree_add, nonbindingoctree_add,
                lr=0.001, candidate_number=11, checkpoint_path=None, device="cuda",
                *, dataset_dir=None, output_dir=None, validation_mode="legacy", additional=False):
    """The existing Python API uses an exclusive end epoch. Set additional=True for a count."""
    train_ids = get_list(n_fold, "train", dataset_dir)
    val_ids = get_list(n_fold, "val", dataset_dir)
    samples = get_train_set(bindingoctree_add, nonbindingoctree_add, train_ids)
    return _fit(model_type, epoches, samples, val_ids, bindingoctree_add, nonbindingoctree_add,
                n_fold, lr, candidate_number, checkpoint_path, device, output_dir,
                validation_mode, additional)


def train_model_chen11(model_type, epoches, chen11_octree_add, joined_octree_add,
                       lr=0.001, checkpoint_path=None, device="cuda", *,
                       dataset_dir=None, output_dir=None, validation_mode="legacy",
                       additional=False):
    train, val = Path(chen11_octree_add), Path(joined_octree_add)
    samples = get_train_set_chen11(train / "BS_octree_cg", train / "nonBS_octree_cg")
    return _fit(model_type, epoches, samples, get_validation_list_joined(dataset_dir),
                val / "BS_octree_cg", val / "nonBS_octree_cg", "chen11", lr, 5,
                checkpoint_path, device, output_dir, validation_mode, additional)
