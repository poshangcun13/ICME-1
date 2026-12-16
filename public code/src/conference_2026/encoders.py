"""Release backbones and fixed, label-free input adapters for the audit."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
WEIGHTS = ROOT / "checkpoints"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
BIPOLAR_CHAINS = ("FP1 F7 T7 P7 O1", "FP2 F8 T8 P8 O2", "FP1 F3 C3 P3 O1", "FP2 F4 C4 P4 O2")
COMMON = "FP1 FP2 F7 F3 FZ F4 F8 FC5 FC1 FC2 FC6 T7 C3 CZ C4 T8 CP5 CP1 CP2 CP6 P7 P3 PZ P4 P8 O1 OZ O2".split()


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_weights(path):
    scalar = np._core.multiarray.scalar
    metadata = [argparse.Namespace, np.dtype, (scalar, "numpy.core.multiarray.scalar"),
                np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(metadata):
        return torch.load(path, map_location="cpu", weights_only=True)


def map_montage(channels, targets):
    from mne.channels import make_standard_montage

    montage = make_standard_montage("standard_1020").get_positions()["ch_pos"]
    position = {k.upper(): v for k, v in montage.items()}
    source = {name: i for i, name in enumerate(channels)}
    base = [(i, position[name]) for name, i in source.items() if name in position]
    indices, xyz = zip(*base)
    matrix = np.zeros((len(targets), len(channels)), np.float32)
    for row, target in enumerate(targets):
        if target in source:
            matrix[row, source[target]] = 1
            continue
        distances = np.linalg.norm(np.asarray(xyz) - position[target], axis=1)
        closest = np.argsort(distances)[:3]
        weight = 1 / np.maximum(distances[closest], 1e-6) ** 2
        matrix[row, np.asarray(indices)[closest]] = weight / weight.sum()
    return torch.from_numpy(matrix).to(DEVICE)


def tfm(channels, samples, dataset):
    repo = UPSTREAM / "tfm"
    source = load_module("audit_tfm", repo / "models" / "tfm_token.py")
    weights = repo / "pretrained_weigths" / "multiple_dataset_settings"
    tokenizer = source.get_tfm_tokenizer_2x2x8()
    tokenizer.load_state_dict(read_weights(weights / "Pretrained_tfm_tokenizer_2x2x8" / "tfm_tokenizer_last.pth"))
    encoder = source.get_tfm_token_classifier_64x4(n_classes=8192)
    encoder.load_state_dict(read_weights(weights / "MTP_Pretrained_tfm_encoder_64x4" / "tfm_encoder_mtp_last.pth"))
    encoder.classification_head = nn.Identity()
    tokenizer.eval().to(DEVICE)
    encoder.eval().to(DEVICE)
    active = list(dict.fromkeys(name for chain in BIPOLAR_CHAINS for name in chain.split()))
    mapping = map_montage(channels, active)
    pairs = [(active.index(a), active.index(b)) for chain in BIPOLAR_CHAINS
             for a, b in zip(chain.split(), chain.split()[1:])]
    left, right = zip(*pairs)
    hann = torch.hann_window(200, device=DEVICE)

    def embed(x):
        x = mapping @ x
        x = x[:, left] - x[:, right]
        flat = x.flatten(0, 1)
        stft = torch.stft(flat, 200, hop_length=100, window=hann, center=False, return_complex=True)
        _, codes, _ = tokenizer.tokenize(stft[:, :100].abs(), flat)
        return encoder(codes.reshape(len(x), 16, -1))

    return embed, max(200, math.ceil(samples/100)*100), 20, "16 release bipolar derivations; 200-point STFT; CLS"


def brainpro(channels, samples, dataset):
    source = load_module("audit_brainpro", UPSTREAM / "brainpro" / "BrainPro_v1.py")
    state = read_weights(WEIGHTS / "brainpro" / "brainpro-base.pth")
    length = math.ceil(samples/20)*20
    keep = tuple(i for i, name in enumerate(channels) if name in source.predefined_channels)
    names = [channels[i] for i in keep]
    branch = 1 if dataset == "physio" else 2
    model = source.BrainPro(channel_names=names, n_times=length, n_classes=1,
                            branch=branch, mode="all", checkpoint=state,
                            freeze_encoders=True, linear_head=True)
    model.classifier = nn.Identity()
    model.eval().to(DEVICE)

    def embed(x):
        z = model(x[:, keep])
        tokens = z.reshape(len(x), -1, 128).transpose(1, 2)
        return F.adaptive_avg_pool1d(tokens, min(12, tokens.shape[-1])).flatten(1)

    return embed, length, 24, f"{len(keep)} supported channels; branch {branch}; up to 12 temporal bins"


def leaf(channels, samples, dataset):
    from types import SimpleNamespace
    import yaml

    repo = UPSTREAM / "leaf"
    source = load_module("audit_leaf", repo / "LEAF.py")
    config = SimpleNamespace(**yaml.safe_load((repo / "configs" / "LEAF_mpnet.yaml").read_text())["model"])
    montage = json.loads((repo / "configs" / "LEAF-ch65" / "LEAF-ch65.json").read_text(encoding="utf-8"))
    targets = [name.upper() for name in montage["Electrodes"]]
    mapping = map_montage(channels, targets)
    model = source.Tower(config)
    model.load_state_dict(read_weights(WEIGHTS / "leaf" / "leaf-v1.0-pretrain.ckpt"))
    model.eval().to(DEVICE)

    def embed(x):
        return model(mapping @ x).flatten(1)

    length = math.ceil(samples/config.window_len)*config.window_len
    return embed, length, 48, f"{len(targets)} template channels; both pretraining towers"


def codebrain(channels, samples, dataset):
    repo = UPSTREAM / "codebrain"
    sys.path.insert(0, str(repo))
    source = load_module("audit_codebrain", repo / "Models" / "SSSM.py")
    state = {k.removeprefix("module."): v for k, v in read_weights(WEIGHTS / "codebrain" / "CodeBrain.pth").items()}
    model = source.SSSM(in_channels=200, res_channels=200, skip_channels=200, out_channels=200,
                        num_res_layers=8, diffusion_step_embed_dim_in=200,
                        diffusion_step_embed_dim_mid=200, diffusion_step_embed_dim_out=200,
                        s4_lmax=570, s4_d_state=64, s4_dropout=0.1, s4_bidirectional=True,
                        s4_layernorm=True, codebook_size_t=4096, codebook_size_f=4096,
                        if_codebook=False)
    model.load_state_dict(state)
    model.eval().to(DEVICE)
    keep = tuple(channels.index(name) for name in COMMON if name in channels)

    def embed(x):
        x = x[:, keep].unflatten(-1, (-1, 200))
        z = model(x).reshape_as(x)
        return z.mean(dim=1).flatten(1)

    return embed, math.ceil(samples/200)*200, 20, f"{len(keep)} common channels; pooled electrodes, retained patch positions"


class BuiltinPickle(pickle.Unpickler):
    def find_class(self, module, name):
        numpy_types = {("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
                       ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}
        if (module, name) in numpy_types:
            return numpy_types[module, name]
        raise pickle.UnpicklingError(f"Unexpected global in electrode map: {module}.{name}")


def steegformer(channels, samples, dataset):
    repo = UPSTREAM / "steegformer"
    source = load_module("audit_steegformer", repo / "easy_start" / "models_vit_eeg.py")
    with (repo / "pretrain" / "senloc_file" / "sen_chan_idx.pkl").open("rb") as mapping:
        channel_map = {k.upper(): v for k, v in BuiltinPickle(mapping).load()["channels_mapping"].items()}
    keep = tuple(channels.index(name) for name in COMMON if name in channels and name in channel_map)
    index = torch.tensor([channel_map[channels[i]] for i in keep], dtype=torch.long, device=DEVICE)
    model = source.vit_small_patch16(global_pool=True, num_classes=0)
    state = read_weights(WEIGHTS / "steegformer" / "checkpoint-300.pth")["model"]
    accepted = {k: state[k] for k, v in model.state_dict().items() if k in state and state[k].shape == v.shape}
    missing, _ = model.load_state_dict(accepted, strict=False)
    if set(missing) - {"pos_embed", "fc_norm.weight", "fc_norm.bias"}:
        raise ValueError(f"Missing ST-EEGFormer backbone weights: {missing}")
    model.eval().to(DEVICE)

    def embed(x):
        return model.forward_features(x[:, keep], index.expand(len(x), -1))

    return embed, math.ceil(samples/16)*16, 12, f"{len(keep)} supported common channels; release global pool"


def create(model, dataset, channels, fs, original_length):
    channels = tuple(ALIASES.get(ch, ch) for ch in channels)
    rate = 128 if model == "steegformer" else 200
    native_length = round(original_length * rate/fs)
    embed, padded, batch, description = globals()[model](channels, native_length, dataset)

    def predict(wave):
        x = torch.as_tensor(np.array(wave, dtype=np.float32, copy=True), device=DEVICE)
        if rate != fs:
            x = F.interpolate(x, size=native_length, mode="linear", align_corners=False)
        x = F.pad(x, (0, padded-native_length))
        use_amp = DEVICE.type == "cuda" and model in {"steegformer", "leaf"}
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=use_amp):
            z = embed(x)
        return z.float().cpu().numpy()

    return predict, batch, f"{rate} Hz, {native_length}->{padded} samples; {description}"
