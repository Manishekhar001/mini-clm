"""Export the trained heads (data/heads_*.pt) and the centering vectors (data/centering.npz) to JSON.

Two kinds of output, written to ./weights_json:

    heads_<stage>.summary.json   SMALL (tens of KB). Metadata, training metrics, the temperature, and for every tensor:
                                 shape, statistics, percentiles, a histogram, a few sample values, and for matrices the
                                 top singular values and effective rank. Also a probe of how strongly each head changes
                                 its input. This is the file to share / paste / commit so the weights can be inspected.
    heads_<stage>.full.json      LARGE (about 55 MB per stage). Every single number, as nested lists.
                                 Only written with --full.
    centering.summary.json       the average state / action vectors that are subtracted at inference (+ .full.json with --full)
    comparison.json              when several stages exist: how much each tensor changed from one stage to the next

It needs only torch and numpy (no GPU, no transformers, no Qwen download), so it runs on any machine.

Run:
    python export_weights.py                         # summaries for every data/heads_*.pt found
    python export_weights.py --full                  # also every raw number
    python export_weights.py --full --decimals 4     # smaller full files
    python export_weights.py --files path/to/heads_post.pt --out somewhere/
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "weights_json")
STAGE_ORDER = ("pre", "mid", "post")

PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
HISTOGRAM_BINS = 20
SAMPLE_ROWS, SAMPLE_COLS = 4, 8      # corner of each matrix included in the summary
TOP_SINGULAR = 10
PROBE_SAMPLES = 2048                 # random unit vectors pushed through each head


# ===================================== HELPERS =====================================
def num(x, decimals=6):
    """A JSON-safe float (NaN / inf become null)."""
    x = float(x)
    return round(x, decimals) if math.isfinite(x) else None


def to_list(array, decimals):
    """A numpy array -> nested lists of rounded floats."""
    a = np.round(np.asarray(array, dtype=np.float64), decimals)
    a = np.where(np.isfinite(a), a, np.nan)
    return json.loads(json.dumps(a.tolist()).replace("NaN", "null"))


def tensor_stats(t):
    """Statistics of one tensor (any shape)."""
    a = t.detach().double().cpu().numpy().ravel()
    counts, edges = np.histogram(a, bins=HISTOGRAM_BINS)
    stats = {
        "mean": num(a.mean()), "std": num(a.std()), "min": num(a.min()), "max": num(a.max()),
        "abs_mean": num(np.abs(a).mean()), "rms": num(np.sqrt((a ** 2).mean())),
        "l2_norm": num(np.linalg.norm(a)),
        "fraction_near_zero": num((np.abs(a) < 1e-6).mean()),
        "percentiles": {f"p{p}": num(v) for p, v in zip(PERCENTILES, np.percentile(a, PERCENTILES))},
        "histogram": {"bin_edges": [num(e) for e in edges], "counts": counts.tolist()},
    }
    return stats


def matrix_spectrum(w):
    """Singular-value facts of a 2-D weight matrix."""
    s = torch.linalg.svdvals(w.detach().double().cpu()).numpy()
    if s.max() <= 0:
        return {"top_singular_values": [0.0] * min(TOP_SINGULAR, len(s)), "stable_rank": 0.0, "effective_rank": 0.0}
    p = s / s.sum()
    p = p[p > 0]
    return {
        "top_singular_values": [num(v) for v in s[:TOP_SINGULAR]],
        "smallest_singular_value": num(s[-1]),
        "stable_rank": num((s ** 2).sum() / s.max() ** 2),          # ||W||_F^2 / ||W||_2^2
        "effective_rank": num(math.exp(-(p * np.log(p)).sum())),    # exp(entropy of the normalised spectrum)
    }


def describe_tensor(t, decimals):
    info = {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""), "numel": t.numel(),
            "stats": tensor_stats(t)}
    if t.ndim == 2:
        info["sample_top_left"] = to_list(t[:SAMPLE_ROWS, :SAMPLE_COLS].numpy(), decimals)
        info["spectrum"] = matrix_spectrum(t)
    elif t.ndim == 1:
        info["sample_first"] = to_list(t[:SAMPLE_COLS].numpy(), decimals)
    return info


def head_forward(sd, x):
    """The same computation as clm.Head: normalize(x + out(GELU(layer1(x)))). Returns (output, residual)."""
    h = torch.nn.functional.gelu(x @ sd["layer1.weight"].T + sd["layer1.bias"])
    residual = h @ sd["out.weight"].T + sd["out.bias"]
    return torch.nn.functional.normalize(x + residual, dim=-1), residual


@torch.no_grad()
def probe_head(sd, in_dim, seed=0):
    """How much does the head change a vector? Measured on random unit-length inputs.

    (The real inputs are centered Qwen vectors, which are not random, so read these as a rough size, not exact values.)"""
    g = torch.Generator().manual_seed(seed)
    x = torch.nn.functional.normalize(torch.randn(PROBE_SAMPLES, in_dim, generator=g, dtype=torch.float64), dim=-1)
    sd = {k: v.double() for k, v in sd.items()}
    y, residual = head_forward(sd, x)
    cos_in_out = (x * y).sum(-1)
    yy = y @ y.T
    off_diag = (yy.sum() - yy.diagonal().sum()) / (len(y) * (len(y) - 1))
    return {
        "inputs": f"{PROBE_SAMPLES} random unit vectors of size {in_dim}",
        "residual_norm_mean": num(residual.norm(dim=-1).mean()),     # 0 = the head does nothing (its starting point)
        "cosine_input_vs_output_mean": num(cos_in_out.mean()),      # 1 = output points the same way as the input
        "cosine_input_vs_output_min": num(cos_in_out.min()),
        "output_mean_pairwise_cosine": num(off_diag),               # near 1 = the head collapses different inputs together
    }


# ===================================== EXPORT =====================================
def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise SystemExit(f"Could not read {path}: {error}")


def summarize_checkpoint(path, ck, decimals):
    log_scale = float(ck["log_scale"])
    summary = {
        "file": os.path.basename(path),
        "stage": ck.get("stage"), "arch": ck.get("arch"), "model_name": ck.get("model_name"),
        "recipe_id": ck.get("recipe"), "in_dim": ck.get("in_dim"), "width": ck.get("width"),
        "log_scale": num(log_scale),
        "scale_used_at_inference": num(min(math.exp(log_scale), 100.0)),   # clm.py: log_scale.exp().clamp(max=100)
        "temperature": num(1.0 / min(math.exp(log_scale), 100.0)),
        "metrics_at_save": {k: num(v) if isinstance(v, (int, float)) else v for k, v in (ck.get("metrics") or {}).items()},
        "heads": {},
    }
    for head in ("state_head", "action_head"):
        sd = {k: v.float() for k, v in ck[head].items()}
        summary["heads"][head] = {
            "parameter_count": sum(v.numel() for v in sd.values()),
            "tensors": {name: describe_tensor(t, decimals) for name, t in sd.items()},
            "probe": probe_head(sd, ck["in_dim"]),
        }
    a, s = ck["action_head"], ck["state_head"]
    if a.keys() == s.keys():                                       # how different are the two heads from each other?
        summary["state_vs_action_relative_difference"] = {
            k: num((s[k].double() - a[k].double()).norm() / (a[k].double().norm() + 1e-12)) for k in a}
    return summary


def full_checkpoint(ck, decimals):
    return {
        "stage": ck.get("stage"), "arch": ck.get("arch"), "model_name": ck.get("model_name"), "recipe_id": ck.get("recipe"),
        "in_dim": ck.get("in_dim"), "width": ck.get("width"), "log_scale": num(float(ck["log_scale"])),
        "formula": "output = normalize(x + out.weight @ GELU(layer1.weight @ x + layer1.bias) + out.bias)",
        "state_head": {k: to_list(v.float().numpy(), decimals) for k, v in ck["state_head"].items()},
        "action_head": {k: to_list(v.float().numpy(), decimals) for k, v in ck["action_head"].items()},
    }


def export_centering(path, out_dir, decimals, full):
    c = np.load(path)
    sm, am = c["state_mean"].astype(np.float64), c["action_mean"].astype(np.float64)
    cos = float(sm @ am / (np.linalg.norm(sm) * np.linalg.norm(am) + 1e-12))
    summary = {"file": os.path.basename(path), "recipe_id": str(c["recipe"]),
               "cosine_state_mean_vs_action_mean": num(cos)}
    for name, v in (("state_mean", sm), ("action_mean", am)):
        summary[name] = {"shape": list(v.shape), "stats": tensor_stats(torch.from_numpy(v)),
                         "sample_first": to_list(v[:SAMPLE_COLS], decimals)}
    write(os.path.join(out_dir, "centering.summary.json"), summary)
    if full:
        write(os.path.join(out_dir, "centering.full.json"),
              {"recipe_id": str(c["recipe"]), "state_mean": to_list(sm, decimals), "action_mean": to_list(am, decimals)})


def compare_stages(checkpoints):
    """Relative change ||new - old|| / ||old|| of every tensor between consecutive stages."""
    names = [s for s in STAGE_ORDER if s in checkpoints]
    out = {}
    for old, new in zip(names, names[1:]):
        key = f"{old} -> {new}"
        out[key] = {"log_scale_change": num(float(checkpoints[new]["log_scale"]) - float(checkpoints[old]["log_scale"]))}
        for head in ("state_head", "action_head"):
            a, b = checkpoints[old][head], checkpoints[new][head]
            out[key][head] = {k: num((b[k].double() - a[k].double()).norm() / (a[k].double().norm() + 1e-12)) for k in a}
    return out


def write(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
    print(f"  wrote {os.path.relpath(path, HERE)}  ({os.path.getsize(path) / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="+", help="checkpoint files (default: every data/heads_*.pt)")
    parser.add_argument("--centering", default=os.path.join(DATA_DIR, "centering.npz"), help="centering file (skipped if missing)")
    parser.add_argument("--out", default=OUT_DIR, help="output folder")
    parser.add_argument("--full", action="store_true", help="also write every raw number (about 55 MB per stage)")
    parser.add_argument("--decimals", type=int, default=6, help="decimals kept in the JSON")
    args = parser.parse_args()

    files = args.files or sorted(glob.glob(os.path.join(DATA_DIR, "heads_*.pt")))
    if not files:
        raise SystemExit(f"No checkpoints found in {DATA_DIR}. Train first (python 4_train.py --stage all) or pass --files.")
    os.makedirs(args.out, exist_ok=True)

    checkpoints = {}
    for path in files:
        print(f"{path}:")
        ck = load_checkpoint(path)
        stage = ck.get("stage") or os.path.splitext(os.path.basename(path))[0].replace("heads_", "")
        checkpoints[stage] = ck
        write(os.path.join(args.out, f"heads_{stage}.summary.json"), summarize_checkpoint(path, ck, args.decimals))
        if args.full:
            write(os.path.join(args.out, f"heads_{stage}.full.json"), full_checkpoint(ck, args.decimals))

    if len(checkpoints) > 1:
        write(os.path.join(args.out, "comparison.json"), compare_stages(checkpoints))
    if os.path.exists(args.centering):
        print(f"{args.centering}:")
        export_centering(args.centering, args.out, args.decimals, args.full)
    else:
        print(f"({args.centering} not found: centering skipped)")
    print("\nShare the *.summary.json files (and comparison.json) to have the weights inspected; the .full.json files are huge.")


if __name__ == "__main__":
    main()
