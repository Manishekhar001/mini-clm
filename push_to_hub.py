"""Push the trained model to the Hugging Face Hub as ONE model: Qwen3-0.6B + the trained heads.

What gets uploaded (and nothing else - your .env, your training data and the big vector files stay on your laptop):
    model.safetensors        the Qwen backbone weights AND the heads, the centering averages and the 'independent' readout
    config.json              the Qwen config plus a "mini_clm" block (the recipe), so the settings travel with the model
    modeling_mini_clm.py     the small model class that turns the weights into a working scorer
    tokenizer files          Qwen's tokenizer, so AutoTokenizer.from_pretrained(repo) works
    README.md                a model card, written for you from your results

Anyone can then load the whole thing with two lines and does NOT need your project folder:

    model = AutoModel.from_pretrained("YOUR_USERNAME/mini-clm", trust_remote_code=True, dtype=torch.bfloat16)
    model.rank("Question: What is the capital of Japan?", ["Tokyo", "Osaka", "Paris"])

Before uploading, the script loads the packaged model back from ./hf_upload and checks that it gives the SAME probabilities
as your local clm.Scorer. If they differ it stops, so a broken upload can never go out.

First time only: log in with a token that has WRITE access (huggingface.co/settings/tokens):
    hf auth login            (or: huggingface-cli login, or set the HF_TOKEN environment variable)

Run:
    python push_to_hub.py --repo YOUR_USERNAME/mini-clm --dry-run    # build + check everything in ./hf_upload, upload nothing
    python push_to_hub.py --repo YOUR_USERNAME/mini-clm              # upload as a PRIVATE repo (the safe default)
    python push_to_hub.py --repo YOUR_USERNAME/mini-clm --public     # make it public
    python push_to_hub.py --repo YOUR_USERNAME/mini-clm --license apache-2.0   # add a license line to the model card

Check the licenses of your training data before you make the repo public (see the model card notes).
"""
import argparse
import copy
import gc
import json
import os
import shutil

import numpy as np

import clm

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE_DIR = os.path.join(HERE, "hf_upload")          # the folder that gets uploaded (made fresh every run)
MODELING_FILE = "modeling_mini_clm.py"               # must sit next to this script
BENCH_ORDER = ["race", "boolq", "arc-easy", "arc-challenge", "csqa"]
READOUT_NAMES = ("state_mean", "state_proj", "action_mean", "action_proj", "mean_query", "weights")
# Must be the same text as in independent_readout.question_ids(). The check before uploading catches a mismatch.
READOUT_SYSTEM_PROMPT = "Answer the question directly with the shortest correct answer. For a yes/no question, answer Yes or No."

# A few situations used to compare the packaged model with your local clm.Scorer before anything is uploaded.
CHECK_CASES = [
    ("Question: What is the capital of Japan?", ["Tokyo", "Osaka", "Paris", "Berlin"]),
    ("The Nile is a major river in northeastern Africa. It flows north through Egypt into the Mediterranean Sea.\n\n"
     "Question: does the nile flow into the mediterranean sea?", ["Yes", "No"]),
    ("Question: Which gas do plants take in for photosynthesis?",
     ["Carbon dioxide", "Oxygen", "Nitrogen", "Helium", "Hydrogen"]),
]
CHECK_TOLERANCE = 2e-3                               # largest allowed difference between two probabilities


# ================================== READ WHAT WAS TRAINED ==================================
def load_checkpoint_info(stage):
    """Read a saved stage's settings and test numbers. Stops if it does not match the current clm.py."""
    import torch
    path = clm.ckpt_path(stage)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("recipe") != clm.RECIPE_ID or ck.get("arch") != clm.HEAD_ARCH:
        raise SystemExit(f"{path} was trained with a different recipe or head design than clm.py says now. "
                         "Retrain (python 4_train.py --stage all) before pushing, or the upload would not work.")
    return ck


def load_readout():
    """The small readout of the 'independent' stage. Stops if it does not match the current clm.py."""
    import torch
    path = clm.ckpt_path("independent")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    got = (ck.get("arch"), ck.get("model"), ck.get("recipe"))
    if got != ("independent-readout-v1", clm.MODEL_NAME, clm.RECIPE_ID):
        raise SystemExit(f"{path} does not match this embedding recipe (arch/model/recipe = {got}).")
    missing = [name for name in READOUT_NAMES if name not in ck]
    if missing:
        raise SystemExit(f"{path} is missing {missing}; the 'independent' stage cannot be packaged.")
    return ck


# ================================== BUILD THE MODEL FOLDER ==================================
def build_model_files(post, readout):
    """Write model.safetensors, config.json and the tokenizer into STAGE_DIR. Returns the "mini_clm" settings block."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModel, AutoTokenizer

    print(f"Loading {clm.MODEL_NAME} (bfloat16, on the CPU) ...")
    backbone = AutoModel.from_pretrained(clm.MODEL_NAME, dtype=torch.bfloat16)      # a plain Qwen3Model, no text-writing layer
    tensors = {name: value.detach().cpu().clone().contiguous() for name, value in backbone.state_dict().items()}
    if "embed_tokens.weight" not in tensors:
        raise SystemExit("Unexpected backbone weight names (no 'embed_tokens.weight'); the packaged file would not load.")

    # The heads, kept in float32 exactly as they were trained.
    for side in ("state_head", "action_head"):
        for key, value in post[side].items():
            tensors[f"heads.{side}.{key}"] = value.float().clone().contiguous()
    if int(post["in_dim"]) != backbone.config.hidden_size:
        raise SystemExit("The heads do not match the backbone's hidden size.")

    # The averages subtracted from every vector at inference.
    if clm.CENTER:
        state_mean, action_mean = clm.load_centering()        # also checks that the recipe matches
        tensors["centering.state_mean"] = torch.from_numpy(np.asarray(state_mean, dtype=np.float32)).clone()
        tensors["centering.action_mean"] = torch.from_numpy(np.asarray(action_mean, dtype=np.float32)).clone()

    readout_shapes = {}
    for name in READOUT_NAMES:
        value = torch.as_tensor(readout[name]).float().clone().contiguous()
        tensors[f"readout.{name}"] = value
        readout_shapes[name] = list(value.shape)

    mini_clm = {
        "base_model": clm.MODEL_NAME, "recipe": clm.RECIPE, "recipe_id": clm.RECIPE_ID, "head_arch": clm.HEAD_ARCH,
        "in_dim": int(post["in_dim"]), "head_width": int(post["width"]),
        "stages": ["independent"], "default_stage": "independent",
        "state_mode": clm.STATE_MODE, "state_suffix": clm.STATE_SUFFIX, "action_prefix": clm.ACTION_PREFIX,
        "state_pooling": clm.STATE_POOLING, "action_pooling": clm.ACTION_POOLING,
        "skip_action_prefix": clm.SKIP_ACTION_PREFIX, "center": bool(clm.CENTER),
        "max_state_tokens": clm.MAX_STATE_TOKENS, "max_action_tokens": clm.MAX_ACTION_TOKENS,
        "readout_system_prompt": READOUT_SYSTEM_PROMPT, "readout_shapes": readout_shapes,
    }

    config = copy.deepcopy(backbone.config)
    config.mini_clm = mini_clm
    config.architectures = ["MiniCLMModel"]
    config.auto_map = {"AutoModel": "modeling_mini_clm.MiniCLMModel"}
    config.save_pretrained(STAGE_DIR)
    config_path = os.path.join(STAGE_DIR, "config.json")
    with open(config_path, encoding="utf-8") as f:            # make sure the three extra entries are really in the file
        data = json.load(f)
    data.update({"mini_clm": mini_clm, "architectures": ["MiniCLMModel"], "auto_map": config.auto_map})
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    save_file(tensors, os.path.join(STAGE_DIR, "model.safetensors"), metadata={"format": "pt"})
    AutoTokenizer.from_pretrained(clm.MODEL_NAME).save_pretrained(STAGE_DIR)
    shutil.copy2(os.path.join(HERE, MODELING_FILE), os.path.join(STAGE_DIR, MODELING_FILE))
    del backbone, tensors
    gc.collect()
    return mini_clm


# ================================== CHECK BEFORE UPLOADING ==================================
def verify_package():
    """Load the packaged folder like a stranger would and compare it with the local clm.Scorer."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        print("\nCHECK SKIPPED: no CUDA GPU here, so the local clm.Scorer cannot run. The package was NOT compared.")
        return
    print("\nChecking the package against your local clm.Scorer ...")
    scorer = clm.Scorer(("independent",))
    reference = [scorer.rank(state, options)["independent"] for state, options in CHECK_CASES]
    del scorer
    gc.collect()
    torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(STAGE_DIR)
    model = AutoModel.from_pretrained(STAGE_DIR, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
    model.set_tokenizer(tok)
    worst = 0.0
    for (state, options), want in zip(CHECK_CASES, reference):
        got = model.rank(state, options)
        worst = max(worst, max(abs(a - b) for a, b in zip(got, want)))
    print(f"  independent: largest probability difference {worst:.5f}")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if worst > CHECK_TOLERANCE:
        raise SystemExit(f"The packaged model does not give the same answers as clm.Scorer (difference {worst:.4f} > {CHECK_TOLERANCE}). "
                         "Nothing was uploaded. Send me this message and the output above.")
    print("  OK: the packaged model matches clm.Scorer.")


# ====================================== MODEL CARD ======================================
def benchmark_section():
    """A results table built from results/correct_*.npz (written by benchmark.py). Empty text if there are none."""
    folder = os.path.join(HERE, "results")
    rows = []
    for name in BENCH_ORDER:
        path = os.path.join(folder, f"correct_{name}.npz")
        if os.path.exists(path):
            with np.load(path) as data:
                if "after 'independent'" in data:
                    correct = data["after 'independent'"]
                    rows.append(f"| {name} | {len(correct):,} | {correct.mean():.1%} |")
    if not rows:
        return ""
    return "\n".join(["## Final model accuracy", "", "| Benchmark | Questions | Independent |",
                      "|---|---:|---:|", *rows])


def usage_section(repo):
    return ("```python\n"
            "import torch\n"
            "from transformers import AutoModel, AutoTokenizer\n\n"
            f"repo = \"{repo}\"                    # for a private repo add token=... to both calls\n"
            "tok = AutoTokenizer.from_pretrained(repo)\n"
            "model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16).to(\"cuda\").eval()\n"
            "model.set_tokenizer(tok)\n\n"
            "question = \"Question: What is the capital of Japan?\"\n"
            "options = [\"Tokyo\", \"Osaka\", \"Paris\"]\n"
            "probs = model.rank(question, options)\n"
            "print(probs)  # one probability per option, in input order\n"
            "model.rank_many([question], [options])     # many situations at once\n"
            "```\n\n"
            "A recent `transformers` is needed (the `dtype=` argument; older versions call it `torch_dtype=`). "
            "A GPU is recommended. `trust_remote_code=True` runs `modeling_mini_clm.py` from this repo, so read it first.\n\n"
            "The model is a normal `Qwen3Model` (calling `model(input_ids=...)` gives Qwen's hidden states) with the trained heads attached. "
            "**Write situations the way the model was trained:** a passage first when there is one, then `Question: ...`. "
            "Bare questions with no context are out-of-distribution and score worse.\n")


def model_card(repo, license_id):
    """Render the model card for the final independent scorer."""
    recipe = (f"- Backbone: `{clm.MODEL_NAME}` (frozen, its weights are inside this repo)\n"
              f"- Situation text: `{clm.STATE_MODE}` mode, suffix `{clm.STATE_SUFFIX!r}`\n"
              f"- Option text prefix: `{clm.ACTION_PREFIX!r}`\n"
              f"- Pooling: `state:{clm.STATE_POOLING},action:{clm.ACTION_POOLING}`; centering: `{clm.CENTER}` (averages stored in the weights)\n"
              f"- Head: residual MLP (`{clm.HEAD_ARCH}`), width {clm.HEAD_WIDTH}\n"
              f"- Recipe id: `{clm.RECIPE_ID}`")
    fills = {"@@LICENSE_LINE@@": f"license: {license_id}" if license_id else "", "@@BASE_MODEL@@": clm.MODEL_NAME, "@@REPO@@": repo,
             "@@RECIPE@@": recipe, "@@USAGE@@": usage_section(repo),
             "@@BENCHMARKS@@": benchmark_section()}

    template_path = os.path.join(HERE, "MODEL_CARD.md")
    with open(template_path, encoding="utf-8") as f:
        card = f.read()
    for token, value in fills.items():
        card = card.replace(token, value)
    return card


# ======================================== MAIN ========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="the model page to create, e.g. YOUR_USERNAME/mini-clm")
    parser.add_argument("--public", action="store_true", help="make the repo public (default: private)")
    parser.add_argument("--dry-run", action="store_true", help="build and check ./hf_upload but upload nothing")
    parser.add_argument("--skip-check", action="store_true", help="do not compare the package with clm.Scorer (not recommended)")
    parser.add_argument("--stages", choices=["independent"], help=argparse.SUPPRESS)
    parser.add_argument("--license", default=None, help="license id for the model card, e.g. apache-2.0 (left out if not given)")
    parser.add_argument("--token", default=None, help="Hugging Face token (default: your saved login or HF_TOKEN)")
    parser.add_argument("--message", default="Upload mini CLM: Qwen backbone + trained heads as one model", help="commit message")
    args = parser.parse_args()

    if clm.STATE_MODE != "plain":
        raise SystemExit("The packaged model only knows the 'plain' situation recipe, but clm.py says STATE_MODE = "
                         f"'{clm.STATE_MODE}'. Use the plain recipe or extend modeling_mini_clm.py.")
    if not os.path.exists(os.path.join(HERE, MODELING_FILE)):
        raise SystemExit(f"{MODELING_FILE} must be in the same folder as this script.")

    for stage in ("independent", "post"):
        if not os.path.isfile(clm.ckpt_path(stage)):
            raise SystemExit(f"The final scorer requires {clm.ckpt_path(stage)}.")
    readout = load_readout()
    post = load_checkpoint_info("post")
    if clm.CENTER and not os.path.exists(clm.CENTER_PATH):
        raise SystemExit(f"{clm.CENTER_PATH} is missing but CENTER is on in clm.py; the model cannot be used without it. Rerun 2_embed.py.")

    # 2. Build the folder to upload (a fixed set of files, so a secret like .env can never go along).
    if os.path.exists(STAGE_DIR):
        shutil.rmtree(STAGE_DIR)
    os.makedirs(STAGE_DIR)
    build_model_files(post, readout)

    # 3. Check it, then write the model card.
    if args.skip_check:
        print("\nCheck skipped (--skip-check).")
    else:
        verify_package()
    repo = args.repo
    with open(os.path.join(STAGE_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(model_card(repo, args.license))

    total_mb = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(STAGE_DIR) for f in fs) / 1024 ** 2
    print(f"\nPrepared {STAGE_DIR} ({total_mb:.0f} MB), final model: independent")
    for d, _, fs in os.walk(STAGE_DIR):
        for f in sorted(fs):
            print("  ", os.path.relpath(os.path.join(d, f), STAGE_DIR))
    if args.dry_run:
        print("\nDry run: nothing was uploaded. Open hf_upload/README.md to check the model card, then run again without --dry-run.")
        return

    # 4. Upload.
    try:
        from huggingface_hub import HfApi, get_token
    except ImportError:
        raise SystemExit("Install the Hub library first: pip install huggingface_hub")
    token = args.token or os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise SystemExit("You are not logged in. Run `hf auth login` (a token with WRITE access), or set the HF_TOKEN variable.")
    api = HfApi()
    try:
        user = api.whoami(token=token)["name"]
    except Exception as error:
        raise SystemExit(f"The token was rejected: {error}")
    if "/" not in repo:
        repo = f"{user}/{repo}"
        with open(os.path.join(STAGE_DIR, "README.md"), "w", encoding="utf-8") as f:     # rewrite with the full repo id
            f.write(model_card(repo, args.license))
    print(f"\nLogged in as {user}. Uploading to {repo} ({'public' if args.public else 'private'}) ...")
    api.create_repo(repo_id=repo, repo_type="model", private=not args.public, exist_ok=True, token=token)
    api.upload_folder(folder_path=STAGE_DIR, repo_id=repo, repo_type="model", commit_message=args.message, token=token)
    print(f"Done: https://huggingface.co/{repo}")
    if not args.public:
        print("The repo is private. Make it public in the repo's Settings on huggingface.co when you are ready, "
              "after checking the license notes in the model card.")


if __name__ == "__main__":
    main()
