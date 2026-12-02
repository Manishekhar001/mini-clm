# Mini CLM

Mini CLM ranks a list of possible answers or actions for a given situation. It returns one probability per option, in the order supplied. The highest probability is the model's choice.

The final scorer is called **`independent`**. A frozen Qwen3-0.6B backbone encodes the text. Two trained heads adapt these vectors: the state head handles the situation, and the action head handles each option. The final readout combines seven signals into one score for each situation–option pair. For example, when scoring Tokyo as the capital of Japan, it uses the question and “Tokyo”. Osaka enters the calculation only when the scores are converted to probabilities across the list.

## Use the packaged model

Set `source` to the folder created by the export command below, or to your Hugging Face repo ID after publishing.

```python
import torch
from transformers import AutoModel, AutoTokenizer

source = "./hf_upload"  # or "YOUR_USERNAME/mini-clm"
tokenizer = AutoTokenizer.from_pretrained(source)
model = AutoModel.from_pretrained(
    source, trust_remote_code=True, dtype=torch.bfloat16
).to("cuda").eval()
model.set_tokenizer(tokenizer)

options = ["Tokyo", "Osaka", "Paris"]
probs = model.rank("Question: What is the capital of Japan?", options)
print(dict(zip(options, probs)))
```

Inside the training project, the equivalent call is `clm.Scorer(stages=("independent",)).rank(question, options)["independent"]`. Calling `clm.Scorer()` with its defaults selects the earlier `pre`, `mid`, and `post` stages.

## Package and push to Hugging Face

The exporter combines these inputs into one `model.safetensors` file.

| Source | What the final scorer uses |
|---|---|
| `Qwen/Qwen3-0.6B` | Frozen backbone weights, including the token embeddings. |
| `data/centering.npz` | Average state and action vectors subtracted before applying the heads. |
| `data/heads_post.pt` | Trained state and action heads. The exporter also saves the stage's score scale. |
| **`data/heads_independent.pt`** | The checkpoint selected by `--stages independent`. It contains the readout's averages, projections, and scoring weights. The similarly named `data/independent_readout.pt` is unused by this export. |

Run these commands from the project environment. Replace `YOUR_USERNAME` with your Hugging Face account name.

```powershell
python push_to_hub.py --repo YOUR_USERNAME/mini-clm --stages independent --dry-run
```

The dry run prepares `hf_upload/` with the weights, `config.json`, `modeling_mini_clm.py`, the tokenizer and chat template, and a generated model card. On CUDA it also compares the packaged scorer with the local scorer on three examples. Edit `MODEL_CARD.md` to change the Hub README for future exports.

To upload, log in with a token that can write to the destination repo. The exporter creates new repos as private by default.

```powershell
hf auth login
python push_to_hub.py --repo YOUR_USERNAME/mini-clm --stages independent
```

## Results

Accuracy on the same 1,000 sampled questions per benchmark for each method. The independent readout uses labeled benchmark training examples to fit its scoring weights and a separate selection set to choose its regularization strength.

| Method | RACE | BoolQ | ARC-Easy | ARC-Challenge | CommonsenseQA |
|---|---:|---:|---:|---:|---:|
| Frozen Qwen vectors | 33.5% | 50.2% | 42.7% | 24.6% | 31.9% |
| Stage 3 (`post`) | 34.9% | 52.6% | 43.3% | 27.4% | 38.1% |
| Final (`independent`) | 36.2% | 67.4% | 49.1% | 26.8% | 38.4% |

The largest change from `post` was on BoolQ, where the readout answered 674 of 1,000 questions correctly, up from 526. ARC-Challenge accuracy fell from 27.4% to 26.8%. These figures measure answer selection on the sampled questions. Agent-action accuracy is evaluated separately with `eval_stage3.py` for the earlier heads.

## Speed

Run `python bench_latency.py` to measure median and 95th percentile latency for the methods implemented in that script. The accuracy table above reports no timing measurements.

## How it was trained

| stage | data | what it teaches | learning rate |
|---|---|---|---|
| 1. pre | Q&A pairs, 3 hard negatives each | broad question-to-answer matching | 3e-4 |
| 2. mid | the same pairs, up to 10 hard negatives each | fine discrimination between plausible answers | 1e-4 |
| 3. post | agent steps (task + history -> next action), mixed with Q&A replay | decisions in agent settings without forgetting stage 1 | 5e-5 |

For the final readout, `program_independent_readout.py` learns 128-dimensional projections from Q&A training pairs and fits separate scoring weights for yes/no options and other options.

The loss for the three head-training stages is bidirectional InfoNCE with in-batch and mined negatives. Hard negatives come from nearest neighbors in embedding space plus wrong answers written by a small model (`2b_write_negatives.py`).

**Data** (built by `1a` and `1b`, all public): Nemotron-CC Diverse-QA sample and SQuAD 1.1 for Q&A (SQuAD is CC BY-SA 4.0), and `neulab/adp-v2` agent recordings. Check each license before redistributing anything derived from them.

## Lessons from building it

1. **Last-token embeddings of a chat template collapse.** The first version embedded the last token of a ChatML text, which is the newline after `<|im_end|>` and only means "a new turn starts". Every question got almost the same vector (mean pairwise cosine 0.986), so the model could not tell questions apart. Fix: plain text ending in `Answer:`, mean pooling over all tokens, and subtracting the training-set mean vector (centering). Mean cosine fell to about 0.
2. **An easy metric hid it.** The first test picked among 15 random answers from other documents, which only needs "a name vs a date". It reported 79% while same-type choices were at chance. The model is now judged on hard, same-type negatives, and the training log prints a collapse check every epoch.
3. **A deep head made the model worse than raw Qwen.** A three-layer head rebuilt the embedding space and squeezed all answers of one kind together. The head is now residual with a zero-initialized last layer, so it starts as raw Qwen and learns small corrections, with lower learning rates.

## Limitations

- It compares meaning; it does not do arithmetic or notice that something is missing. A card-game question that needs "18 damage vs 10 armor" gets a confident wrong answer.
- Training data is narrow (Wikipedia/web Q&A and agent steps). Games, policies and scoring tasks are out-of-distribution.
- One situation, one question, two or more options. No multi-question input and no numeric score output.
- Probabilities are not calibrated. Do not use it where a wrong answer is costly.
- The agent split is by recording, not by task, so a task seen in training can reappear in test.
- A CUDA GPU is required.

## Run it

```
pip install -r requirements.txt

python 1a_build_qa_pairs.py          # Q&A pairs (stages 1-2)
python 1b_build_agent_pairs.py       # agent pairs (stage 3)
python 2_embed.py                    # embed everything with the frozen backbone (slow, resumable)
python 2b_write_negatives.py         # optional: a small model writes plausible wrong answers
python 3_mine_negatives.py           # mine hard negatives
python 4_train.py --stage all        # train the heads
python 5_demo.py                     # try it, or type your own situations
python benchmark.py                  # public benchmarks + baselines: Qwen log-likelihood, bge-small, all-MiniLM
python bench_latency.py              # speed at batch size 1: median and p95 per question
python eval_stage3.py                # did stage 3 learn anything? held-out agent steps, top-1 / top-3
```

The embedding recipe lives in one place, `clm.py` (settings block). Changing any of it requires rerunning steps 2 to 4; old vectors and checkpoints are rejected automatically.

### Recipe v2

- **States: `mean+last` pooling.** Mean pooling over a long passage drowned the question, so every question about one RACE passage got nearly the same vector. The last token (`Answer:`) has read the question and is about to predict the answer; it is now averaged in.
- **Options: the `Answer: ` prefix is no longer pooled.** Qwen is causal, so the prefix tokens see only themselves and their vectors were identical for every option; for a short option like `Tokyo` they were 2 of 3 pooled tokens.
- **Training: false negatives are masked.** The same answer text in two pairs of a batch (`Yes`, a common agent command) was counted as a wrong answer, which pushed identical answers apart.
- **Hard negatives: stricter filter.** Rewordings (`the Eiffel Tower` / `Eiffel Tower`), containments (`1889` / `in 1889`), near-identical vectors and repeats are no longer used as wrong answers.

## Files

| file | purpose |
|---|---|
| `clm.py` | settings, embedding recipe, centering, head, `Scorer` |
| `1a_`, `1b_` | build Q&A and agent training pairs |
| `2_embed.py`, `2b_`, `3_` | embed, write and mine negatives |
| `4_train.py` | three-stage training and evaluation |
| `5_demo.py`, `demo_cases.json` | interactive demo and examples |
| `benchmark.py` | RACE, BoolQ, ARC, CommonsenseQA evaluation, with the baseline rows next to the CLM |
| `baselines.py` | Qwen3-0.6B log-likelihood scoring and the ready-made embedders (bge-small-en-v1.5, all-MiniLM-L6-v2) |
| `bench_latency.py` | median and p95 latency of the CLM vs Qwen log-likelihood |
| `eval_stage3.py` | stage 3 on held-out agent recordings, against random, a most-common-action prior and `mid` |
| `push_to_hub.py`, `MODEL_CARD.md` | Hugging Face upload and model card template |

## Credit

Idea and recipe: Kwok et al., *Contrastive Language Models*, Stanford / NVIDIA, 2026. Backbone: Qwen3-0.6B.
