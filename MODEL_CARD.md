---
@@LICENSE_LINE@@
base_model: @@BASE_MODEL@@
library_name: transformers
tags:
- custom_code
- contrastive-learning
- system-one
- decision-making
- action-scoring
---

# Mini CLM

Mini CLM ranks candidate answers or actions for a given situation. The frozen `@@BASE_MODEL@@` backbone encodes the text. A state head adapts the situation vector and an action head adapts each option vector. The `independent` stage builds on the `post` heads and combines seven signals into one score for each option. A softmax across the supplied options gives their probabilities in input order.

## Usage

@@USAGE@@

## Package contents

`model.safetensors` contains the backbone, the selected heads, and the centering vectors. For the final `independent` stage, it also contains the readout from `heads_independent.pt`. The tokenizer files and chat template encode the inputs, `config.json` records the scoring settings, and `modeling_mini_clm.py` implements `rank()`.

## Training and evaluation

The state and action heads were trained on question–answer pairs from Nemotron-CC Diverse-QA and SQuAD 1.1, followed by agent steps from `neulab/adp-v2` mixed with Q&A examples. The independent readout uses projections learned from Q&A training pairs. Its scoring weights were fit on labeled benchmark training examples, with a separate selection set used to choose regularization.

### Held-out pairs

These accuracies describe the indicated heads. The Q&A and agent columns ask the model to select one correct option among 16. Tricky Q&A uses plausible wrong answers.

@@METRICS_TABLE@@

@@BENCHMARKS@@

## Embedding settings

@@RECIPE@@

## Limitations

The probabilities describe preferences among the supplied choices and are uncalibrated. Arithmetic, multi-step reasoning, and actions outside the training domains can receive confidently wrong rankings.

## Credit

This project independently implements the scoring idea from *Contrastive Language Models* (Kwok et al., 2026) using `@@BASE_MODEL@@`.
