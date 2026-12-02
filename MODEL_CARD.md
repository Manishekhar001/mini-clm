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

`model.safetensors` contains the backbone, the state and action heads, the centering vectors, and the independent readout. Together they form a single scorer. The tokenizer files and chat template encode the inputs, `config.json` records the scoring settings, and `modeling_mini_clm.py` implements `rank()`.

## Training and evaluation

The two heads progressed through three training stages:

1. **`pre`** learned to match questions and answers from Nemotron-CC Diverse-QA and SQuAD 1.1.
2. **`mid`** used harder incorrect answers to distinguish plausible choices.
3. **`post`** mixed agent decisions from `neulab/adp-v2` with Q&A examples.

The final **`independent`** model uses the resulting heads and projections learned from Q&A training pairs. Its scoring weights were fit on labeled benchmark training examples, with a separate selection set used to choose regularization.

@@BENCHMARKS@@

## Embedding settings

@@RECIPE@@

## Limitations

The probabilities describe preferences among the supplied choices and are uncalibrated. Arithmetic, multi-step reasoning, and actions outside the training domains can receive confidently wrong rankings.

## Credit

This project independently implements the scoring idea from *Contrastive Language Models* (Kwok et al., 2026) using `@@BASE_MODEL@@`.
