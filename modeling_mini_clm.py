"""Mini CLM as ONE Hugging Face model: a Qwen3 backbone plus the trained heads.

Load it with:

    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
    model.set_tokenizer(tok)
    model.rank("Question: What is the capital of Japan?", ["Tokyo", "Osaka", "Paris"])

The class IS a Qwen3Model (same weights, same forward), with a few extra small modules:
    heads       one pair of trained heads (state head + action head + temperature) per stage
    centering   the average state / action vector of the training data
    readout     the small readout used by the 'independent' stage
The text recipe (how a situation / option becomes token ids and then one vector) is a copy of clm.py. It lives in
`config.mini_clm`, so the settings travel with the model.
"""
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, Qwen3Model


# ================================== SMALL MODULES ==================================
class MiniCLMHead(nn.Module):
    """output = unit_length( x + W2 * GELU( W1 * x ) )   (same as Head in clm.py)"""

    def __init__(self, dim, width):
        super().__init__()
        self.layer1 = nn.Linear(dim, width)
        self.out = nn.Linear(width, dim)
        self.act = nn.GELU()

    def forward(self, x):
        x = x + self.out(self.act(self.layer1(x)))
        return nn.functional.normalize(x, dim=-1)


class MiniCLMHeadPair(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.state_head = MiniCLMHead(dim, width)
        self.action_head = MiniCLMHead(dim, width)
        self.log_scale = nn.Parameter(torch.zeros(()), requires_grad=False)   # the learned temperature (log)


class MiniCLMCentering(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.state_mean = nn.Parameter(torch.zeros(dim), requires_grad=False)
        self.action_mean = nn.Parameter(torch.zeros(dim), requires_grad=False)


class MiniCLMReadout(nn.Module):
    NAMES = ("state_mean", "state_proj", "action_mean", "action_proj", "mean_query", "weights")

    def __init__(self, shapes):
        super().__init__()
        for name in self.NAMES:
            setattr(self, name, nn.Parameter(torch.zeros(*shapes[name]), requires_grad=False))


# ============================ THE 'independent' READOUT (copy of independent_readout.py) ============================
def _binary_option(text):
    return text.strip().lower().rstrip(".") in {"yes", "no"}


def _option_features(query, state, actions, first, bag, mean_query):
    """Each row describes one option. Contributions are independent of the other rows."""
    return torch.stack((actions @ state, first @ query, bag @ query,
                        first @ mean_query, bag @ mean_query,
                        actions @ (query - mean_query)), dim=1)


def _scores(features, options, weights):
    flags = torch.tensor([_binary_option(t) for t in options], device=features.device).long()
    return (features * weights[flags]).sum(1)


def _project(vectors, mean, projection):
    return nn.functional.normalize((vectors - mean) @ projection, dim=-1)


def _render_plain(kept):
    """A conversation as plain text. One message = just its text. Several = "role: text" blocks."""
    if len(kept) == 1:
        return kept[0]["content"]
    return "\n\n".join(f"{m['role']}: {m['content']}" for m in kept)


# ====================================== THE MODEL ======================================
class MiniCLMModel(Qwen3Model):
    def __init__(self, config):
        super().__init__(config)
        cfg = config.mini_clm
        dim, width = cfg["in_dim"], cfg["head_width"]
        self.heads = nn.ModuleDict({stage: MiniCLMHeadPair(dim, width) for stage in cfg["head_stages"]})
        self.centering = MiniCLMCentering(dim) if cfg["center"] else None
        self.readout = MiniCLMReadout(cfg["readout_shapes"]) if "independent" in cfg["stages"] else None
        # Qwen initializes before these modules exist. Set the precision policy once they are attached.
        self._keep_in_fp32_modules = [name for name in ("heads", "centering", "readout")
                                      if getattr(self, name) is not None]
        self._keep_in_fp32_modules_strict = self._keep_in_fp32_modules.copy()
        self._tok = None

    # ---------------------------------- tokenizer ----------------------------------
    def set_tokenizer(self, tokenizer):
        """Give the model its tokenizer (AutoTokenizer.from_pretrained(repo)). Returns the model."""
        self._tok = tokenizer
        return self

    def _tokenizer(self):
        if self._tok is None:
            path = getattr(self.config, "_name_or_path", "")
            if not path:
                raise ValueError("No tokenizer yet. Call model.set_tokenizer(AutoTokenizer.from_pretrained(repo)) first.")
            self._tok = AutoTokenizer.from_pretrained(path)
        return self._tok

    # ------------------------------ text -> token ids (the recipe) ------------------------------
    def _state_ids(self, tok, state):
        """A situation (text, or a list of {"role", "content"} messages) -> token ids, keeping the END of it."""
        cfg = self.config.mini_clm
        messages = [{"role": "user", "content": state}] if isinstance(state, str) else list(state)
        limit = cfg["max_state_tokens"]
        kept, chars = [], 0
        for msg in reversed(messages):
            kept.append(msg)
            chars += len(msg["content"])
            if chars > 8 * limit:
                break
        kept.reverse()
        ids = tok(_render_plain(kept) + cfg["state_suffix"], add_special_tokens=False)["input_ids"]
        return ids[-limit:]

    def _action_tokens(self, tok, text):
        """(token ids, number of leading prefix tokens to leave out of pooling) for one option."""
        cfg = self.config.mini_clm
        prefix = cfg["action_prefix"]
        ids = tok(prefix + (text or " "), add_special_tokens=False)["input_ids"][:cfg["max_action_tokens"]] or [tok.pad_token_id]
        skip = 0
        if cfg["skip_action_prefix"] and prefix:
            prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
            while skip < min(len(prefix_ids), len(ids)) and ids[skip] == prefix_ids[skip]:
                skip += 1
            skip = min(skip, len(ids) - 1)
        return ids, skip

    def _question_ids(self, tok, state):
        """Token ids for the 'independent' stage: the question inside Qwen's chat template."""
        cfg = self.config.mini_clm
        if not isinstance(state, str):
            state = _render_plain(list(state))
        messages = [{"role": "system", "content": cfg["readout_system_prompt"]},
                    {"role": "user", "content": state}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok(text, add_special_tokens=False)["input_ids"][-cfg["max_state_tokens"]:]

    # ------------------------------- token ids -> one vector each -------------------------------
    @torch.inference_mode()
    def _embed(self, tok, token_lists, pooling, skips=None, batch_size=8):
        """One unit-length vector per token list (float16, N x hidden). Same as clm.embed_all."""
        device = self.get_input_embeddings().weight.device
        skips = [0] * len(token_lists) if skips is None else skips
        order = np.argsort([-len(t) for t in token_lists])           # longest first
        out = torch.zeros((len(token_lists), self.config.hidden_size), dtype=torch.float16)

        def unit(v):
            return v / (v.norm(dim=-1, keepdim=True) + 1e-12)

        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            longest = max(len(token_lists[i]) for i in idx)
            ids = torch.full((len(idx), longest), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(idx), longest), dtype=torch.long)
            pool = torch.zeros((len(idx), longest), dtype=torch.float32)
            for row, i in enumerate(idx):
                t = token_lists[i]
                ids[row, longest - len(t):] = torch.tensor(t)        # pad on the LEFT so the last token is always real
                mask[row, longest - len(t):] = 1
                pool[row, longest - len(t) + min(skips[i], len(t) - 1):] = 1.0
            hidden = self(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).last_hidden_state.float()
            weights = pool.to(device).unsqueeze(-1)
            mean_vec = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            if pooling == "last":
                vec = hidden[:, -1]
            elif pooling == "mean":
                vec = mean_vec
            elif pooling == "mean+last":
                vec = unit(mean_vec) + unit(hidden[:, -1])
            else:
                raise ValueError(f"unknown pooling '{pooling}'")
            out[torch.from_numpy(idx)] = unit(vec).cpu().half()
        if not torch.isfinite(out.float()).all():
            raise RuntimeError("Got NaN/inf in the embeddings. Try a smaller batch_size or dtype=torch.float32.")
        return out

    def _center(self, raw, which):
        """(raw - saved average), back to unit length, rounded to float16 like the training vectors. which = "state"/"action"."""
        x = raw.float()
        if self.centering is None:
            return x
        mean = getattr(self.centering, f"{which}_mean").detach().float().cpu()
        x = x - mean
        x = x / (x.norm(dim=1, keepdim=True) + 1e-12)
        return x.half().float()

    def _state_vectors(self, tok, states, batch_size):
        cfg = self.config.mini_clm
        raw = self._embed(tok, [self._state_ids(tok, s) for s in states], cfg["state_pooling"], batch_size=batch_size)
        return self._center(raw, "state").to(self.get_input_embeddings().weight.device)

    def _action_vectors(self, tok, texts, batch_size):
        cfg = self.config.mini_clm
        encoded = [self._action_tokens(tok, t) for t in texts]
        raw = self._embed(tok, [ids for ids, _ in encoded], cfg["action_pooling"], [skip for _, skip in encoded], batch_size)
        return self._center(raw, "action").to(self.get_input_embeddings().weight.device)

    @staticmethod
    def _apply_head(head, x):
        return head(x.to(head.layer1.weight.dtype)).float()

    # ------------------------------- the 'independent' stage -------------------------------
    def _option_vectors(self, tok, texts):
        """First-token vector and average-token vector of every option, taken from Qwen's tied word-embedding table."""
        if not self.config.tie_word_embeddings:
            raise ValueError("The 'independent' stage requires tied input/output vocabulary weights")
        limit = self.config.mini_clm["max_action_tokens"]
        W = self.get_input_embeddings().weight
        prefix, content = [], []
        for text in texts:
            ids = tok(text.strip() or " ", add_special_tokens=False)["input_ids"][:limit]
            prefix.append(ids[0])
            content.append(ids)
        first = W[prefix].detach().float().cpu()
        pad = nn.utils.rnn.pad_sequence([torch.tensor(ids) for ids in content], batch_first=True)
        lengths = torch.tensor([len(s) for s in content])
        chunks = []
        for i in range(0, len(texts), 256):
            token_ids = pad[i:i + 256]
            n = lengths[i:i + 256]
            mask = torch.arange(token_ids.shape[1])[None, :] < n[:, None]
            token_vectors = W[token_ids.to(W.device)].float()
            chunks.append(((token_vectors * mask.to(W.device)[:, :, None]).sum(1) / n.to(W.device)[:, None]).cpu())
        return first, torch.cat(chunks)

    def _independent_logits(self, tok, states, texts, rows, S, A, batch_size):
        ro = {name: getattr(self.readout, name).detach().float().cpu() for name in MiniCLMReadout.NAMES}
        query = self._embed(tok, [self._question_ids(tok, s) for s in states], "last", batch_size=batch_size).float()
        first, bag = self._option_vectors(tok, texts)
        post = self.heads["post"]                                   # the 'independent' stage builds on the 'post' heads
        post_s = self._apply_head(post.state_head, S).cpu()
        post_a = self._apply_head(post.action_head, A).cpu()
        zs = _project(S.cpu(), ro["state_mean"], ro["state_proj"])
        za = _project(A.cpu(), ro["action_mean"], ro["action_proj"])
        logits = []
        for i, ids in enumerate(rows):
            f = _option_features(query[i], post_s[i], post_a[ids], first[ids], bag[ids], ro["mean_query"])
            f = torch.cat((f, (za[ids] @ zs[i])[:, None]), dim=1)
            logits.append(_scores(f, [texts[j] for j in ids], ro["weights"]))
        return logits

    # ------------------------------------- public API -------------------------------------
    @torch.inference_mode()
    def rank_many(self, states, options_list, stage=None, batch_size=8):
        """Score many situations at once. states[i] goes with options_list[i].

        Returns one list of probabilities per situation (each list adds up to 1).
        stage: one of config.mini_clm["stages"] (default: config.mini_clm["default_stage"]); "all" returns {stage: result}."""
        cfg = self.config.mini_clm
        tok = self._tokenizer()
        states = list(states)
        options_list = [list(o) for o in options_list]
        stage = stage or cfg["default_stage"]
        chosen = list(cfg["stages"]) if stage == "all" else [stage]
        for s in chosen:
            if s not in cfg["stages"]:
                raise ValueError(f"stage '{s}' is not in this model. Available: {cfg['stages']}")

        texts, index, rows = [], {}, []                              # every distinct option text is embedded once
        for options in options_list:
            r = []
            for option in options:
                if option not in index:
                    index[option] = len(texts)
                    texts.append(option)
                r.append(index[option])
            rows.append(r)

        S = self._state_vectors(tok, states, batch_size)
        A = self._action_vectors(tok, texts, batch_size)
        result = {}
        for s in chosen:
            if s == "independent":
                logits = self._independent_logits(tok, states, texts, rows, S, A, batch_size)
            else:
                pair = self.heads[s]
                scale = pair.log_scale.detach().float().exp().clamp(max=100.0)
                zs = self._apply_head(pair.state_head, S)
                za = self._apply_head(pair.action_head, A)
                logits = [scale * (za[r] @ zs[i]) for i, r in enumerate(rows)]
            result[s] = [l.softmax(-1).tolist() for l in logits]
        return result if stage == "all" else result[stage]

    def rank(self, state, options, stage=None, batch_size=8):
        """One situation, a list of options -> one probability per option (in the order given).

        stage=None uses the default stage; stage="all" returns {stage: probabilities} for every stage."""
        result = self.rank_many([state], [list(options)], stage, batch_size)
        if stage == "all":
            return {s: probs[0] for s, probs in result.items()}
        return result[0]
