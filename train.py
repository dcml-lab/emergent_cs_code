#!/usr/bin/env python
"""Tokenizer -> packed blocks -> GPT-2 training, as three subcommands.

  python train.py tokenizer --out-dir tok/ --soloweb-eng en.jsonl --soloweb-deu de.jsonl \
                            --tongueswitcher ts.jsonl --denglisch dgl.jsonl
  python train.py pack      --splits-dir splits/ --tokenizer-dir tok/ --out-dir packed/
  python train.py train     --packed-dir packed/bl --tokenizer-dir tok/ --output-dir run/ \
                            --eval-jsonl mono_en.jsonl mono_de.jsonl dgl.jsonl ts.jsonl \
                            --eval-name monoweb_eng monoweb_deu denglisch_manual tongueswitcher \
                            --train-condition bl --dynamics-csv run/dynamics.csv \
                            --n-layer 4 [--max-steps N | --token-budget fixed --fixed-tokens 2740000000]

`train` scores Switch BPB / mono BPB / ACS during training at log-spaced steps
(the dynamics CSV behind the paper's training curves) via switch_bpb.py in this
directory. If --max-steps is omitted, it is computed from a token budget:
  --token-budget fixed      : --fixed-tokens total training tokens
  --token-budget chinchilla : --chinchilla-mult (default 20) x total parameters
  --token-budget epochs     : --epochs passes over the packed pool
Milestone checkpoints at k*N tokens (k in 1,2,4,5,20/3,10,20,40,80) are saved
automatically when a budget is used, unless --checkpoint-step is given explicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


# =========================================================================== #
# tokenizer                                                                    #
# =========================================================================== #

def _stream(path, outp, skip, char_budget):
    n_lines = n_chars = 0
    with open(path) as r, open(outp, "w") as w:
        for i, line in enumerate(r):
            if i < skip:
                continue
            try:
                t = json.loads(line).get("text", "")
            except Exception:
                continue
            if not t:
                continue
            w.write(t.replace("\n", " ") + "\n")
            n_lines += 1
            n_chars += len(t)
            if n_chars >= char_budget:
                break
    return n_lines, n_chars


def cmd_tokenizer(a):
    """Joint 30k byte-level BPE over SoloWeb-EN, SoloWeb-DE, leak-free TongueSwitcher,
    and Denglisch. SoloWeb sources skip the first --skip-docs docs (held-out).
    Special tokens: <s> <pad> </s> <unk> <mask> (ids 0-4). The BPE is trained with
    add_prefix_space=False; the saved Hugging Face wrapper pins True."""
    import shutil
    import tempfile
    from tokenizers import ByteLevelBPETokenizer
    from transformers import GPT2TokenizerFast

    os.makedirs(a.out_dir, exist_ok=True)
    prov = {"vocab_size": a.vocab_size, "char_budget_per_source": a.char_budget, "sources": {}}
    txt_files = []
    tmpdir = tempfile.mkdtemp(prefix="swtok_", dir=a.out_dir)
    sources = [
        ("soloweb_eng", a.soloweb_eng, a.skip_docs),
        ("soloweb_deu", a.soloweb_deu, a.skip_docs),
        ("tongueswitcher", a.tongueswitcher, 0),
        ("denglisch", a.denglisch, 0),
    ]
    for name, path, skip in sources:
        outp = os.path.join(tmpdir, f"{name}.txt")
        n_lines, n_chars = _stream(path, outp, skip, a.char_budget)
        prov["sources"][name] = {"lines": n_lines, "chars": n_chars}
        txt_files.append(outp)
        print(f"{name}: {n_lines:,} lines, {n_chars:,} chars", flush=True)
        if n_lines == 0:
            raise SystemExit(f"tokenizer source '{name}' ({path}) yielded 0 lines — "
                             f"empty/missing corpus file; refusing to train a tokenizer on it")

    tok = ByteLevelBPETokenizer(add_prefix_space=False)
    tok.train(files=txt_files, vocab_size=a.vocab_size, min_frequency=2,
              special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    tok.save_model(a.out_dir)

    hf = GPT2TokenizerFast(
        vocab_file=f"{a.out_dir}/vocab.json", merges_file=f"{a.out_dir}/merges.txt",
        bos_token="<s>", eos_token="</s>", unk_token="<unk>",
        pad_token="<pad>", mask_token="<mask>", add_prefix_space=True,
    )
    hf.save_pretrained(a.out_dir)
    with open(f"{a.out_dir}/train_sources.json", "w") as f:
        json.dump(prov, f, indent=1)
    shutil.rmtree(tmpdir)
    print(f"saved tokenizer to {a.out_dir} (vocab {hf.vocab_size})")
    # loud sanity checks: a silently undersized vocab (truncated source) or a broken
    # roundtrip poisons every downstream run, so fail here instead
    if hf.vocab_size < 0.9 * a.vocab_size:
        raise SystemExit(f"tokenizer sanity check FAILED: vocab has {hf.vocab_size} entries, "
                         f"requested {a.vocab_size}; a training source is probably empty or "
                         f"truncated (see {a.out_dir}/train_sources.json for per-source counts)")
    s = "Ich dachte, Tiktok is my place, aber naja."
    rt = hf.decode(hf(s)["input_ids"])
    # the wrapper pins add_prefix_space=True, so decode carries one leading space
    if rt.lstrip(" ") != s:
        raise SystemExit(f"tokenizer sanity check FAILED: encode->decode roundtrip mismatch: {rt!r}")
    print("sanity: True |", len(hf(s)["input_ids"]), "tokens")


# =========================================================================== #
# pack                                                                         #
# =========================================================================== #

def complete_metadata(path: Path) -> dict | None:
    import numpy as np
    meta_path = path / "metadata.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return None
    block_file = Path(meta.get("block_file", ""))
    packed_tokens = int(meta.get("packed_tokens") or 0)
    if not block_file.exists() or packed_tokens <= 0:
        return None
    expected_bytes = packed_tokens * np.dtype(np.uint16).itemsize
    if block_file.stat().st_size != expected_bytes:
        return None
    return meta


def iter_jsonl_texts(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get("text", "")).strip()
            if text:
                yield text, row


def flush_blocks(out_handle, carry: list, block_size: int):
    import numpy as np
    n_blocks = len(carry) // block_size
    if n_blocks <= 0:
        return 0, 0
    n_tokens = n_blocks * block_size
    arr = np.asarray(carry[:n_tokens], dtype=np.uint16)
    arr.tofile(out_handle)
    del carry[:n_tokens]
    return n_blocks, n_tokens


def pack_condition(condition_dir: Path, out_dir: Path, tokenizer, block_size: int,
                   batch_size: int, log_every: int) -> dict:
    import numpy as np
    condition = condition_dir.name
    train_paths = sorted(condition_dir.glob("train_*.jsonl"))
    if not train_paths:
        raise ValueError(f"No train_*.jsonl files in {condition_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = out_dir / "train_blocks_u16.bin"
    eos = tokenizer.eos_token or ""
    max_id = len(tokenizer) - 1
    if max_id > np.iinfo(np.uint16).max:
        raise ValueError(f"Tokenizer too large for uint16: max id {max_id}")

    start = time.time()
    carry: list = []
    rows = source_tokens = chars = bytes_ = model_tokens = blocks = 0
    batch_texts: list = []
    input_files = []

    with out_bin.open("wb") as out_handle:
        for path in train_paths:
            file_rows = file_source_tokens = 0
            input_files.append(str(path))
            for text, row in iter_jsonl_texts(path):
                batch_texts.append(text + eos)
                rows += 1
                file_rows += 1
                n_source = int(row.get("num_tokens") or len(text.split()))
                source_tokens += n_source
                file_source_tokens += n_source
                chars += len(text)
                bytes_ += len(text.encode("utf-8"))
                if len(batch_texts) >= batch_size:
                    encoded = tokenizer(batch_texts, add_special_tokens=False, padding=False, truncation=False)
                    for ids in encoded["input_ids"]:
                        model_tokens += len(ids)
                        carry.extend(ids)
                    n_blocks, _ = flush_blocks(out_handle, carry, block_size)
                    blocks += n_blocks
                    batch_texts.clear()
                if log_every and rows % log_every == 0:
                    elapsed = max(time.time() - start, 1e-6)
                    print(json.dumps({"condition": condition, "rows": rows,
                                      "source_tokens": source_tokens, "model_tokens": model_tokens,
                                      "blocks": blocks, "rows_per_sec": rows / elapsed}), flush=True)
            print(json.dumps({"condition": condition, "finished_input": str(path),
                              "file_rows": file_rows, "file_source_tokens": file_source_tokens}), flush=True)
        if batch_texts:
            encoded = tokenizer(batch_texts, add_special_tokens=False, padding=False, truncation=False)
            for ids in encoded["input_ids"]:
                model_tokens += len(ids)
                carry.extend(ids)
            n_blocks, _ = flush_blocks(out_handle, carry, block_size)
            blocks += n_blocks
            batch_texts.clear()

    meta = {
        "condition": condition,
        "input_files": input_files,
        "block_file": str(out_bin),
        "dtype": "uint16",
        "block_size": block_size,
        "rows": rows,
        "source_tokens": source_tokens,
        "chars": chars,
        "bytes": bytes_,
        "model_tokens_with_eos": model_tokens,
        "packed_blocks": blocks,
        "packed_tokens": blocks * block_size,
        "dropped_remainder_tokens": len(carry),
        "tokenizer_vocab_size": len(tokenizer),
        "elapsed_sec": time.time() - start,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"done_condition": condition, **meta}), flush=True)
    return meta


def cmd_pack(args):
    """Pretokenize raw JSONL splits (one subdir per condition, train_*.jsonl inside)
    into packed uint16 token blocks consumed by `train`."""
    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained(str(args.tokenizer_dir), add_prefix_space=True)
    selected = set(args.condition or [])
    condition_dirs = sorted(path for path in args.splits_dir.iterdir() if path.is_dir())
    if selected:
        condition_dirs = [path for path in condition_dirs if path.name in selected]
    if not condition_dirs:
        raise SystemExit("No condition directories selected")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_meta = []
    start = time.time()
    for condition_dir in condition_dirs:
        condition_out = args.out_dir / condition_dir.name
        if args.skip_existing:
            meta = complete_metadata(condition_out)
            if meta is not None:
                print(json.dumps({"skip_existing_condition": condition_dir.name,
                                  "metadata": str(condition_out / "metadata.json")}), flush=True)
                all_meta.append(meta)
                continue
        all_meta.append(pack_condition(condition_dir, condition_out, tokenizer,
                                       args.block_size, args.batch_size, args.log_every))
    manifest = {
        "splits_dir": str(args.splits_dir),
        "tokenizer_dir": str(args.tokenizer_dir),
        "out_dir": str(args.out_dir),
        "block_size": args.block_size,
        "conditions": all_meta,
        "elapsed_sec": time.time() - start,
    }
    (args.out_dir / "packed_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"done": str(args.out_dir), "conditions": len(all_meta),
                      "elapsed_sec": manifest["elapsed_sec"]}), flush=True)


# =========================================================================== #
# train                                                                        #
# =========================================================================== #

def count_params(vocab_size: int, block_size: int, n_embd: int, n_layer: int, n_head: int) -> int:
    from transformers import GPT2Config, GPT2LMHeadModel
    cfg = GPT2Config(vocab_size=vocab_size, n_positions=block_size, n_ctx=block_size,
                     n_embd=n_embd, n_layer=n_layer, n_head=n_head)
    return sum(p.numel() for p in GPT2LMHeadModel(cfg).parameters())


def plan_steps(packed_tokens: int, nparams: int, batch: int, block: int, grad: int,
               budget: str, fixed_tokens: int, epochs: float, mult: float, world: int = 1):
    """Token budget -> (max_steps, milestone checkpoint steps, target_tokens).
    Milestones at k*N tokens, k in {1,2,4,5,20/3,10,20,40,80} (the paper's
    token-multiple checkpoint grid)."""
    if budget == "chinchilla":
        target = int(mult * nparams)
    elif budget == "fixed":
        target = int(fixed_tokens)
    else:
        target = int(packed_tokens * epochs)
    # the HF Trainer consumes batch*block*grad tokens per step on EACH of the `world`
    # DDP ranks; planning with world=1 on a multi-GPU run overshoots the budget world-fold
    per_step = batch * block * grad * world
    max_steps = max(1, math.ceil(target / per_step))
    milestones = [1, 2, 4, 5, 20 / 3.0, 10, 20, 40, 80]
    ck = sorted(set(min(max_steps, max(1, int(round(k * nparams / per_step))))
                    for k in milestones if k * nparams <= target * 1.001))
    return max_steps, ck, target


def cmd_train(args):
    import numpy as np
    import torch
    import torch.distributed as dist
    import wandb
    from torch.utils.data import Dataset
    from transformers import (GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast, Trainer,
                              TrainerCallback, TrainingArguments, set_seed)
    from switch_bpb import read_jsonl, score_rows, load_acs_pairs, score_acs

    def _is_main_process() -> bool:
        return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0

    def _barrier() -> None:
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    def _unwrap(model):
        # under DDP the Trainer passes a DistributedDataParallel wrapper; score the raw module so
        # the forward does NOT trigger DDP's gradient-sync hooks (which would deadlock without a
        # backward).
        return model.module if hasattr(model, "module") else model

    class PackedBlockDataset(Dataset):
        def __init__(self, bin_path: Path, block_size: int, start_block: int = 0,
                     n_blocks: int = 0, block_indices=None) -> None:
            self.bin_path = Path(bin_path)
            self.block_size = int(block_size)
            self.start_block = int(start_block)
            self.block_indices = block_indices
            self.n_blocks = len(block_indices) if block_indices is not None else int(n_blocks)
            self._data = None

        def __len__(self) -> int:
            return self.n_blocks

        @property
        def data(self):
            if self._data is None:
                self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
            return self._data

        def __getitem__(self, idx: int):
            if idx < 0 or idx >= self.n_blocks:
                raise IndexError(idx)
            block_idx = int(self.block_indices[idx]) if self.block_indices is not None else self.start_block + idx
            start = block_idx * self.block_size
            arr = np.asarray(self.data[start: start + self.block_size], dtype=np.int64)
            input_ids = torch.from_numpy(arr.copy())
            return {"input_ids": input_ids, "labels": input_ids.clone(),
                    "attention_mask": torch.ones_like(input_ids)}

        def __getstate__(self):
            state = self.__dict__.copy()
            state["_data"] = None
            return state

    class DynamicsScorer(TrainerCallback):
        def __init__(self, tokenizer, eval_rows, out_csv: Path, condition: str, max_length: int,
                     score_points: int, max_steps: int, acs_pairs=None, acs_batch_size: int = 64,
                     acs_max_length: int = 256) -> None:
            self.tokenizer = tokenizer
            self.eval_rows = eval_rows
            self.out_csv = out_csv
            self.condition = condition
            self.max_length = max_length
            self.max_steps = max_steps
            self.acs_pairs = acs_pairs
            self.acs_batch_size = acs_batch_size
            self.acs_max_length = acs_max_length
            # LOG-spaced eval points from 1..max_steps (step 0 handled separately in
            # on_train_begin), so the fast early dynamics are well resolved with few points.
            n = max(1, score_points)
            pts = np.unique(np.geomspace(1, max(1, max_steps), n).round().astype(int))
            self.targets = sorted(set(int(x) for x in pts if 1 <= x <= max_steps) | {max_steps})
            self._idx = 0
            self.rows = []

        def _score(self, model, step: int) -> None:
            # DDP-safe: only rank 0 runs the eval forward (on the unwrapped module); other ranks
            # wait at the barrier. Params are identical across ranks under DDP.
            if not _is_main_process():
                _barrier()
                return
            model = _unwrap(model)
            device = next(model.parameters()).device
            was_training = model.training
            model.eval()
            metrics_by_name = {}
            for name, rows in self.eval_rows.items():
                metrics_by_name[name] = score_rows(model, self.tokenizer, rows, device, self.max_length)
            # ACS minimal-pairs: NEVER lets a scoring failure kill training — keys stay present
            # (None) so the csv header is stable.
            acs = {"acs_acc_raw": None, "acs_acc_bpb": None, "acs_margin_bpb": None, "acs_n_pairs": None}
            if self.acs_pairs:
                try:
                    acs = score_acs(model, self.tokenizer, self.acs_pairs, device,
                                    self.acs_max_length, self.acs_batch_size)
                except Exception as exc:  # noqa: BLE001
                    print(f"ACS_SCORING_WARNING step={step}: {exc}", flush=True)
            if was_training:
                model.train()

            # Monolingual dense eval = held-out mono corpora (same distribution as training), so
            # base = their average is the headline non-switch baseline. Every CS corpus
            # (denglisch = gold labels, tongueswitcher = auto labels) gets prefixed columns.
            eng = metrics_by_name["monoweb_eng"]["total_bpb"]
            deu = metrics_by_name["monoweb_deu"]["total_bpb"]
            base = (eng + deu) / 2 if eng is not None and deu is not None else None
            row = {
                "train_condition": self.condition,
                "step": step,
                "epoch_fraction": step / self.max_steps if self.max_steps else None,
                "monoweb_eng_overall_bpb": eng,
                "monoweb_deu_overall_bpb": deu,
                "monoweb_avg_bpb": base,
            }
            for cs_name in [n for n in metrics_by_name if not n.startswith("monoweb")]:
                m = metrics_by_name[cs_name]
                sp = m.get("switch_token_span_bpb")
                pt = m.get("switch_point_bpb")
                ns = m.get("no_switch_span_bpb")
                row[f"{cs_name}_overall_bpb"] = m.get("total_bpb")
                row[f"{cs_name}_switch_token_span_bpb"] = sp
                row[f"{cs_name}_switch_point_bpb"] = pt
                row[f"{cs_name}_nonswitch_bpb"] = ns
                row[f"{cs_name}_switch_excess_within_bpb"] = (sp - ns) if sp is not None and ns is not None else None
                row[f"{cs_name}_E_to_D_switch_token_span_bpb"] = m.get("E_to_D_switch_token_span_bpb")
                row[f"{cs_name}_D_to_E_switch_token_span_bpb"] = m.get("D_to_E_switch_token_span_bpb")
                row[f"{cs_name}_E_to_D_switch_point_bpb"] = m.get("E_to_D_switch_point_bpb")
                row[f"{cs_name}_D_to_E_switch_point_bpb"] = m.get("D_to_E_switch_point_bpb")
                row[f"{cs_name}_switch_excess_bpb"] = (sp - base) if sp is not None and base is not None else None
                row[f"{cs_name}_switch_point_excess_bpb"] = (pt - base) if pt is not None and base is not None else None
                row[f"{cs_name}_n_switch_words"] = m.get("n_switch_words")
                row[f"{cs_name}_n_switch_points"] = m.get("n_switch_points")
            # convenience aliases: "headline" = the gold Denglisch corpus
            row["switch_excess_bpb"] = row.get("denglisch_manual_switch_excess_bpb")
            row["switch_point_excess_bpb"] = row.get("denglisch_manual_switch_point_excess_bpb")
            row.update(acs)
            if wandb.run is not None:
                wandb.log(row, step=step)
            self.rows.append(row)
            self.out_csv.parent.mkdir(parents=True, exist_ok=True)
            with self.out_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
                writer.writeheader()
                writer.writerows(self.rows)
            print(json.dumps(row), flush=True)
            _barrier()   # rank 0 finishes writing; other ranks resume together

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            # step-0 eval: the random-init baseline.
            if model is not None:
                self._score(model, 0)
            return control

        def on_step_end(self, args, state, control, model=None, **kwargs):
            if model is None:
                return control
            while self._idx < len(self.targets) and state.global_step >= self.targets[self._idx]:
                self._score(model, state.global_step)
                self._idx += 1
            return control

    class EvalLossIncreaseWarning(TrainerCallback):
        def __init__(self, threshold: float, metric: str = "eval_loss") -> None:
            self.threshold = float(threshold)
            self.metric = metric
            self.previous = None

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if self.threshold <= 0 or not metrics or self.metric not in metrics:
                return control
            current = float(metrics[self.metric])
            if self.previous is not None:
                delta = current - self.previous
                if delta > self.threshold:
                    warning = {"step": int(state.global_step), "metric": self.metric,
                               "previous": self.previous, "current": current,
                               "delta": delta, "threshold": self.threshold}
                    print("EVAL_LOSS_INCREASE_WARNING " + json.dumps(warning), flush=True)
                    if wandb.run is not None:
                        wandb.log({f"warning/{self.metric}_increase": delta,
                                   f"warning/{self.metric}": current}, step=state.global_step)
            self.previous = current
            return control

    class ExactStepCheckpoint(TrainerCallback):
        def __init__(self, output_dir: Path, tokenizer, checkpoint_steps) -> None:
            self.output_dir = Path(output_dir)
            self.tokenizer = tokenizer
            self.checkpoint_steps = set(int(step) for step in checkpoint_steps if int(step) > 0)
            self.saved = set()

        def on_step_end(self, args, state, control, model=None, **kwargs):
            if model is None:
                return control
            step = int(state.global_step)
            if step in self.checkpoint_steps and step not in self.saved:
                if _is_main_process():   # DDP-safe: only rank 0 writes (unwrapped module)
                    checkpoint_dir = self.output_dir / f"checkpoint-step-{step}"
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    _unwrap(model).save_pretrained(checkpoint_dir)
                    self.tokenizer.save_pretrained(checkpoint_dir)
                    print(json.dumps({"saved_exact_checkpoint": str(checkpoint_dir), "step": step}), flush=True)
                self.saved.add(step)
                _barrier()
            return control

    args_ = args
    if args_.output_dir.exists() and any(args_.output_dir.iterdir()) and not (args_.overwrite or args_.allow_resume):
        raise SystemExit(f"Refusing to overwrite non-empty output dir: {args_.output_dir}")
    args_.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args_.seed)

    meta_path = args_.packed_dir / "metadata.json"
    meta = json.loads(meta_path.read_text())
    block_size = int(meta["block_size"])
    total_blocks = int(meta["packed_blocks"])
    if total_blocks < 2:
        raise SystemExit(f"Not enough packed blocks in {args_.packed_dir}")

    tokenizer = GPT2TokenizerFast.from_pretrained(str(args_.tokenizer_dir), add_prefix_space=True)

    # --max-steps wins; otherwise compute it (and milestone checkpoints) from the token budget.
    max_steps = args_.max_steps
    checkpoint_steps = list(args_.checkpoint_step)
    if max_steps is None:
        nparams = count_params(len(tokenizer), block_size, args_.n_embd, args_.n_layer, args_.n_head)
        max_steps, auto_ck, target = plan_steps(
            int(meta["packed_tokens"]), nparams, args_.batch_size, block_size, args_.grad_accum,
            args_.token_budget, args_.fixed_tokens, args_.epochs, args_.chinchilla_mult,
            world=int(os.environ.get("WORLD_SIZE", "1")))
        if not checkpoint_steps:
            checkpoint_steps = auto_ck
        print(json.dumps({"planned_max_steps": max_steps, "target_tokens": target,
                          "n_params": nparams, "checkpoint_steps": checkpoint_steps}), flush=True)
    eval_steps = args_.eval_steps if args_.eval_steps else max(1, max_steps // args_.score_points)

    # HF eval_loss held-out split: 1% of the packed data — a genuine held-out signal
    # (overfitting check + independent perplexity).
    split_block = max(1, int(0.99 * total_blocks))
    if split_block >= total_blocks:
        split_block = total_blocks - 1
    n_eval = total_blocks - split_block
    eval_cap = args_.eval_max_blocks if args_.eval_max_blocks > 0 else n_eval
    if args_.random_packed_split:
        rng = np.random.default_rng(args_.seed)
        indices = rng.permutation(total_blocks)
        train_ds = PackedBlockDataset(Path(meta["block_file"]), block_size, block_indices=indices[:split_block])
        eval_ds = PackedBlockDataset(Path(meta["block_file"]), block_size,
                                     block_indices=indices[split_block:split_block + eval_cap])
    else:
        train_ds = PackedBlockDataset(Path(meta["block_file"]), block_size, 0, split_block)
        eval_ds = PackedBlockDataset(Path(meta["block_file"]), block_size, split_block, min(n_eval, eval_cap))

    if args_.report_to == "wandb":
        if args_.wandb_project:
            os.environ["WANDB_PROJECT"] = args_.wandb_project
        if args_.wandb_entity:
            os.environ["WANDB_ENTITY"] = args_.wandb_entity
        if args_.wandb_group:
            os.environ["WANDB_RUN_GROUP"] = args_.wandb_group

    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=block_size,
        n_ctx=block_size,
        n_embd=args_.n_embd,
        n_layer=args_.n_layer,
        n_head=args_.n_head,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = GPT2LMHeadModel(config)
    # Cap only the large monolingual sets (BPB over a few hundred docs is already very stable);
    # always use the FULL code-switch corpus (switch events are the scarce, noisy signal).
    eval_rows = {name: read_jsonl(path, args_.dense_eval_limit if name.startswith("monoweb") else 0)
                 for name, path in zip(args_.eval_name, args_.eval_jsonl)}

    train_args = TrainingArguments(
        output_dir=str(args_.output_dir),
        overwrite_output_dir=args_.overwrite,
        max_steps=max_steps,
        seed=args_.seed,        # drives weight init AND the train dataloader shuffle order
        data_seed=args_.seed,   # explicit: same global pool, different shuffle order per seed
        per_device_train_batch_size=args_.batch_size,
        per_device_eval_batch_size=args_.batch_size,
        gradient_accumulation_steps=args_.grad_accum,
        learning_rate=args_.learning_rate,
        warmup_steps=max(10, max_steps // 20),
        weight_decay=0.01,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy=("steps" if args_.save_checkpoints else "no"),
        save_steps=args_.save_steps,
        save_total_limit=1,
        logging_steps=args_.logging_steps,
        report_to=args_.report_to,
        run_name=args_.wandb_run_name or args_.output_dir.name,
        bf16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    callbacks = []
    acs_pairs = None
    if not args_.no_acs and not args_.no_dynamics and args_.acs_pairs_csv:
        try:
            acs_pairs = load_acs_pairs(args_.acs_pairs_csv, args_.acs_limit)
            print(f"ACS: {len(acs_pairs)} minimal pairs from {args_.acs_pairs_csv}", flush=True)
        except Exception as exc:  # missing csv must never block training
            print(f"ACS_LOAD_WARNING: {exc} — ACS scoring disabled for this run", flush=True)
    if not args_.no_dynamics:
        callbacks.append(DynamicsScorer(
            tokenizer, eval_rows, args_.dynamics_csv, args_.train_condition,
            block_size, args_.score_points, max_steps,
            acs_pairs=acs_pairs, acs_batch_size=args_.acs_batch_size,
            acs_max_length=args_.acs_max_length,
        ))
    callbacks.append(EvalLossIncreaseWarning(args_.eval_loss_warning_threshold, args_.eval_loss_warning_metric))
    if checkpoint_steps:
        callbacks.append(ExactStepCheckpoint(args_.output_dir, tokenizer, checkpoint_steps))

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        callbacks=callbacks,
    )
    import glob as _glob
    # Resume ONLY from a valid HF Trainer checkpoint (has trainer_state.json), and ONLY when NOT
    # overwriting: with --overwrite (every fresh sweep run) a leftover checkpoint must NOT be
    # resumed — resuming re-runs the LR schedule from peak on an already-annealed model, stitching
    # two anneal cycles into one run. Use --allow-resume for a genuine requeue continuation.
    _resume = bool(args_.allow_resume and not args_.overwrite and args_.save_checkpoints
                   and _glob.glob(str(args_.output_dir / "checkpoint-*" / "trainer_state.json")))
    trainer.train(resume_from_checkpoint=_resume)
    metrics = trainer.evaluate()
    if metrics.get("eval_loss", 100) < 50:
        metrics["eval_ppl"] = math.exp(metrics["eval_loss"])
    metrics["packed_metadata"] = meta
    metrics["train_blocks"] = len(train_ds)
    metrics["eval_blocks"] = len(eval_ds)
    trainer.save_model(args_.output_dir / "final")
    tokenizer.save_pretrained(args_.output_dir / "final")
    (args_.output_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    fields = sorted({key for row in trainer.state.log_history for key in row})
    with (args_.output_dir / "log_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(trainer.state.log_history)
    (args_.output_dir / "run_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


# =========================================================================== #
# CLI                                                                          #
# =========================================================================== #

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("tokenizer", help="train the joint byte-level BPE")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--soloweb-eng", required=True)
    p.add_argument("--soloweb-deu", required=True)
    p.add_argument("--tongueswitcher", required=True)
    p.add_argument("--denglisch", required=True)
    p.add_argument("--char-budget", type=int, default=400_000_000)
    p.add_argument("--vocab-size", type=int, default=30000)
    p.add_argument("--skip-docs", type=int, default=6000)
    p.set_defaults(func=cmd_tokenizer)

    p = sub.add_parser("pack", help="pretokenize jsonl splits into packed uint16 blocks")
    p.add_argument("--splits-dir", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--condition", action="append", default=None)
    p.add_argument("--log-every", type=int, default=100_000)
    p.add_argument("--skip-existing", action="store_true")
    p.set_defaults(func=cmd_pack)

    p = sub.add_parser("train", help="train GPT-2 from packed blocks (with in-training Switch BPB)")
    p.add_argument("--packed-dir", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--eval-jsonl", type=Path, nargs="+", required=True,
                   help="monoweb_eng, monoweb_deu, then one or more CS corpora (denglisch, tongueswitcher)")
    p.add_argument("--eval-name", nargs="+", required=True)
    p.add_argument("--dense-eval-limit", type=int, default=0,
                   help="cap docs per mono eval set for the in-training dense curve (0=all)")
    p.add_argument("--train-condition", required=True)
    p.add_argument("--dynamics-csv", type=Path, required=True)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--max-steps", type=int, default=None,
                   help="explicit step count; omit to compute from --token-budget")
    p.add_argument("--token-budget", choices=["fixed", "chinchilla", "epochs"], default="fixed")
    p.add_argument("--fixed-tokens", type=int, default=0)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--chinchilla-mult", type=float, default=20.0)
    p.add_argument("--save-steps", type=int, default=0)
    p.add_argument("--checkpoint-step", type=int, action="append", default=[])
    p.add_argument("--eval-steps", type=int, default=0,
                   help="HF eval_loss cadence (0 = max_steps // score-points)")
    p.add_argument("--score-points", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--n-layer", type=int, required=True)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--n-embd", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=5e-4)
    p.add_argument("--logging-steps", type=int, default=100)
    p.add_argument("--report-to", default="none", choices=["none", "wandb"])
    p.add_argument("--wandb-project", default="")
    p.add_argument("--wandb-entity", default="")
    p.add_argument("--wandb-run-name", default="")
    p.add_argument("--wandb-group", default="")
    p.add_argument("--eval-loss-warning-threshold", type=float, default=0.05)
    p.add_argument("--eval-loss-warning-metric", default="eval_loss")
    p.add_argument("--random-packed-split", action="store_true")
    p.add_argument("--allow-resume", action="store_true",
                   help="resume from an existing checkpoint (genuine requeue continuation)")
    p.add_argument("--eval-max-blocks", type=int, default=0,
                   help="optional hard cap on the HF eval_loss held-out split (0 = full 1%% split)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--save-checkpoints", action="store_true",
                   help="save resumable Trainer checkpoints (optimizer+scheduler+RNG) for long runs")
    p.add_argument("--no-dynamics", action="store_true",
                   help="skip the in-training dynamics scorer")
    p.add_argument("--acs-pairs-csv", type=Path,
                   default=Path(os.environ["ACS_PAIRS"]) if os.environ.get("ACS_PAIRS") else None,
                   help="ACS pairs CSV (rebuild with data.py acs). Or set ACS_PAIRS. Omit / --no-acs to skip.")
    p.add_argument("--no-acs", action="store_true", help="skip ACS scoring in the dynamics logs")
    p.add_argument("--acs-limit", type=int, default=0, help="cap pairs (0 = all)")
    p.add_argument("--acs-batch-size", type=int, default=64)
    p.add_argument("--acs-max-length", type=int, default=256)
    p.set_defaults(func=cmd_train)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
