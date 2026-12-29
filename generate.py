#!/usr/bin/env python
"""Generation study: build prompts, sample completions, tag them, plot.

Stages chain through plain files (prompts.jsonl -> generations.csv -> tagged.csv):

  python generate.py prompts --gold ts_heldout.jsonl --out prompts.jsonl
  python generate.py sample  --models <run-or-final-dir> ... --prompts prompts.jsonl \
                             --out-csv generations.csv [--temps 0 0.6 1.0] [--seeds 5]
  python generate.py tag     --in-csv generations.csv --out-csv tagged.csv [--full] [--runs-nopropn]
  python generate.py validate --gold gold_tokens.jsonl [-n 200]
  python generate.py plots   --tagged tagged.csv [--nopropn-runs runs.csv] --out-dir out/

`tag`, `validate` need the TongueSwitcher rule-based tagger (Sterner & Teufel):
clone https://github.com/igorsterner/TongueSwitcher and set TONGUESWITCHER_SRC to
its src/ directory. Validation vs the gold TS held-out: 97.2% token agreement.

Switch counting (documented in the paper appendix): PRIMARY counts only tokens with
an alphabetic character (smoothing paints punctuation/digits with a language);
SECONDARY (`*_nopropn`) additionally excludes PROPN tokens. The multiword-switch
metric is a >=2-word minority-language run among a completion's lexical words.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import types
from pathlib import Path

# --------------------------------------------------------------------------- #
# prompts: cut gold-tagged tweets after the k-th switch                         #
# --------------------------------------------------------------------------- #

NO_SPACE_BEFORE = {".", ",", "!", "?", ":", ";", ")", "]", "}", "%", "…", "'s", "n't", "'"}
NO_SPACE_AFTER = {"(", "[", "{", "#", "@"}


def detok(tokens):
    out = ""
    for i, t in enumerate(tokens):
        if i == 0 or t in NO_SPACE_BEFORE or (out and out[-1] in NO_SPACE_AFTER):
            out += t
        else:
            out += " " + t
    return out


def switch_positions(tags):
    pos, prev = [], None
    for i, t in enumerate(tags):
        if t in ("D", "E"):
            if prev is not None and t != prev:
                pos.append(i)
            prev = t
    return pos


def _gold_tokens(tw):
    """Gold rows carry either explicit `tokens` or `text` + `token_spans`."""
    if "tokens" in tw:
        return tw["tokens"]
    return [tw["text"][a:b] for a, b in tw["token_spans"]]


def cmd_prompts(args):
    """TS sets: for k in {1..4}, up to `--per-set` tweets whose gold tags contain exactly k
    D<->E switch points inside a 10-32-token prompt prefix; the prefix is cut >=2 lexical
    words after the k-th switch (before the (k+1)-th) and the tweet must continue past the
    cut. Plus an optional made-up clause-switching set from a CSV with a `prompt` column."""
    import random
    import pandas as pd

    rng = random.Random(args.seed)
    tweets = [json.loads(l) for l in open(args.gold)]
    rng.shuffle(tweets)
    rows = []
    for k in (1, 2, 3, 4):
        picked = 0
        for ti, tw in enumerate(tweets):
            if picked >= args.per_set:
                break
            toks, tags = _gold_tokens(tw), tw["tags"]
            sw = switch_positions(tags)
            if len(sw) < k:
                continue
            kth = sw[k - 1]
            # cut >=2 lexical words after the k-th switch, before the (k+1)-th switch
            lex_after, cut = 0, None
            limit = sw[k] if len(sw) > k else len(toks)
            for j in range(kth, limit):
                if tags[j] in ("D", "E"):
                    lex_after += 1
                if lex_after >= 2 and j + 1 < len(toks):
                    cut = j + 1
                    break
            if cut is None or not (10 <= cut <= 32) or len(toks) - cut < 4:
                continue
            if switch_positions(tags[:cut]) != sw[:k]:
                continue
            rows.append(dict(set=f"ts{k}sw", prompt_id=picked, prompt=detok(toks[:cut]),
                             k_prompt_switches=k, source_idx=ti))
            picked += 1
        print(f"ts{k}sw: {picked} prompts")

    if args.clauseswitch_csv and Path(args.clauseswitch_csv).exists():
        cs = pd.read_csv(args.clauseswitch_csv)
        for i, p in enumerate(sorted(cs.prompt.unique())):
            rows.append(dict(set="clauseswitch_madeup", prompt_id=i, prompt=p,
                             k_prompt_switches=None, source_idx=-1))
        print(f"clauseswitch_madeup: {cs.prompt.nunique()} prompts")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {args.out} ({len(rows)} prompts)")


# --------------------------------------------------------------------------- #
# sample: temperature-sweep completions                                        #
# --------------------------------------------------------------------------- #

def _resolve_final(path: str) -> tuple[str, str]:
    """Accept a run dir (containing models_packed/*/final) or a final/ dir itself.
    Returns (run_name, final_dir)."""
    p = Path(path)
    if (p / "config.json").exists():
        run = p.parent.parent.parent.name if p.name == "final" else p.name
        return run, str(p)
    finals = glob.glob(str(p / "models_packed" / "*" / "final"))
    if not finals:
        raise SystemExit(f"no final model under {path}")
    return p.name, finals[0]


def cmd_sample(args):
    """Sample `--max-new`-token completions for every (model, temperature, seed, prompt).
    T=0 is greedy; T>0 is pure temperature sampling (no top-k/top-p truncation). The seed
    is set once per (model, temp, seed) before iterating prompt batches, so completions
    depend on --batch; keep it fixed within a sweep."""
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    models = [_resolve_final(m) for m in args.models]
    labels = args.labels or [run for run, _ in models]
    if len(labels) != len(models):
        raise SystemExit("--labels must match --models")
    prompts = [json.loads(l) for l in open(args.prompts)]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}; {len(models)} models x {len(args.temps)} temps x "
          f"{len(prompts)} prompts x {args.seeds} seeds", flush=True)

    rows = []
    for (run, final), label in zip(models, labels):
        tok = AutoTokenizer.from_pretrained(final)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(final).to(device).eval()
        for temp in args.temps:
            for seed in range(args.seeds):
                torch.manual_seed(10000 + 137 * seed)
                for s in range(0, len(prompts), args.batch):
                    batch = prompts[s:s + args.batch]
                    enc = tok([p["prompt"] for p in batch], return_tensors="pt", padding=True).to(device)
                    with torch.no_grad():
                        gen = model.generate(
                            **enc, max_new_tokens=args.max_new,
                            do_sample=temp > 0, temperature=max(temp, 1e-6) if temp > 0 else None,
                            top_k=0 if temp > 0 else None, top_p=None,
                            pad_token_id=tok.pad_token_id)
                    comps = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    for p, c in zip(batch, comps):
                        row = dict(run=run, model=label, set=p["set"], prompt_id=p["prompt_id"],
                                   k_prompt_switches=p.get("k_prompt_switches"),
                                   temp=temp, seed=seed, completion=c)
                        if args.keep_prompt:
                            row["prompt"] = p["prompt"]
                        rows.append(row)
            print(f"{label}: T={temp} done ({len(rows)} total)", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"wrote {args.out_csv} ({len(rows)} rows)", flush=True)


# --------------------------------------------------------------------------- #
# TongueSwitcher tagger driver (external repo, read-only library)              #
# --------------------------------------------------------------------------- #

def _setup_imports():
    repo_src = Path(os.environ.get("TONGUESWITCHER_SRC", ""))
    if not str(repo_src):
        raise SystemExit("Set TONGUESWITCHER_SRC to the TongueSwitcher src/ directory "
                         "(clone https://github.com/igorsterner/TongueSwitcher)")
    try:
        import _jsonnet  # noqa
    except ImportError:
        import _gojsonnet as _gj
        m = types.ModuleType("_jsonnet")
        m.evaluate_file = _gj.evaluate_file
        m.evaluate_snippet = _gj.evaluate_snippet
        sys.modules["_jsonnet"] = m
    try:
        import tokenizations  # noqa  (pytokenizations: no py3.12 wheel)
    except ImportError:
        # Only TongueSwitcher's own eval/classifier modules use it; they are pulled in by
        # the package's import-everything __init__ but never called on our tagging path.
        m = types.ModuleType("tokenizations")
        def _unavailable(*a, **k):
            raise ImportError("pytokenizations is not installed (only needed for "
                              "TongueSwitcher's own evaluation scripts)")
        m.get_alignments = _unavailable
        sys.modules["tokenizations"] = m
    os.chdir(repo_src)                 # relative ../data resource paths
    sys.path.insert(0, str(repo_src))


def build_tagger(reset=None):
    import _jsonnet
    from easydict import EasyDict
    from data_loader_manager.data_loader_tongueswitcher import DataLoaderCS
    from tongueswitcher.tweet_level_processor import TongueSwitcher
    cfg = EasyDict(json.loads(_jsonnet.evaluate_file("../configs/tongueswitcher_detection.jsonnet")))
    os.makedirs("../data/cache", exist_ok=True)
    # First run compiles the wordlists (~2 min) and pickles them to ../data/cache/;
    # afterwards reuse the cache (reset=False) so subsequent runs load in ~1s.
    if reset is None:
        reset = not (os.path.isfile("../data/cache/dictionaries.pkl") and
                     os.path.isfile("../data/cache/affixes.pkl"))
    cfg.args = EasyDict({"reset_dictionaries": reset})
    dl = DataLoaderCS(cfg)
    dl.data = EasyDict()
    dl.LoadDictionaries(cfg.data_loader.dataset_modules.module_dict["LoadDictionaries"])
    return TongueSwitcher(cfg, dl)


def tag_texts(tagger, texts, batch=64):
    from flair.data import Sentence
    out = []
    for s in range(0, len(texts), batch):
        sents = [Sentence(t if isinstance(t, str) and t.strip() else ".") for t in texts[s:s + batch]]
        tagger.flair_tagger.predict(sents, mini_batch_size=batch, verbose=False)
        for sent in sents:
            words = [{"token": tok.text, "lan": "U", "pos": tok.get_label("upos").value}
                     for tok in sent]
            full = tagger.tongueswitcher_detect(words)
            out.append(([w["token"] for w in full], [w["lan"] for w in full],
                        [w.get("pos", "X") for w in full]))
        print(f"  {min(s + batch, len(texts))}/{len(texts)}", flush=True)
    return out


def _runs(seq):
    runs = []
    for t in seq:
        if not runs or runs[-1] != t:
            runs.append(t)
    return runs


def _has_alpha(t):
    return any(c.isalpha() for c in t)


def summarize(tags, tokens=None, poses=None):
    tokens = tokens if tokens is not None else [""] * len(tags)
    poses = poses if poses is not None else ["X"] * len(tags)
    # V2 primary: alphabetic tokens only (smoothing paints punctuation with a language)
    lex = [t for t, tok in zip(tags, tokens) if t in ("D", "E") and _has_alpha(tok)]
    runs = _runs(lex)
    sw = max(0, len(runs) - 1)
    # V3 secondary: additionally exclude PROPN tokens
    lex3 = [t for t, tok, p in zip(tags, tokens, poses)
            if t in ("D", "E") and _has_alpha(tok) and p != "PROPN"]
    sw3 = max(0, len(_runs(lex3)) - 1)
    # minority-run structure: majority language of the completion's lexical words, and the
    # longest consecutive run of the OTHER language. run>=2 separates deliberate multi-word
    # switches from single-word loanword/insertion tags.
    nD = sum(1 for t in lex if t == "D")
    maj = "D" if nD >= len(lex) - nD else "E"
    max_run = cur = n_runs = 0
    first_min_pos = -1
    for i, t in enumerate(lex):
        if t != maj:
            if cur == 0:
                n_runs += 1
                if first_min_pos < 0:
                    first_min_pos = i
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 0
    return {"ts_pattern": "->".join(runs), "ts_switches": sw,
            "ts_mixed": int("D" in lex and "E" in lex),
            "ts_n_D": tags.count("D"), "ts_n_E": tags.count("E"),
            "ts_n_M": tags.count("M"), "ts_n_U": tags.count("U"),
            "ts_switch_rate_100w": round(100.0 * sw / max(len(lex), 1), 3),
            "ts_switches_nopropn": sw3,
            "ts_switch_rate_100w_nopropn": round(100.0 * sw3 / max(len(lex3), 1), 3),
            "ts_majority": maj, "ts_max_minority_run": max_run,
            "ts_n_minority_runs": n_runs, "ts_first_minority_pos": first_min_pos}


def run_stats_nopropn(tags, tokens, poses):
    lex = [t for t, tok, p in zip(tags, tokens, poses)
           if t in ("D", "E") and _has_alpha(tok) and p != "PROPN"]
    nD = sum(1 for t in lex if t == "D")
    maj = "D" if nD >= len(lex) - nD else "E"
    max_run = cur = n_runs = 0
    for t in lex:
        if t != maj:
            if cur == 0:
                n_runs += 1
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 0
    return maj, max_run, n_runs


def cmd_tag(args):
    """Tag completions with the TongueSwitcher pipeline. Default: summary columns only.
    --full also stores per-token arrays (ts_tokens/ts_tags). --runs-nopropn adds the
    PROPN-excluded minority-run columns used by the multiword-switch metric."""
    import pandas as pd

    out_csv = Path(args.out_csv).resolve()
    in_csv = Path(args.in_csv).resolve()
    _setup_imports()                     # chdir's into the TongueSwitcher repo
    tagger = build_tagger()
    df = pd.read_csv(in_csv)
    res = tag_texts(tagger, df["completion"].astype(str).tolist(), batch=args.batch)
    if args.full:
        df["ts_tokens"] = [json.dumps(t, ensure_ascii=False) for t, _, _ in res]
        df["ts_tags"] = [json.dumps(g, ensure_ascii=False) for _, g, _ in res]
    summ = pd.DataFrame([summarize(g, t, p) for t, g, p in res])
    for c in summ.columns:
        df[c] = summ[c].values
    if args.runs_nopropn:
        stats = [run_stats_nopropn(g, t, p) for t, g, p in res]
        df["ts_majority_np"] = [s[0] for s in stats]
        df["ts_max_minority_run_np"] = [s[1] for s in stats]
        df["ts_n_minority_runs_np"] = [s[2] for s in stats]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(df)} rows, mean rate "
          f"{df.ts_switch_rate_100w.mean():.2f}/100w)", flush=True)


def cmd_validate(args):
    """Tag gold TS sentences (gold tokenization) -> per-token D/E agreement + confusion +
    per-language P/R/F1. Reproduces the paper's 97.2% agreement figure."""
    import itertools

    gold_path = Path(args.gold).resolve()
    _setup_imports()
    tagger = build_tagger()

    def _parse_list(v):
        return v if isinstance(v, list) else json.loads(v.replace("'", '"'))

    rows = []
    with open(gold_path) as f:
        for line in itertools.islice(f, args.n if args.n > 0 else None):
            r = json.loads(line)
            toks = _gold_tokens(r)
            tags = _parse_list(r["tags"])
            punct = r.get("punct")
            punct = _parse_list(punct) if punct is not None else [False] * len(toks)
            if toks and tags and len(toks) == len(tags):
                rows.append((toks, tags, punct))
    from flair.data import Sentence
    sents = [Sentence(list(toks), use_tokenizer=False) for toks, _, _ in rows]
    tagger.flair_tagger.predict(sents, mini_batch_size=64, verbose=False)

    agree = tot = 0
    conf = {}
    for (toks, gold, punct), sent in zip(rows, sents):
        pos = [t.get_label("upos").value for t in sent]
        words = [{"token": toks[i], "lan": "U", "pos": pos[i] if i < len(pos) else "X"}
                 for i in range(len(toks))]
        pred = [w["lan"] for w in tagger.tongueswitcher_detect(words)]
        for i, (g, p) in enumerate(zip(gold, pred)):
            if g not in ("D", "E"):
                continue
            if i < len(punct) and punct[i]:   # official protocol excludes punctuation
                continue
            tot += 1
            conf[(g, p)] = conf.get((g, p), 0) + 1
            if p == g:
                agree += 1
    print(f"sentences={len(rows)}  lexical gold tokens={tot}  "
          f"agreement={agree/max(tot,1):.4f}", flush=True)
    print("confusion (gold -> pred):")
    for (g, p), c in sorted(conf.items()):
        print(f"  {g} -> {p}: {c}  ({c/max(tot,1)*100:.1f}%)")
    for lg in ("D", "E"):
        tp = conf.get((lg, lg), 0)
        fp = sum(c for (g, p), c in conf.items() if p == lg and g != lg)
        fn = sum(c for (g, p), c in conf.items() if g == lg and p != lg)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        print(f"  {lg}: P={prec:.4f} R={rec:.4f} F1={f1:.4f} (support={tp+fn})")


# --------------------------------------------------------------------------- #
# plots: multiword-switch (>=2-word minority run) figures                      #
# --------------------------------------------------------------------------- #

def cmd_plots(args):
    """gen_grid_mw: (N,D) map of multiword-switch share (T=0.6, TS prompts);
    gen_inout_violin: multiword share by input-prompt switch count. If --nopropn-runs is
    given, uses the PROPN-excluded run metric; otherwise falls back to
    ts_max_minority_run (includes proper nouns)."""
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    LAB = {"t11": "11M", "t22": "22M", "gpt2sL4": "52M", "gpt2sL12": "108M",
           "gpt2mL16": "232M", "gpt2lL24": "511M", "gpt2xlL25": "817M"}
    NTOT = {"11M": 10.84e6, "22M": 22.2e6, "52M": 51.4e6, "108M": 108.1e6,
            "232M": 232.3e6, "511M": 510.7e6, "817M": 816.5e6}
    DMAP = {"D0p5B": .5e9, "D1B": 1e9, "D2p74B": 2.74e9, "D5p5B": 5.5e9,
            "D11B": 11e9, "D24B": 24e9, "D52B": 52e9}
    ORDER = ["11M", "22M", "52M", "108M", "232M", "511M", "817M"]
    CB = plt.get_cmap("viridis")(np.linspace(0.05, 0.9, len(ORDER)))
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "legend.fontsize": 8.5,
                         "xtick.labelsize": 9.5, "ytick.labelsize": 9.5})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    KEYS = ["run", "set", "prompt_id", "temp", "seed"]
    d = pd.read_csv(args.tagged, usecols=KEYS + ["ts_max_minority_run"], low_memory=False)
    if args.nopropn_runs and Path(args.nopropn_runs).exists():
        npd = pd.read_csv(args.nopropn_runs, usecols=KEYS + ["ts_max_minority_run_np"], low_memory=False)
        d = d.merge(npd, on=KEYS, how="left")
        d["mw"] = (d.ts_max_minority_run_np >= 2).astype(float)
        src = "nopropn"
    else:
        d["mw"] = (d.ts_max_minority_run >= 2).astype(float)
        src = "incl-propn"
    print("multiword source:", src)
    d["size"] = d["run"].str.extract(r"sw7_([a-z0-9L]+)_D")[0].map(LAB)
    d["D"] = d["run"].str.extract(r"_(D[0-9p]+B)")[0].map(DMAP)
    t6 = d[(d.temp == 0.6) & d["set"].str.startswith("ts")].copy()

    # single-panel (N, D) map of multiword share
    cells = t6.groupby(["size", "D"])["mw"].mean().reset_index()
    cells["lN"] = np.log10(cells["size"].map(NTOT))
    cells["lD"] = np.log10(cells.D)
    fig, ax = plt.subplots(figsize=(4.6, 3.7))
    z = cells.mw.to_numpy(float) * 100
    tri = Triangulation(cells.lN.to_numpy(), cells.lD.to_numpy())
    cf = ax.tricontourf(tri, z, levels=12, cmap="viridis", alpha=.9)
    fig.colorbar(cf, ax=ax, fraction=.046, pad=.04, label="% of completions")
    ax.scatter(cells.lN, cells.lD, s=10, color="k", alpha=.75, zorder=3)
    ax.set_xticks(sorted(cells.lN.unique()))
    ax.set_xticklabels(ORDER, rotation=45)
    ax.set_yticks(sorted(cells.lD.unique()))
    ax.set_yticklabels([f"{v/1e9:g}B" for v in sorted(cells.D.unique())])
    ax.set_xlabel("$N$ (parameters)")
    ax.set_ylabel("$D$ (tokens)")
    ax.set_title("Completions with a $\\geq$2-word switch")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"gen_grid_mw.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote gen_grid_mw")

    # violin: multiword share by input-prompt switch count
    t6["n_in"] = t6["set"].str.extract(r"ts(\d)sw")[0].astype(int)
    per = t6.groupby(["n_in", "size", "run", "seed"])["mw"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    data = [per[per.n_in == k]["mw"].to_numpy() * 100 for k in (1, 2, 3, 4)]
    vp = ax.violinplot(data, positions=[1, 2, 3, 4], widths=0.8, showmedians=True,
                       showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor("0.82")
        b.set_alpha(.8)
    vp["cmedians"].set_color("0.25")
    rng = np.random.default_rng(0)
    for c, sz in zip(CB, ORDER):
        sub = per[per["size"] == sz]
        ax.scatter(sub.n_in + rng.uniform(-0.22, 0.22, len(sub)), sub.mw * 100,
                   s=7, color=c, alpha=.65, label=sz, zorder=3, edgecolors="none")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("switches in input prompt")
    ax.set_ylabel("% completions with $\\geq$2-word switch")
    ax.grid(alpha=.3, axis="y")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.17),
              handletextpad=0.1, columnspacing=0.8, markerscale=1.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"gen_inout_violin.{ext}", dpi=200, bbox_inches="tight")
    print("wrote gen_inout_violin")


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prompts", help="build prompt sets from gold-tagged tweets")
    p.add_argument("--gold", required=True, help="gold TS held-out jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--per-set", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--clauseswitch-csv", default=None, help="optional made-up prompts CSV (column `prompt`)")
    p.set_defaults(func=cmd_prompts)

    p = sub.add_parser("sample", help="temperature-sweep completions")
    p.add_argument("--models", nargs="+", required=True, help="run dirs or final/ dirs")
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--temps", nargs="+", type=float,
                   default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--max-new", type=int, default=48)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--keep-prompt", action="store_true", help="store the prompt text in each row")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("tag", help="TongueSwitcher-tag completions (needs TONGUESWITCHER_SRC)")
    p.add_argument("--in-csv", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--full", action="store_true", help="also store per-token arrays")
    p.add_argument("--runs-nopropn", action="store_true", help="add PROPN-excluded minority-run columns")
    p.set_defaults(func=cmd_tag)

    p = sub.add_parser("validate", help="tagger vs gold agreement (needs TONGUESWITCHER_SRC)")
    p.add_argument("--gold", required=True)
    p.add_argument("-n", type=int, default=0, help="limit sentences (0 = all)")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("plots", help="multiword-switch figures from a tagged sweep CSV")
    p.add_argument("--tagged", required=True)
    p.add_argument("--nopropn-runs", default=None)
    p.add_argument("--out-dir", default="out")
    p.set_defaults(func=cmd_plots)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
