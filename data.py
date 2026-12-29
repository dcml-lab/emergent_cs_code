#!/usr/bin/env python
"""Build the training data: FineWeb download -> LID clean -> held-out split -> pools,
plus the leak-free TongueSwitcher set and the ACS minimal-pair subset.

  python data.py download     --raw-root raw/ --manifest raw/download.tsv [--build-manifest] [--task K]
  python data.py clean        --out-root clean/ --manifest clean/manifest.tsv \
                              [--build-manifest --en-glob .. --de-glob ..] [--task K] [--reduce --concat]
  python data.py heldout      --clean-dir clean/ --out-dir heldout/ [--n 6000]
  python data.py pool         --run-dir run/ --condition bl --tokens-eng N --tokens-deu N \
                              [--tokens-cs N --tongueswitcher ts.jsonl] --tokenizer tok/ --clean-dir clean/
  python data.py pool         --rungs D0p5B:250000000 D1B:500000000 ... --out-root pools/ \
                              --tokenizer tok/ --clean-dir clean/     (nested 7x7 rungs)
  python data.py ts-leakfree  --ts ts.jsonl --acs-pairs acs.csv --out-train .. [--out-heldout .. --heldout-n 6000]
  python data.py ts-leakfree  --chunk-index --input leakfree.jsonl --tokenizer tok/ --chunk-id K --out-dir idx/
  python data.py acs          --out acs_pairs.csv       (gated HF dataset; accept terms first)
  python data.py denglisch    --csv Manu_corpus_collapsed.csv --out valid_denglisch_manual_cs.jsonl
  python data.py ts-ingest    --glob 'ts_release/*.jsonl' --out tongueswitcher.jsonl
  python data.py ts-eval      --in heldout_raw.jsonl --out valid_tongueswitcher_cs.jsonl

`download --build-manifest` records the HF dataset revision (commit sha) it resolved,
and every shard download is pinned to that revision — so a later rerun fetches the
same corpus snapshot the paper used. The stage workers (`download --task K`,
`clean --task K`, `ts-leakfree --chunk-index --chunk-id K`) are idempotent and meant
to run as cluster array tasks (see slurm/launch.py); with no --task they loop serially.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import time
from pathlib import Path


# =========================================================================== #
# download                                                                     #
# =========================================================================== #

def build_download_manifest(a):
    """One manifest line per shard: idx lang repo revision remote_path local_root.
    Defaults give ~40B raw tokens/lang so >=30B survives the strict LID clean:
    EN = HuggingFaceFW/fineweb sample/100BT (plain FineWeb, NOT edu);
    DE = HuggingFaceFW/fineweb-2 data/deu_Latn/train. First N shards (deterministic)."""
    from huggingface_hub import HfApi
    api = HfApi()
    os.makedirs(os.path.dirname(a.manifest), exist_ok=True)
    rows = []
    for lang, repo, prefix, n, root, rev in (
            ("en", a.en_repo, a.en_prefix, a.en_shards, f"{a.raw_root}/eng", a.en_revision),
            ("de", a.de_repo, a.de_prefix, a.de_shards, f"{a.raw_root}/deu", a.de_revision)):
        sha = api.repo_info(repo, repo_type="dataset", revision=rev).sha
        files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset", revision=sha)
                       if f.startswith(prefix) and f.endswith(".parquet"))[:n]
        print(f"{lang}: {repo}@{sha[:12]} '{prefix}' -> {len(files)} shards (requested {n})")
        for rp in files:
            rows.append((lang, repo, sha, rp, root))
    with open(a.manifest, "w") as w:
        for idx, r in enumerate(rows):
            w.write(f"{idx}\t" + "\t".join(r) + "\n")
    print(f"wrote {a.manifest}: {len(rows)} shards (revisions pinned)")


def download_shard(repo, revision, remote, local_root):
    """Idempotent: hf_hub_download resumes/caches and verifies the etag; skip if the
    target already exists at the expected size."""
    from huggingface_hub import HfApi, hf_hub_download
    dest = os.path.join(local_root, remote)
    if os.path.exists(dest):
        try:
            want = HfApi().get_paths_info(repo, [remote], repo_type="dataset", revision=revision)[0].size
            if want and os.path.getsize(dest) == want:
                print(f"[skip] {dest} ({want} bytes)")
                return
        except Exception:
            if os.path.getsize(dest) > 0:
                print(f"[skip?] {dest} exists ({os.path.getsize(dest)} bytes; size unverified)")
                return
    p = hf_hub_download(repo_id=repo, filename=remote, repo_type="dataset",
                        revision=revision, local_dir=local_root)
    print(f"[done] {p} ({os.path.getsize(p)} bytes)")


def _read_manifest(path):
    rows = []
    for line in open(path):
        parts = line.rstrip("\n").split("\t")
        rows.append(parts)
    return rows


def cmd_download(a):
    if a.build_manifest:
        build_download_manifest(a)
        return  # manifest only; rerun without --build-manifest (or with --task K) to fetch
    rows = _read_manifest(a.manifest)
    todo = rows if a.task is None else [rows[a.task]]
    for i, parts in enumerate(todo):
        if len(parts) == 6:
            _, lang, repo, rev, remote, root = parts
        else:  # legacy 5-column manifest without a pinned revision
            _, lang, repo, remote, root = parts
            rev = None
        print(f"[{i + 1}/{len(todo)}] {lang} {remote}", flush=True)
        download_shard(repo, rev, remote, root)


# =========================================================================== #
# clean                                                                        #
# =========================================================================== #

def build_clean_manifest(a):
    """One task per (shard, row-group chunk): idx lang fmt input start end out stats."""
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(a.manifest), exist_ok=True)
    rows = []
    globs = [("en", a.en_glob), ("de", a.de_glob)]
    if a.es_glob:
        globs.append(("es", a.es_glob))
    for lang, patt in globs:
        if not patt:
            continue
        files = sorted(glob.glob(patt))
        if not files:
            print(f"[warn] no files for {lang}: {patt}")
        for f in files:
            base = os.path.splitext(os.path.basename(f))[0]
            fmt = "parquet" if f.endswith(".parquet") else "jsonl"
            if fmt == "parquet":
                nrg = pq.ParquetFile(f).num_row_groups
                for c in range(math.ceil(nrg / a.chunk_rg)):
                    s, e = c * a.chunk_rg, min((c + 1) * a.chunk_rg, nrg)
                    rows.append((lang, fmt, f, s, e,
                                 f"{a.out_root}/chunks/{lang}/{base}.c{c:03d}.jsonl",
                                 f"{a.out_root}/stats/{lang}/{base}.c{c:03d}.json"))
            else:
                rows.append((lang, fmt, f, 0, -1,
                             f"{a.out_root}/chunks/{lang}/{base}.jsonl",
                             f"{a.out_root}/stats/{lang}/{base}.json"))
    with open(a.manifest, "w") as w:
        for idx, r in enumerate(rows):
            w.write(f"{idx}\t" + "\t".join(str(x) for x in r) + "\n")
    print(f"wrote {a.manifest}: {len(rows)} tasks, chunk_rg={a.chunk_rg}")


def clean_chunk(lang, fmt, inp, start, end, out, stats, minchars, conf, lid_model, nltk_data):
    """Sentence-level LID decontamination of ONE chunk: NLTK punkt segmentation, fastText
    lid.176 per sentence, DROP any document with >=1 off-language sentence (top-1 LID !=
    target at prob > conf, sentence >= minchars alnum chars) — the strict filter.
    Idempotent + atomic (OUT.tmp -> os.replace; marked-done stats short-circuit)."""
    import pyarrow.parquet as pq

    if os.path.exists(stats) and os.path.exists(out):
        try:
            if json.load(open(stats)).get("done"):
                print(f"[skip] {stats} already done")
                return
        except Exception:
            pass

    import nltk
    if nltk_data:
        nltk.data.path.insert(0, nltk_data)
    from nltk.tokenize import sent_tokenize
    import fasttext
    LID = fasttext.load_model(lid_model)
    NLLANG = {"de": "german", "en": "english", "es": "spanish"}[lang]
    TGT = f"__label__{lang}"

    def alnum(s):
        return sum(ch.isalnum() for ch in s)

    def records():
        if fmt == "parquet":
            pf = pq.ParquetFile(inp)
            e = pf.num_row_groups if end < 0 else end
            cols = [c for c in ("id", "text", "url", "dump", "date") if c in pf.schema_arrow.names]
            for rg in range(start, e):
                tb = pf.read_row_group(rg, columns=cols).to_pydict()
                for i in range(len(tb["text"])):
                    yield {c: tb[c][i] for c in cols}
        else:
            with open(inp) as fh:
                for ln, line in enumerate(fh):
                    if ln < start:
                        continue
                    if end >= 0 and ln >= end:
                        break
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    yield {"id": r.get("id") or r.get("doc_id"), "text": r.get("text", ""),
                           "url": r.get("url"), "dump": r.get("dump"), "date": r.get("date")}

    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs(os.path.dirname(stats), exist_ok=True)
    st = dict(docs_in=0, docs_kept=0, dropped_offlang=0, empty=0,
              words_in=0, words_kept=0, chars_in=0, chars_kept=0, sents=0, sents_scored=0)
    t0 = time.time()
    with open(out + ".tmp", "w") as w:
        for r in records():
            txt = r.get("text") or ""
            st["docs_in"] += 1
            w_ct = len(txt.split())
            c_ct = len(txt)
            st["words_in"] += w_ct
            st["chars_in"] += c_ct
            if not txt.strip():
                st["empty"] += 1
                continue
            off = False
            for s in sent_tokenize(txt, language=NLLANG):
                s = s.replace("\n", " ").strip()
                if not s:
                    continue
                st["sents"] += 1
                if alnum(s) < minchars:
                    continue
                labs, probs = LID.predict(s)
                if float(probs[0]) <= conf:
                    continue
                st["sents_scored"] += 1
                if labs[0] != TGT:
                    off = True
                    break
            if off:
                st["dropped_offlang"] += 1
                continue
            st["docs_kept"] += 1
            st["words_kept"] += w_ct
            st["chars_kept"] += c_ct
            w.write(json.dumps({"id": r.get("id"), "lang": lang, "text": txt,
                                "url": r.get("url"), "dump": r.get("dump"),
                                **({"date": str(r["date"])} if r.get("date") is not None else {})},
                               ensure_ascii=False) + "\n")
    os.replace(out + ".tmp", out)
    st.update(done=True, lang=lang, input=inp, start=start, end=end,
              minchars=minchars, conf=conf, elapsed_s=round(time.time() - t0, 1))
    with open(stats + ".tmp", "w") as f:
        json.dump(st, f)
    os.replace(stats + ".tmp", stats)
    print(f"[done] {inp}[{start}:{end}] kept {st['docs_kept']}/{st['docs_in']} "
          f"({100*st['docs_kept']/max(st['docs_in'],1):.1f}%) in {st['elapsed_s']}s")


BPE_RATIO = {"en": 1.452, "de": 1.629}   # measured sw_union word->token ratios on SoloWeb


def clean_reduce(a):
    """Aggregate per-chunk stats into MANIFEST.md (retention + token estimates) and, with
    --concat, concatenate chunks into fineweb_clean_{eng,deu,spa}_train.jsonl."""
    expected = {}
    for line in open(a.manifest):
        _, lang, fmt, f, s, e, out, stats = line.rstrip("\n").split("\t")
        expected[stats] = (lang, out)
    agg = {}
    missing = []
    done_chunks: dict = {}
    for stats, (lang, out) in expected.items():
        if not os.path.exists(stats):
            missing.append(stats)
            continue
        d = json.load(open(stats))
        if not d.get("done"):
            missing.append(stats)
            continue
        A = agg.setdefault(lang, dict(tasks=0, docs_in=0, docs_kept=0, dropped_offlang=0, empty=0,
                                      words_in=0, words_kept=0, chars_in=0, chars_kept=0,
                                      sents=0, sents_scored=0))
        A["tasks"] += 1
        for k in ("docs_in", "docs_kept", "dropped_offlang", "empty", "words_in", "words_kept",
                  "chars_in", "chars_kept", "sents", "sents_scored"):
            A[k] += d.get(k, 0)
        done_chunks.setdefault(lang, []).append(out)

    lines = ["# FineWeb LID-decontamination — result manifest", "",
             f"Params from chunks (strict: drop doc if >=1 off-language sentence). Missing/undone tasks: "
             f"**{len(missing)}** of {len(expected)}.", ""]
    lines += ["| lang | tasks | docs in | docs kept | retention | off-lang dropped | words kept | ~BPE tokens (est) | >=30B? |",
              "|---|---|---|---|---|---|---|---|---|"]
    for lang in sorted(agg):
        A = agg[lang]
        ret = 100 * A["docs_kept"] / max(A["docs_in"], 1)
        drop = 100 * A["dropped_offlang"] / max(A["docs_in"], 1)
        bpe = A["words_kept"] * BPE_RATIO.get(lang, 1.5)
        lines.append(f"| {lang} | {A['tasks']} | {A['docs_in']:,} | {A['docs_kept']:,} | {ret:.2f}% | "
                     f"{drop:.2f}% | {A['words_kept']:,} | {bpe/1e9:.2f}B | "
                     f"{'YES' if bpe >= 30e9 else 'NO ('+format(bpe/1e9,'.1f')+'B)'} |")
    lines += ["", "_BPE estimate = words_kept x sw_union ratio (en 1.452, de 1.629); exact count comes at "
              "tokenization time._"]
    md = a.out_root + "/MANIFEST.md"
    open(md, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {md}")
    if missing:
        print(f"[incomplete] {len(missing)} tasks not done; rerun the array (idempotent) before concat.")
        for m in missing[:5]:
            print("   missing:", m)
        return
    if a.concat:
        for lang, tag in (("en", "eng"), ("de", "deu"), ("es", "spa")):
            if lang not in done_chunks:
                continue
            dst = f"{a.out_root}/fineweb_clean_{tag}_train.jsonl"
            chunks = sorted(done_chunks[lang])
            print(f"concat {len(chunks)} {lang} chunks -> {dst}")
            with open(dst, "w") as w:
                for c in chunks:
                    with open(c) as r:
                        for line in r:
                            w.write(line)
        print("concat done.")


def cmd_clean(a):
    if a.build_manifest:
        build_clean_manifest(a)
        return
    if a.reduce:
        clean_reduce(a)
        return
    rows = _read_manifest(a.manifest)
    todo = rows if a.task is None else [rows[a.task]]
    for _, lang, fmt, inp, s, e, out, stats in todo:
        clean_chunk(lang, fmt, inp, int(s), int(e), out, stats,
                    a.minchars, a.conf, a.lid_model, a.nltk_data)


# =========================================================================== #
# heldout                                                                      #
# =========================================================================== #

def cmd_heldout(a):
    """Reserve the SoloWeb held-out eval split: the first N docs of each cleaned pool
    (train pools must skip these via --skip-docs N). Basenames stay valid_monoweb_*.jsonl
    because the trainer looks for those names."""
    os.makedirs(a.out_dir, exist_ok=True)
    for tag in ("eng", "deu"):
        src = f"{a.clean_dir}/fineweb_clean_{tag}_train.jsonl"
        dst = f"{a.out_dir}/valid_monoweb_{tag}.jsonl"
        n = 0
        with open(src) as r, open(dst + ".tmp", "w") as w:
            for line in r:
                d = json.loads(line)
                w.write(json.dumps({"text": d["text"], "lang": tag, "source": "soloweb"},
                                   ensure_ascii=False) + "\n")
                n += 1
                if n >= a.n:
                    break
        os.replace(dst + ".tmp", dst)
        print(f"{dst}: {n} docs")


# =========================================================================== #
# pool (exact token accounting)                                                #
# =========================================================================== #

def _truncate_to(tok, text, r):
    """Return (truncated_text, token_count<=r) cutting at the character offset of token r."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    while len(enc["input_ids"]) > r:
        text = text[:enc["offset_mapping"][r - 1][1]]
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return text, len(enc["input_ids"])


def _build_split(tok, src, outp, tgt, skip):
    """Stream docs from src into outp until exactly tgt tokens (packer accounting:
    len(BPE(text)) + 1 EOS per doc; the crossing doc is truncated at the exact boundary)."""
    if tgt <= 0:
        return {"target": tgt, "actual": 0, "docs": 0}
    n_tok = n_docs = 0
    t0 = time.time()
    done = False
    batch_lines: list = []
    batch_texts: list = []
    with open(src) as r, open(outp + ".tmp", "w") as w:
        def flush():
            nonlocal n_tok, n_docs, done
            if not batch_texts:
                return
            encs = tok(batch_texts, add_special_tokens=False)["input_ids"]
            for line, txt, e in zip(batch_lines, batch_texts, encs):
                if done:
                    break
                n = len(e) + 1                      # +1 = packer EOS per doc
                if n_tok + n < tgt:
                    w.write(line)
                    n_tok += n
                    n_docs += 1
                else:
                    rr = max(tgt - n_tok - 1, 1)
                    ttxt, tcnt = _truncate_to(tok, txt, rr)
                    w.write(json.dumps({"text": ttxt}, ensure_ascii=False) + "\n")
                    n_tok += tcnt + 1
                    n_docs += 1
                    done = True
            batch_lines.clear()
            batch_texts.clear()
        for i, line in enumerate(r):
            if i < skip:
                continue
            if done:
                break
            try:
                t = json.loads(line)["text"]
            except Exception:
                continue
            if not t:
                continue
            batch_lines.append(line)
            batch_texts.append(t)
            if len(batch_texts) >= 512:
                flush()
        flush()
    os.replace(outp + ".tmp", outp)
    print(f"  {os.path.basename(outp)}: {n_tok:,}/{tgt:,} tokens ({n_docs:,} docs, "
          f"{n_tok-tgt:+,}) {time.time()-t0:.0f}s", flush=True)
    return {"target": tgt, "actual": n_tok, "docs": n_docs}


def pool_run(a):
    """Generic pool for ONE run: per-language targets + optional leak-free TongueSwitcher
    prefix, cut at exact token boundaries. Writes <run>/data/splits/<cond>/train_*.jsonl."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    outd = os.path.join(a.run_dir, "data", "splits", a.condition)
    os.makedirs(outd, exist_ok=True)
    summary = {"tokenizer": a.tokenizer, "condition": a.condition}
    summary["eng"] = _build_split(tok, os.path.join(a.clean_dir, "fineweb_clean_eng_train.jsonl"),
                                  os.path.join(outd, "train_eng.jsonl"), a.tokens_eng, a.skip_docs)
    summary["deu"] = _build_split(tok, os.path.join(a.clean_dir, "fineweb_clean_deu_train.jsonl"),
                                  os.path.join(outd, "train_deu.jsonl"), a.tokens_deu, a.skip_docs)
    if a.tokens_cs > 0:
        if not a.tongueswitcher:
            raise SystemExit("--tongueswitcher is required when --tokens-cs > 0")
        summary["cs"] = _build_split(tok, a.tongueswitcher,
                                     os.path.join(outd, "train_cs.jsonl"), a.tokens_cs, 0)
    with open(os.path.join(a.run_dir, "data", "pool_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("done")


def pool_rungs(a):
    """Nested budget rungs (the 7x7 sweep pools): single streaming pass per language, each
    doc teed into every rung whose per-language target is not yet reached; the crossing doc
    is truncated at the exact token boundary, so rungs are nested prefixes by construction."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rungs = []
    for r in a.rungs:
        name, t = r.split(":")
        rungs.append((name, int(t)))
    rungs.sort(key=lambda x: x[1])          # smallest first
    summary = {"skip_docs": a.skip_docs, "tokenizer": a.tokenizer, "rungs": {}}
    RTGT = dict(rungs)

    for lang in ("eng", "deu"):
        src = f"{a.clean_dir}/fineweb_clean_{lang}_train.jsonl"
        outs, counts, docs = {}, {}, {}
        open_rungs = []
        for name, tgt in rungs:
            d = os.path.join(a.out_root, name, "data", "splits", "sw")
            os.makedirs(d, exist_ok=True)
            outs[name] = open(os.path.join(d, f"train_{lang}.jsonl"), "w")
            counts[name] = 0
            docs[name] = 0
            open_rungs.append(name)
        t0 = time.time()
        batch_lines: list = []
        batch_texts: list = []

        def flush():
            if not batch_texts:
                return
            encs = tok(batch_texts, add_special_tokens=False)["input_ids"]
            for line, txt, e in zip(batch_lines, batch_texts, encs):
                n = len(e) + 1                       # +1 = the packer's per-doc EOS token
                done = []
                for name in open_rungs:
                    remaining = RTGT[name] - counts[name]
                    if n < remaining:                # whole doc fits with room to spare
                        outs[name].write(line)
                        counts[name] += n
                        docs[name] += 1
                    else:                            # crossing doc: truncate to land exactly
                        r = max(remaining - 1, 1)    # tokens of text to keep (1 reserved for EOS)
                        ttxt, tcnt = _truncate_to(tok, txt, r)
                        outs[name].write(json.dumps({"text": ttxt}, ensure_ascii=False) + "\n")
                        counts[name] += tcnt + 1
                        docs[name] += 1
                        done.append(name)
                for name in done:
                    outs[name].close()
                    print(f"  [{lang}] rung {name} closed: {counts[name]:,} tokens "
                          f"({docs[name]:,} docs, {counts[name]-RTGT[name]:+,} vs target) "
                          f"{time.time()-t0:.0f}s", flush=True)
                    open_rungs.remove(name)
            batch_lines.clear()
            batch_texts.clear()

        with open(src) as fh:
            for i, line in enumerate(fh):
                if i < a.skip_docs:
                    continue
                if not open_rungs:
                    break
                try:
                    text = json.loads(line)["text"]
                except Exception:
                    continue
                batch_lines.append(line)
                batch_texts.append(text)
                if len(batch_texts) >= a.batch:
                    flush()
            flush()
        for name in open_rungs:   # source exhausted before target (shouldn't happen)
            outs[name].close()
            print(f"  [{lang}] WARNING rung {name} EXHAUSTED at {counts[name]:,} tokens", flush=True)
        summary["rungs"].setdefault(lang, {})
        for name, tgt in rungs:
            summary["rungs"][lang][name] = {"target": tgt, "actual": counts[name], "docs": docs[name]}

    with open(os.path.join(a.out_root, "soloweb_pool_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("wrote", os.path.join(a.out_root, "soloweb_pool_summary.json"))


def cmd_pool(a):
    if a.rungs:
        if not a.out_root:
            raise SystemExit("--rungs mode needs --out-root")
        pool_rungs(a)
    else:
        if not (a.run_dir and a.condition and a.tokens_eng is not None and a.tokens_deu is not None):
            raise SystemExit("per-run mode needs --run-dir --condition --tokens-eng --tokens-deu")
        pool_run(a)


# =========================================================================== #
# ts-leakfree (+ chunk index)                                                  #
# =========================================================================== #

def _norm(s: str) -> str:
    return " ".join(s.split())


def _row_text(row: dict) -> str:
    t = row.get("text")
    if t:
        return str(t)
    toks = row.get("tokens")
    if isinstance(toks, list):
        return " ".join(str(x) for x in toks)
    return ""


def ts_leakfree(a):
    """Drop TongueSwitcher documents whose text contains an ACS observed sentence (the
    anti-join that makes ACS scoring leak-safe), then optionally reserve the first
    --heldout-n leak-free docs as the gold eval split."""
    observed = []
    with open(a.acs_pairs, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            s = _norm(row.get("observed_sentence", ""))
            if s:
                observed.append(s)
    observed.sort(key=len, reverse=True)

    try:                     # Aho-Corasick when available: one pass instead of O(docs x patterns)
        import ahocorasick
        A = ahocorasick.Automaton()
        for i, s in enumerate(observed):
            A.add_word(s, i)
        A.make_automaton()
        def hit(text):
            return next(A.iter(text), None) is not None
    except ImportError:
        def hit(text):
            return any(obs in text for obs in observed)

    # streamed: the corpus can be tens of GB, so never hold it in memory
    n_in = n_ex = n_kept = held_n = 0
    held_max = a.heldout_n if (a.out_heldout and a.heldout_n > 0) else 0
    Path(a.out_train).parent.mkdir(parents=True, exist_ok=True)
    train_f = open(a.out_train, "w", encoding="utf-8")
    held_f = exc_f = None
    if held_max:
        Path(a.out_heldout).parent.mkdir(parents=True, exist_ok=True)
        held_f = open(a.out_heldout, "w", encoding="utf-8")
    if a.out_excluded:
        Path(a.out_excluded).parent.mkdir(parents=True, exist_ok=True)
        exc_f = open(a.out_excluded, "w", encoding="utf-8")
    with open(a.ts, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            text = _norm(_row_text(row))
            if not text:
                continue
            n_in += 1
            if hit(text):
                n_ex += 1
                if exc_f:
                    exc_f.write(line if line.endswith("\n") else line + "\n")
            else:
                if "text" not in row:
                    row["text"] = _row_text(row)
                out = json.dumps(row, ensure_ascii=False) + "\n"
                if n_kept < held_max:
                    held_f.write(out)
                    held_n += 1
                else:
                    train_f.write(out)
                n_kept += 1
    train_f.close()
    if held_f:
        held_f.close()
    if exc_f:
        exc_f.close()
    print(f"ts={n_in} excluded={n_ex} train={n_kept - held_n} heldout={held_n} "
          f"acs_observed={len(observed)}", flush=True)
    if n_ex < 1000:
        print("warning: exclusion count is far below the paper's 7,674 tweets; "
              "check that --ts text fields match ACS observed sentences", flush=True)


# ---- lexical D/E/U tagger (TongueSwitcher wordlists as data; used by chunk-index) ---- #

_CLEAN_RE = re.compile(r"[^A-Za-zÄÖÜäöüß'’.\-]")


class LexTagger:
    """Lexical D/E/U word tagger using TongueSwitcher wordlists as data (not their
    framework). Decision order mirrors their word_processor's lexical subset; misses go
    to U ("abstain"), which never creates a switch. Needs TONGUESWITCHER_ROOT."""

    def __init__(self, homograph_default="context"):
        RES = Path(os.environ.get("TONGUESWITCHER_ROOT", ""))
        WL = RES / "resources" / "wordlists_as_text_files"
        WD = RES / "data" / "wordlist_data"
        HOMO = RES / "data" / "interlingual_homographs" / "il_homograph_pos_tags.json"

        def load(p):
            return {w.strip().lower() for w in open(p, encoding="utf-8") if w.strip()}

        self.en = load(WL / "pure_english.txt")
        self.de = load(WL / "pure_german.txt") | load(WL / "big_german.txt")
        self.cs = self.en - self.de                      # English-only words
        self.en12 = load(WD / "two_letter_english_words.txt")
        self.de12 = load(WD / "two_letter_german_words.txt")
        homo = json.load(open(HOMO))
        self.homo_major = {}
        for w, posmap in homo.items():
            lans = list(posmap.values())
            self.homo_major[w] = max(set(lans), key=lans.count)
        self.homographs = set(homo.keys())
        self.homograph_default = homograph_default

    def tag_word(self, raw, prev_lang=None, split_hint=None):
        w = _CLEAN_RE.sub("", raw)
        if not w:
            return "U"
        wl = w.lower()
        if (wl in self.cs and len(w) > 2) or wl in self.en12:
            return "E"
        if wl in self.homographs:
            if self.homograph_default == "context" and split_hint in ("E", "D"):
                return split_hint
            if self.homograph_default == "prev" and prev_lang in ("E", "D"):
                return prev_lang
            return self.homo_major.get(wl, "D")
        if (wl in self.de and len(w) > 2) or wl in self.de12:
            return "D"
        if (wl in self.en and len(w) > 2) or wl in self.en12:
            return "E"
        if any(c in wl for c in "äöüß"):
            return "D"
        return "U"


def ts_chunk_index(a):
    """Contiguous chunks of the leak-free TS pool with EXACT counted quantities (BPE,
    per-language words/BPE, directional switch points and spans), so any CS-token budget
    maps to switch/language counts by cumsum lookup. One task per chunk; idempotent."""
    from transformers import AutoTokenizer
    out = os.path.join(a.out_dir, f"chunk_{a.chunk_id:04d}.json")
    if os.path.exists(out):
        print(f"[skip] {out}")
        return
    os.makedirs(a.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    tagger = LexTagger()
    lo, hi = a.chunk_id * a.chunk_docs, (a.chunk_id + 1) * a.chunk_docs

    st = dict(chunk_id=a.chunk_id, doc_lo=lo, doc_hi_excl=hi, docs=0, words=0,
              bpe_fulltext=0, bpe_words=0,
              D_words=0, E_words=0, U_words=0, D_bpe=0, E_bpe=0, U_bpe=0,
              sw_D2E=0, sw_E2D=0,
              span_D2E_words=0, span_D2E_bpe=0, span_E2D_words=0, span_E2D_bpe=0)
    t0 = time.time()
    texts_batch: list = []

    def flush_fulltext(batch):
        if not batch:
            return 0
        enc = tok(batch, add_special_tokens=False)["input_ids"]
        return sum(len(e) for e in enc)

    with open(a.input) as fh:
        for i, line in enumerate(fh):
            if i < lo:
                continue
            if i >= hi:
                break
            text = json.loads(line).get("text", "")
            if not text:
                continue
            st["docs"] += 1
            texts_batch.append(text)
            if len(texts_batch) >= 512:
                st["bpe_fulltext"] += flush_fulltext(texts_batch)
                texts_batch = []
            words = text.split()
            st["words"] += len(words)
            # per-word BPE with GPT2 leading-space convention (approximates in-context tokenization)
            encs = tok([" " + w for w in words], add_special_tokens=False)["input_ids"]
            lens = [len(e) for e in encs]
            st["bpe_words"] += sum(lens)
            prev = None          # previous LEXICAL language (D/E); U words never create switches
            run_dir = None       # direction of the current switched-into run, e.g. "D2E"
            for w, L in zip(words, lens):
                t = tagger.tag_word(w, prev_lang=prev)
                if t == "D":
                    st["D_words"] += 1
                    st["D_bpe"] += L
                elif t == "E":
                    st["E_words"] += 1
                    st["E_bpe"] += L
                else:
                    st["U_words"] += 1
                    st["U_bpe"] += L
                if t in ("D", "E"):
                    if prev is not None and t != prev:
                        run_dir = f"{prev}2{t}"
                        st[f"sw_{run_dir}"] += 1
                    if run_dir is not None and t == run_dir[-1]:
                        st[f"span_{run_dir}_words"] += 1
                        st[f"span_{run_dir}_bpe"] += L
                    elif run_dir is not None and t != run_dir[-1]:
                        run_dir = None
                    prev = t
    st["bpe_fulltext"] += flush_fulltext(texts_batch)
    st["elapsed_s"] = round(time.time() - t0, 1)
    with open(out + ".tmp", "w") as f:
        json.dump(st, f)
    os.replace(out + ".tmp", out)
    print(f"[done] chunk {a.chunk_id}: {st['docs']:,} docs, {st['bpe_fulltext']/1e6:.1f}M BPE, "
          f"D/E words {st['D_words']/1e6:.1f}M/{st['E_words']/1e6:.1f}M, "
          f"switches {st['sw_D2E']+st['sw_E2D']:,} in {st['elapsed_s']}s")


def cmd_ts_leakfree(a):
    if a.chunk_index:
        if a.chunk_id is None:
            raise SystemExit("--chunk-index needs --chunk-id")
        ts_chunk_index(a)
    else:
        if not (a.ts and a.acs_pairs and a.out_train):
            raise SystemExit("anti-join mode needs --ts --acs-pairs --out-train")
        ts_leakfree(a)


# =========================================================================== #
# acs                                                                          #
# =========================================================================== #

def cmd_acs(a):
    """Rebuild the leak-mitigated ACS German-English subset from the gated HF dataset
    (igorsterner/acs-benchmark; accept the terms first). Ships only the pair ids."""
    wanted = {line.strip() for line in Path(a.ids).read_text(encoding="utf-8").splitlines() if line.strip()}
    from datasets import get_dataset_split_names, load_dataset

    found: dict = {}
    for split in get_dataset_split_names(a.dataset, a.config):
        ds = load_dataset(a.dataset, a.config, split=split)
        for row in ds:
            rid = str(row.get("id", ""))
            if rid in wanted and rid not in found:
                found[rid] = {"id": rid, "split": split,
                              "observed_sentence": row.get("observed_sentence", ""),
                              "manipulated_sentence": row.get("manipulated_sentence", "")}
    missing = wanted - set(found)
    if missing:
        raise SystemExit(f"ACS download missing {len(missing)} of {len(wanted)} ids "
                         f"(e.g. {next(iter(missing))})")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "split", "observed_sentence", "manipulated_sentence"])
        w.writeheader()
        for rid in sorted(found):
            w.writerow(found[rid])
    print(f"wrote {len(found)} pairs to {a.out}")


# =========================================================================== #
# eval converters: Denglisch CSV / TongueSwitcher corpus -> switch_bpb JSONL   #
# =========================================================================== #

_ATTACH_L = set(".,):?!;}]%")  # attach to the previous token (no space before)
_ATTACH_R = set("([{#")        # attach to the next token (no space after)


def _detok(tokens):
    """Denglisch detokenizer. Verified to reproduce the paper's eval text and
    token_spans exactly on all 4,202 manual-corpus sentences."""
    text, spans = "", []
    for i, t in enumerate(tokens):
        if i > 0 and t not in _ATTACH_L and tokens[i - 1] not in _ATTACH_R:
            text += " "
        start = len(text)
        text += t
        spans.append([start, start + len(t)])
    return text, spans


def cmd_denglisch(a):
    """Denglisch manual corpus (HaifaCLG/Denglisch corpus/Manu_corpus_collapsed.csv,
    unzipped) -> the switch_bpb eval JSONL the paper scores as `denglisch_manual`.
    Keeps all sentences; tags are the corpus's collapsed tags (E/D/M/SE/SD/SO/O),
    of which switch_bpb treats E/D as lexical."""
    from collections import OrderedDict
    sents: "OrderedDict[tuple, list]" = OrderedDict()
    with open(a.csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sents.setdefault((row["sen_id"], row["sen_num"]), []).append(
                (row["token"], row["categ"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as out:
        for (sid, snum), tw in sents.items():
            toks = [t for t, _ in tw]
            text, spans = _detok(toks)
            out.write(json.dumps(
                {"text": text, "source": "Denglisch", "split": "manual",
                 "sen_id": sid, "sen_num": snum, "tokens": toks,
                 "tags": [c for _, c in tw], "token_spans": spans},
                ensure_ascii=False) + "\n")
    print(f"wrote {len(sents)} sentences to {a.out}")


def cmd_ts_ingest(a):
    """TongueSwitcher corpus release (Zenodo 10011601) month files -> one JSONL with
    stable ids. Rows ({text, date, annotation}) pass through untouched; each gets
    id <YYYY>_<MM>_<%06d> parsed from its file's name (fallback: the file stem)."""
    files = sorted(glob.glob(a.glob))
    if not files:
        raise SystemExit(f"no files match {a.glob}")
    month_re = re.compile(r"(20\d\d)[-_.](\d\d)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w", encoding="utf-8") as out:
        for fp in files:
            m = month_re.search(os.path.basename(fp))
            prefix = f"{m.group(1)}_{m.group(2)}" if m else Path(fp).stem
            with open(fp, encoding="utf-8") as fh:
                for i, line in enumerate(fh, 1):
                    row = json.loads(line)
                    row["id"] = f"{prefix}_{i:06d}"
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
    print(f"wrote {n} tweets from {len(files)} files to {a.out}")


def cmd_ts_eval(a):
    """Raw-schema TongueSwitcher rows ({text, annotation: [{token, lan, pos, ...}]},
    e.g. the --out-heldout of ts-leakfree) -> the switch_bpb eval JSONL: text is the
    space-joined token sequence, tags = per-word `lan`. By default `pos` is NOT
    emitted: with it, the scorer skips PUNCT words, but the paper's TongueSwitcher
    numbers count punctuation as D/E words. Pass --keep-pos to emit pos and get the
    punctuation-filtered variant."""
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.inp, encoding="utf-8") as fh, open(a.out, "w", encoding="utf-8") as out:
        for line in fh:
            row = json.loads(line)
            ann = row.get("annotation") or []
            text, spans = "", []
            for w in ann:
                t = w.get("token", "")
                if text:
                    text += " "
                start = len(text)
                text += t
                spans.append([start, start + len(t)])
            rec = {"id": row.get("id", f"doc_{n:06d}"), "text": text,
                   "tags": [w.get("lan", "") for w in ann], "token_spans": spans}
            if a.keep_pos:
                rec["pos"] = [w.get("pos", "") for w in ann]
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} docs to {a.out}")


# =========================================================================== #
# CLI                                                                          #
# =========================================================================== #

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download", help="FineWeb(-2) shards from the HF Hub (revision-pinned)")
    p.add_argument("--raw-root", default=os.environ.get("RAW_ROOT"))
    p.add_argument("--manifest", default=os.environ.get("DL_MANIFEST"))
    p.add_argument("--build-manifest", action="store_true")
    p.add_argument("--task", type=int, default=None, help="manifest row to download (array task)")
    p.add_argument("--en-repo", default=os.environ.get("EN_REPO", "HuggingFaceFW/fineweb"))
    p.add_argument("--en-prefix", default=os.environ.get("EN_PREFIX", "sample/100BT"))
    p.add_argument("--en-shards", type=int, default=int(os.environ.get("EN_SHARDS", "60")))
    p.add_argument("--en-revision", default=os.environ.get("EN_REVISION", "main"))
    p.add_argument("--de-repo", default=os.environ.get("DE_REPO", "HuggingFaceFW/fineweb-2"))
    p.add_argument("--de-prefix", default=os.environ.get("DE_PREFIX", "data/deu_Latn/train"))
    p.add_argument("--de-shards", type=int, default=int(os.environ.get("DE_SHARDS", "72")))
    p.add_argument("--de-revision", default=os.environ.get("DE_REVISION", "main"))
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("clean", help="sentence-level LID decontamination (the SoloWeb filter)")
    p.add_argument("--out-root", default=os.environ.get("OUT_ROOT"))
    p.add_argument("--manifest", default=os.environ.get("MANIFEST"))
    p.add_argument("--build-manifest", action="store_true")
    p.add_argument("--task", type=int, default=None, help="manifest row to clean (array task)")
    p.add_argument("--reduce", action="store_true", help="aggregate stats; with --concat also concatenate")
    p.add_argument("--concat", action="store_true")
    p.add_argument("--en-glob", default=os.environ.get("EN_GLOB"))
    p.add_argument("--de-glob", default=os.environ.get("DE_GLOB"))
    p.add_argument("--es-glob", default=os.environ.get("ES_GLOB"))
    p.add_argument("--chunk-rg", type=int, default=int(os.environ.get("CHUNK_RG", "120")))
    p.add_argument("--minchars", type=int, default=int(os.environ.get("MINCHARS", "25")))
    p.add_argument("--conf", type=float, default=float(os.environ.get("CONF", "0.50")))
    p.add_argument("--lid-model", default=os.environ.get("LID_MODEL"))
    p.add_argument("--nltk-data", default=os.environ.get("NLTK_DATA"))
    p.set_defaults(func=cmd_clean)

    p = sub.add_parser("heldout", help="reserve the first N cleaned docs per language as eval")
    p.add_argument("--clean-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n", type=int, default=6000)
    p.set_defaults(func=cmd_heldout)

    p = sub.add_parser("pool", help="exact-token training pools (per-run, or nested --rungs)")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--clean-dir", required=True)
    p.add_argument("--skip-docs", type=int, default=6000)
    p.add_argument("--run-dir")
    p.add_argument("--condition")
    p.add_argument("--tokens-eng", type=int)
    p.add_argument("--tokens-deu", type=int)
    p.add_argument("--tokens-cs", type=int, default=0)
    p.add_argument("--tongueswitcher", default="")
    p.add_argument("--rungs", nargs="+", default=None, help="name:tokens_per_language ...")
    p.add_argument("--out-root")
    p.add_argument("--batch", type=int, default=512)
    p.set_defaults(func=cmd_pool)

    p = sub.add_parser("ts-leakfree", help="TS minus ACS sentences (anti-join), or --chunk-index")
    p.add_argument("--ts", type=Path)
    p.add_argument("--acs-pairs", type=Path)
    p.add_argument("--out-train", type=Path)
    p.add_argument("--out-excluded", type=Path, default=None)
    p.add_argument("--out-heldout", type=Path, default=None)
    p.add_argument("--heldout-n", type=int, default=0)
    p.add_argument("--chunk-index", action="store_true")
    p.add_argument("--input")
    p.add_argument("--tokenizer")
    p.add_argument("--chunk-docs", type=int, default=500_000)
    p.add_argument("--chunk-id", type=int, default=None)
    p.add_argument("--out-dir")
    p.set_defaults(func=cmd_ts_leakfree)

    p = sub.add_parser("acs", help="rebuild the ACS minimal-pair subset (gated HF dataset)")
    p.add_argument("--ids", type=Path, default=Path(__file__).resolve().parent / "data" / "acs_pair_ids.txt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", default="igorsterner/acs-benchmark")
    p.add_argument("--config", default="de-en")
    p.set_defaults(func=cmd_acs)

    p = sub.add_parser("denglisch", help="Denglisch manual CSV -> switch_bpb eval JSONL")
    p.add_argument("--csv", type=Path, required=True,
                   help="corpus/Manu_corpus_collapsed.csv from HaifaCLG/Denglisch (unzipped)")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_denglisch)

    p = sub.add_parser("ts-ingest", help="TongueSwitcher Zenodo month files -> one JSONL with ids")
    p.add_argument("--glob", required=True, help="glob over the extracted month .jsonl files")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_ts_ingest)

    p = sub.add_parser("ts-eval", help="raw TS rows (e.g. ts-leakfree --out-heldout) -> eval JSONL")
    p.add_argument("--in", dest="inp", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keep-pos", action="store_true",
                   help="emit per-word pos: the scorer then SKIPS punctuation; the paper's "
                        "TS numbers count punctuation as D/E words (default: omit pos)")
    p.set_defaults(func=cmd_ts_eval)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
