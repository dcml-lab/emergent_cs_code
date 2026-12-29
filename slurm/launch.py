#!/usr/bin/env python
"""Generic Slurm launcher: submit the pool->pack->train chains described by a config.

  python slurm/launch.py configs/fig1_ladder.yaml --dry     # print the job graph
  python slurm/launch.py configs/fig1_ladder.yaml           # submit it

The experiment grids live in configs/*.yaml as literal data (one entry per pool and
per training run); this file is the ONLY place that touches sbatch. Site settings
(paths, partitions, accounts) come from configs/site.yaml, overridable per-key by
environment variables of the same (uppercased) name.

Skip logic matches the original submitters: a pool whose packed metadata.json exists
is not rebuilt; a run whose final/model.safetensors exists is not retrained.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def load_site(path):
    site = yaml.safe_load(open(path))
    for k in list(site):
        env = os.environ.get(k.upper())
        if env is not None:
            site[k] = env
    for req in ("cs_root", "env"):
        if not site.get(req):
            raise SystemExit(f"site config missing '{req}' (configs/site.yaml)")
    return site


class Launcher:
    def __init__(self, site, dry):
        self.site = site
        self.dry = dry
        self._fake = 900000
        self.n_sub = 0

    def sbatch(self, *, name, wrap, time, cpu=False, gpus=0, cpus=4, mem="16G", dep=None):
        s = self.site
        cmd = ["sbatch", "--parsable", f"--job-name={name}", f"--time={time}",
               f"--cpus-per-task={cpus}", f"--mem={mem}",
               f"--output={s['cs_root']}/logs/%x_%j.out", f"--error={s['cs_root']}/logs/%x_%j.err"]
        part = s.get("cpu_partition") if cpu else s.get("partition")
        acct = s.get("cpu_account") if cpu else s.get("account")
        if part:
            cmd.append(f"--partition={part}")
        if acct:
            cmd.append(f"--account={acct}")
        if gpus:
            cmd.append(f"--gres=gpu:{gpus}")
        if dep:
            cmd.append(f"--dependency=afterok:{dep}")
        full = f"source {s['env']}/bin/activate && {wrap}"
        cmd += ["--wrap", full]
        self.n_sub += 1
        if self.dry:
            self._fake += 1
            print(f"[DRY] {name}" + (f" (after {dep})" if dep else "") + f": {wrap}")
            return str(self._fake)
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0:
            raise SystemExit(f"sbatch failed for {name}: {out.stderr.strip()}")
        jid = out.stdout.strip().split(";")[0]
        print(f"{name} -> {jid}" + (f" (after {dep})" if dep else ""))
        time.sleep(0.5)   # pace submissions (shared-scheduler etiquette)
        return jid


def active_job_names():
    """Names of this user's queued/running Slurm jobs, so a relaunch never doubles
    up on — or deletes the run directory of — work that is still in flight."""
    try:
        out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%j"],
                             capture_output=True, text=True, timeout=30)
        return set(out.stdout.split())
    except Exception:
        return set()


def ensure_symlink(src, dst):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    if os.path.islink(dst) or os.path.exists(dst):
        try:
            os.remove(dst)
        except OSError:
            pass
    os.symlink(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--site", default=str(REPO / "configs" / "site.yaml"))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    site = load_site(a.site)
    cfg = yaml.safe_load(open(a.config))
    L = Launcher(site, a.dry)
    root = site["cs_root"]
    tok = site.get("tokenizer", f"{root}/data/sw_union_tokenizer")
    clean = site.get("clean_dir", f"{root}/data/fineweb_clean")
    mono = site.get("mono_heldout", f"{root}/data/soloweb_heldout")
    ts_held = site.get("ts_heldout", f"{root}/data/ts_heldout")
    dgl = site.get("denglisch_eval", f"{root}/data/valid_denglisch_manual_cs.jsonl")
    ts_train = site.get("ts_leakfree", f"{root}/data/tongueswitcher_train_leakfree.jsonl")
    acs = site.get("acs_pairs", f"{root}/data/acs_pairs.csv")
    os.makedirs(f"{root}/logs", exist_ok=True)

    pack_job = {}     # pool key -> job id, "done", or "active"
    pool_meta = {}    # pool key -> (pool_dir, condition)
    active = active_job_names()

    for p in cfg.get("pools", []):
        fam = p["family"]
        cond = p["condition"]
        if "rungs" in p:   # nested rung pools: one prepare job + one pack job per rung
            out_root = f"{root}/runs/{fam}"
            rung_args = " ".join(f"{k}:{v}" for k, v in p["rungs"].items())
            missing = [k for k in p["rungs"]
                       if not os.path.exists(f"{out_root}/{k}/data/splits/{cond}")]
            prep = None
            if missing:
                prep = L.sbatch(name=f"pool_{fam}", cpu=True, cpus=16, mem="64G",
                                time=p.get("prepare_time", "1-00:00:00"),
                                wrap=f"export TOKENIZERS_PARALLELISM=true && python {REPO}/data.py pool "
                                     f"--rungs {rung_args} --out-root {out_root} "
                                     f"--tokenizer {tok} --clean-dir {clean}")
            for rung in p["rungs"]:
                key = f"{fam}/{rung}"
                pdir = f"{out_root}/{rung}"
                pool_meta[key] = (pdir, cond)
                if os.path.exists(f"{pdir}/data/packed_512/{cond}/metadata.json"):
                    pack_job[key] = "done"
                    print(f"[pool done] {key}")
                    continue
                if f"pack_{rung}" in active or f"pool_{fam}" in active:
                    pack_job[key] = "active"
                    print(f"[pool building] {key}: job already queued/running")
                    continue
                if not a.dry:
                    ensure_symlink(tok, f"{pdir}/data/tokenizer")
                pack_job[key] = L.sbatch(
                    name=f"pack_{rung}", cpu=True, cpus=8, mem="32G", time="06:00:00",
                    dep=prep,
                    wrap=f"python {REPO}/train.py pack --splits-dir {pdir}/data/splits "
                         f"--tokenizer-dir {tok} --out-dir {pdir}/data/packed_512 --condition {cond}")
        else:              # per-run pool
            name = p["name"]
            key = f"{fam}/{name}"
            pdir = f"{root}/runs/{fam}/{name}"
            pool_meta[key] = (pdir, cond)
            if os.path.exists(f"{pdir}/data/packed_512/{cond}/metadata.json"):
                pack_job[key] = "done"
                print(f"[pool done] {key}")
                continue
            if f"pool_{name}" in active or f"pack_{name}" in active:
                pack_job[key] = "active"
                print(f"[pool building] {key}: job already queued/running")
                continue
            if not a.dry:
                ensure_symlink(tok, f"{pdir}/data/tokenizer")
            ts_arg = f" --tokens-cs {p['cs']} --tongueswitcher {ts_train}" if p.get("cs", 0) > 0 else ""
            prep = L.sbatch(name=f"pool_{name}", cpu=True, cpus=16, mem="64G", time="12:00:00",
                            wrap=f"export TOKENIZERS_PARALLELISM=true && python {REPO}/data.py pool "
                                 f"--run-dir {pdir} --condition {cond} --tokens-eng {p['eng']} "
                                 f"--tokens-deu {p['deu']}{ts_arg} --tokenizer {tok} --clean-dir {clean}")
            pack_job[key] = L.sbatch(
                name=f"pack_{name}", cpu=True, cpus=8, mem="32G", time="06:00:00", dep=prep,
                wrap=f"python {REPO}/train.py pack --splits-dir {pdir}/data/splits "
                     f"--tokenizer-dir {tok} --out-dir {pdir}/data/packed_512 --condition {cond}")

    n = 0
    for t in cfg.get("trains", []):
        run = t["run"]
        key = t["pool"]
        cond = t.get("condition") or pool_meta.get(key, (None, None))[1]
        run_dir = f"{root}/runs/{run}"
        if glob.glob(f"{run_dir}/models_packed/*/final/model.safetensors"):
            print(f"[skip] {run}")
            continue
        if run in active:
            print(f"[active] {run}: already queued/running — not resubmitting (and not wiping its dir)")
            continue
        if pack_job.get(key) == "active":
            print(f"[waiting] {run}: its pool is still building in an earlier launch — resubmit later")
            continue
        pdir = pool_meta[key][0] if key in pool_meta else f"{root}/runs/{key}"
        if not a.dry:
            import shutil
            shutil.rmtree(run_dir, ignore_errors=True)
            os.makedirs(f"{run_dir}/data", exist_ok=True)
            ensure_symlink(f"{pdir}/data/packed_512", f"{run_dir}/data/packed_512")
            ensure_symlink(tok, f"{run_dir}/data/tokenizer")
        model_name = f"{t['tag']}_L{t['n_layer']}"
        gpus = t.get("gpus", 1)
        budget = (f"--token-budget epochs --epochs {t['epochs']}" if "epochs" in t
                  else f"--token-budget fixed --fixed-tokens {t['fixed_tokens']}")
        train_cmd = (
            f"--packed-dir {run_dir}/data/packed_512/{cond} --tokenizer-dir {run_dir}/data/tokenizer "
            f"--output-dir {run_dir}/models_packed/{model_name} "
            f"--dynamics-csv {run_dir}/dynamics_packed/{model_name}_dynamics.csv "
            f"--eval-jsonl {mono}/valid_monoweb_eng.jsonl {mono}/valid_monoweb_deu.jsonl "
            f"{dgl} {ts_held}/valid_tongueswitcher_cs.jsonl "
            f"--eval-name monoweb_eng monoweb_deu denglisch_manual tongueswitcher "
            f"--dense-eval-limit {t.get('dense_eval_limit', 400)} "
            f"--train-condition {model_name} --seed {t.get('seed', 1)} {budget} "
            f"--score-points {t.get('score_points', 20)} --logging-steps 50 "
            f"--batch-size {t['batch']} --grad-accum {t.get('grad_accum', 1)} "
            f"--n-layer {t['n_layer']} --n-head {t['n_head']} --n-embd {t['n_embd']} "
            f"--random-packed-split --acs-pairs-csv {acs} --overwrite")
        runner = (f"python {REPO}/train.py train" if gpus == 1 else
                  f"torchrun --standalone --redirects 3 --tee 3 --nproc_per_node={gpus} "
                  f"{REPO}/train.py train")
        dep = pack_job.get(key)
        L.sbatch(name=run, gpus=gpus, cpus=8, mem="128G",
                 time=t.get("time", "1-00:00:00"),
                 dep=None if dep in (None, "done") else dep,
                 wrap=f"export TMPDIR={run_dir}/tmp && mkdir -p {run_dir}/tmp && {runner} {train_cmd}")
        n += 1
    print(f"total: {n} trains, {L.n_sub - n} pool/pack jobs" + (" [DRY]" if a.dry else ""))


if __name__ == "__main__":
    main()
