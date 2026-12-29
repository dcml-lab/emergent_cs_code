# Code-Switching Ability Emerges From Bilingual Pre-Training

> **Find the [models](https://huggingface.co/drooryck/emergent-codeswitching-models) and [data](https://huggingface.co/datasets/drooryck/emergent-codeswitching-data) on 🤗 Hugging Face.**

Code for the paper [*Code-Switching Ability Emerges From Bilingual Pre-Training*](https://arxiv.org/abs/2612.22901) ([pdf](https://arxiv.org/pdf/2612.22901)). Six Python files; each `-h` explains itself.

| file | what it does |
|---|---|
| `switch_bpb.py` | **the metric**: Switch BPB + ACS minimal-pair accuracy for any HF causal LM |
| `figures.py` | main-text figures 1–4 + the scaling-fit table, from shipped CSVs |
| `data.py` | FineWeb download → LID clean → held-out split → training pools → leak-free TS → ACS subset |
| `train.py` | tokenizer → packed blocks → GPT-2 training (with in-training Switch BPB) |
| `generate.py` | prompts → sampled completions → TongueSwitcher tagging → generation figures |
| `slurm/launch.py` | submits the pool→pack→train chains in `configs/*.yaml` (one YAML per experiment) |

## 1. Reproduce the paper figures (no GPU/corpora needed)

```bash
pip install -r requirements-figures.txt
python figures.py            # figures 1–4 + fit table from data/*.csv -> out/
```

## 2. Score your own model with Switch BPB

```bash
pip install torch transformers
python switch_bpb.py score --model-dir <model-dir> --eval-jsonl <cs_tagged.jsonl>
python switch_bpb.py acs   --model-dir <model-dir> --pairs-csv <acs_pairs.csv>
```

`switch_bpb.py` is a standalone that you could use in your own project (easy to port into other language pairs)  
`<model-dir>` can be any local HF causal-LM folder.

```bash
hf download drooryck/emergent-codeswitching-models \
    --include "fig2_scaling_sweep/52M_D2.74B_s1/*" --local-dir paper_models
python switch_bpb.py score --model-dir paper_models/fig2_scaling_sweep/52M_D2.74B_s1 \
    --eval-jsonl <cs_tagged.jsonl>
```

IF you score your own code-switched data, the eval JSONL schema is documented at the top of the file.
We cannot ship Denglisch/TongueSwitcher here directly because of their licenses but you can download them yourself, see DATA.md. 
You can built the eval files the paper used with the `data.py acs` / `denglisch` / `ts-eval` commands in §3. 

## 3. Retrain the models

Every final checkpoint from models used in the paper is [on Hugging Face](https://huggingface.co/drooryck/emergent-codeswitching-models).
You can use this section to retrain models from scratch. See [`DATA.md`](DATA.md) for the corpora we trained on. The commands below give the recipe of how to use our files to retrain exactly our models, but training other bilingual models would also be simple by simply downloading other language fineweb data or by taking different eval datasets for example, and the commands below can easily be adapted to such a workflow.

**Configuration.** Just configure one file that you copy from `configs/site.yaml.example`. 
You will need two specify two variables:
1. `cs_root`, a writable working directory which is the `$ROOT`
in the commands below (`data/`, `runs/`, `logs/`)
2. `env`, a venv with `requirements.txt` installed.
3. If you are working on a Slurm cluster also set `partition`/`account` (for GPU training/scoring jobs) and
`cpu_partition`/`cpu_account` (data-prep arrays).

```bash
pip install -r requirements.txt
cp configs/site.yaml.example configs/site.yaml   # then set cs_root + env (+ Slurm partition/account)
export ROOT=<your cs_root>

python data.py download --build-manifest --raw-root $ROOT/data/fineweb_raw \
    --manifest $ROOT/data/fineweb_raw/download.tsv       # manifest only i.e. the list of shards to fetch
python data.py download --manifest $ROOT/data/fineweb_raw/download.tsv \
    --task $SLURM_ARRAY_TASK_ID
# ≈1.2 TB. One manifest line per shard: submit as a Slurm array of that many tasks
# (e.g. sbatch --array=0-$(($(wc -l < $ROOT/data/fineweb_raw/download.tsv)-1))%8 ...),
# or omit --task to fetch everything serially.

wget https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin -P $ROOT/data
python -m nltk.downloader punkt punkt_tab                # sentence splitter used by the LID clean
python data.py clean --build-manifest --manifest $ROOT/data/clean.tsv --out-root $ROOT/data/fineweb_clean \
    --en-glob "$ROOT/data/fineweb_raw/eng/sample/100BT/*.parquet" \
    --de-glob "$ROOT/data/fineweb_raw/deu/data/deu_Latn/train/*.parquet"
python data.py clean --manifest $ROOT/data/clean.tsv --lid-model $ROOT/data/lid.176.bin \
    --task $SLURM_ARRAY_TASK_ID        # array again: one clean.tsv line per task
python data.py clean --manifest $ROOT/data/clean.tsv --out-root $ROOT/data/fineweb_clean --reduce --concat

python data.py heldout --clean-dir $ROOT/data/fineweb_clean --out-dir $ROOT/data/soloweb_heldout
python data.py acs --out $ROOT/data/acs_pairs.csv        # gated: accept ACS terms first on HF
python data.py denglisch --csv Manu_corpus_collapsed.csv \
    --out $ROOT/data/valid_denglisch_manual_cs.jsonl      # CSV from HaifaCLG/Denglisch
python data.py ts-ingest --glob '<ts-zenodo-extract>/*.jsonl' \
    --out $ROOT/data/tongueswitcher.jsonl                 # TongueSwitcher month files from Zenodo (DATA.md)
python data.py ts-leakfree --ts $ROOT/data/tongueswitcher.jsonl --acs-pairs $ROOT/data/acs_pairs.csv \
    --out-train $ROOT/data/tongueswitcher_train_leakfree.jsonl \
    --out-heldout $ROOT/data/ts_heldout/heldout_raw.jsonl --heldout-n 6000
python data.py ts-eval --in $ROOT/data/ts_heldout/heldout_raw.jsonl \
    --out $ROOT/data/ts_heldout/valid_tongueswitcher_cs.jsonl
python train.py tokenizer --out-dir $ROOT/data/sw_union_tokenizer \
    --soloweb-eng $ROOT/data/fineweb_clean/fineweb_clean_eng_train.jsonl \
    --soloweb-deu $ROOT/data/fineweb_clean/fineweb_clean_deu_train.jsonl \
    --tongueswitcher $ROOT/data/tongueswitcher_train_leakfree.jsonl \
    --denglisch $ROOT/data/valid_denglisch_manual_cs.jsonl
# (the tokenizer trainer skips the first 6000 SoloWeb docs that comprise the held-out eval set)

python slurm/launch.py configs/fig2_sweep.yaml --dry     # inspect the job graph
python slurm/launch.py configs/fig2_sweep.yaml           # pools -> pack -> 51 trains
```

Every paper experiment (and reference models) in the main text has a config file.  
For example `configs/fig1_ladder` is the fraction-of-Chinchilla ladder you see in Figure 1.  
`configs/_generate.py` is a provenance record for why those exact numbers of tokens etc.  
You can Launch the configs one at a time, in any order.

Figures 1–4 can be redrawn as explained in paragraph 1 from the shipped `data/*.csv`. If you retrain, then you should aggregate your
rescored final checkpoints into CSVs with the same headers as e.g. `fig2_points.csv` and run `python figures.py all --data-dir <your-dir>`.

**Approximate computational resources needed:**
Disk: the raw FineWeb shards are ≈1.2 TB; budget ~3 TB including cleaned and packed
copies.  
Compute: one 52M model at 2.74B tokens is ~3 h on one H100; reproducing every
experiment in the paper is ≈6,000 H100-hours.

## 4. Generating code-switched outputs from model

```bash
python generate.py prompts --gold $ROOT/data/ts_heldout/valid_tongueswitcher_cs.jsonl \
    --out prompts.jsonl                                  # the TS eval file built in §3
python generate.py sample --models <run-dirs> --prompts prompts.jsonl --out-csv gen.csv
python generate.py tag --in-csv gen.csv --out-csv tagged.csv --runs-nopropn
python generate.py plots --tagged tagged.csv --nopropn-runs tagged.csv --out-dir out/
```

For the third step only here, you will need the TongueSwitcher word language tagger: clone https://github.com/igorsterner/TongueSwitcher,
`export TONGUESWITCHER_SRC=<clone>/src`, and
`pip install flair easydict HanTa gojsonnet fasttext-langdetect emoji clean-text`.  
The tagger compiles its wordlists when you first use it, which requires the raw lists that TongueSwitcher's
README describes (dict.cc wordlist and the Leipzig and Urban Dictionary lists) placed under the clone's `data/wordlist_data/`.

## Citation

```bibtex
@misc{rooryck2026codeswitching,
  title         = {Code-Switching Ability Emerges From Bilingual Pre-Training},
  author        = {Rooryck, Dries and Kangaslahti, Sara and Nayak, Nihal V. and Carvalho, Wilka and Alvarez-Melis, David},
  year          = {2026},
  eprint        = {2612.22901},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.22901},
}
```

## License

[MIT](LICENSE).
