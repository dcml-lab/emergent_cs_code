#!/usr/bin/env python
"""Generate the experiment configs (one YAML per paper experiment) from the grid
definitions. The YAMLs are checked in as literal data — this generator is provenance:
it encodes exactly the enumerations of the paper's original submit scripts.

The compensated-dose token constants (TDE/TEN: language mass inside a TongueSwitcher
prefix of a given BPE size) were measured on the leak-free TS pool via
`data.py ts-leakfree --chunk-index` + the prefix-constants reduction; the values baked
in below are the paper's. The reduction script itself is not part of this release, so
the baked-in constants only need revisiting if you rebuild the TongueSwitcher pool
differently — in that case re-measure TDE/TEN on your pool (language mass per BPE
prefix size) and pass the result via --constants.

  python configs/_generate.py [--constants CONSTANTS.json]
"""
import argparse
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent

# size tag -> (model_tag, n_layer, n_embd, n_head, batch, grad_accum, gpus)
CFG = {
    "t11":      ("gpt2s", 4, 256, 4, 64, 1, 1),
    "t22":      ("gpt2s", 6, 384, 6, 64, 1, 1),
    "gpt2sL4":  ("gpt2s", 4, 768, 12, 64, 1, 1),
    "gpt2sL12": ("gpt2s", 12, 768, 12, 64, 1, 1),
    "gpt2mL16": ("gpt2m", 16, 1024, 16, 16, 1, 4),
    "gpt2mL24": ("gpt2m", 24, 1024, 16, 16, 1, 4),
    "gpt2lL24": ("gpt2l", 24, 1280, 20, 8, 2, 4),
    "gpt2xlL25": ("gpt2xl", 25, 1600, 25, 4, 4, 4),
}
N_TOTAL = {"gpt2sL4": 51_400_000, "gpt2sL12": 108_100_000,
           "gpt2mL16": 232_300_000, "gpt2mL24": 333_000_000}


def train_entry(run, pool, size, fixed_tokens=None, epochs=None, seed=1, time=None, **over):
    tag, nl, ne, nh, bs, ga, ng = CFG[size]
    d = dict(run=run, pool=pool, tag=tag, n_layer=nl, n_embd=ne, n_head=nh,
             batch=bs, grad_accum=ga, gpus=ng, seed=seed)
    if fixed_tokens is not None:
        d["fixed_tokens"] = int(fixed_tokens)
    if epochs is not None:
        d["epochs"] = float(epochs)
    d.update(over)
    if time:
        d["time"] = time
    elif d["gpus"] > 1:
        d["time"] = "2-00:00:00"
    return d


def dump(name, cfg):
    with open(HERE / name, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, width=120)
    print(f"wrote {name}: {len(cfg.get('pools', []))} pools, {len(cfg.get('trains', []))} trains")


def fig1():
    """SoloWeb fraction-of-Chinchilla ladder: 4 sizes x 7 fractions, 50/50, zero CS.
    Seeds: 3 at 52M/108M, 1 at 232M/334M."""
    fracs = [("f1o20", 20), ("f1o10", 10), ("f1o5", 5), ("f1o4", 4), ("f1o3", 3), ("f1o2", 2), ("f1x", 1)]
    pools, trains = [], []
    for size in ("gpt2sL4", "gpt2sL12", "gpt2mL16", "gpt2mL24"):
        seeds = [1, 2, 3] if size in ("gpt2sL4", "gpt2sL12") else [1]
        for ftag, den in fracs:
            D = 20 * N_TOTAL[size] // den
            D = (D + 500_000) // 1_000_000 * 1_000_000   # round to 1M
            en = D // 2
            cell = f"p0sw_{size}_{ftag}"
            pools.append(dict(family="exp12_swd_pools", name=cell, condition="bl",
                              eng=int(en), deu=int(D - en)))
            for s in seeds:
                trains.append(train_entry(f"exp12_swp0_{size}_{ftag}_s{s}",
                                          f"exp12_swd_pools/{cell}", size,
                                          fixed_tokens=D, seed=s))
    dump("fig1_ladder.yaml", dict(pools=pools, trains=trains))


def fig2():
    """SoloWeb 7x7 (N,D) sweep: 7 sizes x 7 nested rungs, zero CS.
    Seed 1 everywhere + seeds 2,3 at (52M, D2p74B)."""
    rungs = {"D0p5B": 250_000_000, "D1B": 500_000_000, "D2p74B": 1_370_000_000,
             "D5p5B": 2_750_000_000, "D11B": 5_500_000_000, "D24B": 12_000_000_000,
             "D52B": 26_000_000_000}
    dtok = {"D0p5B": 5e8, "D1B": 1e9, "D2p74B": 2.74e9, "D5p5B": 5.5e9,
            "D11B": 11e9, "D24B": 24e9, "D52B": 52e9}
    pools = [dict(family="exp12_sw7_pools", condition="sw",
                  rungs={k: int(v) for k, v in rungs.items()})]
    trains = []
    for size in ("t11", "t22", "gpt2sL4", "gpt2sL12", "gpt2mL16", "gpt2lL24", "gpt2xlL25"):
        for name, ft in dtok.items():
            seeds = [1, 2, 3] if (size == "gpt2sL4" and name == "D2p74B") else [1]
            for s in seeds:
                e = train_entry(f"exp12_sw7_{size}_{name}_s{s}", f"exp12_sw7_pools/{name}",
                                size, fixed_tokens=ft, seed=s)
                # big-budget overrides from the original submitter
                if size == "gpt2sL12" and name in ("D24B", "D52B"):
                    e.update(gpus=4, batch=16)
                if e["gpus"] == 1:
                    e["time"] = "2-00:00:00" if name in ("D24B", "D52B") else "1-00:00:00"
                else:
                    e["time"] = "3-00:00:00" if name in ("D24B", "D52B") else "2-00:00:00"
                trains.append(e)
    dump("fig2_sweep.yaml", dict(pools=pools, trains=trains))


def fig3():
    """SoloWeb 5x5 D_en x D_de grid at 108M; balanced diagonals at 1B/2.74B/11B come
    from the fig2 rungs, so those three cells are skipped here."""
    tok = {"0p125B": 125_000_000, "0p5B": 500_000_000, "1p37B": 1_370_000_000,
           "2p75B": 2_750_000_000, "5p5B": 5_500_000_000}
    # the four extreme-ratio 5.5B cells were never part of the paper's grid
    absent = {("0p5B", "5p5B"), ("1p37B", "5p5B"), ("5p5B", "0p5B"), ("5p5B", "1p37B")}
    pools, trains = [], []
    for en in tok:
        for de in tok:
            if en == de and en in ("0p5B", "1p37B", "5p5B"):
                continue
            if (en, de) in absent:
                continue
            cell = f"p2b_en{en}_de{de}"
            pools.append(dict(family="exp12_swd_pools", name=cell, condition="bl",
                              eng=tok[en], deu=tok[de]))
            trains.append(train_entry(f"exp12_swp2b_gpt2sL12_en{en}_de{de}_s1",
                                      f"exp12_swd_pools/{cell}", "gpt2sL12",
                                      fixed_tokens=tok[en] + tok[de]))
    dump("fig3_grid.yaml", dict(pools=pools, trains=trains))


def fig3_dose(tde, ten):
    """Dose factorial at 108M: D_en x D_de in {0.5,1.37,5.5}B x dose in
    {0, 0.1, 1, 10, 100}% of the leak-free TS pool, composition-compensated."""
    FULL = 983_519_712
    doses = [0, 983_520, 9_835_197, 98_351_971, FULL]
    cstag = {0: "cs0", 983_520: "cs0p98M", 9_835_197: "cs9p8M", 98_351_971: "cs98M", FULL: "csFULL"}
    btag = {500_000_000: "0p5B", 1_370_000_000: "1p37B", 5_500_000_000: "5p5B"}
    tde = dict(tde)
    ten = dict(ten)
    tde[0] = ten[0] = 0

    def covered(en, de, cs):
        if en != de:
            return False
        if cs == 0:
            return True
        if en == 1_370_000_000 and cs in (9_835_197, 98_351_971, FULL):
            return True
        if en == 5_500_000_000 and cs in (98_351_971, FULL):
            return True
        return False

    pools, trains = [], []
    for en in btag:
        for de in btag:
            for cs in doses:
                ce, cd = en - ten[cs], de - tde[cs]
                if ce < 0 or cd < 0 or covered(en, de, cs):
                    continue
                cond = "bl" if cs == 0 else "dose"
                cell = f"fact_en{btag[en]}_de{btag[de]}_{cstag[cs]}"
                pools.append(dict(family="exp12_swfact_pools", name=cell, condition=cond,
                                  eng=int(ce), deu=int(cd), cs=int(cs)))
                trains.append(train_entry(
                    f"exp12_swfact_gpt2sL12_en{btag[en]}_de{btag[de]}_{cstag[cs]}_s1",
                    f"exp12_swfact_pools/{cell}", "gpt2sL12",
                    fixed_tokens=en + de, condition=cond))
    dump("fig3_dose_grid.yaml", dict(pools=pools, trains=trains))


def fig4():
    """Fig 4 family: A) D_en x D_de at 52M (zero dose); B) compensated dose ladder at
    2.74B/11B for 52M/108M/232M; C) dose x composition cross at 52M, D=2.74B.
    TDE/TEN constants here are the submitter's measured values (FULL=961,656,924)."""
    FULL = 961_656_924
    TDE = {9_600_000: 8_173_069, 24_000_000: 20_449_444, 48_000_000: 41_270_102,
           96_000_000: 83_587_632, 240_000_000: 208_433_879, 480_000_000: 417_757_909,
           FULL: 838_614_141}
    TEN = {9_600_000: 1_426_931, 24_000_000: 3_550_556, 48_000_000: 6_729_898,
           96_000_000: 12_412_368, 240_000_000: 31_566_121, 480_000_000: 62_242_091,
           FULL: 123_042_783}
    cstag = {9_600_000: "cs9p6M", 24_000_000: "cs24M", 48_000_000: "cs48M",
             96_000_000: "cs96M", 240_000_000: "cs240M", 480_000_000: "cs480M", FULL: "csFULL"}
    pools, trains = [], []
    seen_pools = set()

    def pool(cell, cond, e, d, c):
        if cell in seen_pools:
            return
        seen_pools.add(cell)
        pools.append(dict(family="exp12_swd_pools", name=cell, condition=cond,
                          eng=int(e), deu=int(d), **({"cs": int(c)} if c else {})))

    # A) grid at 52M
    btag = {125_000_000: "0p125B", 500_000_000: "0p5B", 1_370_000_000: "1p37B", 2_750_000_000: "2p75B"}
    for en in btag:
        for de in btag:
            cell = f"p2b_en{btag[en]}_de{btag[de]}"
            pool(cell, "bl", en, de, 0)
            trains.append(train_entry(f"exp12_swp2b_gpt2sL4_en{btag[en]}_de{btag[de]}_s1",
                                      f"exp12_swd_pools/{cell}", "gpt2sL4",
                                      fixed_tokens=en + de, condition="bl"))
    # B) compensated dose ladder
    dtag = {2_740_000_000: "D2p74B", 11_000_000_000: "D11B"}
    dose_by_d = {2_740_000_000: [9_600_000, 24_000_000, 48_000_000, 96_000_000,
                                 240_000_000, 480_000_000, FULL],
                 11_000_000_000: [24_000_000, 96_000_000, 240_000_000, FULL]}
    for D in dtag:
        for cs in dose_by_d[D]:
            eng, deu = D // 2 - TEN[cs], D // 2 - TDE[cs]
            cell = f"dose_{dtag[D]}_{cstag[cs]}"
            pool(cell, "dose", eng, deu, cs)
            for size in ("gpt2sL4", "gpt2sL12", "gpt2mL16"):
                seeds = [1, 2, 3] if (size == "gpt2sL4" and D == 2_740_000_000
                                      and cs == 9_600_000) else [1]
                for s in seeds:
                    trains.append(train_entry(
                        f"exp12_swdose_{size}_{dtag[D]}_{cstag[cs]}_s{s}",
                        f"exp12_swd_pools/{cell}", size, fixed_tokens=D, seed=s,
                        condition="dose"))
    # C) dose x composition cross at 52M, D=2.74B
    DX = 2_740_000_000
    for g in (25, 75):
        for cs in (0, 24_000_000, 96_000_000, 480_000_000):
            if cs == 0:
                eng, deu, cond, ctag = DX * (100 - g) // 100, DX * g // 100, "bl", "cs0"
            else:
                eng = DX * (100 - g) // 100 - TEN[cs]
                deu = DX * g // 100 - TDE[cs]
                cond, ctag = "dose", cstag[cs]
            cell = f"cross_D2p74B_g{g}_{ctag}"
            pool(cell, cond, eng, deu, cs)
            trains.append(train_entry(f"exp12_swcross_gpt2sL4_D2p74B_g{g}_{ctag}_s1",
                                      f"exp12_swd_pools/{cell}", "gpt2sL4",
                                      fixed_tokens=DX, condition=cond))
    dump("fig4_substitution.yaml", dict(pools=pools, trains=trains))


def fig4_334m():
    """334M compensated dose ladder at D=2.74B (fourth size on Figure 4): 7 dose runs on
    the shared dose pools + 1 zero-dose anchor on the sw7 D2p74B rung."""
    trains = []
    for d in ("cs9p6M", "cs24M", "cs48M", "cs96M", "cs240M", "cs480M", "csFULL"):
        trains.append(train_entry(f"exp12_swdose_gpt2mL24_D2p74B_{d}_s1",
                                  f"exp12_swd_pools/dose_D2p74B_{d}", "gpt2mL24",
                                  fixed_tokens=2_740_000_000, condition="dose",
                                  time="1-00:00:00"))
    trains.append(train_entry("exp12_sw7_gpt2mL24_D2p74B_s1", "exp12_sw7_pools/D2p74B",
                              "gpt2mL24", fixed_tokens=2_740_000_000, condition="sw",
                              time="1-00:00:00"))
    dump("fig4_334m.yaml", dict(trains=trains))


def engonly():
    """English-only reference for Figure 1: 52M, 1x Chinchilla, 99.9% EN / 0.1% DE."""
    D, de = 1_028_000_000, 1_000_000
    pools = [dict(family="exp12_swd_pools", name="p0sw_engonly_f1x", condition="bl",
                  eng=D - de, deu=de)]
    trains = [train_entry("exp12_swref_engonly_gpt2sL4_s1",
                          "exp12_swd_pools/p0sw_engonly_f1x", "gpt2sL4", fixed_tokens=D)]
    dump("engonly_ref.yaml", dict(pools=pools, trains=trains))


def tsonly():
    """TS-only specialists: Figure 1 sizes, 1 epoch over the packed leak-free TS pool,
    3 seeds. The pool is 100% TongueSwitcher (zero SoloWeb)."""
    pools = [dict(family="exp12_tsonly_pool_v2", name=".", condition="g",
                  eng=0, deu=0, cs=2_000_000_000,
                  _note="cs target far above the ~0.98B-token pool: the builder stops at "
                        "source exhaustion, i.e. takes ALL leak-free TS")]
    trains = []
    for size in ("gpt2sL4", "gpt2sL12", "gpt2mL16", "gpt2mL24"):
        for s in (1, 2, 3):
            trains.append(train_entry(f"exp12_tsonly_{size}_s{s}",
                                      "exp12_tsonly_pool_v2/.", size,
                                      epochs=1.0, seed=s, condition="g"))
    dump("tsonly.yaml", dict(pools=pools, trains=trains))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--constants", default=None,
                    help="ts_prefix_tags CONSTANTS.json for the fig3 dose grid")
    a = ap.parse_args()
    fig1()
    fig2()
    fig3()
    if a.constants:
        c = json.load(open(a.constants))
        tde = {int(k): v["TDE"] for k, v in c.items()}
        ten = {int(k): v["TEN"] for k, v in c.items()}
    else:  # the paper's measured values
        tde = {983_520: 843_143, 9_835_197: 8_378_787, 98_351_971: None, 983_519_712: None}
        raise SystemExit("pass --constants CONSTANTS.json (ts_prefix_tags) to generate the dose grid")
    fig3_dose(tde, ten)
    fig4()
    fig4_334m()
    engonly()
    tsonly()
