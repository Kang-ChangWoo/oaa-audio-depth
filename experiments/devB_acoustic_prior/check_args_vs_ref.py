#!/usr/bin/env python3
"""Pre-launch guard (rule adopted 2026-12-11 after two recipe-copying errors): compare EVERY training argument of a
queued `train_oaa.py` command against a reference run's recorded args, before any GPU time is spent.

  python experiments/devB_acoustic_prior/check_args_vs_ref.py REF [REF ...] -- <train_oaa.py arguments ...>
    REF = a run dir containing train_done.json, a train_done.json, or a configs/<ds>/<run>.json file

Prints every key whose value differs (reference vs queued), ignoring bookkeeping keys (run name, output dir,
init path, worker count, data module). Exit code 1 if any non-bookkeeping difference exists, so a queue line can
be guarded as `python check_args_vs_ref.py REF -- ARGS && python train_oaa.py ARGS`. Differences that are the
point of the experiment are listed with --allow key1,key2 and then reported but not fatal.
Keys absent from an older reference are compared against the queued parser's DEFAULT; a default that differs
from the reference's recorded value counts as a difference (this is how `stem_stride1` was missed).
"""
import os, sys, json, argparse
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); sys.path.insert(0, REPO)
BOOK = {"run_name", "out_dir", "init", "num_workers", "data_module", "seed", "val_every"}


def load_ref(p):
    if os.path.isdir(p): p = os.path.join(p, "train_done.json")
    d = json.load(open(p)); return d.get("args", d)


def main():
    argv = sys.argv[1:]
    if "--" not in argv: sys.exit(__doc__)
    i = argv.index("--"); head, cand = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(); ap.add_argument("refs", nargs="+"); ap.add_argument("--allow", default="")
    a = ap.parse_args(head); allow = set(filter(None, a.allow.split(",")))
    import train_oaa
    parser = train_oaa.make_parser()
    if "--run-name" not in cand: cand = cand + ["--run-name", "_check"]
    q = vars(parser.parse_args(cand)); dflt = vars(parser.parse_args(["--run-name", "_check"]))
    bad = 0; nrem = [0]
    for r in a.refs:
        ref = load_ref(r); print(f"== reference {r}")
        for k in sorted(set(ref) | set(q)):
            if k in BOOK: continue
            rv = ref.get(k, "<absent>"); qv = q.get(k, "<not a flag here>")
            if qv == "<not a flag here>":     # flag recorded by an older trainer but removed since: behaviour is now fixed in code
                print(f"   REMOVED  {k}: reference {rv!r} (flag no longer exists -- confirm the code's fixed behaviour equals this)"); nrem[0] += 1
                continue
            if rv == "<absent>":            # older reference: the flag did not exist; queued value must be the default
                if qv != dflt.get(k): print(f"   NEW-FLAG {k}: queued {qv!r} != default {dflt.get(k)!r} (absent in reference)"); bad += k not in allow
                continue
            if rv != qv and not (rv is None and qv in (False, 0, 0.0, "", "none", "off")):
                tag = "ALLOWED " if k in allow else "DIFF    "; print(f"   {tag}{k}: reference {rv!r}  queued {qv!r}"); bad += k not in allow
    print(f"non-allowed differences: {bad}; removed flags to confirm by reading the code: {nrem[0]}"); sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
