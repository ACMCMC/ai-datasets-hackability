"""A hand-audit sheet for the second-look judgments: random samples of newly admitted concepts, of concepts the judge called artifacts but that failed the strict gates, and of unskewed control concepts the judge called artifacts."""
import json

import pandas as pd

from hackability.data import CFG

W = CFG["work_dir"]


def block(df, title, n, seed):
    out = [f"## {title} ({len(df)} in total, {min(n, len(df))} shown)\n"]
    for _, r in df.sample(min(n, len(df)), random_state=seed).iterrows():
        ex = " | ".join(t[:90] for t in json.loads(r.examples)[:4])
        out.append(f"- **{r.stratum}**, concept {r.name}: AI share {r.ai_frac:.2f} (stratum {r.base:.2f}); type {r.type_0}/{r.type_1}, fidelity {r.fidelity:.2f}, quotes ok {bool(r.quotes_ok_0)}/{bool(r.quotes_ok_1)}\n"
                   f"  - description: {r.description_0}\n  - examples: `{ex}`\n  - first judge said: {r.desc_first[:140]}\n")
    return "\n".join(out)


def main():
    o = pd.read_parquet(f"{W}/rejudge_flags.parquet")
    o["name"] = o.index
    new = o[(o.group == "dropped") & o.admit]
    fail = o[(o.group == "dropped") & o.both & ~o.admit]
    ctrl = o[(o.group == "control_unskewed") & o.both]
    miss = o[(o.group == "admitted_first") & ~o.admit]
    txt = ("# Audit sheet for the second-look judgments\n\nFor each entry decide: is the description correct, and is it a dataset artifact (a trace of collection, extraction, prompting, generation or "
           "formatting) and not ordinary content or style? Entries are random samples; nothing is hand-picked.\n\n" + block(new, "Newly admitted", 45, 0) + "\n" + block(fail, "Called artifact by both passes but failed a strict gate (fidelity, quotes, confidence)", 25, 1)
           + "\n" + block(ctrl, "Unskewed control concepts called artifact by both passes (false-positive check)", 20, 2) + "\n" + block(miss, "Admitted by the first judge, not confirmed by the second", 25, 3))
    open("/home/aldancreo/ai-datasets-hackability/results/AUDIT.md", "w").write(txt)
    print(len(txt))


if __name__ == "__main__":
    main()
