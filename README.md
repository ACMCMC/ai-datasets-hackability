# Do AI-text-detection datasets contain artifacts that detectors exploit?

An audit of 18 detection datasets (70 dataset/domain strata, 457k documents). An artifact is a feature induced only by how a dataset was generated (prompted, templated, formatted, collected or extracted), not by who wrote the text.

We find them in three stages:

1. **Shortlisted features.** DetectorScope (Gemma-2-2b detector, one Gemma Scope SAE per layer 7, 13, 17 and 22) gives the features. Qwen3.8 shortlists the ones that could be artifacts.
2. **Artifacts.** Qwen4 decides whether a shortlisted feature is an artifact. If it is, it describes it and writes a regular expression.
3. **Canonical artifacts.** We deduplicate the artifacts by the validation documents their expressions match, and keep one canonical artifact per group.

An independent judge (Qwen3.8) then evaluates the canonical artifacts on test.

## Layout

- `config.yaml`: all settings, including the work directory `$W` (corpus, runs, judgments; large, outside the repo).
- `hackability/`: one module per step, each with a docstring. Corpus (`data`, `split`), skew (`skew`), DetectorScope (`ds_*`), substrings (`substr*`), cleaning (`clean*`), detectors (`detect`, `finetune`), `results`, and `export_explorer` for the explorer data.
- `scripts/`: `pipeline.sh` runs the stages in order, read it first. `gpus.sh` prints the GPUs we may use, `judges.sh` and `qwen4.sh` start the vLLM servers, `env.sh` is sourced by all.
- `annotations/`: the human annotation study and the artifact study built on it (`annotations/round4/all`).
- `app/`: the explorer.

The DetectorScope library has its own venv (`$W/ds-venv`, `pip install "detectorscope[train] @ git+https://github.com/google-deepmind/detectorscope@52ecc87"`). The rest uses the main venv.

## Artifact study

Run in this order, from the repo root:

```
python -m annotations.llm --name round4/all --runs 1          # stage 1
scripts/qwen4.sh GPU GPU                                      # stage 2 servers
python -m annotations.extract --step run                      # stage 2
python -m annotations.extract --step final
python -m annotations.stage3 --step match                     # stage 3, CPU
python -m annotations.stage3 --step cluster
python -m annotations.stage3 --step test                      # contamination of the test documents, CPU
python -m annotations.validate                                # judge servers on ports 8000+
python -m annotations.report                                  # figures and LaTeX table, CPU
python -m hackability.export_explorer                         # explorer data
python -m annotations.fresh                                   # lists stale outputs
```

Stage 2 saves the reasoning and reply of every call in `stage2_traces.jsonl`. Old runs go to `$W/archive`.

## Rules

- The detector, SAEs and heads use train documents. Scores, thresholds and judge evidence use validation documents. Every reported number comes from test documents.
- An artifact is defined without any detector's reliance on it.
- The explorer and the report show no hand-written rules or strings. Text comes from the data or the model.

## Explorer

`app/` is a static Vite + React + TypeScript + Tailwind site (shadcn/ui) that reads the gzipped JSON in `app/public/data`.

```
cd app && npm install && npm run dev       # local
cd app && npm run build && vercel deploy   # preview
```
