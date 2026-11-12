# Which detector was trained on which dataset

Primary sources only: Hugging Face model cards, the authors' repositories and papers. A cell says what the sources state; "not stated" means the source is silent, not that the model was not trained on it. Machine-readable version: `detector_training_data.csv`.

## Detectors

| Detector | Trained on | Source | Which of our datasets |
|---|---|---|---|
| openai-community/roberta-base-openai-detector and roberta-large | GPT-2 output dataset: WebText (human) vs outputs of the 1.5B GPT-2 | model card ("classify the outputs from the 1.5B GPT-2 model versus WebText") | `gpt2output`. Our raw files are only the valid and test splits, so our documents are not in its training split |
| Hello-SimpleAI/chatgpt-detector-roberta | HC3 English, "all Hello-SimpleAI/HC3 data (without held-out)", one epoch, mix of full texts and split sentences | model card | `hc3`, all 5 domains. Every document we use is in its training data |
| yaful/MAGE (Longformer) | MAGE / Deepfake: "trained on the entire dataset" (447,674 texts, 10 human sources, 27 LLMs) | GitHub README (the model card is empty) | `mage`. Our main documents come from `train.csv`, and the held-out test set from `test.csv`. "Entire dataset" means the held-out test split may also be in its training data (see below) |
| desklib/ai-text-detector-v1.01 | RAID (card lists liamdugan/raid as the training dataset) | model card; split not stated | `raid`. Our documents come from RAID's labeled `train.csv`, RAID's test labels are hidden |
| fakespot-ai/roberta-base-ai-text-detection-v1 | RAID (8 domains, 11 generators, 11 attacks), 13 more open datasets (CHEAT, GPT-Sentinel, MGTBench, TuringBench, Amazon Reviews 2023, Ghostbuster, HC3, TweepFake, browndw human-AI parallel corpus, dmitva, Human-Style-Answers, Claude-3-Opus-Instruct-15K, Falcon RefinedWeb), and text the authors generated with GPT-4o, Gemma 2, Phi 3, Mixtral, Llama 3, Qwen 2.5 | `apollo-text.md` and `data/README.md` in FakespotAILabs/ApolloDFT (read 2026-10-23) | `raid`, `hc3`, `ghostbuster`, `turingbench`, `mgtbench`. Not trained on `m4`, `mage`, `detectrl`, `coling_m4gt`, `pan24`, `gpt2output` |
| DeTeCtive (heyongxin233/DeTeCtive) | one checkpoint per dataset: Deepfake (MAGE), M4 monolingual, M4 multilingual, OUTFOX, TuringBench. The paper's Deepfake training split has 332K documents | GitHub README, paper | we run only `Deepfake_best.pth`, so `mage` is in its training data and `m4`, `outfox` and `turingbench` are not. Its kNN database is 100K MAGE train documents that exclude every document in our samples |

Not used in Part B (they cannot have learned these artifacts): RADAR (trained on WebText and Vicuna completions), and the zero-shot Fast-DetectGPT and Binoculars.

The detector-by-dataset table below covers the 12 datasets of the first runs; of the six later ones, Fakespot was also trained on CHEAT, and no used detector was trained on beemo, gpabenchmark, hart, hc3plus or seqxgpt.

## Detector by dataset (what Part B can say)

| Dataset | Trained on it | Not trained on it |
|---|---|---|
| gpt2output | none of our documents (OpenAI detectors saw the train split only) | all 10 |
| hc3 | chatgpt-roberta (all of it), fakespot-roberta | the other 8 |
| mage | mage-longformer, detective (Deepfake checkpoint) | the other 8 |
| raid | desklib, fakespot-roberta | the other 8 |
| m4, outfox | none as run (DeTeCtive has checkpoints for them, which we did not run) | all 10 |
| ghostbuster, mgtbench, turingbench | fakespot-roberta | the other 9 |
| detectrl, pan24, coling_m4gt | none | all 10 |

A detector's change after artifact removal means something different in the two columns. Where it was trained on the dataset, it may have learned the artifact because the artifact predicts the label in its training data. Where it was not, it can only rely on the artifact if the artifact generalizes in the sense of a generic AI-versus-human cue.

## Two corrections to what I said before

1. **The held-out MAGE test is not clean for yaful/MAGE.** Its README says the model was trained on the entire dataset, which is not limited to `train.csv`. I called `test.csv` held out. The paper's own model is at `nealcly/detection-longformer`, but that page has no model card, so I cannot tell which splits it saw. The `_mt` results should be read as "documents the model probably also saw", not as a clean replication.
2. **GPT-2 Output is the clean case for the OpenAI detectors**, not a contaminated one: our files are the valid and test splits.

## What I could not verify

- Fakespot's 14 additional sources.
- Whether desklib trained on all of RAID's `train.csv` or a subset.
- Whether DeTeCtive's released `Deepfake_best.pth` was trained on the full 332K Deepfake split or on one of the paper's six scenarios.
- Document-level overlap between MAGE's human sources (which include XSum, WritingPrompts and Yelp) and `detectrl`'s xsum, writing_prompt and yelp_review. The source corpora are the same, so overlap with documents seen by a MAGE-trained detector is possible. I did not check it.
