# Context

## Research question (hypothesis, not a result)

> Can lightweight ML approaches give a useful trade-off between scientific
> entity/relation extraction quality and computational cost?

This project tests that hypothesis on SciERC. It does not claim that any model
here is novel or better than published systems. Whether the trade-off is "useful"
is decided only by the numbers in `results/` after running on the real data.

## Why it matters

Transformer-based extractors are the usual choice for scientific IE but need GPUs
and large models. Many student, lab, or on-device settings only have a CPU. Knowing
how much quality is lost (or not) with sparse linear models and CRFs, and what
that buys in training time, latency and model size, helps pick a model for those
settings.

## Dataset

SciERC (Luan et al., EMNLP 2018, https://aclanthology.org/D18-1360/): abstracts from
AI conference papers annotated with 6 entity types (Task, Method, Metric, Material,
OtherScientificTerm, Generic) and 7 relation types (USED-FOR, FEATURE-OF,
HYPONYM-OF, PART-OF, COMPARE, CONJUNCTION, EVALUATE-FOR). The official
train/dev/test splits are used; model selection uses dev only.

## What is compared

| Stage | Approaches |
|---|---|
| NER | A: TF-IDF + LogisticRegression on candidate spans · B: TF-IDF + LinearSVC · C: BIO CRF · D: MiniLM embeddings + LR |
| RE | TF-IDF (entity-marked sentence) + type/distance features with LR and LinearSVC · MiniLM + LR (only if D runs) |
| Cost | training time, warm inference ms/sentence, model size, load time |

## Current status

As of the build date the SciERC files were not available in the build environment,
so no quality or cost numbers on SciERC exist yet. See README → "Completed vs BLOCKED".
