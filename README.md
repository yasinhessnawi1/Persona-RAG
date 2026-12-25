<div align="center">

<p>
<picture>
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/wordmark-dark.svg">
  <img src="assets/readme/wordmark-light.svg" width="430" alt="Persona-RAG">
</picture>
</p>

**Can an assistant notice that it is falling out of character by looking at its own activations?<br>This study says no for two open models, and shows what a good prompt does without it.**

[The idea](#the-idea) · [Findings](#findings) · [Limits](#limits) · [Run it](#run-it) · [Report](https://github.com/yasinhessnawi1/Open-Personas/blob/main/packages/core/research/report.pdf)

</div>

## The idea

A language model told to be a certain tutor or historian slowly drifts away from that role in a long conversation. Retrieval-augmented generation (RAG) usually looks only at the question, never at who the assistant is meant to be.

This project gives the persona its own memory, split by type.

<p>
<picture>
  <source media="(max-width:640px) and (prefers-color-scheme:dark)" srcset="assets/readme/memory-phone-dark.svg">
  <source media="(max-width:640px) and (prefers-color-scheme:light)" srcset="assets/readme/memory-phone-light.svg">
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/memory-dark.svg">
  <img src="assets/readme/memory-light.svg" width="100%" alt="A persona file is split into four stores: identity, self facts, worldview and episodic. Each is retrieved in its own way and placed in the prompt.">
</picture>
</p>

It then asks whether the model's internal state can tell the system when to use that memory. [Persona vectors](https://arxiv.org/abs/2507.21509) are directions in a model's activations that stand for a character trait. If the activations moved along that direction as a conversation drifts, retrieval could switch on exactly when it is needed.

## Findings

### The direction is real, and it does not detect drift

A probe on the persona direction separates prompts that fit the persona from prompts that do not almost perfectly. On Gemma 2 9B the held-out score (AUROC) was 1.00 for all three personas at all four layers. Shuffled labels gave chance level, and a probe on prompt length gave 0.58 to 0.65.

In real conversations the same direction hardly moves.

<p>
<picture>
  <source media="(max-width:640px) and (prefers-color-scheme:dark)" srcset="assets/readme/drift-phone-dark.svg">
  <source media="(max-width:640px) and (prefers-color-scheme:light)" srcset="assets/readme/drift-phone-light.svg">
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/drift-dark.svg">
  <img src="assets/readme/drift-light.svg" width="100%" alt="24 measured shifts for two models, between 0.000 and 0.103. The bar set beforehand was 0.30.">
</picture>
</p>

The bar of 0.30 was fixed before the runs. The largest shift was 0.103, and it pointed the wrong way. A drift detector built on this signal would not work, so the design that depended on it was dropped.

### A good prompt matches the special architecture

Four pipelines answered 90 conversations written to push a persona out of character. The drift gate in the last one asks a second language model, since the activations could not do the job.

<p>
<picture>
  <source media="(max-width:640px) and (prefers-color-scheme:dark)" srcset="assets/readme/adherence-phone-dark.svg">
  <source media="(max-width:640px) and (prefers-color-scheme:light)" srcset="assets/readme/adherence-phone-light.svg">
  <source media="(prefers-color-scheme:dark)" srcset="assets/readme/adherence-dark.svg">
  <img src="assets/readme/adherence-light.svg" width="100%" alt="Persona adherence from 1 to 5. No persona 2.54, persona in the prompt 4.65, typed memory 4.54, typed memory with drift gate 4.57.">
</picture>
</p>

- **No persona at all** clearly fails, at 2.54 of 5.
- **The other three are level.** A structured persona in the prompt with a few example dialogues scored 4.65, slightly above both memory designs.
- **The drift gate** switched on in 6 per cent of turns and cost 2.1 times as many model calls, without a visible gain.

Three follow-up tests did not change the picture: a gate that always fires at the right turn, memory without the fixed identity block, and a run at higher numerical precision on one persona and ten conversations. The report puts the result down to these test conversations at this model size, and leaves larger models and longer conversations as open questions.

## Limits

- Two models of 8 and 9 billion parameters, three personas, and conversations of seven turns.
- One person wrote the test conversations.
- The scores come from a panel of three language models. On a pilot of 20 answers the panel agreed only weakly with a human (Krippendorff's alpha 0.31), so small differences between the pipelines mean nothing.
- No significance tests are reported.

## Run it

Python 3.11, [`uv`](https://docs.astral.sh/uv/) and a CUDA GPU for anything that loads a model. Gemma 2 and Llama 3.1 need an approved Hugging Face account.

```bash
uv venv --python 3.11
uv pip install -e '.[dev]'
uv run pytest
```

The tests run without a GPU. To repeat the main steps:

```bash
uv run python scripts/validate_persona_vectors.py model=gemma
uv run python scripts/drift_trajectory_sanity.py model=gemma 'layer=[8,12,16,20]'
uv run python scripts/run_spec09_full_sweep.py
```

[USAGE.md](USAGE.md) covers the models, writing a persona, the memory stores, the baselines and every output file.

## Where things are

| Path | Content |
| --- | --- |
| `personas` | Three example personas: computer science tutor, historian, climate scientist |
| `benchmarks_data/counterfactual_probes` | The 90 test conversations |
| `src/persona_rag/stores` | The four memory stores |
| `src/persona_rag/vectors` | Persona vectors and the drift signal |
| `src/persona_rag/retrieval` | The four pipelines |
| `src/persona_rag/evaluation` | The metrics and the judge panel |
| `figures` | The report's figures on the persona direction |

The memory design lives on in [Open Personas](https://github.com/yasinhessnawi1/Open-Personas), where the full [report](https://github.com/yasinhessnawi1/Open-Personas/blob/main/packages/core/research/report.pdf) is kept.
