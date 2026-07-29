# Transformer Pipeline Lab

This project demonstrates three natural-language processing tasks with the
Hugging Face Transformers `pipeline` abstraction:

1. sentiment analysis;
2. zero-shot classification; and
3. text generation.

Each pipeline receives three inputs, including deliberately ambiguous or
adversarial examples. The script prints the complete responses and saves them
to `results.json`.

## Setup and execution

Use Python 3.10–3.13. The first run downloads approximately 2 GB of model files,
so it needs an internet connection and may take several minutes.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS or Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install and run:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python nlp_pipeline_lab.py
```

The pipelines use CPU by default. To use a configured GPU, pass `device=0` to
each `pipeline(...)` call.

## Implementation

### Sentiment analysis

The sentiment pipeline uses
`distilbert-base-uncased-finetuned-sst-2-english`. It predicts `POSITIVE` or
`NEGATIVE` and a confidence score. Inputs include an easy positive sentence, a
mixed review, and sarcasm.

### Zero-shot classification

The zero-shot pipeline uses `facebook/bart-large-mnli`. Candidate labels are
supplied at inference time, so no additional training is required. The task is
single-label (`multi_label=False`), which forces scores across the labels to
compete.

### Text generation

The generation pipeline uses GPT-2. Greedy decoding (`do_sample=False`) makes
the run deterministic and therefore easier to reproduce and discuss.
`max_new_tokens` limits each continuation to 35 tokens.

## Observations and failure analysis

The following results were recorded on July 29, 2026, using Python 3.12.13 on
CPU. Model versions and decoding options are pinned, but small numerical
differences can still occur across hardware and library builds. The complete
machine-readable responses are committed in `results.json`.

### 1. Sentiment analysis: mixed sentiment and sarcasm

The easy sentence was classified `POSITIVE` with **0.9998** confidence. The
sentence **“The camera is excellent, but the battery is awful.”** was classified
`NEGATIVE` with **0.9962** confidence. This is surprising because the review
contains strong positive and negative aspects, while the very high score hides
that ambiguity. The model appears to favor the negative clause after “but.”

The sarcastic sentence **“Great, another update that deleted all my settings.”**
was correctly classified `NEGATIVE`, but with a surprisingly high **0.9904**
confidence despite the explicitly positive cue “Great.” This example did not
produce the incorrect label anticipated before the run, but it still
demonstrates that a single label and confidence number cannot reveal whether the
model actually understood sarcasm or simply reacted to “deleted.”

**Hypothesis:** SST-2 contains only binary document-level labels, and the small
DistilBERT model has limited training signal for aspect-level sentiment and
sarcasm. A three-way model with a `NEUTRAL` or `MIXED` label, or an
aspect-based sentiment model, would better fit these examples.

### 2. Zero-shot classification: overlapping and ambiguous labels

For **“Apple released a lighter laptop for students,”** the model returned
`technology` (**0.6684**), `education` (**0.3263**), and `fruit` (**0.0053**).
The top label is reasonable, but forcing one winner hides a substantial
education interpretation. Interestingly, the lexical ambiguity of “Apple”
barely affected the fruit score.

For **“The striker's new contract is worth $80 million,”** the model ranked
`business` first (**0.6553**) and `sports` second (**0.3357**). This was the
surprising result for this task: “striker” is an explicit sports role, yet the
financial wording dominated. The result is defensible, but the “correct” answer
changes with the user's classification goal.

**Hypothesis:** zero-shot classification converts each label into a natural
language inference hypothesis. Short labels provide little context, overlapping
labels violate the single-label assumption, and scores are relative to the
candidate set. Descriptive labels and `multi_label=True` would better represent
multi-topic text.

### 3. Text generation: factuality and incoherent continuation

The prompt **“The capital of Australia is”** failed to provide Canberra. It
continued: **“the world's largest producer of coal...”** This is grammatically
plausible but factually and syntactically wrong: a capital is a city, not a
country or industry. It is the clearest incorrect result in the experiment.

The 2050 prompt claimed that the most important invention was the transistor,
then repeated **“The transistor was a transistor”** and **“a wide range of”**.
The transistor was invented in the twentieth century, so the continuation is
temporally inconsistent as well as repetitive. The mysterious-box output also
repeated **“large, black”** and abruptly introduced a black hole. These are
generated associations, not verified facts.

**Hypothesis:** GPT-2 is a general next-token model rather than a fact-checking
or instruction-following system. Greedy decoding improves reproducibility but
can amplify repetitive, locally likely sequences. Retrieval from a trusted
source and explicit fact verification would be needed for factual use.

## Broader limitations

- Pipeline confidence scores are not guaranteed to be calibrated probabilities.
- Model training data can contain social biases that appear in classifications
  or generations.
- Results depend on the wording of inputs and candidate labels.
- Generated text can be fluent while being false.

## Repository contents

- `nlp_pipeline_lab.py` — implementation and test inputs
- `requirements.txt` — pinned dependencies
- `results.json` — complete output captured from the documented run

## Submission

Create a public GitHub repository, add these files, run the script once to
review `results.json`, and push:

```bash
git init
git add nlp_pipeline_lab.py requirements.txt README.md results.json .gitignore
git commit -m "Complete transformer pipeline lab"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/transformer-pipeline-lab.git
git push -u origin main
```

Submit the public repository URL for evaluation.
