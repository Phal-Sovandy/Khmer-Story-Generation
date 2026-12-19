# Khmer Story Generation

Generating Khmer folk stories word by word. Compares a GRU and a Transformer trained from scratch with a small pretrained Khmer model (Goldfish), used both as it is and fully fine-tuned on the stories.

Give it the start of a story:

> កាលពីព្រេងនាយ មានស្ដេចមួយអង្គ (*Once upon a time there was a king*)

and it writes the next words.

## What's inside

| File | What it is |
|---|---|
| `khmer_story.jsonl` | 244 Khmer folk stories, one per line (`title`, `content`) |
| `notebook.ipynb` | Everything: dataset statistics, pipeline, all four models, training, generation, comparison, and the written report (Q1–Q4) |
| `khmer_story_pipeline.svg` | Pipeline diagram (used in the notebook and here) |

Training saves `gru_best.pt` and `transformer_best.pt` (the best checkpoint of each model). They're git-ignored because they're large.

## How it works

![Pipeline](khmer_story_pipeline.svg)

- **Tokens:** Khmer has no spaces between words, but most stories mark word boundaries with zero-width spaces. These become normal spaces, so each word is one token (~15k words).
- **Data:** split 80/10/10 by story, then cut into 64-word windows. The target is the same window shifted by one word.
- **Models:**
  - GRU: 2 layers, 512 hidden units.
  - Transformer: 6 layers, decoder-only (encoder layers with a causal mask), with a learned relative position bias instead of positional embeddings.
  - Goldfish: [`goldfish-models/khm_khmr_100mb`](https://huggingface.co/goldfish-models/khm_khmr_100mb), a 125M GPT-2 model pretrained on ~100 MB of Khmer, used as it is and also fully fine-tuned on our training stories (best epoch kept).
- **Generation:** temperature sampling, top-p (nucleus) sampling, and beam search.
- **Evaluation:** perplexity per word on the test stories (comparable across tokenizers), plus reading the samples.

## Results

| Model | Params | Test perplexity (per word) |
|---|---|---|
| GRU | 14.5M | 422 |
| Transformer | 22.4M | 401 |
| Goldfish (pretrained) | 125M | 260 |
| Goldfish (fine-tuned) | 125M | 186 |

The fine-tuned Goldfish is clearly best: it writes in the folk-tale style with characters and dialogue, but repeats phrases. The untouched Goldfish is fluent but writes news-style text. Our two models pick up the folk-tale vocabulary but don't write coherent sentences. Everything overfits quickly because the dataset is small (fine-tuning peaks at epoch 3). See Q4 at the end of the notebook for limitations and next steps.

## Run it

```bash
pip install torch tokenizers transformers scikit-learn numpy matplotlib seaborn
```

Open `notebook.ipynb` and run all cells. It runs on Apple Silicon (MPS) or CPU, and downloads Goldfish (~500 MB) on first run. Training the two small models takes about 10–15 minutes on an M-series Mac, and fine-tuning Goldfish under a minute per epoch.
