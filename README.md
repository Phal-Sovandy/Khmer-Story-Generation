# Khmer Story Generation

Training small language models to continue Khmer folk stories, word by word. Compares a GRU with a decoder-only Transformer.

Give it the start of a story:

> កាល ពី ព្រេង នាយ មាន មនុស្ស កម្សត់ ពីរ នាក់ ប្ដី ប្រពន្ធ

and it writes the next words.

## What's inside

| File | What it is |
|---|---|
| `khmer_story.jsonl` | 244 Khmer folk stories, one per line (`title`, `content`) |
| `notebook.ipynb` | Everything: data prep, tokenizer, both models, training, generation, comparison |

Training saves `gru_best.pt` and `transformer_best.pt` (the best checkpoint of each model). They're not in the repo because they're large.

## How it works

- **Tokenizer:** word-level, splitting on whitespace (zero-width spaces are turned into normal spaces first). About 15k words.
- **Data:** stories are cut into 64-word windows. The target is the same window shifted by one word.
- **Models:**
  - GRU: 2 layers, 512 hidden units.
  - Transformer: 6 layers, decoder-only (encoder layers with a causal mask), with a learned relative position bias instead of positional embeddings.
- **Generation:** temperature sampling, top-p (nucleus) sampling, and beam search.

## Results

| Model | Params | Best val perplexity | Test perplexity |
|---|---|---|---|
| GRU | 14.5M | 410 | 512 |
| Transformer | 22.4M | 316 | 362 |

The Transformer does better and writes more coherent text. Both overfit after about 10–15 epochs, since the dataset is small. See the end of the notebook for next steps.

## Run it

```bash
pip install torch tokenizers scikit-learn numpy matplotlib seaborn
```

Open `notebook.ipynb` and run all cells. It runs on Apple Silicon (MPS) or CPU. Training both models takes roughly 15–25 minutes on an M-series Mac.
