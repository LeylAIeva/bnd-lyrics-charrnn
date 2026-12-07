# Character-level lyrics generator (PyTorch)

A learning project: generating song lyrics one character at a time, built step by step from a simple counting baseline up to an LSTM, and evaluated on songs the model never saw during training.

## Results

Validation loss (cross-entropy per character) on 2 held-out songs. The model was trained on 10 songs.

| Model | Best val loss |
|---|---|
| Random guess (60 characters) | 4.09 |
| Counting baseline (character pairs, trained on train songs only) | 2.56 |
| RNN (hidden size 64) | 2.18 |
| LSTM (hidden size 64) | 2.08 |
| LSTM + dropout 0.3 | 2.09 |

- Neural models clearly beat the counting baseline on unseen songs (about 0.4-0.5 lower loss).
- The differences between RNN, LSTM and LSTM + dropout are small. With only 2 validation songs the loss moves by about ±0.05 between evaluations, so I cannot say which of the three is best.
- All models start to overfit after roughly 1000-1500 training steps: train loss keeps falling while val loss goes up. Dropout slows this down but does not remove it.
- Generated text contains some real words and the right line structure, but most of it is not meaningful.

## What I did

1. `01_data` - cleaning the lyrics (removing section labels, fixing odd characters) and building one text with a song separator.
2. `02_ngram_baseline` - counting which character follows which and sampling from it.
3. `03_mlp` - embedding + linear layer trained with Adam (still sees only one previous character).
4. `04_rnn` - an RNN written by hand (hidden state, `tanh`), trained with batches and gradient clipping.
5. `05_lstm` - train/val split by songs, `nn.RNN` / `nn.LSTM`, dropout, temperature sampling.

## What I learned

<2-3 sentences in your own words: for example what overfitting looked like in the loss curves, what the hidden state does, and what surprised you.>

## Limitations

- Very small dataset: 12 songs, about 18,000 characters. Validation uses only 2 songs, so the numbers are noisy.
- Character-level models need much more text to produce real sentences.
- <anything else you noticed>

## Data

The lyrics are copyrighted and are **not included** in this repository. To run the notebooks, create `data/lyrics.csv` with columns `title` and `lyrics` (one song per row). `01_data.ipynb` creates `data/lyrics_clean.txt` from it.

## How to run

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install torch pandas ipykernel
```

Then run the notebooks in order: `01_data`, `02_ngram_baseline`, `03_mlp`, `04_rnn`, `05_lstm`.