# learn-bert

A short notebook course on BERT that I put together for students who know a bit of Python and neural networks and want to understand what BERT actually does, without wading through the full paper on day one.

Each notebook takes one idea and walks through it slowly: first with a toy example small enough to check by hand, then with a real (tiny) pretrained BERT. Everything uses Keras / TensorFlow and NumPy.

![attention animation](images/attention_flow.gif)

## The notebooks

| # | notebook | what it covers |
|---|---|---|
| 00 | [`00_why_bert.ipynb`](00_why_bert.ipynb) | why one vector per word is not enough; "bank" by the river vs "bank" with money |
| 01 | [`01_self_attention_gently.ipynb`](01_self_attention_gently.ipynb) | self-attention in four NumPy steps, then queries, keys and values |
| 02 | [`02_transformer_encoder.ipynb`](02_transformer_encoder.ipynb) | multi-head attention, position embeddings, the encoder block and the stack |
| 03 | [`03_masked_language_modeling.ipynb`](03_masked_language_modeling.ipynb) | how BERT is pretrained: the 15% masking game and next sentence prediction |
| 04 | [`04_tokenization_wordpiece.ipynb`](04_tokenization_wordpiece.ipynb) | WordPiece, `[CLS]` / `[SEP]` / `[MASK]`, segment and position embeddings |
| 05 | [`05_finetune_bert.ipynb`](05_finetune_bert.ipynb) | feature extraction and fine-tuning on a small sentiment dataset |

Go in order if BERT is new to you. If you already know attention, 03 to 05 stand on their own.

![masking animation](images/masking.gif)

## Running it

**Colab:** open a notebook, uncomment the `pip install` line in the first code cell and run it. Colab may ask you to restart the runtime once after installing.

**Locally:**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

No GPU needed. Every notebook finishes in under a minute on a laptop CPU (05 is the slowest, about half a minute of training). Notebooks 00, 02, 03, 04 and 05 download a small pretrained BERT the first time (`bert_tiny_en_uncased`, 2 layers, about 17 MB) and cache it.

## What's in the folders

* `images/` - all diagrams and animations used in the notebooks.
* `scripts/make_figures.py` - the matplotlib code that draws every one of them. Run `python scripts/make_figures.py` to regenerate or tweak them.
* `data/` - 800 training and 300 test sentences taken from SST-2 (the Stanford Sentiment Treebank, Socher et al., 2013, binary version from GLUE). `scripts/make_small_sst2.py` shows how they were sampled.

## Papers behind it

* Vaswani et al. (2017). *Attention Is All You Need.*
* Devlin, Chang, Lee, Toutanova (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.*
* Turc, Chang, Lee, Toutanova (2019). *Well-Read Students Learn Better: On the Importance of Pre-training Compact Models.* (the tiny BERT used here)
* Liu et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.*
* Socher et al. (2013). *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.*

If something is unclear or broken, open an issue and I'll take a look.
