"""
Draws every diagram and animation used in the notebooks.

Run from the repo root:
    python scripts/make_figures.py

Everything here is plain matplotlib (plus Pillow for writing the GIFs),
so you can change colours, sentences or frame counts and regenerate.
The attention numbers in the GIFs are a hand-made toy example meant to
show the idea, they are not read from a trained model.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.animation import FuncAnimation, PillowWriter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(OUT, exist_ok=True)

# a small palette I reuse everywhere
BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8C8C8C", "#8172B2"
LIGHT = {"blue": "#DCE6F2", "orange": "#F8E0CF", "green": "#DDEEDF", "red": "#F2D7D8",
         "grey": "#EEEEEE", "purple": "#E4E0F0", "yellow": "#FFF3C4"}


def box(ax, x, y, w, h, text, fc, ec="#333333", fs=11, weight="normal", r=0.08):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight=weight)


def arrow(ax, x0, y0, x1, y1, color="#333333", lw=1.5, style="-|>", ms=12):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms,
                                 color=color, lw=lw))


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- 1
def static_vs_contextual():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax in axes:
        ax.set_xlim(-0.2, 1.25); ax.set_ylim(-0.2, 1.15)
        ax.axhline(0, color=GREY, lw=0.6); ax.axvline(0, color=GREY, lw=0.6)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    ax = axes[0]
    ax.set_title("Static embedding (word2vec, GloVe)\none vector per word, whatever the sentence", fontsize=11)
    ax.annotate("", xy=(0.75, 0.62), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=2.5))
    ax.text(0.78, 0.66, '"bank"', color=PURPLE, fontsize=12, weight="bold")
    ax.text(0.02, 1.02, '"we sat on the river bank"', fontsize=9.5, color="#444")
    ax.text(0.02, 0.93, '"I opened a bank account"', fontsize=9.5, color="#444")
    ax.text(0.62, 0.12, "both sentences get\nthe exact same arrow", fontsize=9.5, color="#444", style="italic")

    ax = axes[1]
    ax.set_title("Contextual embedding (BERT)\nthe vector depends on the neighbours", fontsize=11)
    ax.annotate("", xy=(0.25, 0.9), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.5))
    ax.text(0.05, 0.98, '"bank" near river, water, grass', color=GREEN, fontsize=10, weight="bold")
    ax.annotate("", xy=(0.95, 0.25), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.5))
    ax.text(0.55, 0.33, '"bank" near money,\naccount, loan', color=ORANGE, fontsize=10, weight="bold")
    save(fig, "static_vs_contextual.png")


# ---------------------------------------------------------------- 2
def qkv_diagram():
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.2); ax.axis("off")
    box(ax, 0.2, 1.6, 1.4, 1.0, "token\nvectors\nX", LIGHT["grey"], fs=10)
    names = [("Q = X·Wq\n(what am I\nlooking for?)", LIGHT["blue"], 3.0),
             ("K = X·Wk\n(what do I\noffer?)", LIGHT["orange"], 1.6),
             ("V = X·Wv\n(what do I\npass on?)", LIGHT["green"], 0.2)]
    for text, c, y in names:
        box(ax, 2.4, y, 1.9, 1.05, text, c, fs=9)
        arrow(ax, 1.6, 2.1, 2.4, y + 0.5)
    box(ax, 5.2, 2.15, 1.9, 1.0, "scores\nQ·Kᵀ / √d", LIGHT["purple"], fs=10)
    arrow(ax, 4.3, 3.5, 5.2, 2.8); arrow(ax, 4.3, 2.1, 5.2, 2.5)
    box(ax, 7.4, 2.15, 1.5, 1.0, "softmax\n(rows sum to 1)", LIGHT["yellow"], fs=9.5)
    arrow(ax, 7.1, 2.65, 7.4, 2.65)
    box(ax, 9.2, 1.3, 1.6, 1.0, "weights · V\n= new vectors", LIGHT["red"], fs=9.5)
    arrow(ax, 8.15, 2.15, 9.6, 2.3); arrow(ax, 4.3, 0.7, 9.4, 1.3)
    ax.text(5.5, 0.15, "Every token asks a question (Q), every token holds a label (K) and some content (V).",
            ha="center", fontsize=9.5, style="italic", color="#444")
    save(fig, "qkv_diagram.png")


# ---------------------------------------------------------------- 3 (GIF)
TOY_TOKENS = ["the", "animal", "was", "tired", "so", "it", "slept"]
# hand-made attention pattern, rows = the token doing the looking
TOY_ATT = np.array([
    [.40, .35, .05, .05, .05, .05, .05],
    [.10, .45, .10, .15, .05, .10, .05],
    [.05, .30, .30, .25, .03, .04, .03],
    [.03, .45, .15, .30, .02, .03, .02],
    [.05, .10, .15, .25, .30, .05, .10],
    [.04, .62, .04, .10, .04, .12, .04],
    [.03, .30, .05, .12, .05, .30, .15],
])


def attention_flow_gif():
    n = len(TOY_TOKENS)
    xs = np.linspace(0.6, 9.4, n)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))

    def draw(q):
        ax.clear(); ax.set_xlim(0, 10); ax.set_ylim(-0.4, 3.4); ax.axis("off")
        ax.set_title(f'"{TOY_TOKENS[q]}" looks at every word in the sentence', fontsize=12)
        w = TOY_ATT[q]
        for j in range(n):
            ax.plot([xs[q], xs[j]], [2.55, 0.75], color=BLUE, lw=0.5 + 14 * w[j], alpha=0.25 + 0.75 * w[j] / w.max(),
                    solid_capstyle="round")
            box(ax, xs[j] - 0.55, 0.2, 1.1, 0.5, TOY_TOKENS[j], LIGHT["grey"], fs=10)
            ax.text(xs[j], -0.25, f"{w[j]:.2f}", ha="center", fontsize=9, color=BLUE)
        for j in range(n):
            fc = LIGHT["yellow"] if j == q else "white"
            box(ax, xs[j] - 0.55, 2.6, 1.1, 0.5, TOY_TOKENS[j], fc, ec=ORANGE if j == q else "#BBBBBB",
                fs=10, weight="bold" if j == q else "normal")

    anim = FuncAnimation(fig, draw, frames=n, interval=1100)
    anim.save(os.path.join(OUT, "attention_flow.gif"), writer=PillowWriter(fps=1), dpi=80)
    plt.close(fig)
    print("wrote attention_flow.gif")


# ---------------------------------------------------------------- 4
def encoder_block():
    fig, ax = plt.subplots(figsize=(5.2, 7.2))
    ax.set_xlim(0, 6); ax.set_ylim(0, 10); ax.axis("off")
    box(ax, 1.5, 0.3, 3, 0.8, "input vectors (one per token)", LIGHT["grey"], fs=9.5)
    box(ax, 1.5, 2.0, 3, 1.1, "multi-head\nself-attention", LIGHT["blue"], fs=11)
    box(ax, 1.5, 3.9, 3, 0.8, "add  &  layer norm", LIGHT["yellow"], fs=10)
    box(ax, 1.5, 5.5, 3, 1.1, "feed-forward\n(same small MLP per token)", LIGHT["green"], fs=10)
    box(ax, 1.5, 7.4, 3, 0.8, "add  &  layer norm", LIGHT["yellow"], fs=10)
    box(ax, 1.5, 9.0, 3, 0.8, "output vectors (same shape)", LIGHT["grey"], fs=9.5)
    for y0, y1 in [(1.1, 2.0), (3.1, 3.9), (4.7, 5.5), (6.6, 7.4), (8.2, 9.0)]:
        arrow(ax, 3, y0, 3, y1)
    # residual paths
    ax.plot([1.5, 0.7, 0.7, 1.5], [1.5, 1.5, 4.3, 4.3], color=RED, lw=1.6, ls="--")
    ax.plot([1.5, 0.7, 0.7, 1.5], [5.0, 5.0, 7.8, 7.8], color=RED, lw=1.6, ls="--")
    ax.text(0.15, 2.9, "shortcut", rotation=90, color=RED, fontsize=9)
    ax.text(0.15, 6.4, "shortcut", rotation=90, color=RED, fontsize=9)
    ax.add_patch(FancyBboxPatch((1.2, 1.7), 3.6, 6.8, boxstyle="round,pad=0.05", fc="none", ec=PURPLE, lw=1.2, ls=":"))
    ax.text(4.95, 5.0, "one encoder\nlayer", color=PURPLE, fontsize=9.5)
    save(fig, "encoder_block.png")


# ---------------------------------------------------------------- 5 (GIF)
def encoder_stack_gif():
    n_layers = 4
    tokens = ["[CLS]", "river", "bank", "[SEP]"]
    rng = np.random.default_rng(7)
    cols = [rng.random((len(tokens), 3)) * 0.6 + 0.3 for _ in range(n_layers + 1)]
    fig, ax = plt.subplots(figsize=(6.5, 6))

    def draw(f):
        ax.clear(); ax.set_xlim(0, 10); ax.set_ylim(-0.5, 11); ax.axis("off")
        ax.set_title("Vectors climb the encoder stack", fontsize=12)
        for i in range(n_layers):
            y = 1.6 + i * 2.2
            active = (f - 1) == i
            box(ax, 1.0, y, 8, 1.3, f"encoder layer {i + 1}", LIGHT["blue"] if active else LIGHT["grey"],
                ec=BLUE if active else "#999999", fs=10, weight="bold" if active else "normal")
        level = min(f, n_layers)
        y = 0.2 if level == 0 else 1.6 + (level - 1) * 2.2 + 1.45
        for j, t in enumerate(tokens):
            x = 1.6 + j * 2.0
            ax.add_patch(plt.Rectangle((x, y), 0.9, 0.55, fc=cols[level][j], ec="#333333"))
            if level == 0:
                ax.text(x + 0.45, y - 0.3, t, ha="center", fontsize=9)
        ax.text(9.6, y + 0.2, "x" if level == 0 else f"h{level}", fontsize=10, color=PURPLE)
        if f == n_layers + 1:
            ax.text(5, 10.6, "same shape out as in: (tokens × hidden size)", ha="center", fontsize=10, color=GREEN)

    anim = FuncAnimation(fig, draw, frames=n_layers + 2, interval=900)
    anim.save(os.path.join(OUT, "encoder_stack.gif"), writer=PillowWriter(fps=1.2), dpi=75)
    plt.close(fig)
    print("wrote encoder_stack.gif")


# ---------------------------------------------------------------- 6 (GIF)
def masking_gif():
    words = ["the", "cat", "sat", "on", "the", "warm", "mat", "near", "the", "door"]
    picked = {1: "[MASK]", 6: "[MASK]"}      # 2 of 10 positions, roughly 15-20%
    # stages: 0 plain, 1 pick, 2 replace, 3 predict
    fig, ax = plt.subplots(figsize=(9, 3.0))
    xs = np.linspace(0.6, 9.4, len(words))
    titles = ["Start with an ordinary sentence",
              "Pick about 15% of the tokens at random",
              "Hide them behind [MASK]",
              "The model has to guess the hidden words",
              "The loss only counts the hidden positions"]

    def draw(stage):
        ax.clear(); ax.set_xlim(0, 10); ax.set_ylim(-0.6, 2.4); ax.axis("off")
        ax.set_title(titles[stage], fontsize=12)
        for i, w in enumerate(words):
            fc, txt, ec = "white", w, "#BBBBBB"
            if i in picked and stage >= 1:
                fc, ec = LIGHT["yellow"], ORANGE
            if i in picked and stage >= 2:
                txt, fc = "[MASK]", LIGHT["red"]
            box(ax, xs[i] - 0.45, 0.8, 0.9, 0.55, txt, fc, ec=ec, fs=8.5 if txt == "[MASK]" else 10)
            if i in picked and stage >= 3:
                arrow(ax, xs[i], 0.75, xs[i], 0.15, color=GREEN)
                ax.text(xs[i], -0.25, f"{w}?", ha="center", fontsize=10, color=GREEN, weight="bold")
            if stage == 4 and i not in picked:
                ax.text(xs[i], 0.45, "skip", ha="center", fontsize=7.5, color=GREY)

    anim = FuncAnimation(fig, draw, frames=len(titles), interval=1300)
    anim.save(os.path.join(OUT, "masking.gif"), writer=PillowWriter(fps=0.8), dpi=80)
    plt.close(fig)
    print("wrote masking.gif")


# ---------------------------------------------------------------- 7
def nsp_pairs():
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.4); ax.axis("off")
    ax.set_title("Next sentence prediction: does B really follow A?", fontsize=12)
    box(ax, 0.2, 1.9, 3.4, 0.8, "A: the storm knocked out the power", LIGHT["blue"], fs=9.5)
    box(ax, 3.8, 1.9, 3.4, 0.8, "B: so we ate dinner by candlelight", LIGHT["green"], fs=9.5)
    box(ax, 7.6, 1.9, 2.2, 0.8, "IsNext", LIGHT["green"], ec=GREEN, fs=11, weight="bold")
    box(ax, 0.2, 0.4, 3.4, 0.8, "A: the storm knocked out the power", LIGHT["blue"], fs=9.5)
    box(ax, 3.8, 0.4, 3.4, 0.8, "B: penguins cannot fly", LIGHT["red"], fs=9.5)
    box(ax, 7.6, 0.4, 2.2, 0.8, "NotNext", LIGHT["red"], ec=RED, fs=11, weight="bold")
    arrow(ax, 7.2, 2.3, 7.6, 2.3); arrow(ax, 7.2, 0.8, 7.6, 0.8)
    save(fig, "nsp_pairs.png")


# ---------------------------------------------------------------- 8
def bert_input_embeddings():
    # the layout follows Figure 2 of the BERT paper (Devlin et al., 2019)
    toks = ["[CLS]", "my", "dog", "is", "cute", "[SEP]", "he", "likes", "play", "##ing", "[SEP]"]
    seg = ["A"] * 6 + ["B"] * 5
    n = len(toks)
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(-1.9, n + 0.2); ax.set_ylim(-0.3, 5.4); ax.axis("off")
    rows = [("Input", 4.4, None), ("Token\nembeddings", 3.2, LIGHT["yellow"]),
            ("Segment\nembeddings", 1.9, None), ("Position\nembeddings", 0.6, LIGHT["grey"])]
    for label, y, _ in rows:
        ax.text(-1.0, y + 0.3, label, ha="center", va="center", fontsize=9.5, weight="bold")
    for i, t in enumerate(toks):
        special = t.startswith("[")
        box(ax, i + 0.05, 4.4, 0.9, 0.6, t, LIGHT["red"] if special else "white", fs=9)
        box(ax, i + 0.05, 3.2, 0.9, 0.6, f"E$_{{{t.replace('#', '')}}}$" if not special else f"E$_{{{t[1:-1]}}}$",
            LIGHT["yellow"], fs=8)
        box(ax, i + 0.05, 1.9, 0.9, 0.6, f"E$_{seg[i]}$", LIGHT["green"] if seg[i] == "A" else LIGHT["blue"], fs=9)
        box(ax, i + 0.05, 0.6, 0.9, 0.6, f"E$_{{{i}}}$", LIGHT["grey"], fs=9)
        ax.text(i + 0.5, 2.95, "+", ha="center", fontsize=12)
        ax.text(i + 0.5, 1.65, "+", ha="center", fontsize=12)
    ax.text(n / 2, 0.05, "the three vectors are added element by element, then layer-normalised",
            ha="center", fontsize=9.5, style="italic", color="#444")
    save(fig, "bert_input_embeddings.png")


# ---------------------------------------------------------------- 9 (GIF)
TOY_VOCAB = {"un", "##believ", "##able", "##ably", "##ly", "play", "##ing", "##s", "believe", "able"}


def wordpiece_steps(word, vocab):
    """Greedy longest-match-first, recording each attempt for the animation."""
    steps, pieces, start = [], [], 0
    while start < len(word):
        end, found = len(word), None
        while end > start:
            cand = word[start:end] if start == 0 else "##" + word[start:end]
            ok = cand in vocab
            steps.append((start, end, cand, ok, list(pieces)))
            if ok:
                found = cand
                break
            end -= 1
        if found is None:
            return steps, ["[UNK]"]
        pieces.append(found)
        start = end
    steps.append((len(word), len(word), None, True, list(pieces)))
    return steps, pieces


def wordpiece_gif():
    word = "unbelievably"
    steps, pieces = wordpiece_steps(word, TOY_VOCAB)
    # keep the GIF short: only show every attempt for the first piece region if it gets long
    fig, ax = plt.subplots(figsize=(8.5, 3.0))

    def draw(k):
        start, end, cand, ok, done = steps[k]
        ax.clear(); ax.set_xlim(-0.5, len(word) + 0.5); ax.set_ylim(-1.4, 2.0); ax.axis("off")
        ax.set_title("WordPiece: take the longest piece that is in the vocabulary", fontsize=11.5)
        for i, ch in enumerate(word):
            fc = "white"
            if start <= i < end and cand is not None:
                fc = LIGHT["green"] if ok else LIGHT["red"]
            elif i < start:
                fc = LIGHT["grey"]
            ax.add_patch(plt.Rectangle((i, 0.6), 0.95, 0.8, fc=fc, ec="#666666"))
            ax.text(i + 0.47, 1.0, ch, ha="center", va="center", fontsize=13, family="monospace")
        if cand is not None:
            ax.text(len(word) / 2, 0.1, f'try "{cand}"  ->  ' + ("in vocab, keep it" if ok else "not in vocab, shorten"),
                    ha="center", fontsize=10.5, color=GREEN if ok else RED)
        else:
            ax.text(len(word) / 2, 0.1, "done", ha="center", fontsize=11, color=GREEN, weight="bold")
        ax.text(len(word) / 2, -0.8, "pieces so far: " + ("  ".join(done) if done else "-"),
                ha="center", fontsize=11, family="monospace")

    anim = FuncAnimation(fig, draw, frames=len(steps), interval=500)
    anim.save(os.path.join(OUT, "wordpiece_greedy.gif"), writer=PillowWriter(fps=2), dpi=75)
    plt.close(fig)
    print("wrote wordpiece_greedy.gif", pieces, len(steps), "frames")


# ---------------------------------------------------------------- 10
def finetune_setup():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.6); ax.axis("off")
    box(ax, 0.1, 1.3, 2.0, 1.0, '"a gentle,\nfunny film"', LIGHT["grey"], fs=10)
    box(ax, 2.6, 1.3, 1.7, 1.0, "tokenizer\n+ [CLS] [SEP]", LIGHT["yellow"], fs=9.5)
    box(ax, 4.8, 0.8, 2.2, 2.0, "pretrained\nBERT encoder", LIGHT["blue"], fs=11, weight="bold")
    box(ax, 7.5, 1.3, 1.4, 1.0, "[CLS]\nvector", LIGHT["purple"], fs=10)
    box(ax, 9.4, 1.3, 1.5, 1.0, "small dense\nlayer ->\npos / neg", LIGHT["green"], fs=9)
    for a, b in [(2.1, 2.6), (4.3, 4.8), (7.0, 7.5), (8.9, 9.4)]:
        arrow(ax, a, 1.8, b, 1.8)
    ax.text(5.9, 3.2, "feature extraction: freeze this", ha="center", fontsize=9.5, color=RED)
    ax.text(5.9, 0.35, "fine-tuning: let these weights move a little too", ha="center", fontsize=9.5, color=GREEN)
    save(fig, "finetune_setup.png")


if __name__ == "__main__":
    static_vs_contextual()
    qkv_diagram()
    attention_flow_gif()
    encoder_block()
    encoder_stack_gif()
    masking_gif()
    nsp_pairs()
    bert_input_embeddings()
    wordpiece_gif()
    finetune_setup()
