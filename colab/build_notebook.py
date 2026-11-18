"""Builds BanglaDialect_Midterm.ipynb (no outputs). Run:  python build_notebook.py
Each PART is appended in order; Colab-ready: reads data from a public URL, no local files."""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": []}
cells = []
md = lambda t: cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip("\n")))

# =====================================================================================  TITLE
md("""
# Bangla Regional Dialect Identification
**CSC 4233 NLP, Section B: Mid-Term Project** | Group G08 | Members: MD Hozrat Ali Naeem (23-54595-3), Ahnaf Abid Riad (23-54594-3), Gazi Sajid Salman (23-55602-3)

**Task:** given a short Bangla sentence, predict its regional dialect (12-class text classification).
**Data:** BanglaDial (Mahi & Khan, Mendeley Data, DOI 10.17632/sx6ybcps2n.2, CC BY 4.0).
**How to run:** `Runtime -> Run all`. No uploads or manual setup are needed; the data is read from a public GitHub link.

| Part | Content |
|---|---|
| 1 | Setup, data loading, cleaning for a fair evaluation |
| 2 | Exploratory data analysis (EDA) |
| 3 | Preprocessing pipeline (reusable function) |
| 4 | Stratified train / validation / test split |
| 5 | Preprocessing ablation, representations (BoW, TF-IDF, character n-grams, Word2Vec, FastText), classical classifiers, per-class results |
| 6 | Character n-gram language model (statistical language model) |
| 7 | Stratified 5-fold cross-validation |
| 8 | Evaluation of the best model: confusion matrix, informative words, error analysis |
""")

# =====================================================================================  PART 1
md("""
## Part 1. Setup and data

### 1.1 Install and import
Colab already contains scikit-learn, pandas and matplotlib. We only install `gensim` (Word2Vec, FastText) and `nltk` (Bengali stop-word list).
All random seeds are fixed (`SEED = 42`) so that every number in the report can be reproduced.
""")
code("""
!pip -q install gensim nltk
""")
code("""
import os, re, random, unicodedata, warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED)
sns.set_theme(style="whitegrid")
pd.set_option("display.max_colwidth", 80)

# The dataset is read from a public GitHub link (the group GitHub repository).
DATA_URL = os.environ.get(
    "BANGLADIAL_URL",
    "https://raw.githubusercontent.com/GaziArnob/Bangla-Regional-Dialect-Identification/main/colab/banglaDial.csv")
# QUICK_RUN = True skips the 3.9 GB pretrained FastText download and the 5-fold cross-validation (fast demo run).
QUICK_RUN = False
print("Reading data from:", DATA_URL, "| QUICK_RUN =", QUICK_RUN)
""")

md("""
### 1.2 Load the dataset
BanglaDial has two columns: `sentence` (Bangla text) and `label` (dialect). We apply Unicode NFC normalisation immediately.
Bangla letters can be encoded in more than one way (for example `য়` can be one character or two), so without NFC identical-looking words would be counted as different words.
""")
code("""
raw = pd.read_csv(DATA_URL)
raw["sentence"] = raw["sentence"].astype(str).map(lambda s: unicodedata.normalize("NFC", s).strip())
print("shape:", raw.shape, "| columns:", raw.columns.tolist())
print("missing values:", raw.isna().sum().to_dict())
raw.sample(8, random_state=SEED)
""")

md("""
### 1.3 Remove duplicates and conflicting labels (before any split)
A random split of a dataset that contains repeated sentences puts the *same* sentence in both train and test, which inflates the score.
We therefore (a) drop sentences that appear under **more than one dialect label** (the label cannot be trusted), and (b) keep only one copy of each exact duplicate.

To compare sentences we build a comparison key that ignores punctuation and extra spaces.
**Important:** the key removes characters by Unicode category (`P` = punctuation, `S` = symbols). A shortcut such as the regex `[^\\w\\s]` is wrong for Bangla, because Python does not treat Bangla vowel signs (া, ি, ে ...) as word characters and would delete them.
""")
code("""
def norm_key(s):
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return re.sub(r"\\s+", " ", s).strip()

raw["key"] = raw["sentence"].map(norm_key)
n_start = len(raw)
raw = raw[raw["key"] != ""]
n_empty = n_start - len(raw)

labels_per_key = raw.groupby("key")["label"].nunique()
conflict_keys = set(labels_per_key[labels_per_key > 1].index)
n_conflict_texts = len(conflict_keys)
n_conflict_rows = raw["key"].isin(conflict_keys).sum()
raw = raw[~raw["key"].isin(conflict_keys)]

n_before_dup = len(raw)
df = raw.drop_duplicates("key").reset_index(drop=True)
n_dup = n_before_dup - len(df)

print(f"rows at start                          : {n_start}")
print(f"empty after cleaning                   : {n_empty}")
print(f"sentences with >1 label (removed)      : {n_conflict_texts} sentences = {n_conflict_rows} rows")
print(f"repeated copies (removed, 1 copy kept) : {n_dup}")
print(f"rows used for the experiments          : {len(df)}")
""")

# =====================================================================================  PART 2
md("""
## Part 2. Exploratory data analysis (EDA)
We look at the class distribution (is the data imbalanced?), the sentence length, and the most frequent words per class before and after preprocessing.
""")
md("### 2.1 Class distribution")
code("""
counts = df["label"].value_counts()
ratio = counts.max() / counts.min()
print(counts.to_string())
print(f"\\nlargest / smallest class = {counts.index[0]} / {counts.index[-1]} = {ratio:.1f} : 1  -> the data is imbalanced")

fig, ax = plt.subplots(figsize=(9, 4))
sns.barplot(x=counts.values, y=counts.index, color="#3b6ea5", ax=ax)
ax.set_xlabel("number of sentences"); ax.set_ylabel("dialect"); ax.set_title("Figure 1. Class distribution")
for i, v in enumerate(counts.values):
    ax.text(v + 60, i, str(v), va="center", fontsize=8)
plt.tight_layout(); plt.show()
""")
md("""
**Figure 1 interpretation:** *(write one line after you look at the figure: which classes are largest/smallest, and why this makes macro-F1 the right main metric)*
""")

md("### 2.2 Sentence length")
code("""
df["n_words"] = df["sentence"].str.split().str.len()
df["n_chars"] = df["sentence"].str.len()
print(df[["n_words", "n_chars"]].describe().round(1).to_string())

fig, ax = plt.subplots(figsize=(8, 3.6))
sns.histplot(df["n_words"], bins=range(1, 31), color="#3b6ea5", ax=ax)
ax.set_xlabel("words per sentence"); ax.set_title("Figure 2. Sentence length (words)")
plt.tight_layout(); plt.show()
""")
md("""
**Figure 2 interpretation:** *(one line: typical sentence length, and what very short sentences mean for n-gram / embedding models)*
""")

md("### 2.3 Sentence length per dialect")
code("""
order = df.groupby("label")["n_words"].median().sort_values().index
fig, ax = plt.subplots(figsize=(9, 4.2))
sns.boxplot(data=df, y="label", x="n_words", order=order, color="#9dc0e0", showfliers=False, ax=ax)
ax.set_xlabel("words per sentence"); ax.set_ylabel("dialect"); ax.set_title("Figure 3. Sentence length by dialect")
plt.tight_layout(); plt.show()
""")
md("""
**Figure 3 interpretation:** *(one line: do some dialects have systematically shorter or longer sentences? If yes, length could act as a shortcut and must be noted)*
""")

# =====================================================================================  PART 3
md("""
## Part 3. Preprocessing pipeline
One reusable function, `preprocess(text, ...)`. Every step is switchable, so the ablation study (later) can turn steps on and off.

| Step | What it does | Why |
|---|---|---|
| Unicode NFC | canonical form of every character | identical-looking words must be identical strings |
| Regex cleaning | removes URLs, HTML tags, emoji/symbols, Latin letters | BanglaDial is already clean, so this step is a safety net (we measure how often it fires) |
| Digits | optional: replace Bangla/ASCII digits with the token `NUM` | numbers carry no dialect information but may carry noise |
| Bangla tokeniser | keeps maximal runs of Bengali-block characters `[\\u0980-\\u09FF]+` | unlike `str.split()` or `\\w+`, it never cuts a word at a vowel sign |
| Stop-word removal | optional: NLTK Bengali stop-word list (about 390 words) | removes frequent function words |
| Stemming | optional: simple suffix stripper (rule based) | merges inflected forms |

*Case folding is not needed: Bangla has no upper/lower case and the corpus contains almost no English.*
Punctuation is already removed in the source data, so punctuation removal cannot be ablated; this is a limitation we report.
""")
code("""
import nltk
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

BN_STOP = {unicodedata.normalize("NFC", w) for w in stopwords.words("bengali")}
print("Bengali stop-words:", len(BN_STOP), "| examples:", sorted(BN_STOP)[:10])

URL_RE   = re.compile(r"(https?://\\S+|www\\.\\S+)")
HTML_RE  = re.compile(r"<[^>]+>|&\\w+;")
DIGIT_RE = re.compile(r"[0-9\\u09E6-\\u09EF]+")            # ASCII and Bangla digits
BN_TOKEN = re.compile(r"[\\u0980-\\u09FF]+")               # Bengali Unicode block

# A deliberately simple suffix list (longest first). Real Bangla morphology is much richer, see limitations below.
SUFFIXES = sorted(["গুলোকে", "গুলোর", "গুলির", "গুলো", "গুলি", "গুলা", "দেরকে", "দের", "েরা", "ের",
                   "কে", "রে", "তে", "টি", "টা", "টো", "খানা", "খানি", "রা", "ে", "র"], key=len, reverse=True)

def stem_word(w, min_len=2):
    for suf in SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= min_len:
            return w[: -len(suf)]
    return w

def tokenize(text, remove_stopwords=False, stem=False, mask_digits=False):
    t = unicodedata.normalize("NFC", str(text))
    t = URL_RE.sub(" ", t)
    t = HTML_RE.sub(" ", t)
    t = DIGIT_RE.sub(" NUM " if mask_digits else " ", t)
    out = []
    for chunk in t.split():
        if chunk == "NUM":
            out.append("NUM")
        else:
            out += BN_TOKEN.findall(chunk)
    if remove_stopwords:
        out = [w for w in out if w not in BN_STOP]
    if stem:
        out = [w if w == "NUM" else stem_word(w) for w in out]
    return out

def preprocess(text, **kw):
    return " ".join(tokenize(text, **kw))

demo = df["sentence"].sample(5, random_state=3).tolist() + ["আমি ১২৫ টাকা দিছি http://x.com <b>ভালো</b> 😀 hello"]
for s in demo:
    print("raw      :", s)
    print("tokens   :", preprocess(s))
    print("-stop    :", preprocess(s, remove_stopwords=True))
    print("-stop+stem:", preprocess(s, remove_stopwords=True, stem=True))
    print("digits   :", preprocess(s, mask_digits=True))
    print()
""")

md("""
### 3.1 How often do the cleaning rules actually fire?
The assignment asks for regex cleaning of URLs, HTML, emoji and numbers. We count how many sentences each rule touches, so the report can say honestly whether the step matters for this corpus.
""")
code("""
EMOJI_LIKE = re.compile(r"[^\\u0980-\\u09FF\\s0-9A-Za-z]")
has = lambda rx: df["sentence"].map(lambda t: bool(rx.search(t)))
rules = {
    "URL": has(URL_RE),
    "HTML tag / entity": has(HTML_RE),
    "digits (ASCII or Bangla)": has(DIGIT_RE),
    "Latin letters": has(re.compile(r"[A-Za-z]")),
    "emoji / other symbols": has(EMOJI_LIKE),
}
pd.DataFrame({"sentences affected": {k: int(v.sum()) for k, v in rules.items()}}).assign(
    percent=lambda t: (t["sentences affected"] / len(df) * 100).round(3))
""")

md("""
### 3.2 Most frequent words per class, before and after preprocessing
*Before* = plain whitespace tokens. *After* = tokeniser + stop-word removal + stemming.
""")
code("""
def top_words(tokenizer, k=7):
    rows = {}
    for lab, g in df.groupby("label"):
        c = Counter(w for s in g["sentence"] for w in tokenizer(s))
        rows[lab] = " | ".join(w for w, _ in c.most_common(k))
    return pd.Series(rows)

tw = pd.DataFrame({
    "before (raw tokens)": top_words(str.split),
    "after (stop-words removed + stemmed)": top_words(lambda s: tokenize(s, remove_stopwords=True, stem=True)),
})
tw
""")
code("""
vocab_raw = len({w for s in df["sentence"] for w in s.split()})
vocab_pre = len({w for s in df["sentence"] for w in tokenize(s, remove_stopwords=True, stem=True)})
print(f"vocabulary size  raw tokens: {vocab_raw}   after preprocessing: {vocab_pre}   (-{(1 - vocab_pre / vocab_raw) * 100:.1f}%)")
""")
md("""
**Limitations of Bangla stemming (for the report):** our stemmer only strips a short list of common suffixes. It cannot handle irregular verb forms, and **dialect verb endings differ from standard Bangla** (for example Chittagonian and Sylheti verb forms), so it may merge forms that are actually dialect markers or fail to merge real inflections. The ablation in Part 5 measures whether stemming and stop-word removal help or hurt dialect identification.
""")

# =====================================================================================  PART 4
md("""
## Part 4. Train / validation / test split
Stratified **70 / 15 / 15** split with a fixed seed. Stratification keeps the class proportions identical in all three parts, which matters for the small classes (for example Rajshahi).
The test set is **not touched** until the final evaluation. Every vectoriser, vocabulary, Word2Vec model and hyper-parameter is fitted on the training part (and tuned on validation) only.
""")
code("""
train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
val_df, test_df   = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED)

print(f"train {len(train_df)} | validation {len(val_df)} | test {len(test_df)}")
split_table = pd.DataFrame({
    "train": train_df["label"].value_counts(), "validation": val_df["label"].value_counts(), "test": test_df["label"].value_counts()})
split_table["train %"] = (split_table["train"] / split_table["train"].sum() * 100).round(2)
split_table["test %"]  = (split_table["test"]  / split_table["test"].sum()  * 100).round(2)
split_table.sort_values("train", ascending=False)
""")

# =====================================================================================  PART 5
md("""
## Part 5. Representations and classical classifiers

| Step | What | Data used |
|---|---|---|
| 5.1 | Preprocessing **ablation**: which pipeline variant gives the best macro-F1, and why | validation |
| 5.2 | Fix the pipeline for all later experiments | |
| 5.3 | Word-level representations (BoW, TF-IDF) and character TF-IDF | fitted on **train** only |
| 5.4 | Character n-gram experiments: which character setting works best | validation |
| 5.5 | Word embeddings: Word2Vec, FastText trained on our corpus, pretrained FastText Bangla | trained on **train** only (or pretrained) |
| 5.6 | Train and tune the classifiers | tune on **validation** |
| 5.7 | Comparison table | **test**, each final model evaluated once |
| 5.8 | Per-class F1 of the best model of each family | test |

**Metric.** Because the classes are imbalanced (Figure 1), **macro-F1** (the unweighted mean of the 12 per-class F1 scores) is the main metric. Accuracy is reported as supplementary information.
""")
code("""
import time, gc, subprocess
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score

y_train, y_val, y_test = train_df["label"].values, val_df["label"].values, test_df["label"].values
LABELS = sorted(df["label"].unique())

def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_P": p, "macro_R": r, "macro_F1": f}

def prep_series(series, **kw):
    return series.map(lambda t: preprocess(t, **kw))
""")

md("""
### 5.1 Preprocessing ablation (central experiment)
Dialects differ from standard Bangla mostly in **function words** (pronouns such as মুই, আঁই, হামার; particles) and in **verb endings** (করতাসি, করুম). Standard preprocessing removes exactly these: stop-word lists are full of pronouns and particles, and stemming cuts endings. Our hypothesis is therefore that **minimal preprocessing wins**.

We compare five pipeline variants. Everything else is held fixed (TF-IDF with unigrams + bigrams, fixed hyper-parameters, same split), so any change in macro-F1 comes from the preprocessing only. Two different classifiers are used so the conclusion does not depend on one model. The comparison uses the **validation** set.

| Variant | Meaning |
|---|---|
| A | Bangla tokeniser only (minimal preprocessing) |
| B | A + stop-word removal |
| C | A + stemming |
| D | A + stop-word removal + stemming |
| E | A, with digits kept as the token `NUM` instead of being deleted |
""")
code("""
VARIANTS = {
    "A tokens only":              dict(),
    "B + stop-words removed":     dict(remove_stopwords=True),
    "C + stemming":               dict(stem=True),
    "D + stop-words + stemming":  dict(remove_stopwords=True, stem=True),
    "E digits kept as NUM":       dict(mask_digits=True),
}
rows, per_class = [], {}
t0 = time.time()
for name, kw in VARIANTS.items():
    tr, va = prep_series(train_df["sentence"], **kw), prep_series(val_df["sentence"], **kw)
    vec = TfidfVectorizer(token_pattern=r"\\S+", lowercase=False, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr, Xva = vec.fit_transform(tr), vec.transform(va)
    p_nb  = MultinomialNB(alpha=0.1).fit(Xtr, y_train).predict(Xva)
    p_svm = LinearSVC(C=0.5, class_weight="balanced", random_state=SEED).fit(Xtr, y_train).predict(Xva)
    rows.append({"variant": name, "vocabulary": Xtr.shape[1],
                 "NB macro-F1": f1_score(y_val, p_nb, average="macro"), "SVM macro-F1": f1_score(y_val, p_svm, average="macro")})
    per_class[name] = f1_score(y_val, p_svm, average=None, labels=LABELS)
abl = pd.DataFrame(rows).set_index("variant")
abl["mean macro-F1"] = abl[["NB macro-F1", "SVM macro-F1"]].mean(axis=1)
abl["change vs A"] = abl["mean macro-F1"] - abl.loc["A tokens only", "mean macro-F1"]
print(f"ablation took {time.time() - t0:.0f} s")
abl.round(4)
""")
code("""
cols = ["NB macro-F1", "SVM macro-F1"]
fig, ax = plt.subplots(figsize=(8, 3.6))
abl[cols].plot.barh(ax=ax, color=["#9dc0e0", "#3b6ea5"])
ax.set_xlim(abl[cols].min().min() - 0.03, abl[cols].max().max() + 0.01)
ax.invert_yaxis(); ax.legend(loc="lower right"); ax.set_xlabel("macro-F1 (validation)"); ax.set_title("Figure 4. Preprocessing ablation")
plt.tight_layout(); plt.show()
""")
md("""
**Why does it happen? Two checks per dialect.**
(1) How much each dialect's F1 changes when stop-words are removed (B) or words are stemmed (C), compared with minimal preprocessing (A), using the SVM on the validation set.
(2) What share of each dialect's word tokens is on the stop-word list, i.e. how much text the stop-word filter throws away.
""")
code("""
pc = pd.DataFrame(per_class, index=LABELS)
why = pd.DataFrame({
    "F1 with A (minimal)": pc["A tokens only"],
    "change with stop-word removal (B - A)": pc["B + stop-words removed"] - pc["A tokens only"],
    "change with stemming (C - A)": pc["C + stemming"] - pc["A tokens only"],
})
tok = train_df.assign(toks=train_df["sentence"].map(tokenize))
why["% of tokens that are stop-words"] = tok.groupby("label")["toks"].apply(
    lambda s: 100 * sum(w in BN_STOP for t in s for w in t) / max(1, sum(len(t) for t in s)))
why.sort_values("change with stop-word removal (B - A)").round(3)
""")
md("""
**Ablation interpretation:** *(write after you see the tables: which variant is best; how much stop-word removal and stemming cost; which dialects lose most and whether they are the ones with many stop-word tokens; why minimal preprocessing is the right choice for dialect identification, while it would often be fine for topic classification)*
""")

md("""
### 5.2 Fix the pipeline
The variant with the highest mean validation macro-F1 is used for all following experiments. If the minimal variant A is within 0.002 of the best one (a difference far smaller than the noise between runs), we keep A, because the simpler pipeline should win a tie. The choice is made on validation data, not on the test set.
""")
code("""
TIE = 0.002
best_v = abl["mean macro-F1"].idxmax()
BEST_VARIANT = "A tokens only" if abl.loc["A tokens only", "mean macro-F1"] >= abl.loc[best_v, "mean macro-F1"] - TIE else best_v
PREP_KW = VARIANTS[BEST_VARIANT]
print(f"highest validation score: {best_v} | selected: {BEST_VARIANT} -> {PREP_KW}")

txt_tr = prep_series(train_df["sentence"], **PREP_KW)
txt_va = prep_series(val_df["sentence"],   **PREP_KW)
txt_te = prep_series(test_df["sentence"],  **PREP_KW)
print(len(txt_tr), len(txt_va), len(txt_te), "| empty sentences after preprocessing (train):", int((txt_tr.str.len() == 0).sum()))
""")

md("""
### 5.3 Sparse representations (all fitted on the training set only)

| Representation | Setting | Why |
|---|---|---|
| **BoW** | word counts, words seen at least twice | simplest representation; required baseline |
| **TF-IDF word (1,1)** | unigrams | down-weights very common words |
| **TF-IDF word (1,2)** | unigrams + bigrams | adds a little word order (n-gram setting required by the assignment) |
| **TF-IDF char (1,4)** | character 1-4-grams inside words | dialects differ in spelling and endings; character n-grams see these pieces and tolerate unseen spellings |

`min_df=2` removes words that occur only once: they cannot help a classifier and they inflate the vocabulary.
Each representation is defined as a list of vectorisers (several are concatenated side by side), so that Part 7 can rebuild exactly the same features inside every cross-validation fold.
""")
code("""
def word_vec(ngram=(1, 1), counts=False):
    cls = CountVectorizer if counts else TfidfVectorizer
    kw = {} if counts else {"sublinear_tf": True}
    return cls(token_pattern=r"\\S+", lowercase=False, ngram_range=ngram, min_df=2, **kw)

def char_vec(ngram=(1, 4), analyzer="char_wb"):
    return TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=2, sublinear_tf=True, max_features=300000)

SPARSE_SPECS = {
    "BoW":               lambda: [word_vec(counts=True)],
    "TF-IDF word (1,1)": lambda: [word_vec()],
    "TF-IDF word (1,2)": lambda: [word_vec((1, 2))],
    "TF-IDF char (1,4)": lambda: [char_vec((1, 4))],
}

def build_sparse(spec, tr, *others):
    vecs = spec()
    out = [hstack([v.fit_transform(tr) for v in vecs]).tocsr()]
    out += [hstack([v.transform(o) for v in vecs]).tocsr() for o in others]
    return out

reps = {}
for name, spec in SPARSE_SPECS.items():
    reps[name] = tuple(build_sparse(spec, txt_tr, txt_va, txt_te))
    print(f"{name:20s} features: {reps[name][0].shape[1]:>7}")
""")

md("""
### 5.4 Character n-gram experiments
Character n-grams were the strongest features in our first experiments, so we test their settings systematically. All settings use the same **Linear SVM** (`C=1`, balanced class weights) and are compared on the **validation** set.

* `char_wb` builds n-grams only inside words (word boundaries are padded with a space); `char` also builds n-grams that cross the space between two words, which captures short word pairs.
* Longer n-grams (5, 6) can hold a whole dialect ending such as `তাসি`; very long ones become rare.
* The last two settings concatenate character and word features, so the model sees both spelling pieces and whole words.

The best setting is added to the representations as an extra row.
""")
code("""
CHAR_SETTINGS = {
    "char_wb (1,3)":              lambda: [char_vec((1, 3))],
    "char_wb (1,4)":              lambda: [char_vec((1, 4))],
    "char_wb (1,5)":              lambda: [char_vec((1, 5))],
    "char_wb (2,6)":              lambda: [char_vec((2, 6))],
    "char (1,5) across words":    lambda: [char_vec((1, 5), "char")],
    "char_wb (1,5) + word (1,2)": lambda: [char_vec((1, 5)), word_vec((1, 2))],
    "char (1,5) + word (1,2)":    lambda: [char_vec((1, 5), "char"), word_vec((1, 2))],
}
rows = []
for name, spec in CHAR_SETTINGS.items():
    t0 = time.time()
    Xtr, Xva = build_sparse(spec, txt_tr, txt_va)
    p = LinearSVC(C=1.0, class_weight="balanced", random_state=SEED).fit(Xtr, y_train).predict(Xva)
    rows.append({"setting": name, "features": Xtr.shape[1], "val macro-F1": f1_score(y_val, p, average="macro"),
                 "val accuracy": accuracy_score(y_val, p), "seconds": round(time.time() - t0)})
char_tab = pd.DataFrame(rows).set_index("setting").sort_values("val macro-F1", ascending=False)
display(char_tab.round(4))

fig, ax = plt.subplots(figsize=(8, 3.6))
ct = char_tab.sort_values("val macro-F1")
ax.barh(ct.index, ct["val macro-F1"], color="#3b6ea5")
for i, v in enumerate(ct["val macro-F1"]):
    ax.text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=8)
ax.set_xlim(ct["val macro-F1"].min() - 0.01, ct["val macro-F1"].max() + 0.006)
ax.set_xlabel("macro-F1 (validation, Linear SVM)"); ax.set_title("Figure 5. Character n-gram settings")
plt.tight_layout(); plt.show()

BEST_CHAR = char_tab.index[0]
CHAR_REP = f"TF-IDF {BEST_CHAR}"
if BEST_CHAR != "char_wb (1,4)":
    SPARSE_SPECS[CHAR_REP] = CHAR_SETTINGS[BEST_CHAR]
    reps[CHAR_REP] = tuple(build_sparse(SPARSE_SPECS[CHAR_REP], txt_tr, txt_va, txt_te))
else:
    CHAR_REP = "TF-IDF char (1,4)"
print("best character setting:", BEST_CHAR, "-> representation", CHAR_REP)
""")
md("""
**Character n-gram interpretation:** *(write after you see the table: does a longer n-gram range help; does crossing word boundaries help; does adding word features to character features help; is the gain larger than about 0.005, i.e. clearly more than noise?)*
""")

md("""
### 5.5 Word embeddings
Three embedding representations; each sentence is represented by the **average** of its word vectors.

| Embedding | Trained on | Unseen words |
|---|---|---|
| **Word2Vec** (100-dim, skip-gram) | our training sentences | no vector, the word is skipped |
| **FastText, own corpus** (100-dim, character 2-5-grams) | our training sentences | built from its character pieces |
| **FastText pretrained** (`cc.bn.300`, 300-dim) | Bangla Common Crawl and Wikipedia (Grave et al., 2018) | built from its character pieces |

With about 6 words per sentence, every unknown word matters. FastText builds a vector for any word from its character n-grams (subwords), so dialect spellings that never appear in the training data still receive a vector. This is why FastText should handle the dialects better than Word2Vec.

The training sentences are **shuffled** before Word2Vec and FastText are trained. The data file is sorted by dialect, and these models lower their learning rate while they pass through the data, so without shuffling the dialects at the end of the file are learned worse. In one cross-validation fold this cost Word2Vec about 4.6 macro-F1 points (0.568 instead of 0.615).

The pretrained file is large (3.9 GB to download, about 7 GB unpacked), larger than what fits comfortably in Colab's memory next to our data (loading it the usual way crashed the session). We therefore **memory-map** the file and read only the rows needed for the words in our data, computing each word vector exactly as fastText does (mean of the word's own row and the rows of its character n-grams). This was checked against gensim's loader: identical vectors for seen and unseen words. Set `QUICK_RUN = True` in Part 1 to skip this step.
""")
code("""
from gensim.models import Word2Vec, FastText

def avg_vectors(texts, lookup, dim):
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        vs = [lookup(w) for w in t.split()]
        vs = [v for v in vs if v is not None]
        if vs:
            out[i] = np.mean(vs, axis=0)
    return out

def shuffled_tokens(texts):
    # the data file is sorted by dialect; Word2Vec / FastText lower their learning rate while they pass through the data,
    # so without shuffling the dialects at the end of the file would be learned worse
    toks = [t.split() for t in texts]
    return [toks[i] for i in np.random.RandomState(SEED).permutation(len(toks))]

def train_word2vec(texts):
    return Word2Vec(shuffled_tokens(texts), vector_size=100, window=3, min_count=2, sg=1, epochs=15, workers=1, seed=SEED)

def train_fasttext(texts):
    return FastText(shuffled_tokens(texts), vector_size=100, window=3, min_count=2, sg=1, epochs=15, min_n=2, max_n=5, workers=1, seed=SEED)

t0 = time.time()
w2v = train_word2vec(txt_tr)
w2v_look = lambda w: w2v.wv[w] if w in w2v.wv else None
reps["Word2Vec avg"] = tuple(avg_vectors(t, w2v_look, 100) for t in (txt_tr, txt_va, txt_te))
print(f"Word2Vec: vocabulary {len(w2v.wv)} | validation sentences with no known word: {int((np.abs(reps['Word2Vec avg'][1]).sum(axis=1) == 0).sum())}  ({time.time() - t0:.0f}s)")

t0 = time.time()
fto = train_fasttext(txt_tr)
fto_look = lambda w: fto.wv[w]
reps["FastText own avg"] = tuple(avg_vectors(t, fto_look, 100) for t in (txt_tr, txt_va, txt_te))
print(f"FastText (own corpus): vocabulary {len(fto.wv)}, every word gets a vector  ({time.time() - t0:.0f}s)")
for w in [w for w in ["ভালা", "মুই"] if w in w2v.wv]:
    print(f"  nearest to {w}:  Word2Vec {[x for x, _ in w2v.wv.most_similar(w, topn=4)]}  |  FastText {[x for x, _ in fto.wv.most_similar(w, topn=4)]}")
""")
code("""
import mmap, struct

USE_PRETRAINED_FASTTEXT = (not QUICK_RUN) and os.environ.get("NB_NO_FT") != "1"
FT_BIN = os.environ.get("NB_FT_BIN", "cc.bn.300.bin")
FT_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.bn.300.bin.gz"

def fasttext_bin_vectors(path, words):
    # Vectors for `words` from a Facebook fastText .bin file, without loading the file into RAM.
    # The weight matrix is memory-mapped; only the rows our words need are read.
    # A word vector is the mean of its own row (if the word is in the fastText vocabulary) and the rows of its
    # character n-grams, exactly as fastText's get_word_vector does, so unseen words also get a vector.
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    magic, version = struct.unpack_from("<ii", mm, 0)
    assert magic == 793712314, "not a fastText .bin file"
    (dim, ws, epoch, min_count, neg, word_ngrams, loss, model, bucket, minn, maxn, lr_update) = struct.unpack_from("<12i", mm, 8)
    pos = 8 + 48 + 8                                    # magic+version, 12 int args, double t
    size, nwords, nlabels = struct.unpack_from("<3i", mm, pos); pos += 12
    ntokens, prune_size = struct.unpack_from("<2q", mm, pos); pos += 16
    vocab = {}
    for i in range(size):
        end = mm.find(b"\\x00", pos)
        if i < nwords:
            vocab[mm[pos:end].decode("utf-8", errors="replace")] = i
        pos = end + 1 + 8 + 1                           # word, \\0, int64 count, int8 type
    pos += max(0, prune_size) * 8
    quant = mm[pos]; pos += 1
    assert quant == 0, "quantized .ftz models are not supported"
    m, n = struct.unpack_from("<2q", mm, pos); pos += 16
    W = np.ndarray((m, n), dtype=np.float32, buffer=mm, offset=pos)

    def fnv(b):
        h = 2166136261
        for x in b:
            h = ((h ^ ((x - 256 if x > 127 else x) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
        return h

    def rows(word):
        ids = [vocab[word]] if word in vocab else []
        w = ("<" + word + ">").encode("utf-8")
        L = len(w)
        for i in range(L):
            if (w[i] & 0xC0) == 0x80:
                continue
            g, j, k = bytearray(), i, 1
            while j < L and k <= maxn:
                g.append(w[j]); j += 1
                while j < L and (w[j] & 0xC0) == 0x80:
                    g.append(w[j]); j += 1
                if k >= minn and not (k == 1 and (i == 0 or j == L)):
                    ids.append(nwords + fnv(g) % bucket)
                k += 1
        return ids

    out, known = {}, 0
    for word in words:
        r = rows(word)
        known += word in vocab
        out[word] = W[r].mean(axis=0) if r else np.zeros(dim, dtype=np.float32)
    info = {"dim": dim, "nwords": nwords, "bucket": bucket, "minn": minn, "maxn": maxn, "in_vocab": known}
    del W; mm.close(); f.close()
    return out, info

FTP = None
if USE_PRETRAINED_FASTTEXT:
    t0 = time.time()
    if not os.path.exists(FT_BIN):
        print("downloading cc.bn.300.bin.gz (3.9 GB) ...", flush=True)
        subprocess.run(["wget", "-q", "-O", FT_BIN + ".gz", FT_URL], check=True)
        subprocess.run(["gunzip", "-f", FT_BIN + ".gz"], check=True)
        print(f"  downloaded and unpacked ({time.time() - t0:.0f}s)", flush=True)
    words = sorted({w for s in (txt_tr, txt_va, txt_te) for t in s for w in t.split()})
    FTP, info = fasttext_bin_vectors(FT_BIN, words)
    FT_DIM = info["dim"]
    reps["FastText pretrained avg"] = tuple(avg_vectors(t, FTP.get, FT_DIM) for t in (txt_tr, txt_va, txt_te))
    print(f"pretrained FastText ({FT_DIM}-dim, character {info['minn']}-{info['maxn']}-grams): {len(words)} distinct words in our data, "
          f"{info['in_vocab']} ({info['in_vocab'] / len(words) * 100:.1f}%) are in its vocabulary, the rest are built from subwords  ({time.time() - t0:.0f}s)")
else:
    print("pretrained FastText skipped (QUICK_RUN or NB_NO_FT)")
EMB_REPS = [r for r in ["Word2Vec avg", "FastText own avg", "FastText pretrained avg"] if r in reps]
print("embedding representations:", EMB_REPS)
""")

md("""
### 5.6 Classifiers and hyper-parameter tuning
| Classifier | Used on | Tuned hyper-parameter (on validation) | Why |
|---|---|---|---|
| Majority class | - | - | the floor any real model must beat |
| **Multinomial Naive Bayes** | BoW and all TF-IDF representations | smoothing `alpha` in {0.05, 0.2, 1.0} | classic, fast text baseline; needs non-negative features, so it cannot use embeddings |
| **Logistic Regression** | all representations | `C` in {1, 10} | strong linear model |
| **Linear SVM** | all representations | `C` in {0.1, 1} | usually the best linear model for sparse, high-dimensional text |
| **Gaussian Naive Bayes** | embeddings | `var_smoothing` in {1e-9, 1e-6} | the Naive Bayes variant that accepts negative, dense features |

`class_weight="balanced"` is used for Logistic Regression and the SVM so that the small classes (Rajshahi: 885 sentences) are not ignored. Naive Bayes keeps its default class prior.
The **validation** set picks the best value in each grid; the chosen model is then evaluated once on the **test** set.
""")
code("""
results, models, test_predictions = [], {}, {}

def record(rep, clf_name, setting, val_f1, pred_test):
    test_predictions[(rep, clf_name)] = np.asarray(pred_test)
    m = metrics(y_test, pred_test)
    results.append({"representation": rep, "classifier": clf_name, "best setting": setting, "val macro-F1": val_f1, **m})
    return m

def run(rep, clf_name, make, grid):
    Xtr, Xva, Xte = reps[rep]
    best = None
    t0 = time.time()
    for p in grid:
        clf = make(p).fit(Xtr, y_train)
        f1 = f1_score(y_val, clf.predict(Xva), average="macro")
        if best is None or f1 > best[0]:
            best = (f1, p, clf)
    f1, p, clf = best
    models[(rep, clf_name)] = clf
    m = record(rep, clf_name, p, f1, clf.predict(Xte))       # the test set is used once, for the selected model only
    print(f"{rep:30s} {clf_name:20s} best={p!s:8s} val F1={f1:.4f}  test F1={m['macro_F1']:.4f}  ({time.time() - t0:.0f}s)")

maj = DummyClassifier(strategy="most_frequent").fit(reps["BoW"][0], y_train)
record("-", "Majority class", "-", f1_score(y_val, maj.predict(reps["BoW"][1]), average="macro"), maj.predict(reps["BoW"][2]))

SPARSE_REPS = list(SPARSE_SPECS)
for rep in SPARSE_REPS:
    run(rep, "Multinomial NB", lambda a: MultinomialNB(alpha=a), [0.05, 0.2, 1.0])
for rep in SPARSE_REPS:
    run(rep, "Linear SVM", lambda c: LinearSVC(C=c, class_weight="balanced", random_state=SEED), [0.1, 1.0])
""")
code("""
for rep in SPARSE_REPS:
    run(rep, "Logistic Regression", lambda c: LogisticRegression(C=c, max_iter=200, class_weight="balanced"), [1.0, 10.0])
for rep in EMB_REPS:
    run(rep, "Logistic Regression", lambda c: LogisticRegression(C=c, max_iter=300, class_weight="balanced"), [1.0, 10.0])
    run(rep, "Linear SVM",          lambda c: LinearSVC(C=c, class_weight="balanced", random_state=SEED), [0.1, 1.0])
    run(rep, "Gaussian NB",         lambda v: GaussianNB(var_smoothing=v), [1e-9, 1e-6])
""")

md("""
### 5.7 Comparison table (test set)
Rows are *representation + classifier*; the columns are the metrics required by the assignment. The table is sorted by **macro-F1**, the primary metric. `val macro-F1` is the score that was used to choose the hyper-parameter.
""")
code("""
def results_table():
    t = pd.DataFrame(results).sort_values("macro_F1", ascending=False).reset_index(drop=True)
    t.index += 1
    return t.rename(columns={"macro_F1": "test macro-F1", "macro_P": "macro-P", "macro_R": "macro-R"})

NUM = ["val macro-F1", "accuracy", "macro-P", "macro-R", "test macro-F1"]
res = results_table()
res[["representation", "classifier", "best setting"] + NUM].style.format({c: "{:.4f}" for c in NUM}).background_gradient(subset=["test macro-F1"], cmap="Blues")
""")
code("""
def plot_models(table, title):
    plot = table.copy()
    plot["model"] = (plot["representation"].replace({"-": ""}) + " + " + plot["classifier"]).str.strip(" +")
    plot = plot.sort_values("test macro-F1")
    fig, ax = plt.subplots(figsize=(9, max(5, 0.3 * len(plot))))
    ax.barh(plot["model"], plot["test macro-F1"], color="#3b6ea5")
    for i, v in enumerate(plot["test macro-F1"]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlabel("macro-F1 (test)"); ax.set_title(title)
    plt.tight_layout(); plt.show()

plot_models(res, "Figure 6. All models, test macro-F1")
best = res.iloc[0]
print(f"best model on the test set: {best['representation']} + {best['classifier']} | macro-F1 = {best['test macro-F1']:.4f}, accuracy = {best['accuracy']:.4f}")
""")
md("""
**Comparison interpretation:** *(write after you see the table: which representation is best and why; whether character n-grams beat word n-grams; how the three embeddings compare with each other and with TF-IDF; how much the best model improves over the majority baseline)*
""")

md("""
### 5.8 Per-class F1 of the best model of each family
Macro-F1 hides how each dialect is handled. The smallest class, **Rajshahi**, has only about 130 test sentences, so its F1 moves a lot with a few sentences; Part 7 therefore repeats this table on all 59,880 sentences with cross-validation.
""")
code("""
def family(rep):
    if rep.startswith("TF-IDF char"): return "character TF-IDF"
    if rep in ("BoW", "TF-IDF word (1,1)", "TF-IDF word (1,2)"): return "word BoW / TF-IDF"
    if rep.endswith("avg"): return "embedding average"
    if rep == "char n-gram LM": return "character language model"
    return None

def best_per_family():
    out = {}
    for r in results:
        fam = family(r["representation"])
        if fam and (fam not in out or r["val macro-F1"] > out[fam]["val macro-F1"]):
            out[fam] = r
    return out

fam_best = best_per_family()
pc_test = pd.DataFrame({f"{r['representation']} + {r['classifier']}": f1_score(y_test, test_predictions[(r["representation"], r["classifier"])], average=None, labels=LABELS)
                        for r in fam_best.values()}, index=LABELS)
pc_test["test sentences"] = pd.Series(y_test).value_counts().reindex(LABELS).values
pc_test.sort_values(pc_test.columns[0]).round(3)
""")
md("""
**Per-class interpretation:** *(write after you see the table: which dialects are easy for every family and which are hard; does Rajshahi behave very differently from the other classes, and how much should we trust a per-class F1 based on about 130 sentences?)*
""")

# =====================================================================================  PART 6
md("""
## Part 6. Character n-gram language model (statistical language model, CO2)

A **statistical language model** gives a probability to a piece of text. A *character n-gram* model predicts each character from the n-1 characters before it:

`P(sentence) = P(c1 | start) x P(c2 | c1) x ... ` with `P(c_i | previous n-1 characters) = (count(n-gram) + k) / (count(context) + k * V)`

where `V` is the number of distinct characters and `k` is the **add-k smoothing** constant (it gives unseen n-grams a small, non-zero probability). We train **one model per dialect** on that dialect's training sentences and classify a new sentence by the dialect whose model gives it the highest probability (plus the class prior):

`predicted dialect = argmax_d [ log P(d) + log P(sentence | model of d) ]`

This is closely related to Naive Bayes: Multinomial NB treats the features as independent, while the language model conditions each character on its history. Low **perplexity** of a sentence under a dialect's model means the sentence "looks like" that dialect. The order `n` and the smoothing `k` are tuned on the validation set.
""")
code("""
import math
from collections import defaultdict
RUN_CHAR_LM = True

class CharNgramLM:
    def __init__(self, n=4, k=0.1):
        self.n, self.k = n, k
    def _grams(self, s):
        s = "\\x02" * (self.n - 1) + s + "\\x03"
        return [s[i - self.n + 1:i + 1] for i in range(self.n - 1, len(s))]
    def fit(self, texts, y):
        self.classes_ = sorted(set(y))
        self.ng = {c: defaultdict(int) for c in self.classes_}
        self.ctx = {c: defaultdict(int) for c in self.classes_}
        alphabet = {"\\x03"}
        for t, c in zip(texts, y):
            alphabet.update(t)
            for g in self._grams(t):
                self.ng[c][g] += 1
                self.ctx[c][g[:-1]] += 1
        self.V = len(alphabet) + 1                          # +1 for characters never seen in training
        counts = pd.Series(list(y)).value_counts()
        self.logprior = {c: math.log(counts[c] / len(y)) for c in self.classes_}
        return self
    def log_scores(self, text):
        gs, k, kV = self._grams(text), self.k, self.k * self.V
        return [self.logprior[c] + sum(math.log((self.ng[c].get(g, 0) + k) / (self.ctx[c].get(g[:-1], 0) + kV)) for g in gs)
                for c in self.classes_]
    def predict(self, texts):
        return np.array([self.classes_[int(np.argmax(self.log_scores(t)))] for t in texts])
    def perplexity(self, text, c):
        gs = self._grams(text)
        lp = sum(math.log((self.ng[c].get(g, 0) + self.k) / (self.ctx[c].get(g[:-1], 0) + self.k * self.V)) for g in gs)
        return math.exp(-lp / len(gs))
""")
code("""
if RUN_CHAR_LM:
    grid_rows, lm_models = [], {}
    t0 = time.time()
    for n in [3, 4, 5]:
        for k in [0.01, 0.1, 1.0]:
            lm = CharNgramLM(n, k).fit(txt_tr, y_train)
            grid_rows.append({"n": n, "k": k, "val macro-F1": f1_score(y_val, lm.predict(txt_va), average="macro")})
            lm_models[(n, k)] = lm
    lm_grid = pd.DataFrame(grid_rows)
    print(f"language-model grid search took {time.time() - t0:.0f} s")
    piv = lm_grid.pivot(index="n", columns="k", values="val macro-F1")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    sns.heatmap(piv, annot=True, fmt=".4f", cmap="Blues", ax=ax)
    ax.set_title("Figure 7. Character LM: validation macro-F1"); plt.tight_layout(); plt.show()

    top = lm_grid.loc[lm_grid["val macro-F1"].idxmax()]
    LM_N, LM_K = int(top["n"]), float(top["k"])
    lm = lm_models[(LM_N, LM_K)]
    models[("char n-gram LM", "add-k language model")] = lm
    m = record("char n-gram LM", "add-k language model", f"n={LM_N}, k={LM_K:g}", top["val macro-F1"], lm.predict(txt_te))
    print(f"selected n={LM_N}, k={LM_K:g}: val macro-F1 {top['val macro-F1']:.4f} | test macro-F1 {m['macro_F1']:.4f}, accuracy {m['accuracy']:.4f}")
    del lm_models; gc.collect()

    s = test_df["sentence"].iloc[0]; t = txt_te.iloc[0]
    print(f"\\nexample: '{s}' (true: {y_test[0]})")
    print(pd.Series({c: lm.perplexity(t, c) for c in lm.classes_}).sort_values().head(4).round(1).to_string())
""")
code("""
res = results_table()
plot_models(res, "Figure 7b. All models including the character language model")
r = res[res["representation"] == "char n-gram LM"]
if len(r):
    print(f"the character language model ranks {r.index[0]} of {len(res)} models")
""")
md("""
**Language-model interpretation:** *(write after you see the results: which n and k work best and why (larger n sees longer dialect pieces but its counts become sparse); how the language model compares with character Naive Bayes and with the Linear SVM; what the perplexity example shows)*
""")

# =====================================================================================  PART 7
md("""
## Part 7. Stratified 5-fold cross-validation

So far each model was scored on **one** test set of 8,982 sentences. A single split can be lucky or unlucky, and it leaves 30% of the sentences out of training. **Stratified 5-fold cross-validation** uses *all* 59,880 sentences:

1. The data is cut into 5 folds that keep the class proportions (Rajshahi is about 1.5% in every fold).
2. In round *k*, fold *k* is the test set and the other 4 folds (about 47,900 sentences) are the training set.
3. After 5 rounds every sentence has been predicted exactly once by a model that never saw it. We report the **mean and standard deviation** of the 5 scores.

**Rules kept inside each round:** every vectoriser, the Word2Vec model and the own-corpus FastText model are fitted on the 4 training folds only; the test fold is touched once. The pretrained FastText vectors come from outside our data and need no refitting.
**Hyper-parameters** are the ones selected on the validation set in Part 5 / Part 6 (the grid search is not repeated in every fold, to keep the run time reasonable). Because the validation sentences are also part of some test folds, this gives a slightly optimistic estimate; a fully clean estimate would tune inside every fold (nested cross-validation). We note this as a limitation.
To save time, Logistic Regression (the slowest classifier, and on every representation close to the Linear SVM) is cross-validated only on the representation where it scored best on validation, and each embedding only with its best classifier from Part 5.
""")
code("""
from sklearn.model_selection import StratifiedKFold
RUN_CV = not QUICK_RUN

y_all   = df["label"].values
txt_all = prep_series(df["sentence"], **PREP_KW)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

CLF = {
    "Multinomial NB":      lambda p, rep: MultinomialNB(alpha=p),
    "Linear SVM":          lambda p, rep: LinearSVC(C=p, class_weight="balanced", random_state=SEED),
    "Logistic Regression": lambda p, rep: LogisticRegression(C=p, max_iter=300 if rep in EMB_REPS else 200, class_weight="balanced"),
    "Gaussian NB":         lambda p, rep: GaussianNB(var_smoothing=p),
}
best_emb_clf = {}
for r in results:
    if r["representation"] in EMB_REPS and (r["representation"] not in best_emb_clf or r["val macro-F1"] > best_emb_clf[r["representation"]]["val macro-F1"]):
        best_emb_clf[r["representation"]] = r
best_lr_sparse = max((r for r in results if r["representation"] in SPARSE_SPECS and r["classifier"] == "Logistic Regression"),
                     key=lambda r: r["val macro-F1"])
cfg = [(r["representation"], r["classifier"], r["best setting"]) for r in results
       if (r["representation"] in SPARSE_SPECS and (r["classifier"] != "Logistic Regression" or r is best_lr_sparse))
       or (r["representation"] in best_emb_clf and best_emb_clf[r["representation"]] is r)]
use_lm = RUN_CHAR_LM and any(r["representation"] == "char n-gram LM" for r in results)
print(len(cfg) + int(use_lm), "configurations will be cross-validated" if RUN_CV else "configurations (cross-validation skipped: QUICK_RUN)")

def emb_features(rep, tr_t, te_t):
    if rep == "Word2Vec avg":
        w = train_word2vec(tr_t); look, dim = (lambda x: w.wv[x] if x in w.wv else None), 100
    elif rep == "FastText own avg":
        w = train_fasttext(tr_t); look, dim = (lambda x: w.wv[x]), 100
    else:
        look, dim = FTP.get, FT_DIM
    return avg_vectors(tr_t, look, dim), avg_vectors(te_t, look, dim)
""")
code("""
fold_scores, oof = {}, {}
if RUN_CV:
    keys = [(r, c) for r, c, _ in cfg] + ([("char n-gram LM", "add-k language model")] if use_lm else []) + [("-", "Majority class")]
    fold_scores = {k: [] for k in keys}
    oof = {k: np.empty(len(df), dtype=object) for k in keys}       # out-of-fold predictions: one per sentence
    t0 = time.time()
    for k, (tr_i, te_i) in enumerate(skf.split(txt_all, y_all), 1):
        tr_t, te_t = txt_all.iloc[tr_i], txt_all.iloc[te_i]
        ytr, yte = y_all[tr_i], y_all[te_i]
        feats = {}
        for rep in {r for r, _, _ in cfg}:
            feats[rep] = emb_features(rep, tr_t, te_t) if rep in EMB_REPS else build_sparse(SPARSE_SPECS[rep], tr_t, te_t)
        for rep, clf_name, p in cfg:
            Xtr, Xte = feats[rep]
            pred = CLF[clf_name](p, rep).fit(Xtr, ytr).predict(Xte)
            fold_scores[(rep, clf_name)].append(metrics(yte, pred)); oof[(rep, clf_name)][te_i] = pred
        if use_lm:
            pred = CharNgramLM(LM_N, LM_K).fit(tr_t, ytr).predict(te_t)
            fold_scores[("char n-gram LM", "add-k language model")].append(metrics(yte, pred)); oof[("char n-gram LM", "add-k language model")][te_i] = pred
        pred = DummyClassifier(strategy="most_frequent").fit(feats["BoW"][0], ytr).predict(feats["BoW"][1])
        fold_scores[("-", "Majority class")].append(metrics(yte, pred)); oof[("-", "Majority class")][te_i] = pred
        print(f"fold {k}/5 done  ({time.time() - t0:.0f}s)", flush=True)
else:
    print("cross-validation skipped (QUICK_RUN = True)")
""")

md("""
### 7.1 Cross-validated results
Mean and standard deviation over the 5 folds. The last column is the macro-F1 computed once over **all 59,880 out-of-fold predictions**.
""")
code("""
cv = pd.DataFrame()
if fold_scores:
    rows = []
    for (rep, clf_name), sc in fold_scores.items():
        s = pd.DataFrame(sc)
        rows.append({"representation": rep, "classifier": clf_name,
                     "macro-F1 mean": s["macro_F1"].mean(), "macro-F1 std": s["macro_F1"].std(),
                     "accuracy mean": s["accuracy"].mean(), "macro-P mean": s["macro_P"].mean(), "macro-R mean": s["macro_R"].mean(),
                     "min fold F1": s["macro_F1"].min(), "max fold F1": s["macro_F1"].max(),
                     "pooled macro-F1": metrics(y_all, oof[(rep, clf_name)])["macro_F1"]})
    cv = pd.DataFrame(rows).sort_values("macro-F1 mean", ascending=False).reset_index(drop=True)
    cv.index += 1
    display(cv.style.format({c: "{:.4f}" for c in cv.columns[2:]}).background_gradient(subset=["macro-F1 mean"], cmap="Blues"))
""")
code("""
if len(cv):
    plot = cv.copy()
    plot["model"] = (plot["representation"].replace({"-": ""}) + " + " + plot["classifier"]).str.strip(" +")
    plot = plot.sort_values("macro-F1 mean")
    fig, ax = plt.subplots(figsize=(9, max(5, 0.3 * len(plot))))
    ax.barh(plot["model"], plot["macro-F1 mean"], xerr=plot["macro-F1 std"], color="#3b6ea5", capsize=3)
    for i, (m, s) in enumerate(zip(plot["macro-F1 mean"], plot["macro-F1 std"])):
        ax.text(m + s + 0.004, i, f"{m:.3f}", va="center", fontsize=7)
    ax.set_xlabel("macro-F1 (mean over 5 folds, bars = standard deviation)"); ax.set_title("Figure 8. Five-fold cross-validation")
    plt.tight_layout(); plt.show()

    single = pd.DataFrame(results).set_index(["representation", "classifier"])["macro_F1"].rename("single-split test F1")
    cmp_ = cv.set_index(["representation", "classifier"])[["macro-F1 mean", "macro-F1 std"]].join(single)
    cmp_["difference"] = cmp_["single-split test F1"] - cmp_["macro-F1 mean"]
    print("single split minus cross-validation mean (positive = the single split looked better):")
    display(cmp_.drop(index=("-", "Majority class"), errors="ignore").sort_values("macro-F1 mean", ascending=False).round(4))
""")
md("""
### 7.2 Per-class F1 on all sentences
The same per-class table as in 5.8, but computed from the out-of-fold predictions of **all 59,880 sentences** (Rajshahi: 885 sentences instead of about 130), so it is much more stable.
""")
code("""
if len(cv):
    top_keys = [tuple(x) for x in cv[cv["classifier"] != "Majority class"][["representation", "classifier"]].head(3).values]
    pc_cv = pd.DataFrame({f"{r} + {c}": f1_score(y_all, oof[(r, c)].astype(str), average=None, labels=LABELS) for r, c in top_keys}, index=LABELS)
    pc_cv["sentences"] = pd.Series(y_all).value_counts().reindex(LABELS).values
    display(pc_cv.sort_values(pc_cv.columns[0]).round(3))
""")
md("""
**Cross-validation interpretation:** *(write after you see the tables: which model is best on average; whether the order of the models is the same as on the single split; how large the standard deviation is compared with the gaps between models (a gap smaller than the standard deviation is not a reliable difference); whether any single-split score was far from its cross-validated mean; how Rajshahi's F1 on all its 885 sentences compares with its test-set F1)*
""")

# =====================================================================================  PART 8
md("""
## Part 8. Evaluation of the best model and error analysis

This part answers *where and why* the best model fails. It covers the remaining items of the assignment: the confusion matrix, the most informative words per class (from Naive Bayes), and at least 20 misclassified examples grouped into error types.

| Step | Content |
|---|---|
| 8.1 | Choose the best model (by **validation** macro-F1, so the test set is not used for the choice) |
| 8.2 | Per-class precision, recall, F1 |
| 8.3 | Confusion matrix and the most frequent confusions |
| 8.4 | Accuracy by sentence length and by unseen words |
| 8.5 | Ten most informative words per class (Naive Bayes, log-probability ratio) |
| 8.6 | Error types and 30 misclassified examples to read |
| 8.7 | Do models from different families make the same mistakes? |
""")

md("### 8.1 The best model")
code("""
from sklearn.metrics import classification_report, confusion_matrix

cand = [r for r in results if r["classifier"] != "Majority class"]
best_row = max(cand, key=lambda r: r["val macro-F1"])
BEST = f"{best_row['representation']} + {best_row['classifier']}"
y_pred = test_predictions[(best_row["representation"], best_row["classifier"])]
print(f"best model by validation macro-F1: {BEST}")
print(f"test macro-F1 = {best_row['macro_F1']:.4f} | test accuracy = {best_row['accuracy']:.4f} | test sentences = {len(y_test)}")
""")

md("""
### 8.2 Per-class results
Precision = of the sentences predicted as this dialect, how many really are; recall = of the sentences that really are this dialect, how many were found; F1 combines both. `support` is the number of test sentences of the class.
""")
code("""
rep_df = pd.DataFrame(classification_report(y_test, y_pred, labels=LABELS, output_dict=True, zero_division=0)).T.loc[LABELS]
rep_df = rep_df.rename(columns={"f1-score": "F1"}).sort_values("F1")
display(rep_df[["precision", "recall", "F1", "support"]].round(3))

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(rep_df.index, rep_df["F1"], color="#3b6ea5")
for i, v in enumerate(rep_df["F1"]):
    ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=8)
ax.set_xlabel("F1 on the test set"); ax.set_title(f"Figure 9. Per-class F1 ({BEST})")
plt.tight_layout(); plt.show()
""")
md("""
**Per-class interpretation:** *(write after you see the figure: which dialect is easiest and which is hardest, and what the gap between precision and recall tells you, for example for Standard_Bangla)*
""")

md("""
### 8.3 Confusion matrix
Each row is the **true** dialect; each cell shows the percentage of that dialect's test sentences that were predicted as the column dialect. The diagonal is the recall of the class; large numbers off the diagonal show which dialects the model mixes up.
""")
code("""
def plot_cm(y_true, y_hat, title):
    cm = confusion_matrix(y_true, y_hat, labels=LABELS)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(pct, annot=True, fmt=".0f", cmap="Blues", cbar_kws={"label": "% of true class"},
                xticklabels=LABELS, yticklabels=LABELS, ax=ax, annot_kws={"size": 8})
    ax.set_xlabel("predicted dialect"); ax.set_ylabel("true dialect"); ax.set_title(title)
    plt.xticks(rotation=45, ha="right"); plt.tight_layout(); plt.show()
    return cm

cm = plot_cm(y_test, y_pred, f"Figure 10. Confusion matrix on the test set ({BEST})")
pairs = sorted([(LABELS[i], LABELS[j], int(cm[i, j])) for i in range(len(LABELS)) for j in range(len(LABELS)) if i != j], key=lambda x: -x[2])
print("most frequent confusions (true -> predicted, number of test sentences):")
for a, b, c in pairs[:10]:
    print(f"  {a:16s} -> {b:16s} {c}")
TOP_PAIRS = {(a, b) for a, b, _ in pairs[:10]}
""")
code("""
# the same matrix computed from the cross-validation predictions of Part 7: all 59,880 sentences, so more stable
cv_key = (best_row["representation"], best_row["classifier"])
if cv_key in oof:
    plot_cm(y_all, oof[cv_key].astype(str), f"Figure 11. Confusion matrix from 5-fold cross-validation, all sentences ({BEST})")
else:
    print("cross-validation predictions are not available (QUICK_RUN): Figure 11 skipped")
""")
md("""
**Confusion-matrix interpretation:** *(write after you see the figures: which dialect pairs are confused most, and whether the confused dialects are neighbours in geography or share vocabulary; check that the cross-validated matrix shows the same pairs)*
""")

md("""
### 8.4 When does the model fail?
**By sentence length.** A 2-word sentence offers very little evidence for any model.
**By unseen words.** A test sentence is "out of vocabulary" (OOV) if it contains at least one word that never occurs in the training sentences. Longer sentences are more likely to contain an unseen word, so compare the two views carefully: length can hide behind the OOV numbers.
""")
code("""
nw = test_df["sentence"].str.split().str.len().values
bins = pd.cut(nw, [0, 2, 3, 5, 8, 1000], labels=["1-2 words", "3", "4-5", "6-8", "9+"])
ok_best = (y_pred == y_test)
len_tab = pd.DataFrame({"sentences": pd.Series(bins).value_counts().sort_index(),
                        f"accuracy ({BEST})": pd.Series(ok_best).groupby(bins).mean()})
train_vocab = {w for t in txt_tr for w in t.split()}
oov = np.array([any(w not in train_vocab for w in t.split()) for t in txt_te])
print(f"test sentences with at least one unseen word: {oov.mean() * 100:.1f}%")
print(f"accuracy: all words seen {ok_best[~oov].mean():.3f} | at least one unseen word {ok_best[oov].mean():.3f}")
print(f"mean length (words): all words seen {nw[~oov].mean():.1f} | at least one unseen word {nw[oov].mean():.1f}")
display(len_tab.round(3))

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(len_tab.index.astype(str), len_tab.iloc[:, 1], color="#3b6ea5")
for i, v in enumerate(len_tab.iloc[:, 1]):
    ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
ax.axhline(ok_best.mean(), color="grey", ls="--", lw=1); ax.set_ylim(0, 1.05)
ax.set_xlabel("words per sentence"); ax.set_ylabel("accuracy"); ax.set_title("Figure 12. Accuracy by sentence length (dashed = overall)")
plt.tight_layout(); plt.show()
""")
md("""
**Length interpretation:** *(write after you see the figure: how much does accuracy change between the shortest and the longest sentences, and what share of the test set is short? Is the OOV result explained by sentence length?)*
""")

md("""
### 8.5 The ten most informative words per dialect (Naive Bayes)
For each dialect the score of a word is the **log-probability ratio**

`score(word, dialect) = log P(word | dialect) - log P(word | all other dialects)`

(with the smoothing value chosen in Part 5). A large positive score means the word is much more typical of this dialect than of the others. Words seen fewer than 5 times in the dialect are ignored, because the ratio of very rare words is unreliable.
""")
code("""
vec_b = word_vec(counts=True).fit(txt_tr)
alpha_nb = next(r["best setting"] for r in results if r["representation"] == "BoW" and r["classifier"] == "Multinomial NB")
nb = MultinomialNB(alpha=alpha_nb).fit(vec_b.transform(txt_tr), y_train)
fc, V = nb.feature_count_, nb.feature_count_.shape[1]
rest = fc.sum(axis=0, keepdims=True) - fc
p_in  = (fc   + alpha_nb) / (fc.sum(axis=1, keepdims=True)   + alpha_nb * V)
p_out = (rest + alpha_nb) / (rest.sum(axis=1, keepdims=True) + alpha_nb * V)
score = np.where(fc >= 5, np.log(p_in) - np.log(p_out), -np.inf)
vocab = np.array(vec_b.get_feature_names_out())
rows = {}
for k, lab in enumerate(nb.classes_):
    idx = np.argsort(-score[k])[:10]
    rows[lab] = " | ".join(f"{vocab[i]} ({score[k, i]:.1f})" for i in idx)
pd.DataFrame({"10 most informative words (score)": rows})
""")
md("""
**Informative-words interpretation:** *(write after you read the table: do the words look like real dialect markers (pronouns, verb endings, particles)? Are some of them place or person names instead (for example a district name appearing in its own class)? Such topic words are a dataset artefact that can inflate the score of those classes.)*
""")

md("""
### 8.6 Error analysis
Every wrongly classified test sentence receives **one** error type, tested in this order:

| Type | Rule |
|---|---|
| A. very short | the sentence has 1-3 words |
| B. involves Standard_Bangla | the true or the predicted label is Standard_Bangla (a dialect sentence that looks standard, or the reverse) |
| C. frequent neighbour confusion | the (true, predicted) pair is one of the 10 most frequent confusions in 8.3 |
| D. other | none of the above |

The types are a first, automatic grouping. After it you read the sample of 30 sentences and decide whether the groups make sense, then write your own conclusion.
""")
code("""
err = test_df.assign(true=y_test, pred=y_pred, n_words=nw)
err = err[err["true"] != err["pred"]].copy()

def error_type(r):
    if r.n_words <= 3:                                   return "A very short (1-3 words)"
    if "Standard_Bangla" in (r.true, r.pred):            return "B involves Standard_Bangla"
    if (r.true, r.pred) in TOP_PAIRS:                    return "C frequent neighbour confusion"
    return "D other"

err["error type"] = err.apply(error_type, axis=1)
et = err["error type"].value_counts().sort_index()
display(pd.DataFrame({"errors": et, "% of all errors": (et / len(err) * 100).round(1)}))
print(f"{len(err)} wrong sentences out of {len(test_df)} ({len(err) / len(test_df) * 100:.1f}%)")
""")
code("""
sample = err.sample(30, random_state=SEED)[["sentence", "true", "pred", "n_words", "error type"]].reset_index(drop=True)
sample.index += 1
sample
""")
md("""
**Your reading of the 30 examples (required):** *(read the table above. For at least 20 rows write which type of error it is and why the model failed. Typical reasons to look for: the sentence is too short to identify a dialect; the sentence is written in standard Bangla although it has a dialect label; two neighbouring dialects use the same words; a spelling variant that the model never saw; a possible wrong label in the dataset. Keep honest notes, for example "sentence 7: standard Bangla, label may be noisy".)*
""")

md("""
### 8.7 Do models from different families make the same mistakes?
We compare the best model of each family (word BoW / TF-IDF, character TF-IDF, embedding average, character language model). If many sentences are wrong for **every** family, a better model is unlikely to fix them: they are probably ambiguous or mislabelled. If different families are wrong on different sentences, combining them could help.
""")
code("""
fam_best = best_per_family()
pred_all = {f"{fam}: {r['representation']} + {r['classifier']}": test_predictions[(r["representation"], r["classifier"])] for fam, r in fam_best.items()}
correct = pd.DataFrame({k: (np.asarray(v) == y_test) for k, v in pred_all.items()})
print("models compared:"); [print("  ", c) for c in correct.columns]
print(f"correct for every model : {correct.all(axis=1).mean() * 100:.1f}% of test sentences")
print(f"wrong for every model   : {(~correct).all(axis=1).mean() * 100:.1f}%   <- hard core: probably ambiguous or noisy labels")
print(f"models disagree         : {(correct.any(axis=1) & ~correct.all(axis=1)).mean() * 100:.1f}%")
best_col = next(c for c in correct.columns if c.endswith(BEST))
print("share of the BEST model's errors that at least one other family gets right:",
      f"{correct.loc[~correct[best_col]].drop(columns=best_col).any(axis=1).mean() * 100:.1f}%")
""")
md("""
**Final interpretation (write for the report):** *(what the "wrong for every model" share says about how far a model can get on this data; whether combining model families seems promising; which error types in 8.6 you consider fixable by more data or better features and which not)*
""")

nb.cells = cells
path = os.path.join(HERE, "BanglaDialect_Midterm.ipynb")
nbf.write(nb, path)
print("written", path, "with", len(cells), "cells")
