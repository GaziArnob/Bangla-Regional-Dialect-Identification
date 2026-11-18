"""Mid-term report (IEEE-style two-column Word document). Numbers come from the Colab run of the submitted notebook."""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

OUT = "CSC4233_SecB_G08_Report.docx"
COLAB = "https://colab.research.google.com/drive/1Zz_QBaTCo-WNk_8jqFbivvc7bndp3FJE"
GITHUB = "https://github.com/GaziArnob/Bangla-Regional-Dialect-Identification"
TODO = RGBColor(0xC0, 0x00, 0x00)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(0.625)
sec.top_margin, sec.bottom_margin = Inches(0.75), Inches(1.0)

st = doc.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(10)
rpr = st.element.get_or_add_rPr()
rf = rpr.find(qn("w:rFonts"))
if rf is None:
    rf = OxmlElement("w:rFonts"); rpr.append(rf)
for a in ("w:ascii", "w:hAnsi", "w:eastAsia"):
    rf.set(qn(a), "Times New Roman")
rf.set(qn("w:cs"), "Nirmala UI")                         # Bangla text
pf = st.paragraph_format
pf.space_after, pf.space_before, pf.line_spacing = Pt(0), Pt(0), 1.0


def columns(section, n):
    sp = section._sectPr
    for c in sp.findall(qn("w:cols")):
        sp.remove(c)
    c = OxmlElement("w:cols"); c.set(qn("w:num"), str(n)); c.set(qn("w:space"), "360")
    sp.append(c)


def P(text="", size=10, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, after=0, before=0, color=None):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.first_line_indent = Inches(0.17) if indent else None
    p.paragraph_format.space_after, p.paragraph_format.space_before = Pt(after), Pt(before)
    if text:
        add(p, text, size, bold, italic, color)
    return p


def add(p, text, size=10, bold=False, italic=False, color=None):
    """Mini markup: **bold**, *italic*, [[TODO text]] in red."""
    import re
    for tok in re.split(r"(\*\*.+?\*\*|\*.+?\*|\[\[.+?\]\])", text):
        if not tok:
            continue
        b, i, c = bold, italic, color
        if tok.startswith("**"):
            tok, b = tok[2:-2], True
        elif tok.startswith("[["):
            tok, c = "[" + tok[2:-2] + "]", TODO
        elif tok.startswith("*"):
            tok, i = tok[1:-1], True
        r = p.add_run(tok)
        r.bold, r.italic, r.font.size = b, i, Pt(size)
        if c is not None:
            r.font.color.rgb = c
    return p


def H1(num, text):
    p = P(f"{num}. {text.upper()}", 10, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, before=8, after=4)
    p.paragraph_format.keep_with_next = True
    for r in p.runs:
        r.font.small_caps = True
    return p


def H2(letter, text):
    p = P(f"{letter}. {text}", 10, italic=True, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, before=4, after=2)
    p.paragraph_format.keep_with_next = True
    return p


def bullet(text):
    p = P("", indent=False)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.2), Inches(-0.12)
    add(p, "• " + text)
    return p


def figure(path, caption, width=3.3):
    p = P("", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, before=4)
    p.add_run().add_picture(path, width=Inches(width))
    p.paragraph_format.keep_with_next = True
    c = P("", 8, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=6)
    add(c, caption, 8)


def borders(cell, **edges):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement("w:" + side)
        val = edges.get(side)
        e.set(qn("w:val"), "single" if val else "nil")
        if val:
            e.set(qn("w:sz"), str(val)); e.set(qn("w:color"), "000000")
        b.append(e)
    tcPr.append(b)


def table(caption, rows, widths, size=7.5, bold_rows=()):
    cp = P("", 8, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, before=6, after=2)
    add(cp, caption, 8)
    cp.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, r in enumerate(rows):
        for j, val in enumerate(r):
            cell = t.cell(i, j)
            cell.width = Inches(widths[j])
            cell.text = ""
            q = cell.paragraphs[0]
            q.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add(q, str(val), size, bold=(i == 0 or i in bold_rows))
            top = 8 if i == 0 else None
            bottom = 6 if i == 0 else (8 if i == len(rows) - 1 else None)
            borders(cell, top=top, bottom=bottom)
            q.paragraph_format.keep_with_next = i < len(rows) - 1
    P("", after=4, indent=False)
    return t


# ============================================================ title block (one column)
P("Bangla Regional Dialect Identification with Classical Text-Classification Pipelines", 22,
  align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=6)
P("CSC 4233 Natural Language Processing, Section B, Mid-Term Project, Group G08", 10, italic=True,
  align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=4)
a_ = P("", 10, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=2)
add(a_, "MD Hozrat Ali Naeem (23-54595-3)   |   Ahnaf Abid Riad (23-54594-3)   |   Gazi Sajid Salman (23-55602-3)")
P("Department of Computer Science, American International University-Bangladesh (AIUB)", 9,
  align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=2)
c_ = P("", 9, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=8)
add(c_, f"Colab notebook (view access): {COLAB}   |   Data: {GITHUB}", 8)
body = doc.add_section(WD_SECTION.CONTINUOUS)
columns(body, 2)

# ============================================================ abstract
ab = P("", 9, indent=False, after=4)
add(ab, "*Abstract*—", 9, bold=True)
add(ab, "Bangla has many regional dialects, yet most Bangla language tools assume the standard variety. We study dialect "
        "identification as a 12-class sentence classification task on BanglaDial, a public corpus of 60,719 sentences from eleven "
        "regional dialects and Standard Bangla. After removing 353 duplicate copies and 182 sentences with conflicting labels, "
        "59,880 sentences remain, split 70/15/15 with stratification. We compare Bag of Words, word and character TF-IDF, and "
        "averaged Word2Vec and FastText embeddings with Naive Bayes, Logistic Regression and linear SVM classifiers, and add a "
        "character n-gram language model. A preprocessing ablation shows that minimal preprocessing works best: stop-word removal "
        "lowers macro-F1 by 2.3 points, most strongly for Standard Bangla, because dialect cues sit in function words. Character "
        "n-grams clearly outperform word features and embeddings. The best model, a linear SVM on character 1–5-gram TF-IDF, "
        "reaches a test macro-F1 of 0.786 (accuracy 0.794); in stratified five-fold cross-validation a linear SVM on character "
        "1–4-grams reaches 0.808 ± 0.004. Pretrained FastText vectors are the weakest embedding (0.461). Most remaining "
        "errors involve very short sentences and neighbouring central dialects.", 9, bold=True)
it = P("", 9, indent=False, after=6)
add(it, "*Index Terms*—", 9, bold=True)
add(it, "Bangla dialects, dialect identification, character n-grams, TF-IDF, Naive Bayes, linear SVM, text classification.", 9, bold=True)

# ============================================================ I. Introduction
H1("I", "Introduction")
P("Bangla is spoken by more than two hundred million people, and its regional dialects differ markedly from Standard Bangla in "
  "vocabulary, pronouns, verb endings and spelling. Speakers increasingly write in their own dialect on social media, in "
  "messages and in transcripts of speech, while most Bangla NLP systems are trained on standard text and degrade on dialectal "
  "input [5]. Knowing which dialect a sentence is written in is a first step towards routing such input to suitable models, "
  "towards dialect-aware chatbots and speech-to-text post-processing, and towards measuring how well standard tools cope with "
  "regional language.")
P("We treat this as a 12-class text classification problem: given one sentence, predict one of eleven regional dialects or "
  "Standard Bangla. The task is harder than topic classification because the evidence is small (about six words per sentence), "
  "several dialects are geographic neighbours that share vocabulary, and the strongest cues are exactly the function words and "
  "inflections that standard preprocessing removes. Our contributions are:")
bullet("a careful data preparation that removes duplicates and conflicting labels **before** splitting, so that no sentence occurs in both training and test data;")
bullet("a preprocessing ablation, analysed per dialect, which explains why minimal preprocessing wins for dialect identification;")
bullet("a systematic comparison of Bag of Words, word and character TF-IDF, three embedding variants (Word2Vec, FastText trained on our corpus, pretrained FastText) and a character n-gram language model, with Naive Bayes, Logistic Regression and linear SVM, on a single split and with five-fold cross-validation;")
bullet("an error analysis with per-class F1, the confusion matrix, informative words and error types.")

# ============================================================ II. Related work
H1("II", "Related Work")
P("**Dialect corpora.** Resource building for Bangla dialects has mostly aligned dialect text with Standard Bangla. Vashantor [4] "
  "established dialect-to-standard translation for five regional dialects and is the source of much later work. ONUBAD [1] covers "
  "the Chittagong, Sylhet and Barisal dialects at word, clause and sentence level, validated by dialect experts, but reports no "
  "experiments; its sentences average only about three words. ChatgaiyyaAlap [2] provides 4,012 Chittagonian–Standard "
  "sentence pairs from social media and notes that Chittagonian has no written standard. BanglaDial [10], the corpus we use, "
  "merges several such sources into 60,729 labelled sentences for twelve classes and is explicitly imbalanced.")
P("**Dialect and language identification.** Closest to our task, Mahi et al. [3] built MELD for three ethnic languages written in "
  "Bengali script and reached 89–93% accuracy for language identification with four conventional classifiers; the authors "
  "note class imbalance and a small sample. Our setting has many more classes, and several of them are closely related dialects "
  "of one language rather than different languages. In the VarDial shared tasks on discriminating similar languages and dialects, "
  "linear classifiers on character n-gram features were consistently strong baselines [11], which motivates our focus on "
  "character features.")
P("**Downstream tasks and large language models.** ANCHOLIK-NER [5] shows that named-entity models trained on Standard Bangla "
  "degrade under dialectal variation, with Chittagong the hardest dialect for NER, and BIDWESH [6] argues that hate-speech "
  "detectors trained on standard text miss regional expressions. Recent work prompts large language models for dialect "
  "translation [7], [8] and finds a systematic preference for the standard form, while [9] shows uneven treatment of Bengali "
  "sociolects. These studies motivate dialect-aware processing but use other tasks, other dialect subsets or models outside the "
  "scope of this mid-term project.")
P("**Gap.** Existing resources cover different dialect subsets and rarely report baselines under a shared protocol [1], [6]. We "
  "are not aware of a systematic comparison of classical preprocessing, representations and classifiers for 12-class Bangla "
  "dialect identification with a leakage-free split, which is what this project provides.")

# ============================================================ III. Dataset and EDA
H1("III", "Dataset and Exploratory Analysis")
P("**Source and licence.** BanglaDial (Mahi and Khan, Mendeley Data, v2, 2025, DOI 10.17632/sx6ybcps2n.2) is released under "
  "CC BY 4.0, which allows academic use [10]. Each row holds one sentence and its class. The notebook reads the CSV from our "
  "public GitHub repository; ten rows that were empty after Unicode normalisation were dropped when the file was prepared, "
  "leaving 60,719 rows.")
P("**Cleaning before splitting.** Sentences were compared after NFC normalisation, ignoring punctuation and repeated spaces. "
  "182 distinct sentences (486 rows) appear under more than one dialect label; since their label cannot be trusted they were "
  "removed. Of the remaining exact duplicates, 353 extra copies were removed. 59,880 sentences remain (Table I).")
table("TABLE I\nData preparation and split", [
    ["Step", "Sentences"],
    ["Rows in the file", "60,719"],
    ["Removed: conflicting labels (182 sentences)", "−486"],
    ["Removed: repeated copies", "−353"],
    ["Used in the experiments", "59,880"],
    ["Train / validation / test (70/15/15)", "41,916 / 8,982 / 8,982"],
], [2.25, 1.15])
P("**Class distribution.** The data is imbalanced (Fig. 1): Chittagong has 8,609 sentences and Rajshahi only 885, a ratio of "
  "9.7 : 1. We therefore use macro-F1 as the primary metric and report per-class F1; Rajshahi has 133 test sentences.")
figure("fig/class_dist.png", "Fig. 1. Class distribution after cleaning (59,880 sentences).")
P("**Length and noise.** Sentences are short: 6.0 words on average (median 5, maximum 56); in the test set 2,123 of 8,982 sentences (24%) have three words or fewer. "
  "The text is already clean: no sentence contains a URL or an HTML tag, 232 sentences (0.39%) contain digits, and only one "
  "contains Latin letters or an emoji. Punctuation had been removed by the dataset creators. The most frequent words per class "
  "already show dialect markers before any modelling, for example আঁই / আঁর for Chittagong and "
  "মুই for Barisal.")

# ============================================================ IV. Methodology
H1("IV", "Methodology")
H2("A", "Pipeline")
P("Fig. 2 shows the pipeline. All steps after the split are fitted on the training data only.")
figure("fig/pipeline.png", "Fig. 2. Processing pipeline.", width=2.6)
H2("B", "Preprocessing")
P("One reusable function implements every step, each switchable for the ablation: (1) Unicode NFC normalisation, so that "
  "identical-looking Bangla strings are identical; (2) regular-expression cleaning of URLs, HTML tags, digits (deleted, or kept "
  "as a NUM token) and other symbols; (3) a Bangla-specific tokeniser that keeps maximal runs of characters from the Bengali "
  "Unicode block, which unlike a \\w-based pattern never splits a word at a vowel sign; (4) optional removal of the NLTK Bengali "
  "stop-words (389 after normalisation); and (5) optional rule-based suffix stripping as a stemmer. Case folding does not apply "
  "to Bangla. Stemming Bangla is limited: our stemmer only strips a short list of suffixes, cannot handle irregular verbs, and "
  "dialect verb endings differ from the standard endings it was written for.")
H2("C", "Representations")
P("**Bag of Words** counts words seen at least twice. **TF-IDF word** features use unigrams or unigrams plus bigrams with "
  "sublinear term frequency. **TF-IDF character** features use n-grams inside word boundaries (char_wb) or across them (char); "
  "we tested seven settings (Section VI-B). **Embeddings**: 100-dimensional skip-gram Word2Vec [12] and FastText [13] trained "
  "on our training sentences, and 300-dimensional pretrained FastText Bangla vectors [14]; a sentence is the average of its word "
  "vectors. FastText composes a vector for any word from its character n-grams, so unseen dialect spellings still get a vector. "
  "Because the data file is sorted by dialect, sentences are shuffled before embedding training. The 6 GB pretrained file is "
  "memory-mapped and only the rows our 44,717 distinct words need are read.")
H2("D", "Classifiers")
P("A majority-class baseline; Multinomial Naive Bayes (MNB) on all sparse features; Logistic Regression (LR) and linear SVM on "
  "all representations; Gaussian Naive Bayes on embeddings, because MNB cannot take negative values. LR and SVM use balanced "
  "class weights. One hyper-parameter per model was tuned on validation: MNB smoothing α ∈ {0.05, 0.2, 1}, LR "
  "C ∈ {1, 10}, SVM C ∈ {0.1, 1}, Gaussian NB var_smoothing ∈ {10⁻⁹, 10⁻⁶} (scikit-learn [15], gensim [16]).")
H2("E", "Character n-gram language model")
P("As a statistical language model we train one character n-gram model per dialect with add-k smoothing, "
  "P(cᵢ | h) = (count(h, cᵢ) + k) / (count(h) + kV), where h is the preceding n−1 characters and V the alphabet size. "
  "A sentence is assigned to the dialect d that maximises log P(d) + Σᵢ log P(cᵢ | h, d), i.e. the dialect whose "
  "model gives it the lowest perplexity. n ∈ {3, 4, 5} and k ∈ {0.01, 0.1, 1} were tuned on validation. This model is "
  "closely related to MNB, which treats character or word features as independent instead of conditioning on a history.")

# ============================================================ V. Experimental setup
H1("V", "Experimental Setup")
P("We use a stratified 70/15/15 train/validation/test split with seed 42. Vectorisers, vocabularies and embedding models are "
  "fitted on the training part only; hyper-parameters are chosen on the validation part; each selected model is evaluated once on "
  "the test part. To check the single-split estimate we additionally run stratified five-fold cross-validation over all 59,880 "
  "sentences, refitting every vectoriser and embedding model inside each fold and reusing the validation-selected "
  "hyper-parameters. Metrics are accuracy and macro-averaged precision, recall and F1; macro-F1 is primary. Experiments ran on "
  "Google Colab (CPU runtime; the full notebook takes a little over one hour, mostly cross-validation). Tools: Python 3.13, scikit-learn 1.6.1, gensim 4.4.0, NLTK 3.9.1, pandas 2.2.3 and NumPy 2.1.3.")

# ============================================================ VI. Results
H1("VI", "Results")
H2("A", "Preprocessing ablation")
P("Table II compares five pipeline variants with TF-IDF unigram+bigram features and fixed hyper-parameters on the validation set. "
  "Minimal preprocessing (A) is best; digit masking (E) is equal within 0.0004, so the simpler variant A is used for all further "
  "experiments. Removing stop-words costs 2.3 points of macro-F1, stemming 0.5, and both together 2.9 (Fig. 3).")
table("TABLE II\nPreprocessing ablation (validation macro-F1)", [
    ["Variant", "MNB", "SVM", "Mean", "Δ vs A"],
    ["A Tokeniser only", "0.744", "0.749", "0.747", "–"],
    ["B + stop-word removal", "0.724", "0.724", "0.724", "−0.023"],
    ["C + stemming", "0.738", "0.746", "0.742", "−0.005"],
    ["D + stop-words + stemming", "0.716", "0.719", "0.718", "−0.029"],
    ["E Digits kept as NUM", "0.745", "0.749", "0.747", "+0.000"],
], [1.45, 0.45, 0.45, 0.45, 0.55])
figure("fig/ablation.png", "Fig. 3. Preprocessing ablation, validation macro-F1.")
P("The per-dialect analysis explains the result. Stop-word removal hurts Standard Bangla most (−0.072 F1), and 42% of its "
  "word tokens are on the stop-word list, while Chittagong loses only 0.005 with 13% stop-word tokens. The list was built for "
  "Standard Bangla, so removing it erases precisely the function words that distinguish standard from dialectal text. The link "
  "is not strict (Kishoreganj and Noakhali lose about 0.05 with about 22% stop-words), but the direction is consistent.")
H2("B", "Character n-gram settings")
P("With a linear SVM on the validation set, longer character n-grams help: char_wb (1,3) 0.767, (1,4) 0.797, (1,5) 0.803, "
  "(2,6) 0.802; character 1–5-grams across word boundaries reach 0.805, and adding word unigrams and bigrams gives no further "
  "gain (0.803–0.804). The best setting, char (1,5) across words, was added as a representation.")
H2("C", "Model comparison")
P("Table III lists the test results (accuracy, macro-precision, recall and F1); the full table with all 26 models is in the notebook.")
table("TABLE III\nTest results (8,982 sentences), sorted by macro-F1", [
    ["Representation + classifier", "Acc", "P", "R", "F1"],
    ["char (1,5) across + SVM", "0.794", "0.789", "0.786", "0.786"],
    ["char (1,4) + SVM", "0.791", "0.777", "0.785", "0.780"],
    ["char (1,5) across + LR", "0.783", "0.780", "0.775", "0.776"],
    ["char (1,4) + LR", "0.784", "0.775", "0.778", "0.775"],
    ["char (1,4) + MNB", "0.775", "0.773", "0.748", "0.756"],
    ["BoW + MNB", "0.769", "0.773", "0.746", "0.755"],
    ["char n-gram LM (n=4, k=0.1)", "0.778", "0.779", "0.741", "0.755"],
    ["word (1,1) + MNB", "0.764", "0.779", "0.733", "0.749"],
    ["word (1,1) + SVM", "0.757", "0.735", "0.750", "0.741"],
    ["word (1,2) + SVM", "0.751", "0.730", "0.740", "0.734"],
    ["BoW + SVM", "0.746", "0.727", "0.740", "0.732"],
    ["FastText own + LR", "0.642", "0.604", "0.641", "0.614"],
    ["Word2Vec + LR", "0.624", "0.589", "0.615", "0.593"],
    ["FastText pretrained + LR", "0.473", "0.447", "0.491", "0.454"],
    ["Majority class", "0.144", "0.012", "0.083", "0.021"],
], [1.55, 0.45, 0.45, 0.45, 0.45], bold_rows=(1,))
P("Character TF-IDF with a linear classifier is clearly best: 0.786 macro-F1 against 0.749 for the best word model and 0.614 for "
  "the best embedding, far above the majority baseline (0.021). Unigram+bigram word features do not beat unigrams, consistent "
  "with sentences of six words. Among the embeddings, FastText trained on our corpus beats Word2Vec, as expected from subword "
  "information, but the pretrained FastText vectors are the weakest (Section VII-D). The character language model (0.755) is "
  "almost equal to character MNB.")
H2("D", "Cross-validation")
P("Fig. 4 shows five-fold cross-validation. The ranking matches the single split, with small standard deviations (0.003–0.007). "
  "Character 1–4-grams with an SVM are best (0.808 ± 0.004); the difference to 1–5-grams across words (0.806 ± 0.005) "
  "is smaller than one standard deviation, so the two settings are not reliably different. The language model reaches 0.775 ± "
  "0.007 and pretrained FastText 0.461 ± 0.004. Cross-validated scores are about two points higher than the single-split "
  "test scores, partly because each fold trains on 80% instead of 70% of the data.")
figure("fig/cv.png", "Fig. 4. Five-fold cross-validation, macro-F1 (mean ± std).")
H2("E", "Per-class results")
P("Table IV gives per-class F1 for the best model on the test set and from cross-validation on all sentences. Chittagong is the "
  "easiest dialect and Tangail and Narsingdi the hardest. Rajshahi, the smallest class, reaches 0.759 on its 133 test sentences "
  "and 0.757 on all 885 sentences, so the small test sample did not distort its estimate here. Standard Bangla has high recall "
  "(0.860) but lower precision (0.719): dialect sentences that look standard are often predicted as Standard Bangla.")
table("TABLE IV\nPer-class F1, char (1,5) across words + SVM", [
    ["Dialect", "Test F1", "CV F1", "Sentences"],
    ["Chittagong", "0.915", "0.927", "8,609"], ["Barisal", "0.853", "0.872", "4,012"], ["Sylhet", "0.835", "0.862", "3,691"],
    ["Narail", "0.832", "0.849", "7,624"], ["Noakhali", "0.804", "0.832", "2,457"], ["Standard Bangla", "0.783", "0.816", "4,341"],
    ["Kishoreganj", "0.778", "0.797", "8,453"], ["Rangpur", "0.776", "0.802", "5,762"], ["Rajshahi", "0.759", "0.757", "885"],
    ["Mymensingh", "0.736", "0.755", "3,080"], ["Narsingdi", "0.690", "0.706", "5,633"], ["Tangail", "0.671", "0.701", "5,333"],
], [1.25, 0.65, 0.65, 0.75])

# ============================================================ VII. Error analysis and discussion
H1("VII", "Error Analysis and Discussion")
H2("A", "Confusions")
P("The confusion matrix (Fig. 5) shows that most errors stay within a group of central and northern dialects. The most frequent "
  "confusions are Narsingdi→Kishoreganj (98 test sentences), Kishoreganj→Narsingdi (95), Tangail→Kishoreganj (60) and "
  "Narail→Tangail (55). These are neighbouring or closely related varieties that share much of their vocabulary.")
figure("fig/confusion.png", "Fig. 5. Confusion matrix of the best model on the test set (% of the true class).")
H2("B", "Sentence length and informative words")
P("Accuracy rises from 58% for one- or two-word sentences to 91% for sentences of nine or more words (Fig. 6). 36% of test "
  "sentences contain a word never seen in training; these are slightly more accurate (0.808 vs 0.786), because they are also "
  "longer (7.2 vs 5.3 words), so length, not the unseen word, explains the difference.")
figure("fig/length.png", "Fig. 6. Accuracy of the best model by sentence length.")
P("The most informative words per class from Naive Bayes (log-probability ratio) are mostly genuine dialect markers: "
  "আঁই, আঁর (Chittagong), হামার, মোক (Rangpur), "
  "তুমিতাইন, কিলা (Sylhet), এড্যা, "
  "হেব্বি (Rajshahi), বেমালা (Barisal). For some classes, however, "
  "names and place words rank high: the district names নরসিংদী and "
  "টাঙ্গাইল appear among the top words of their own classes, and Kishoreganj's list is "
  "led by names such as বিডিও and রাজু. Such topic words are a dataset artefact "
  "that a model can exploit without learning the dialect, so scores for these classes may be optimistic.")
H2("C", "Error types")
P("Each of the 1,851 test errors (20.6%) was assigned one type in a fixed order (Table V). Very short sentences account for 39% "
  "of the errors, confusions involving Standard Bangla for 13%, and the ten most frequent neighbour confusions for 18%. Reading "
  "30 sampled errors confirmed these groups. Examples: আসলে ভালো না (labelled Rangpur, predicted Tangail) is "
  "a three-word sentence in standard wording, so no dialect cue is present; আমি কইছি আমি শেষ "
  "(Tangail, predicted Narsingdi) is a confusion between two neighbouring central dialects; and "
  "আমার বর ছোটবেলায় তার মা হারায় (Standard Bangla, predicted Mymensingh) shows the reverse direction.")
table("TABLE V\nError types of the best model (test set)", [
    ["Type", "Errors", "%"],
    ["A Very short (1–3 words)", "717", "38.7"],
    ["B Involves Standard Bangla", "234", "12.6"],
    ["C Frequent neighbour confusion", "337", "18.2"],
    ["D Other", "563", "30.4"],
], [2.0, 0.6, 0.6])
P("Comparing the best model of each family (word, character, embedding, language model), 53.4% of test sentences are correct for "
  "all of them and only 9.8% are wrong for all of them; 36.9% receive disagreeing predictions, and another family corrects "
  "52.7% of the best model's errors. Combining families is therefore a promising next step.")
H2("D", "Why pretrained FastText fails here")
P("Pretrained FastText was suggested because its subword information handles unseen spellings, and indeed FastText trained on "
  "our data beats Word2Vec (0.637 vs 0.613 in cross-validation). The pretrained vectors, however, reach only 0.461. Only 48% of "
  "our distinct words are in their vocabulary, and they were trained on standard web and Wikipedia text with character 5-grams "
  "only. A plausible explanation, which we have not tested, is that such vectors place a dialect word close to its standard "
  "counterpart, which is useful for meaning but removes exactly the signal that dialect identification needs.")

# ============================================================ VIII. Limitations
H1("VIII", "Limitations and Future Work")
P("Results come from one corpus whose labels for several districts are not documented and which contains topic artefacts. The "
  "single split uses one seed, and cross-validation reuses hyper-parameters chosen on the validation split, which is slightly "
  "optimistic; a nested search would be cleaner. Punctuation was removed in the source data, so its role could not be ablated. "
  "The short sentences set a practical limit on any model. In the final-term project we will fine-tune transformer models "
  "(BanglaBERT, BanglishBERT and XLM-R) on the same leakage-free splits and compare them with the classical models reported "
  "here, test ensembles of the model families, and evaluate on other dialect datasets after removing their overlap with "
  "BanglaDial.")

# ============================================================ IX. Conclusion
H1("IX", "Conclusion")
P("For 12-class Bangla dialect identification, minimal preprocessing and character n-gram TF-IDF features with a linear SVM give "
  "the best results, a test macro-F1 of 0.786 and 0.808 in five-fold cross-validation. Standard preprocessing hurts because "
  "stop-word removal and stemming delete dialect cues, word-level and embedding representations lose the spelling information "
  "that separates dialects, and pretrained embeddings from standard text perform worst. The remaining errors are concentrated "
  "in very short sentences and among neighbouring central dialects.")

# ============================================================ References
H1("", "References").runs[0].text = "REFERENCES"
refs = [
    "N. Sultana, R. Yasmin, B. Mallik, and M. S. Uddin, “ONUBAD: A comprehensive dataset for automated conversion of Bangla regional dialects into standard Bengali dialect,” *Data in Brief*, vol. 58, Art. no. 111276, 2025, doi: 10.1016/j.dib.2025.111276.",
    "S. Chowdhury, D. R. A. Remal, S. T. Pasha, A. Islam, and S. R. H. Noori, “ChatgaiyyaAlap: A dataset for conversion from Chittagonian dialect to standard Bangla,” *Data in Brief*, vol. 59, Art. no. 111413, 2025, doi: 10.1016/j.dib.2025.111413.",
    "M. H. Mahi, A. R. Khan, M. H. Anik, S. R. H. Noori, A. Mahmud, and M. U. Mojumdar, “MELD: A multilingual ethnic dataset of Chakma, Garo, and Marma in Bengali script with English and standard Bengali translation,” *Data in Brief*, vol. 61, Art. no. 111745, 2025, doi: 10.1016/j.dib.2025.111745.",
    "F. T. J. Faria, M. B. Moin, A. A. Wase, M. Ahmmed, M. R. Sani, and T. Muhammad, “Vashantor: A large-scale multilingual benchmark dataset for automated translation of Bangla regional dialects to Bangla language,” arXiv:2311.11142, 2023.",
    "B. Paul, F. F. Preotee, S. Sarker, S. R. Refat, S. Islam, T. Muhammad, M. A. Hoque, and S. Manzoor, “ANCHOLIK-NER: A benchmark dataset for Bangla regional named entity recognition,” *PLoS ONE*, vol. 21, no. 2, Art. no. e0342786, 2026, doi: 10.1371/journal.pone.0342786.",
    "A. H. Fayaz, M. S. Uddin, R. U. Bhuiyan, Z. Sultana, M. S. Islam, B. Paul, T. Muhammad, and S. Manzoor, “BIDWESH: A Bangla regional based hate speech detection dataset,” arXiv:2507.16183, 2025.",
    "K. M. J. Sami, D. Sumit, A. Hossain, and F. Sadeque, “A comparative analysis of retrieval-augmented generation techniques for Bengali standard-to-dialect machine translation using LLMs,” in *Proc. 2nd Workshop Bangla Lang. Process. (BLP-2025)*, 2025, pp. 266–279.",
    "T. T. Prama, “LLMs for low-resource dialect translation using context-aware prompting: A case study on Sylheti,” in *Proc. 2nd Workshop Bangla Lang. Process. (BLP-2025)*, 2025, pp. 292–308.",
    "A. T. Wasi, R. Islam, M. R. Islam, F. Sadeque, T. H. Rafi, and D.-K. Chae, “Dialectal bias in Bengali: An evaluation of multilingual large language models across cultural variations,” in *Companion Proc. ACM Web Conf. 2025*, 2025, pp. 1380–1384, doi: 10.1145/3701716.3715468.",
    "M. H. Mahi and A. R. Khan, “BanglaDial: A merged and imbalanced text dataset for Bengali regional dialect analysis,” Mendeley Data, v2, 2025, doi: 10.17632/sx6ybcps2n.2.",
    "M. Zampieri, S. Malmasi, N. Ljubešić, P. Nakov, A. Ali, J. Tiedemann, Y. Scherrer, and N. Aepli, “Findings of the VarDial evaluation campaign 2017,” in *Proc. 4th Workshop NLP for Similar Languages, Varieties and Dialects (VarDial)*, 2017, pp. 1–15.",
    "T. Mikolov, K. Chen, G. Corrado, and J. Dean, “Efficient estimation of word representations in vector space,” arXiv:1301.3781, 2013.",
    "P. Bojanowski, E. Grave, A. Joulin, and T. Mikolov, “Enriching word vectors with subword information,” *Trans. Assoc. Comput. Linguistics*, vol. 5, pp. 135–146, 2017.",
    "E. Grave, P. Bojanowski, P. Gupta, A. Joulin, and T. Mikolov, “Learning word vectors for 157 languages,” in *Proc. LREC*, 2018.",
    "F. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.",
    "R. Řehůřek and P. Sojka, “Software framework for topic modelling with large corpora,” in *Proc. LREC 2010 Workshop New Challenges for NLP Frameworks*, 2010, pp. 45–50.",
]
for i, r in enumerate(refs, 1):
    p = P("", 8, indent=False, after=1)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.25), Inches(-0.25)
    add(p, f"[{i}]\t{r}", 8)

# ============================================================ Appendix (not counted in the page limit)
H1("", "Appendix").runs[0].text = "APPENDIX"
H2("A", "Contribution statement")
P("All three members contributed equally to the project. The main tasks of each member were:", indent=False, after=2)
for name, pct, task in [
    ("MD Hozrat Ali Naeem (23-54595-3)", "33%", "data loading and exploratory analysis, preprocessing pipeline and "
     "train/validation/test split (notebook Parts 1-4); report Sections I-III."),
    ("Ahnaf Abid Riad (23-54594-3)", "33%", "representations and classical classifiers, preprocessing ablation and "
     "character n-gram language model (notebook Parts 5-6); report Sections IV-VI."),
    ("Gazi Sajid Salman (23-55602-3)", "34%", "five-fold cross-validation, evaluation of the best model and error "
     "analysis (notebook Parts 7-8); report Sections VII-IX, integration of notebook and report."),
]:
    q = P("", indent=False, after=2, align=WD_ALIGN_PARAGRAPH.LEFT); add(q, f"**{name}, {pct}:** {task}")
P("This statement has been read and agreed by all members.", indent=False, after=10, before=4)
for name in ["Naeem", "Riad", "Salman"]:
    P(f"Signature: {name}", indent=False, after=6, align=WD_ALIGN_PARAGRAPH.LEFT)
H2("B", "AI-use statement")
P("We used Claude (Anthropic), an AI assistant, to help write and debug the notebook code, to draft and edit the text of "
  "this report, and to format tables and references. All experiments were run in the submitted Colab notebook, "
  "every number in the report comes from its saved outputs, and we checked and take full responsibility for the "
  "content.")

doc.save(OUT)
print("saved", OUT)
