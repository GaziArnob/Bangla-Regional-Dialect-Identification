"""Word (.docx) version of the mid-term proposal. Keep text in sync with make_proposal.py."""
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

OUT = "CSC4233_SecB_G08_Proposal.docx"
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Mm(210), Mm(297)
sec.left_margin = sec.right_margin = Mm(14)
sec.top_margin, sec.bottom_margin = Mm(10), Mm(9)

st = doc.styles["Normal"]
st.font.name, st.font.size = "Arial", Pt(8)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
st.paragraph_format.space_after = Pt(1.5)
st.paragraph_format.space_before = Pt(0)
st.paragraph_format.line_spacing = 1.0


def rich(p, text, size=None, color=None):
    """Tiny markup: <b>..</b>, <i>..</i>, &amp;."""
    text = text.replace("&amp;", "&").replace("&nbsp;", " ")
    for tok in re.split(r"(</?[bi]>)", text):
        if tok in ("<b>", "<i>", "</b>", "</i>"):
            rich.state[tok.strip("</>")] = not tok.startswith("</")
            continue
        if not tok:
            continue
        r = p.add_run(tok)
        r.bold, r.italic = rich.state["b"], rich.state["i"]
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
    rich.state = {"b": False, "i": False}


rich.state = {"b": False, "i": False}


def para(text, size=None, after=None, container=None, align=None):
    p = (container or doc).add_paragraph()
    rich(p, text, size)
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if align:
        p.alignment = align
    return p


def heading(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(4), Pt(1.5)
    r = p.add_run(text)
    r.bold, r.font.size, r.font.color.rgb = True, Pt(9.5), NAVY
    p.paragraph_format.keep_with_next = True


def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_)
    tcPr.append(shd)


def set_cell(cell, text, size=7.5, bold=False, center=False):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    rich(p, ("<b>%s</b>" % text) if bold else text, size)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def table(rows, widths_mm, header=True, size=7.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            cell = t.cell(i, j)
            cell.width = Mm(widths_mm[j])
            set_cell(cell, c, size, bold=(header and i == 0))
            if header and i == 0:
                shade(cell, "E8EEF6")
    return t


METH_ROWS = [('Component', 'What we will do'), ('EDA', 'Look at how many sentences each class has, how long they are, and the most common words per class before and after preprocessing, with at least three figures.'), ('Preprocessing', 'One function that we reuse everywhere: regex cleaning (URLs, HTML, emoji, digits; we also report how often these actually appear), Unicode NFC normalisation, a Bangla tokeniser and stop-word list, and an optional simple stemmer. We will also discuss where Bangla stemming falls short.'), ('Ablation (central)', 'Our main experiment. We compare minimal preprocessing with stop-word removal, stemming, both together, and digit masking, and look at the change in macro-F1 overall and for each dialect. We expect minimal preprocessing to win, because the cues we need live in function words and verb endings.'), ('Representations', 'Bag of Words; word TF-IDF (unigrams vs unigrams + bigrams); character TF-IDF, where we try different n-gram ranges, with and without crossing word boundaries, and mixed with word features; averaged word embeddings from Word2Vec and FastText trained on our data, and pretrained FastText Bangla vectors, whose subword pieces may help with unseen dialect spellings.'), ('Classifiers', 'A majority-class baseline, Multinomial Naive Bayes (on BoW and TF-IDF), and Logistic Regression and a linear SVM on every representation (Logistic Regression or Gaussian NB for embeddings). For each model we tune one setting on the validation set (alpha, C or var_smoothing).'), ('Language model', 'One character n-gram language model per dialect with add-k smoothing; a sentence goes to the dialect whose model finds it most likely (lowest perplexity). We tune n and k on the validation set.'), ('Protocol', 'A stratified 70/15/15 split with a fixed seed. Vectorisers only ever see the training data, and we use the test set once. On top of that we run stratified 5-fold cross-validation on all 59,880 sentences.'), ('Evaluation', 'Accuracy, macro-precision, macro-recall and macro-F1 in one table. Rajshahi will only have about 130 test sentences, so we also report F1 for every class, including on all sentences through cross-validation, and the confusion matrix of the best model.'), ('Error analysis', 'The ten most telling words per class from Naive Bayes (log-probability ratio), at least 20 wrongly classified sentences that we read and sort into error types, and accuracy by sentence length.'), ('Deliverable', 'One Colab notebook that runs from top to bottom, and an IEEE report of at most 10 pages. Transformer models are left for the final-term project.')]

# ---------------------------------------------------------------- content
p = doc.add_paragraph()
r = p.add_run("Bangla Regional Dialect Identification with Classical Text-Classification Pipelines")
r.bold, r.font.size = True, Pt(14)
p.paragraph_format.space_after = Pt(1)
para("CSC 4233 NLP, Section B  |  Mid-Term Project Proposal (M2)  |  Group G08  |  Members: MD Hozrat Ali Naeem (23-54595-3), Ahnaf Abid Riad (23-54594-3), Gazi Sajid Salman (23-55602-3)", 7.5)

heading("1. Problem and use case")
para('Most Bangla language tools are built for standard Bangla, but people often write the way they speak, in their '
     'own regional dialect. We want to build a model that reads a short Bangla sentence and tells which of 12 '
     'classes it belongs to: eleven regional dialects or Standard Bangla. This could help chatbots, call-centre and '
     'speech-to-text systems deal with regional input, and it shows how well standard tools cope with it. We also '
     'want to understand why some preprocessing steps help and others hurt: dialect differences often hide in small '
     'function words and verb endings, which are exactly what normal preprocessing throws away.')

heading("2. Dataset")
para('We use <b>BanglaDial</b> (Mahi & Khan, Mendeley Data, v2, 2025, DOI 10.17632/sx6ybcps2n.2). It is released '
     'under <b>CC BY 4.0</b>, so academic use is allowed. It has 60,729 sentences in 12 classes, and the sentences '
     'are short, about 6 words on average. The classes are quite unbalanced: Kishoreganj 8,691, Chittagong 8,660, '
     'Narail 7,743, Rangpur 5,878, Narsingdi 5,735, Tangail 5,410, Standard Bangla 4,403, Barisal 4,046, Sylhet '
     '3,710, Mymensingh 3,096, Noakhali 2,462 and Rajshahi only 885, roughly 10 to 1. That is why macro-F1 is our '
     'main score. The notebook reads the data straight from our public GitHub repository '
     '(github.com/GaziArnob/Bangla-Regional-Dialect-Identification).')
table([
    ["Dataset (all Mendeley Data, all CC BY 4.0)", "Size / content", "Role", "Link"],
    ["BanglaDial", "60,729 sent., 12 labels", "Main", "data.mendeley.com/datasets/sx6ybcps2n"],
    ["Vashantor", "12,500 pairs, 5 dialects, train/val/test", "Cross-source check", "data.mendeley.com/datasets/bj5jgk878b"],
    ["ONUBAD", "980 sent. x 3 dialects, with standard Bangla", "Cross-source check", "data.mendeley.com/datasets/6ft99kf89b"],
    ["Bangla Dialect Dataset", "~4,000 pairs, 6 dialects", "Cross-source check", "data.mendeley.com/datasets/sm63ryv5dt"],
    ["BD-Dialect", "Standard + 5 dialects, aligned", "Related / future", "data.mendeley.com/datasets/k769s4vk5z"],
    ["Parallel Corpus (Dialect Bias Eval.)", "15,376 pairs, 4 dialects", "Related / future", "data.mendeley.com/datasets/42gvc83xkg"],
], [44, 52, 28, 54])
para('Before choosing the data we checked how the public dialect datasets relate to each other. About 99% of the '
     'sentences in Vashantor, ONUBAD and the Bangla Dialect Dataset already appear in BanglaDial. BanglaDial itself '
     'also has 353 repeated copies and 182 sentences that carry two different labels. So we remove duplicates and '
     'conflicting labels first and only then split the data, and we use the other datasets only after taking out the '
     'sentences they share. We leave out the speech dataset because access to it is restricted.').paragraph_format.space_before = Pt(2)

heading("3. Methodology")
steps = ["<b>1 Data</b>\nBanglaDial", "<b>2 Clean + split</b>\ndedup, 70/15/15\nstratified, seed", "<b>3 Preprocess</b>\nreusable fn +\nablation",
         "<b>4 Represent</b>\nBoW, TF-IDF, char\nWord2Vec, FastText", "<b>5 Models</b>\nMajority, NB, LR, SVM\nchar n-gram LM",
         "<b>6 Evaluate</b>\nmacro-F1, per-class\nF1, 5-fold CV", "<b>7 Errors</b>\ntop words,\n20+ cases"]
cells = []
for i, s in enumerate(steps):
    cells.append(s)
    if i < len(steps) - 1:
        cells.append("»")
widths = []
for i in range(len(cells)):
    widths.append(5 if i % 2 else (36 if i == 8 else 22))
ft = doc.add_table(rows=1, cols=len(cells))
ft.alignment = WD_TABLE_ALIGNMENT.CENTER
ft.autofit = False
for j, c in enumerate(cells):
    cell = ft.cell(0, j)
    cell.width = Mm(widths[j])
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    lines = c.split("\n")
    for k, ln in enumerate(lines):
        rich(p, ln, 6.5)
        if k < len(lines) - 1:
            p.add_run().add_break()
    if j % 2 == 0:
        shade(cell, "E8EEF6")
        tcPr = cell._tc.get_or_add_tcPr()
        b = OxmlElement("w:tcBorders")
        for side in ("top", "left", "bottom", "right"):
            e = OxmlElement("w:" + side)
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "6"); e.set(qn("w:color"), "1F3A5F")
            b.append(e)
        tcPr.append(b)
doc.add_paragraph().paragraph_format.space_after = Pt(0)

table(METH_ROWS, [34, 148])

heading("4. Risks")
para('(i) The sentences are very short (about 6 words), which gives n-grams and embeddings little to work with. (ii) '
     'The dataset does not explain how the labels of some district classes were assigned, so some labels may be '
     'wrong and limit accuracy; we will say so openly. (iii) The classes are unbalanced (Rajshahi has only 885 '
     'sentences); stratified splits, macro-F1 and class weights help here. (iv) Overlap between public dialect '
     'datasets can make results look better than they are, which is why we remove duplicates first. (v) The '
     'pretrained FastText file is large (a 3.9 GB download), so we add a quick-run switch that skips it. (vi) Time '
     'before 5 November is short, so the cross-source check is optional.')

heading("5. Member roles")
table([
    ["#", "Member (Name, ID)", "Planned role", "Notebook / report sections"],
    ["1", "MD HOZRAT ALI NAEEM (23-54595-3)", "Data loading, deduplication, EDA, preprocessing function and ablation",
     "Dataset, EDA (3+ figures), stratified split; regex cleaning, Bangla tokeniser / stop-words / stemming, ablation"],
    ["2", "AHNAF ABID RIAD (23-54594-3)", "Word representations and embeddings, Naive Bayes, Logistic Regression, error analysis",
     "BoW, word TF-IDF, Word2Vec, FastText (own and pretrained); Naive Bayes, LR; tuning; informative words, misclassified examples"],
    ["3", "GAZI SAJID SALMAN (23-55602-3)", "Character n-gram experiments, Linear SVM, character language model, cross-validation",
     "char n-gram settings, Linear SVM on all representations, add-k character LM, 5-fold CV, comparison table, confusion matrix"],
], [7, 38, 55, 82])
para("Everyone shares the report writing and can explain every part of the notebook. Each member's tasks and percentage contribution will be signed off in the report appendix.", 7.2).paragraph_format.space_before = Pt(2)

doc.core_properties.title = "Bangla Regional Dialect Identification (Proposal)"
doc.save(OUT)
print("saved", OUT)
