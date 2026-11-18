from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = "CSC4233_SecB_G08_Proposal.pdf"
base = ParagraphStyle("b", fontName="Helvetica", fontSize=7.6, leading=9.2, spaceAfter=1.5)
h = ParagraphStyle("h", parent=base, fontName="Helvetica-Bold", fontSize=8.6, leading=10.5, spaceBefore=3.5, spaceAfter=1.5,
                   textColor=colors.HexColor("#1f3a5f"))
title = ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=12.5, leading=15, spaceAfter=1)
small = ParagraphStyle("s", parent=base, fontSize=6.9, leading=8.2, spaceAfter=0)
P = lambda t, s=base: Paragraph(t, s)


def boxed(fl, pad=3):
    t = Table([[fl]], colWidths=[182 * mm])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#1f3a5f")),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f9fc")),
                           ("LEFTPADDING", (0, 0), (-1, -1), pad), ("RIGHTPADDING", (0, 0), (-1, -1), pad),
                           ("TOPPADDING", (0, 0), (-1, -1), pad - 1), ("BOTTOMPADDING", (0, 0), (-1, -1), pad - 1)]))
    return t


def flow():
    steps = ["<b>1 Data</b><br/>BanglaDial", "<b>2 Clean + split</b><br/>dedup, 70/15/15<br/>stratified, seed",
             "<b>3 Preprocess</b><br/>reusable fn +<br/>ablation", "<b>4 Represent</b><br/>BoW, TF-IDF, char<br/>Word2Vec, FastText",
             "<b>5 Models</b><br/>Majority, NB, LR, SVM<br/>char n-gram LM",
             "<b>6 Evaluate</b><br/>macro-F1, per-class<br/>F1, 5-fold CV", "<b>7 Errors</b><br/>top words,<br/>20+ cases"]
    cell = ParagraphStyle("c", parent=small, alignment=1, fontSize=6.4, leading=7.8)
    row, widths = [], []
    for i, st in enumerate(steps):
        row.append(Paragraph(st, cell)); widths.append(21.5 * mm if i != 4 else 36 * mm)
        if i < len(steps) - 1:
            row.append(Paragraph("<b>&raquo;</b>", cell)); widths.append(2.5 * mm)
    t = Table([row], colWidths=widths)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
          ("LEFTPADDING", (0, 0), (-1, -1), 1), ("RIGHTPADDING", (0, 0), (-1, -1), 1)]
    for i in range(0, len(row), 2):
        st += [("BOX", (i, 0), (i, 0), 0.6, colors.HexColor("#1f3a5f")), ("BACKGROUND", (i, 0), (i, 0), colors.HexColor("#e8eef6"))]
    t.setStyle(TableStyle(st))
    return t


def roles_table():
    hdr = ["#", "Member (Name, ID)", "Planned role", "Notebook / report sections"]
    data = [
        ["1", "MD HOZRAT ALI NAEEM (23-54595-3)", "Data loading, deduplication, EDA, preprocessing function and ablation", "Dataset, EDA (3+ figures), stratified split; regex cleaning, Bangla tokeniser / stop-words / stemming, ablation"],
        ["2", "AHNAF ABID RIAD (23-54594-3)", "Word representations and embeddings, Naive Bayes, Logistic Regression, error analysis", "BoW, word TF-IDF, Word2Vec, FastText (own and pretrained); Naive Bayes, LR; tuning; informative words, misclassified examples"],
        ["3", "GAZI SAJID SALMAN (23-55602-3)", "Character n-gram experiments, Linear SVM, character language model, cross-validation", "char n-gram settings, Linear SVM on all representations, add-k character LM, 5-fold CV, comparison table, confusion matrix"],
    ]
    rows = [[Paragraph("<b>%s</b>" % c, small) for c in hdr]] + [[Paragraph(c, small) for c in r] for r in data]
    t = Table(rows, colWidths=[7 * mm, 38 * mm, 55 * mm, 82 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef6")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8)]))
    return t


METH_ROWS = [('Component', 'What we will do'), ('EDA', 'Look at how many sentences each class has, how long they are, and the most common words per class before and after preprocessing, with at least three figures.'), ('Preprocessing', 'One function that we reuse everywhere: regex cleaning (URLs, HTML, emoji, digits; we also report how often these actually appear), Unicode NFC normalisation, a Bangla tokeniser and stop-word list, and an optional simple stemmer. We will also discuss where Bangla stemming falls short.'), ('Ablation (central)', 'Our main experiment. We compare minimal preprocessing with stop-word removal, stemming, both together, and digit masking, and look at the change in macro-F1 overall and for each dialect. We expect minimal preprocessing to win, because the cues we need live in function words and verb endings.'), ('Representations', 'Bag of Words; word TF-IDF (unigrams vs unigrams + bigrams); character TF-IDF, where we try different n-gram ranges, with and without crossing word boundaries, and mixed with word features; averaged word embeddings from Word2Vec and FastText trained on our data, and pretrained FastText Bangla vectors, whose subword pieces may help with unseen dialect spellings.'), ('Classifiers', 'A majority-class baseline, Multinomial Naive Bayes (on BoW and TF-IDF), and Logistic Regression and a linear SVM on every representation (Logistic Regression or Gaussian NB for embeddings). For each model we tune one setting on the validation set (alpha, C or var_smoothing).'), ('Language model', 'One character n-gram language model per dialect with add-k smoothing; a sentence goes to the dialect whose model finds it most likely (lowest perplexity). We tune n and k on the validation set.'), ('Protocol', 'A stratified 70/15/15 split with a fixed seed. Vectorisers only ever see the training data, and we use the test set once. On top of that we run stratified 5-fold cross-validation on all 59,880 sentences.'), ('Evaluation', 'Accuracy, macro-precision, macro-recall and macro-F1 in one table. Rajshahi will only have about 130 test sentences, so we also report F1 for every class, including on all sentences through cross-validation, and the confusion matrix of the best model.'), ('Error analysis', 'The ten most telling words per class from Naive Bayes (log-probability ratio), at least 20 wrongly classified sentences that we read and sort into error types, and accuracy by sentence length.'), ('Deliverable', 'One Colab notebook that runs from top to bottom, and an IEEE report of at most 10 pages. Transformer models are left for the final-term project.')]


def meth_table():
    rows = [[Paragraph("<b>%s</b>" % c if i == 0 else (("<b>%s</b>" % c) if j == 0 else c), small) for j, c in enumerate(r)]
            for i, r in enumerate(METH_ROWS)]
    tb = Table(rows, colWidths=[34 * mm, 148 * mm])
    tb.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef6")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8)]))
    return tb


story = [
    P("Bangla Regional Dialect Identification with Classical Text-Classification Pipelines", title),
    P("CSC 4233 NLP, Section B &nbsp;|&nbsp; Mid-Term Project Proposal (M2) &nbsp;|&nbsp; Group G08 &nbsp;|&nbsp; "
      'Members: MD Hozrat Ali Naeem (23-54595-3), Ahnaf Abid Riad (23-54594-3), Gazi Sajid Salman (23-55602-3)', small),

    P("1. Problem and use case", h),
    P('Most Bangla language tools are built for standard Bangla, but people often write the way they speak, in their '
      'own regional dialect. We want to build a model that reads a short Bangla sentence and tells which of 12 '
      'classes it belongs to: eleven regional dialects or Standard Bangla. This could help chatbots, call-centre and '
      'speech-to-text systems deal with regional input, and it shows how well standard tools cope with it. We also '
      'want to understand why some preprocessing steps help and others hurt: dialect differences often hide in small '
      'function words and verb endings, which are exactly what normal preprocessing throws away.'),

    P("2. Dataset", h),
    P('We use <b>BanglaDial</b> (Mahi &amp; Khan, Mendeley Data, v2, 2025, DOI 10.17632/sx6ybcps2n.2). It is released '
      'under <b>CC BY 4.0</b>, so academic use is allowed. It has 60,729 sentences in 12 classes, and the sentences '
      'are short, about 6 words on average. The classes are quite unbalanced: Kishoreganj 8,691, Chittagong 8,660, '
      'Narail 7,743, Rangpur 5,878, Narsingdi 5,735, Tangail 5,410, Standard Bangla 4,403, Barisal 4,046, Sylhet '
      '3,710, Mymensingh 3,096, Noakhali 2,462 and Rajshahi only 885, roughly 10 to 1. That is why macro-F1 is our '
      'main score. The notebook reads the data straight from our public GitHub repository '
      '(github.com/GaziArnob/Bangla-Regional-Dialect-Identification).'),
    Spacer(1, 2),
]

rows = [
    ["Dataset (all Mendeley Data, all CC BY 4.0)", "Size / content", "Role", "Link"],
    ["BanglaDial", "60,729 sent., 12 labels", "Main", "data.mendeley.com/datasets/sx6ybcps2n"],
    ["Vashantor", "12,500 pairs, 5 dialects, train/val/test", "Cross-source check", "data.mendeley.com/datasets/bj5jgk878b"],
    ["ONUBAD", "980 sent. x 3 dialects, with standard Bangla", "Cross-source check", "data.mendeley.com/datasets/6ft99kf89b"],
    ["Bangla Dialect Dataset", "~4,000 pairs, 6 dialects", "Cross-source check", "data.mendeley.com/datasets/sm63ryv5dt"],
    ["BD-Dialect", "Standard + 5 dialects, aligned", "Related / future", "data.mendeley.com/datasets/k769s4vk5z"],
    ["Parallel Corpus (Dialect Bias Eval.)", "15,376 pairs, 4 dialects", "Related / future", "data.mendeley.com/datasets/42gvc83xkg"],
]
rows = [[P(c, small) for c in r] for r in rows]
t = Table(rows, colWidths=[44 * mm, 52 * mm, 28 * mm, 54 * mm])
t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef6")),
                       ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
story += [t, Spacer(1, 2),
          P('Before choosing the data we checked how the public dialect datasets relate to each other. About 99% of the '
            'sentences in Vashantor, ONUBAD and the Bangla Dialect Dataset already appear in BanglaDial. BanglaDial itself '
            'also has 353 repeated copies and 182 sentences that carry two different labels. So we remove duplicates and '
            'conflicting labels first and only then split the data, and we use the other datasets only after taking out the '
            'sentences they share. We leave out the speech dataset because access to it is restricted.', base),

    P("3. Methodology", h),
    flow(),
    Spacer(1, 2),
    meth_table(),

    P("4. Risks", h),
    P('(i) The sentences are very short (about 6 words), which gives n-grams and embeddings little to work with. (ii) '
      'The dataset does not explain how the labels of some district classes were assigned, so some labels may be '
      'wrong and limit accuracy; we will say so openly. (iii) The classes are unbalanced (Rajshahi has only 885 '
      'sentences); stratified splits, macro-F1 and class weights help here. (iv) Overlap between public dialect '
      'datasets can make results look better than they are, which is why we remove duplicates first. (v) The '
      'pretrained FastText file is large (a 3.9 GB download), so we add a quick-run switch that skips it. (vi) Time '
      'before 5 November is short, so the cross-source check is optional.'),

    P("5. Member roles", h),
    roles_table(),
    P("Everyone shares the report writing and can explain every part of the notebook. Each member's tasks and percentage contribution will be signed off in the report appendix.", small),
]

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=10 * mm, bottomMargin=9 * mm,
                        title="Bangla Regional Dialect Identification (Proposal)")
doc.build(story)

from pypdf import PdfReader
print("pages:", len(PdfReader(OUT).pages))
