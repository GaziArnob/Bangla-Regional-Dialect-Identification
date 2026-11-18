"""Viva preparation guide (Word + PDF) for the CSC 4233 mid-term project, Group G08."""
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Inches(8.27), Inches(11.69)
s.left_margin = s.right_margin = Inches(0.8)
s.top_margin = s.bottom_margin = Inches(0.7)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
rf = st.element.get_or_add_rPr().get_or_add_rFonts()
rf.set(qn("w:cs"), "Nirmala UI")
st.paragraph_format.space_after = Pt(3)
NAVY = RGBColor(0x1F, 0x3A, 0x5F)


def H(text, lvl=1):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = True; r.font.color.rgb = NAVY
    r.font.size = Pt(15 if lvl == 0 else 12.5 if lvl == 1 else 11)
    p.paragraph_format.space_before = Pt(10 if lvl < 2 else 6); p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True


def T(text, bold=False, italic=False, size=None):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold, r.italic = bold, italic
    if size: r.font.size = Pt(size)
    return p


def B(text):
    p = doc.add_paragraph(style="List Bullet")
    if "::" in text:
        a, b = text.split("::", 1)
        p.add_run(a).bold = True; p.add_run(b)
    else:
        p.add_run(text)


def QA(q, a):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(1)
    r = p.add_run("Q. " + q); r.bold = True
    p.paragraph_format.keep_with_next = True
    p2 = doc.add_paragraph(); p2.paragraph_format.left_indent = Inches(0.25)
    p2.add_run(a)


def table(rows, widths):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths[j]); c.text = ""
            r = c.paragraphs[0].add_run(str(v)); r.font.size = Pt(9.5); r.bold = i == 0
            if i == 0:
                sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "E8EEF6"); c._tc.get_or_add_tcPr().append(sh)
    doc.add_paragraph()


def code(text):
    for line in text.strip("\n").split("\n"):
        p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(0); p.paragraph_format.left_indent = Inches(0.2)
        r = p.add_run(line if line else " "); r.font.name = "Consolas"; r.font.size = Pt(9)
    doc.add_paragraph()


# =============================================================== title
H("Viva Preparation Guide", 0)
T("CSC 4233 NLP, Section B, Mid-Term Project, Group G08: Bangla Regional Dialect Identification", italic=True)
T("MD Hozrat Ali Naeem (23-54595-3)  |  Ahnaf Abid Riad (23-54594-3)  |  Gazi Sajid Salman (23-55602-3)", size=9.5)

H("1. Format and rules")
table([
    ["Part", "Time", "What happens", "How to prepare"],
    ["Project walkthrough", "2 min", "Explain the problem, pipeline, key results and your own contribution", "Learn the script in Section 2"],
    ["Code explanation and run", "2 min", "The teacher runs the notebook on Colab and picks cells; may ask you to change a cell or test the model on new input", "Section 5: where everything is, how to predict a new sentence, how to change a setting"],
    ["Questioning", "3 min", "Questions on any part of the project (not only your own) and on Weeks 1-5 concepts", "Sections 4 and 6"],
], [1.4, 0.5, 2.6, 2.2])
B("Individual viva: :: each member is examined alone; your mark = group mark x your viva factor (1.0, 0.75, 0.5 or 0.25). Absence without an accepted reason = 0.")
B("No laptop needed: :: the teacher runs the notebook on the teacher's own laptop.")
B("Arrive at least 5 minutes early: :: Office Room 9408 I (Annex 9). If you cannot come, inform the teacher at least 24 hours before your slot.")
B("Everyone must know the whole project: :: questions can come from any part of the report and the code, not only your own part.")
B("Report and notebook must be well documented and aligned with the guideline: :: see the checklist in Section 7.")

# =============================================================== walkthrough
H("2. Two-minute walkthrough (say it in your own words)")
T("1. Problem (15 s). Most Bangla NLP tools are built for standard Bangla, but people write in regional dialects. We classify a short sentence "
  "into one of 12 classes: eleven regional dialects or Standard Bangla.")
T("2. Data (20 s). BanglaDial, 60,719 sentences, CC BY 4.0. Before splitting we removed 182 sentences with conflicting labels (486 rows) and "
  "353 duplicate copies, so no sentence is in both train and test. 59,880 sentences, stratified 70/15/15, seed 42. Imbalanced 9.7 : 1, "
  "so macro-F1 is the main metric.")
T("3. Pipeline (25 s). One reusable preprocessing function (NFC, regex cleaning, Bangla tokeniser, optional stop-word removal and stemming). "
  "Representations: BoW, word and character TF-IDF, Word2Vec, FastText (own and pretrained). Classifiers: majority, Multinomial NB, "
  "Logistic Regression, linear SVM, Gaussian NB, plus a character n-gram language model. Tuning on validation, test used once, and "
  "5-fold cross-validation.")
T("4. Results (40 s). Minimal preprocessing wins: stop-word removal costs 2.3 macro-F1 points, most for Standard Bangla. Character n-grams "
  "beat everything: best model character 1-5-gram TF-IDF + linear SVM, test macro-F1 0.786, accuracy 0.794; 0.808 in cross-validation. "
  "Embeddings are much weaker (FastText own 0.614, Word2Vec 0.593, pretrained FastText 0.454).")
T("5. Errors (10 s). 39% of errors are very short sentences; the rest are mostly neighbouring central dialects such as Kishoreganj and "
  "Narsingdi. Chittagong is easiest (F1 0.915), Tangail hardest (0.671).")
T("6. My part (10 s). Say clearly what YOU did (see the roles table).")

# =============================================================== numbers
H("3. Numbers to remember")
table([
    ["Item", "Value"],
    ["Rows in file / used", "60,719 / 59,880 (182 conflicting sentences = 486 rows, 353 duplicate copies removed)"],
    ["Split", "41,916 train / 8,982 validation / 8,982 test (stratified, seed 42)"],
    ["Classes and imbalance", "12; Chittagong 8,609 vs Rajshahi 885 = 9.7 : 1; Rajshahi has 133 test sentences"],
    ["Sentence length", "6.0 words on average, median 5; accuracy 58% (1-2 words) up to 91% (9+ words)"],
    ["Ablation (validation)", "Minimal 0.747; stop-words removed -0.023; stemming -0.005; both -0.029; digits as NUM +0.000"],
    ["Best model (test)", "char (1,5) across words + linear SVM: macro-F1 0.786, accuracy 0.794"],
    ["Best model (5-fold CV)", "char (1,4) + linear SVM: 0.808 +- 0.004"],
    ["Other test macro-F1", "char LR 0.776, char MNB 0.756, BoW MNB 0.755, char LM 0.755, word SVM 0.741, FastText own 0.614, Word2Vec 0.593, pretrained FastText 0.454, majority 0.021"],
    ["Language model", "n = 4, k = 0.1; test 0.755, CV 0.775 +- 0.007"],
    ["Per-class F1 (test)", "Chittagong 0.915 (best), Tangail 0.671 (worst), Rajshahi 0.759 (CV 0.757 on all 885)"],
    ["Errors", "1,851 (20.6%): very short 38.7%, Standard Bangla 12.6%, neighbour pairs 18.2%, other 30.4%"],
    ["Most confused", "Narsingdi -> Kishoreganj 98, Kishoreganj -> Narsingdi 95"],
    ["Families agree", "all 4 families wrong on only 9.8%; another family fixes 52.7% of the best model's errors"],
], [1.7, 4.9])

# =============================================================== questions
H("4. Likely questions about the project")
H("4.1 Problem and data", 2)
QA("Why did you choose this problem?",
   "Dialect text is common in social media and speech transcripts, but Bangla tools assume the standard variety. Identifying the dialect is a first step towards dialect-aware systems, and it is a real multi-class classification problem with public data.")
QA("Why did you remove duplicates and conflicting labels before splitting?",
   "If the same sentence is in train and test, the model is tested on something it has already seen, so the score is inflated (data leakage). A sentence with two different labels cannot be trusted, so we removed all its copies.")
QA("Why macro-F1 and not accuracy?",
   "The classes are imbalanced (9.7 : 1). Accuracy is dominated by the big classes; macro-F1 averages the F1 of all 12 classes equally, so a small class like Rajshahi counts as much as Chittagong.")
QA("What is the licence of the data?", "CC BY 4.0, which allows academic use with attribution.")
QA("Why stratified splitting?", "It keeps the class proportions the same in train, validation and test; without it the small Rajshahi class could almost disappear from one part.")

H("4.2 Preprocessing", 2)
QA("Why NFC normalisation?",
   "Some Bangla letters can be stored as one code point or as two (for example য় vs য + ়). NFC makes identical-looking words identical strings, otherwise one word would be counted as two.")
QA("Why your own Bangla tokeniser instead of split() or \\w+?",
   "Python's \\w does not treat Bangla vowel signs as word characters, so a \\w-based pattern cuts words in the middle. Our tokeniser keeps runs of characters from the Bengali Unicode block.")
QA("Why does minimal preprocessing win?",
   "Dialects differ mostly in pronouns, particles and verb endings. The stop-word list is full of (standard) pronouns and particles, and stemming cuts endings, so both remove the dialect evidence. Stop-word removal hurt Standard Bangla most (-0.072 F1) because 42% of its tokens are stop-words; Chittagong lost only 0.005 with 13% stop-words.")
QA("Why no case folding or punctuation removal ablation?", "Bangla has no upper/lower case, and the dataset creators had already removed punctuation.")
QA("What are the limits of Bangla stemming?",
   "Our stemmer only strips a short list of suffixes; it cannot handle irregular verbs, and dialect endings differ from the standard endings it was written for, so it can merge or miss forms.")
QA("Stemming vs lemmatisation?", "Stemming cuts suffixes by rules and may produce non-words; lemmatisation maps a word to its dictionary form using vocabulary and morphology. Good Bangla lemmatisers are rare, especially for dialects.")

H("4.3 Representations and classifiers", 2)
QA("Why are character n-grams the best?",
   "Dialect cues are spelling pieces and endings (for example the Chittagonian আঁই). Character n-grams capture these pieces, also inside words never seen before, while word features need the exact word.")
QA("char_wb vs char?", "char_wb makes n-grams only inside words (padded with spaces); char also makes n-grams across the space between words, which captures short word pairs. char (1,5) across words was best on validation (0.805).")
QA("Why Multinomial NB cannot use embeddings?", "It models counts and needs non-negative features; embedding values can be negative. That is why we used Logistic Regression or Gaussian NB on embeddings.")
QA("What hyper-parameters did you tune?", "MNB alpha in {0.05, 0.2, 1}, LR C in {1, 10}, SVM C in {0.1, 1}, Gaussian NB var_smoothing in {1e-9, 1e-6}; chosen on the validation set.")
QA("Why class_weight='balanced'?", "So that errors on small classes cost more during training, which helps macro-F1 on an imbalanced dataset.")
QA("Why are embeddings so weak?", "We average the word vectors of a 6-word sentence, which blurs the few dialect words, and embeddings capture meaning rather than spelling. A dialect word and its standard counterpart get similar vectors.")
QA("The teacher expected pretrained FastText to beat Word2Vec. What happened?",
   "FastText trained on our data did beat Word2Vec (CV 0.637 vs 0.613), so subword information helps. Pretrained FastText was the worst (0.461): only 48% of our words are in its vocabulary, it was trained on standard Bangla web text, and it only uses character 5-grams. Our explanation (not tested) is that it maps dialect words close to their standard forms.")
QA("Why did you shuffle before training Word2Vec/FastText?", "The data file is sorted by dialect, and these models lower their learning rate while they pass through the data, so the dialects at the end would be learned worse.")
QA("Why did you memory-map the pretrained FastText file?", "Loading the 6 GB file normally crashed Colab (out of RAM). We read only the rows our 44,717 words need and compute each word vector exactly as fastText does.")

H("4.4 Language model", 2)
QA("How does your character language model classify?",
   "One add-k smoothed character n-gram model per dialect: P(c | previous n-1 characters) = (count(n-gram) + k) / (count(context) + kV). A sentence goes to the dialect with the highest log P(dialect) + sum of log P(c | history), i.e. the lowest perplexity. n = 4 and k = 0.1 were chosen on validation.")
QA("Why smoothing?", "Without it, any n-gram never seen in a dialect's training data gets probability 0 and makes the whole sentence probability 0.")
QA("How is it related to Naive Bayes?", "MNB also computes P(class) x product of P(feature | class) but treats features as independent; the language model conditions each character on the previous characters. Their scores are almost equal (0.755 vs 0.756).")

H("4.5 Evaluation", 2)
QA("Why is the test set used only once?", "If we chose models by looking at the test set, its score would no longer be an unbiased estimate. All choices are made on validation data.")
QA("Why also 5-fold cross-validation?", "One split can be lucky or unlucky. CV uses all 59,880 sentences and gives a mean and standard deviation (about 0.004), so we can see whether a difference between models is real.")
QA("Why is the CV score (0.808) higher than the test score (0.786)?", "Each CV fold trains on 80% of the data instead of 70%; also the hyper-parameters were chosen on the validation split, which is part of the CV test folds, so CV is slightly optimistic.")
QA("Are char (1,4) and char (1,5) really different?", "No: 0.808 +- 0.004 vs 0.806 +- 0.005, the gap is smaller than one standard deviation.")
QA("Precision vs recall for Standard Bangla?", "Recall 0.860 but precision 0.719: many dialect sentences that look standard are predicted as Standard Bangla.")

H("4.6 Error analysis", 2)
QA("What are the main error types?", "Very short sentences (38.7% of errors), confusions involving Standard Bangla (12.6%), frequent neighbour confusions (18.2%), other (30.4%).")
QA("Which dialects are confused and why?", "Narsingdi, Kishoreganj and Tangail, neighbouring central dialects that share vocabulary.")
QA("Give an example of an error.", "আসলে ভালো না (labelled Rangpur, predicted Tangail): three words in standard wording, so there is no dialect cue.")
QA("What did the informative words show?", "Mostly real dialect markers (আঁই, হামার, তাইন), but also district names in their own classes (নরসিংদী, টাঙ্গাইল): a topic artefact that can inflate those classes.")
QA("Why are sentences with an unseen word more accurate?", "They are longer (7.2 vs 5.3 words); length, not the unseen word, explains it.")

H("4.7 Limitations and future work", 2)
QA("Main limitations?", "One corpus with undocumented labels for some districts, topic artefacts, very short sentences, one seed for the single split, and CV that reuses validation-tuned hyper-parameters.")
QA("Why no BERT?", "The mid-term is limited to Weeks 1-5 techniques. In the final-term project we will fine-tune BanglaBERT, BanglishBERT and XLM-R on the same splits.")

# =============================================================== code
H("5. Code part: be ready to run and change things")
table([
    ["If asked about ...", "Go to"],
    ["Data loading, duplicates, conflicting labels", "Part 1 (1.2, 1.3)"],
    ["EDA figures", "Part 2"],
    ["preprocess() / tokenize(), regex, stop-words, stemmer", "Part 3"],
    ["Split", "Part 4"],
    ["Ablation, per-dialect analysis", "Part 5.1, 5.2"],
    ["Vectorisers, char n-gram settings", "Part 5.3, 5.4"],
    ["Word2Vec, FastText", "Part 5.5"],
    ["Classifiers and tuning (run function)", "Part 5.6"],
    ["Comparison table, per-class F1", "Part 5.7, 5.8"],
    ["Character language model", "Part 6"],
    ["5-fold cross-validation", "Part 7"],
    ["Confusion matrix, informative words, errors", "Part 8"],
], [3.6, 3.0])
H("Test the best model on a new sentence", 2)
T("The notebook keeps the trained models but not the fitted vectorisers, so add a new cell at the end and paste this (it refits the best "
  "representation on the training data, about 20 s):")
code('''
vecs = SPARSE_SPECS[CHAR_REP]()                       # same vectorisers as the best model
Xtr = hstack([v.fit_transform(txt_tr) for v in vecs]).tocsr()
clf = LinearSVC(C=1.0, class_weight="balanced", random_state=SEED).fit(Xtr, y_train)

def predict_dialect(sentence):
    t = preprocess(sentence, **PREP_KW)
    return clf.predict(hstack([v.transform([t]) for v in vecs]).tocsr())[0]

for s in ["আঁই ভাত খাইয়ুম", "মুই কাইল বাড়ি যামু", "আমি আগামীকাল বাড়ি যাব"]:
    print(s, "->", predict_dialect(s))
''')
T("Do not promise which label comes out for these sentences: run it first and explain the result (for example, a short or standard-looking sentence can be misclassified).", italic=True)
H("Typical changes the teacher may ask for", 2)
B("Use another classifier setting: :: change the grid in a run(...) call, e.g. LinearSVC C [0.1, 1.0] -> [0.5, 2.0], and rerun that cell.")
B("Use another n-gram range: :: change char_vec((1, 4)) to char_vec((2, 5)) in SPARSE_SPECS and rerun Part 5.3 onwards.")
B("Turn stop-word removal on: :: set PREP_KW = dict(remove_stopwords=True) in Part 5.2 and rerun.")
B("Run fast: :: set QUICK_RUN = True in Part 1 (skips the 3.9 GB FastText download and the cross-validation).")

# =============================================================== weeks 1-5
H("6. Weeks 1-5 concepts they may ask")
QA("What is TF-IDF?", "tf-idf(t, d) = tf(t, d) x log(N / df(t)): a term is important if it is frequent in this document but rare in the collection. We used sublinear tf (1 + log tf).")
QA("BoW vs TF-IDF?", "BoW keeps raw counts; TF-IDF down-weights words that appear in many documents.")
QA("What is Laplace / additive smoothing in Naive Bayes?", "Adding alpha to every count so that a word never seen in a class does not get probability zero; alpha was tuned (best 0.05 or 0.2).")
QA("Why is Naive Bayes 'naive'?", "It assumes the features are independent given the class.")
QA("Logistic Regression vs linear SVM?", "Both learn a linear decision boundary; LR minimises log loss and gives probabilities, the SVM maximises the margin (hinge loss). The SVM was slightly better here.")
QA("What does C mean?", "The inverse of regularisation strength: a larger C fits the training data more closely, a smaller C regularises more.")
QA("Skip-gram vs CBOW?", "Skip-gram predicts the context words from the centre word (better for rare words, we used it); CBOW predicts the centre word from its context.")
QA("Word2Vec vs FastText?", "FastText represents a word as the sum of its character n-grams, so it can build vectors for unseen words; Word2Vec cannot.")
QA("Macro vs micro vs weighted F1?", "Macro: unweighted mean over classes; micro: computed over all decisions (equals accuracy for single-label tasks); weighted: mean weighted by class size.")
QA("Precision, recall, F1?", "Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R).")
QA("What is perplexity?", "exp(- average log probability per token); lower means the model finds the text more likely.")
QA("What is a regular expression used for here?", "Removing URLs, HTML tags, digits and symbols, and defining the Bangla tokeniser [\\u0980-\\u09FF]+.")

# =============================================================== checklist
H("7. Checklist before the viva")
for x in [
    "Fill the 10 interpretation lines in the notebook (they still say '(write after you see ...)') and your reading of the 30 misclassified examples.",
    "Make sure the Colab notebook is shared: Share -> Anyone with the link -> Viewer.",
    "The guideline wants title, group number, members and IDs and the Colab link on the first page of the report, plus a contribution statement and an AI-use statement in the appendix.",
    "Each member runs the notebook once and reads every cell, not only their own part.",
    "Practise the 2-minute walkthrough aloud with a timer.",
    "Practise the 'predict a new sentence' cell once on Colab.",
    "Arrive 5 minutes early at Room 9408 I (Annex 9).",
]:
    B(x)

doc.save("CSC4233_SecB_G08_Viva_Guide.docx")
print("saved")
