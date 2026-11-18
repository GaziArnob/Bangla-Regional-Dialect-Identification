import nbformat, os, sys, time
from nbclient import NotebookClient
nb = nbformat.read("BanglaDialect_Midterm.ipynb", as_version=4)
# test-only: fake transformer predictions so the transformer branch of Part 8 is exercised locally
i = next(k for k, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("## Part 8"))
fake = nbformat.v4.new_code_cell(
    "m = models[('TF-IDF char (1,4)', 'Logistic Regression')]\n"
    "ids = le.transform(m.predict(reps['TF-IDF char (1,4)'][2]))\n"
    "rng = np.random.RandomState(0); flip = rng.rand(len(ids)) < 0.12; ids = np.where(flip, rng.randint(0, 12, len(ids)), ids)\n"
    "test_preds['FakeBERT'] = ids\n"
    "results.append({'representation': 'fine-tuned transformer', 'classifier': 'FakeBERT', 'best setting': '-', 'val macro-F1': 0.5, **metrics(le.inverse_transform(ids) if False else y_test, le.inverse_transform(ids))})")
nb.cells.insert(i, fake)
t = time.time()
try:
    NotebookClient(nb, timeout=6000, kernel_name="nlp311", resources={"metadata": {"path": "."}}).execute()
    print("EXECUTED OK in", round(time.time() - t), "s")
except Exception as e:
    print("FAILED:", str(e)[-3000:])
nbformat.write(nb, os.path.join(os.environ["TEMP"], "executed_p8.ipynb"))
