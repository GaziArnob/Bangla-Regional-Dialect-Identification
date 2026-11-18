import nbformat, os, sys, time
from nbclient import NotebookClient
nb = nbformat.read("BanglaDialect_Midterm.ipynb", as_version=4)
t = time.time()
try:
    NotebookClient(nb, timeout=6000, kernel_name="nlp311", resources={"metadata": {"path": "."}}).execute()
    print("EXECUTED OK in", round(time.time() - t), "s")
except Exception as e:
    print("FAILED:", str(e)[-2500:])
nbformat.write(nb, os.path.join(os.environ["TEMP"], sys.argv[1]))
