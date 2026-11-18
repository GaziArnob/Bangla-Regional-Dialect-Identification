Research paper (final copy): Character n-Grams, Fine-tuned Transformers, Ensembles or LLM Prompting?
A Leakage-Free Comparison for 12-Class Bangla Dialect Identification

BanglaDialect_Transformers_Paper.pdf   - the paper (9 pages, IEEE two-column)
BanglaDialect_Transformers_Paper.docx  - the same paper as Word
figures/                               - the 7 figures used in the paper

code/
  BanglaDialect_Transformers.ipynb     - full notebook (Parts 1-13)
  restore_notebook.py                  - rebuilds the notebook from the mid-term notebook + Parts 9-13
  part9_llm.py                         - zero-shot LLM prompting (Qwen2.5-7B)
  part10_extended.py                   - transformers with a longer budget + first ensembles + QLoRA (2,400 sentences)
  part11_translation.py                - translation probe: Qwen2.5-7B translates 120 test sentences
  part12_seeds_crosscorpus.py          - 3 seeds x 3 transformers, ensembles, significance tests, cross-corpus test
  part13_llms.py                       - Qwen2.5-7B/14B and BLOOMZ-7B1 under 4 prompt settings
  part14_perclass_qlora_full.py        - per-dialect F1 over seeds + QLoRA on the full training set
  part15_final_ensemble_stats.py       - recomputes Fig. 5 / Sec. VII-C numbers from the Part 12 logits (not yet run)
  make_paper.py, results.py            - build the paper (.docx) from the result files
  make_figures.py                      - draws the figures

results/
  colab_results*.json                  - every number reported in the paper (Colab / Kaggle T4 runs)
  translation_probe_outputs.json       - the 120 Qwen translations
  translation_probe_ratings_author.json, Translation_Rating_Sheet.xlsx - author ratings (Table VII)
  translation_probe_ratings.json       - the earlier AI first-pass ratings

The GPU parts (9-14) were run on Colab / Kaggle T4 GPUs; the result files hold their outputs.
To rebuild the paper locally, run make_figures.py and make_paper.py from the paper/ folder
(they read the result files and fig/ from their own folder).
