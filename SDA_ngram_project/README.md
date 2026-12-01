# SDA Group 8 – N-gram analysis

1. Extract the ZIP and open the project folder in VS Code.
2. Install NumPy: `python -m pip install -r requirements.txt`.
3. Put human-written English articles in `data/human/` and AI-generated articles in `data/ai/`. Use identical filenames for matching pairs, e.g. `dark_matter_01.txt` in both folders. Use UTF-8 plain text and at least two pairs. The data folders are intentionally empty.
4. Run `python main.py`.
5. Change `N = 3` in main.py to test other character n-gram sizes.

The three supplied analysis functions are retained. The program performs descriptive pairwise comparisons and leave-one-pair-out classification with an AI index. Same-pair AI-human comparisons are excluded from the aggregate comparison. Ties are classified as human. TF-IDF, separate stylometry and significance testing are not implemented. Character n-grams do not isolate writing style from content.
