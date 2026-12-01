# Teacher Datasets — AIR-RAG / RAGLAB

Place your dataset files here. Any `.jsonl`, `.json`, `.csv`, `.tsv`, `.xlsx` file
will be auto-detected by the Streamlit dashboard.

## AIR-RAG source
```powershell
git clone https://github.com/aialt/AIR-RAG
# Then copy the eval datasets:
xcopy AIR-RAG\data\eval_datasets . /E /I
```

## RAGLAB source
```powershell
git clone https://github.com/fate-ubw/RAGLAB
# Then copy the data:
xcopy RAGLAB\data . /E /I
```

## Expected schema (any recognised column names are auto-mapped)

| Column aliases | Canonical field |
|---|---|
| question / query / input / q / prompt | `question` |
| answer / output / label / gold_answer / target / reference / ground_truth | `answer` |
| id / qid / query_id / question_id / idx | `query_id` |
| context / contexts / passages / docs / documents / ctxs / paragraphs | `documents` |

> The loader gracefully handles lists of passage dicts (with `title` and `text` keys)
> as well as plain-text paragraphs separated by double newlines.
