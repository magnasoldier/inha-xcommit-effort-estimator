# Data layout

- `raw/`: collected Jira dumps as `*.jsonl.gz`. Not committed.
- `processed/<version>/{train,val,test}.parquet`: cleaned and split datasets. Not committed.
- `splits/test_ids.txt`: locked test issue IDs. Committed.

All files are produced by the code in `data_pipeline/`.
