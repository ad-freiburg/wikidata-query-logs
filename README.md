# Wikidata Query Logs Dataset (WDQL)

A dataset of question-SPARQL-pairs built from
[Wikidata Query Logs](https://iccl.inf.tu-dresden.de/web/Wikidata_SPARQL_Logs/en)
from 2017 to 2018 using the [GRASP](https://github.com/ad-freiburg/grasp) S2Q agent.

See this [web app](https://wdql.cs.uni-freiburg.de/) to explore the dataset.

See the [paper](https://arxiv.org/pdf/2602.14594) for more details.

## News

- **2026-12-18**: Fourth WDQL release (`18-12-26`) with additional DeepSeek
  V4.1 Flash and Qwen3.8 Flash Next generations, which also rerun the failed
  queries of the earlier runs. Now 852,534 of the 859,305 deduplicated query
  log entries have generated questions. The new release grows WDQL from 433,668
  to 786,748 samples (train/val/test 629,048 / 79,276 / 78,424) and WDQL
  one-per-cluster from 226,376 to 411,650.
- **2026-09-03**: Third WDQL release (`03-09-26`) with additional Qwen3.5 397B,
  Qwen3.6 27B and Qwen3.6 35B A3B generations on top of the previous Qwen3-Next
  80B A3B and Qwen3.5 27B ones. The new release grows WDQL from 335,450 to
  433,668 samples (train/val/test 346,645 / 43,181 / 43,842) and WDQL
  one-per-cluster from 173,766 to 226,376. Note that clusters and splits are
  recomputed from scratch for every release, so splits are not comparable across
  releases.
- **2026-04-21**: Second WDQL release (`21-04-26`) with additional Qwen3.5 27B
  generations on top of the original Qwen3-Next 80B A3B generations. The new
  release grows WDQL from 200,186 to 335,450 samples (train/val/test
  268,913 / 33,149 / 33,388) and WDQL one-per-cluster from 103,327 to 173,766.
- **2026-04-02**: WDQL has been accepted to [SIGIR 2026](https://sigir2026.org/)
- **2026-02-02**: Initial WDQL release (`02-02-26`) with 200,186 samples
  generated from organic Wikidata query logs using Qwen3-Next 80B A3B.

# Overview

The two most important files are:

- [wdql.tar.gz](https://wdql.cs.uni-freiburg.de/data/latest/wdql.tar.gz): WDQL dataset for KGQA (train/val/test split by cluster, all samples per cluster)
- [wdql-one-per-cluster.tar.gz](https://wdql.cs.uni-freiburg.de/data/latest/wdql-one-per-cluster.tar.gz): WDQL dataset for KGQA (train/val/test split by cluster, one sample per cluster)

Both archives contain three JSONL files: `train.jsonl`, `val.jsonl`, and `test.jsonl`.
Each line in these files is a JSON object with the following structure:

```jsonc
{
  "id": "train_132930",
  "question": "Works by Victor Hugo with French title \"Les Misérables\"",
  "sparql": "PREFIX wdt: <http://www.wikidata.org/prop/direct/> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> SELECT ?work WHERE { ?work wdt:P50 ?author . ?author rdfs:label \"Victor Hugo\"@fr . ?work wdt:P1476 \"Les Misérables\"@fr . }",
  "paraphrases": [
    "What works authored by Victor Hugo have the French title \"Les Misérables\"?",
    "List all works written by Victor Hugo that are titled \"Les Misérables\" in French."
  ],
  "info": {
    // Original SPARQL query from the query logs
    "raw_sparql": "SELECT ?var1 WHERE { ?var1 <http://www.wikidata.org/prop/direct/P50> ?var2 . ?var2 <http://www.w3.org/2000/01/rdf-schema#label> \"string1\"@fr . ?var1 <http://www.wikidata.org/prop/direct/P1476> ?var3 . ?var3 <http://www.w3.org/2000/01/rdf-schema#label> \"string2\"@fr . }"
  }
}
```

> Note: To use WDQL for anything other than KGQA, concatenate the JSONL files
> of `wdql.tar.gz` or `wdql-one-per-cluster.tar.gz` to get a single file with
> all question-SPARQL pairs.

> Note: Initially SPARQL queries were generated without PREFIX
> declarations. Affected queries were fixed post-hoc with this
> [fix_prefixes.py](https://github.com/ad-freiburg/grasp/blob/wikidata-query-logs/scripts/fix_prefixes.py)
> script.

## All Downloads

All assets are available for download at <https://wdql.cs.uni-freiburg.de/data/>.

Top-level (shared across releases):

- `organic-query-logs.tar.gz`: Raw Wikidata SPARQL query logs as TSV files
- `organic.tar.gz`: Processed and deduplicated query logs in a single JSONL file
- `wikidata-benchmarks.tar.gz`: Other Wikidata benchmarks (for comparison)

Per-release files live under a dated subdirectory (e.g. `21-04-26/`). The
`latest/` symlink always points to the most recent release.

- `latest/wdql.tar.gz`: WDQL dataset for KGQA (train/val/test split by cluster, all samples per cluster)
- `latest/wdql-one-per-cluster.tar.gz`: WDQL dataset for KGQA (train/val/test split by cluster, one sample per cluster)
- `latest/organic-generations.tar.gz`: Generated question-SPARQL samples with GRASP, one JSON file with the full agent trace per query log entry
- `latest/organic-generations-dataset.tar.gz`: Processed GRASP samples with question embeddings and clusters

> Note: Releases before `03-09-26` name the two generation archives after the
> models they come from, e.g. `organic-qwen3-next-80b-a3b-and-qwen35-27b.tar.gz`
> for `21-04-26` and `organic-qwen3-next-80b-a3b.tar.gz` for `02-02-26`. Since
> `03-09-26` combines the generations of several models, the archives are called
> `organic-generations.tar.gz` and `organic-generations-dataset.tar.gz`, and the
> news entry of each release lists its models.

Download and extract these files into a subdirectory named `data/` to skip
the corresponding steps in the pipeline below.

## Dataset Creation Statistics

<details>
<summary><code>18-12-26</code> release</summary>

Combines the generations of seven models: Qwen3-Next 80B A3B (354,543 files),
DeepSeek V4.1 Flash (350,919), Qwen3.5 397B (67,220), Qwen3.6 35B A3B (45,417),
Qwen3.6 27B (21,127), Qwen3.8 Flash Next (14,308) and Qwen3.5 27B (5,771).
Generations are named after the query log entry they belong to, so the numbers
are the files that survived merging the runs.

| Stage | Number |
|-------|--------|
| **Data Collection** |  |
| &nbsp;&nbsp;&nbsp;&nbsp;Raw organic SPARQL logs | 3,530,955 |
| &nbsp;&nbsp;&nbsp;&nbsp;After deduplication | 859,305 |
| **SPARQL Fixing and Question Generation with GRASP** |  |
| &nbsp;&nbsp;&nbsp;&nbsp;Processed samples | 852,814 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Skipped 6,491 non-sample files |  |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;GRASP request failed | 6,491 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;With questions (100.0%) | 852,534 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Without questions (0.0%) | 280 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model API failure | 0 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model API timeout | 0 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model output failure | 101 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Cancelled via `CAN` | 59 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model stuck in loop | 120 |
| **Validation** |  |
| &nbsp;&nbsp;&nbsp;&nbsp;Valid (92.3%) | 786,748 |
| &nbsp;&nbsp;&nbsp;&nbsp;Invalid (7.7%) | 65,786 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;SPARQL parsing failed | 1,100 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;SPARQL execution failed | 14,083 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Empty SPARQL result | 50,603 |
| **Clustering** |  |
| &nbsp;&nbsp;&nbsp;&nbsp;Clustered samples (valid) | 786,748 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Num. clusters | 411,650 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Max. cluster size | 334 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Avg. cluster size | 1.91 |
| **KGQA Datasets** |  |
| &nbsp;&nbsp;&nbsp;&nbsp;WDQL (one-per-cluster) | 411,650 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Train / Val / Test | 329,320 / 41,165 / 41,165 |
| &nbsp;&nbsp;&nbsp;&nbsp;WDQL | 786,748 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Train / Val / Test | 629,048 / 79,276 / 78,424 |

</details>

<details>
<summary><code>03-09-26</code> release</summary>

Combines the generations of five models: Qwen3-Next 80B A3B (397,879 files),
Qwen3.5 27B (53,123), Qwen3.5 397B (52,402), Qwen3.6 27B (49,273) and
Qwen3.6 35B A3B (52,184). Generations are named after the query log entry they
belong to, so the numbers are the files that survived merging the five runs.

| Stage | Number |
|-------|--------|
| **Data Collection** |  |
| &nbsp;&nbsp;&nbsp;&nbsp;Raw organic SPARQL logs | 3,530,955 |
| &nbsp;&nbsp;&nbsp;&nbsp;After deduplication | 859,305 |
| **SPARQL Fixing and Question Generation with GRASP** |  |
| &nbsp;&nbsp;&nbsp;&nbsp;Processed samples | 562,657 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Skipped 42,204 non-sample files |  |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;GRASP request failed | 4,036 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Truncated generation | 38,168 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;With questions (83.9%) | 472,140 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Without questions (16.1%) | 90,517 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model API failure | 12,333 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model API timeout | 32,698 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model output failure | 39,689 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Cancelled via `CAN` | 5,571 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model stuck in loop | 226 |
| **Validation** |  |
| &nbsp;&nbsp;&nbsp;&nbsp;Valid (91.9%) | 433,668 |
| &nbsp;&nbsp;&nbsp;&nbsp;Invalid (8.1%) | 38,472 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;SPARQL parsing failed | 1,006 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;SPARQL execution failed | 9,379 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Empty SPARQL result | 28,087 |
| **Clustering** |  |
| &nbsp;&nbsp;&nbsp;&nbsp;Clustered samples (valid) | 433,668 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Num. clusters | 226,376 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Max. cluster size | 249 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Avg. cluster size | 1.92 |
| **KGQA Datasets** |  |
| &nbsp;&nbsp;&nbsp;&nbsp;WDQL (one-per-cluster) | 226,376 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Train / Val / Test | 181,100 / 22,638 / 22,638 |
| &nbsp;&nbsp;&nbsp;&nbsp;WDQL | 433,668 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Train / Val / Test | 346,645 / 43,181 / 43,842 |

</details>

<details>
<summary><code>21-04-26</code> release</summary>

| Stage | Number |
|-------|--------|
| **Data Collection** | |
| &nbsp;&nbsp;&nbsp;&nbsp;Raw organic SPARQL logs | 3,530,955 |
| &nbsp;&nbsp;&nbsp;&nbsp;After deduplication | 859,305 |
| **SPARQL Fixing and Question Generation with GRASP** | |
| &nbsp;&nbsp;&nbsp;&nbsp;Processed samples | 449,715 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;With questions (80.1%) | 360,314 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Without questions (19.9%) | 89,401 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model API failure | 6,873 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model output failure | 78,582 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Cancelled via `CAN` | 3,896 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model stuck in loop | 50 |
| **Validation** | |
| &nbsp;&nbsp;&nbsp;&nbsp;Valid (93.1%) | 335,450 |
| &nbsp;&nbsp;&nbsp;&nbsp;Invalid (6.9%) | 24,864 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;SPARQL parsing failed | 777 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;SPARQL execution failed | 5,875 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Empty SPARQL result | 18,212 |
| **Clustering** | |
| &nbsp;&nbsp;&nbsp;&nbsp;Clustered samples (valid) | 335,450 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Num. clusters | 173,766 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Max. cluster size | 165 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Avg. cluster size | 1.93 |
| **KGQA Datasets** | |
| &nbsp;&nbsp;&nbsp;&nbsp;WDQL (one-per-cluster) | 173,766 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Train / Val / Test | 139,012 / 17,377 / 17,377 |
| &nbsp;&nbsp;&nbsp;&nbsp;WDQL | 335,450 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Train / Val / Test | 268,913 / 33,149 / 33,388 |

</details>

<details>
<summary><code>02-02-26</code> release</summary>

| Stage | Number |
|-------|--------|
| **Data Collection** | |
| &nbsp;&nbsp;&nbsp;&nbsp;Raw organic SPARQL logs | 3,530,955 |
| &nbsp;&nbsp;&nbsp;&nbsp;After deduplication | 859,305 |
| **SPARQL Fixing and Question Generation with GRASP** | |
| &nbsp;&nbsp;&nbsp;&nbsp;Processed samples | 314,430 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;With questions (68.5%) | 215,256 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Without questions (31.5%) | 99,174 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model API failure | 78,104 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model output failure | 18,280 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Cancelled via `CAN` | 2,770 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Model stuck in loop | 20 |
| **Validation** | |
| &nbsp;&nbsp;&nbsp;&nbsp;Valid (93.0%) | 200,186 |
| &nbsp;&nbsp;&nbsp;&nbsp;Invalid (7.0%) | 15,070 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;SPARQL parsing failed | 392 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;SPARQL execution failed | 3,111 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Empty SPARQL result | 11,567 |
| **Clustering** | |
| &nbsp;&nbsp;&nbsp;&nbsp;Clustered samples (valid) | 200,186 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Num. clusters | 103,327 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Max. cluster size | 146 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Avg. cluster size | 1.94 |
| **KGQA Datasets** | |
| &nbsp;&nbsp;&nbsp;&nbsp;WDQL (one-per-cluster) | 103,327 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Train / Val / Test | 82,661 / 10,333 / 10,333 |
| &nbsp;&nbsp;&nbsp;&nbsp;WDQL | 200,186 |
| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Train / Val / Test | 159,815 / 20,485 / 19,886 |

</details>

## Pipeline

### Setup

```bash
# Create data directory and install dependencies
mkdir -p data
pip install -r requirements.txt
```

### 1. Prepare input from query logs

```bash
# Download and extract raw query logs
curl -L https://wdql.cs.uni-freiburg.de/data/organic-query-logs.tar.gz \
  | tar -xzv -C data/
# Build organic.jsonl from TSV files
python prepare_input.py data/*.tsv data/
```

### 2. Generate question-SPARQL pairs with GRASP

> Uses the [`wikidata-query-logs` branch](https://github.com/ad-freiburg/grasp/tree/wikidata-query-logs) of GRASP.

```bash
# Checkout wdql branch of GRASP
git clone -b wikidata-query-logs --single-branch git@github.com:ad-freiburg/grasp.git

# Install and setup GRASP (see GRASP README for more details)
cd grasp
pip install -e .
export GRASP_INDEX_DIR=$(pwd)/grasp-indices
mkdir -p $GRASP_INDEX_DIR

# Download and extract GRASP Wikidata index
curl -L https://ad-publications.cs.uni-freiburg.de/grasp/kg-index/wikidata.tar.gz \
  | tar -xzv -C $GRASP_INDEX_DIR

# Install vLLM and start server with Qwen-3-Next-80B-A3B
pip install vllm
vllm serve Qwen/Qwen3-Next-80B-A3B-Instruct \
  --tool-call-parser hermes \
  --enable-auto-tool-choice \
  --port 8336

# Start GRASP server with wdql config (runs on port 12345)
# By default, the config expects a Wikidata SPARQL endpoint at localhost:7001, but
# here we set it to the public QLever endpoint instead
KG_ENDPOINT=https://qlever.dev/api/wikidata \
  grasp serve configs/wikidata-query-logs/qwen3-next-80b-a3b.yaml

# Run generation script (more options available in the script)
python scripts/run_wikidata_query_logs.py \
  data/organic.jsonl \
  data/organic-qwen3-next-80b-a3b/ \
  http://localhost:12345/run # GRASP server URL
```

A release can combine the generations of multiple models. Since generations are
named after the query log entry they belong to, merging the runs into a single
directory is enough. Give the runs in order of increasing quality; on a
collision the later run wins, unless its file has no questions and the earlier
one has:

```bash
python merge_generations.py \
  data/organic-qwen36-35b-a3b data/organic-qwen3-next-80b-a3b \
  data/organic-qwen35-27b data/organic-qwen36-27b data/organic-qwen35-397b \
  data/organic-deepseek-v41-flash data/organic-qwen38-flash-next \
  data/organic-qwen38-flash-next-classes data/organic-deepseek-v41-flash-classes \
  --output-dir data/organic-generations
```

> Note: `03-09-26` and earlier releases were merged with `cp -a` in the same
> order, so there the last run always won.

### 3. Generate dataset and embeddings

```bash
python generate_dataset.py --data-dir data/organic-generations \
  --output-dir data/organic-generations-dataset
```

### 4. Build clusters from embeddings

```bash
python build_clusters.py --dataset-dir data/organic-generations-dataset
```

### 5. Export KGQA dataset using clusters

```bash
# WDQL uniq dataset (one sample per cluster)
python export_kgqa_dataset.py --dataset-dir data/organic-generations-dataset
# WDQL all dataset (all samples per cluster)
python export_kgqa_dataset.py --dataset-dir data/organic-generations-dataset \
  --output-dir data/wdql --samples-per-cluster -1
```

## Statistics

Generate some statistics about WDQL and other Wikidata datasets:

```bash
# Download and extract other Wikidata benchmarks
curl -L https://wdql.cs.uni-freiburg.de/data/wikidata-benchmarks.tar.gz \
  | tar -xzv -C data/

# Generate statistics
for bench in data/(wdql|wdql-one-per-cluster|spinach|simplequestions|qald7|wwq|qawiki|lcquad2|qald10); \
  do cat $bench/*.jsonl | jq '.sparql' | python sparql_statistics.py \
  > $bench/statistics.txt; \
done
```

> Note: To generate statistics for `wdql` and `wdql-one-per-cluster`, you need to
> complete step 5 above or download and extract the corresponding files first.

## Visualization

Run a Streamlit app to visualize the dataset:

```bash
streamlit run visualize_app.py
```

> Note: To run the app, you need to complete step 4 above or download
> and extract `latest/organic-generations-dataset.tar.gz` first.

Or run it with Docker (dependencies pinned in `constraints.txt`), mounting the
directory that contains the `<release>/organic-generations-dataset` folders:

```bash
docker build -t wdql-visualize .
docker run -d --name wdql-visualize --restart unless-stopped -p 8501:8501 \
  -v $(pwd)/data:/app/data:ro wdql-visualize
# another release than the default 18-12-26:
#   docker run ... wdql-visualize -- --dataset-dir data/21-04-26/organic-qwen3-next-80b-a3b-and-qwen35-27b-dataset
```

The app is then available at http://localhost:8501.

## Citation

If you use the Wikidata Query Logs dataset, please cite our paper:

```bibtex
@inproceedings{DBLP:conf/sigir/WalterB26,
  author       = {Sebastian Walter and
                  Hannah Bast},
  title        = {The Wikidata Query Logs Dataset},
  booktitle    = {{SIGIR}},
  pages        = {3442--3447},
  publisher    = {{ACM}},
  year         = {2026}
}
```
