# RA-KGR

Risk-aware triple reranking for knowledge graph question answering. The reranker learns adjacent-triple compatibility from reference paths and uses a predicted multi-hop probability to allocate support and partner slots under a fixed triple budget.

## Reproduce the statistical tables

From the repository root, use Python 3.11 and the dependencies in requirements.txt. The statistical inputs are under results/. The following commands use a POSIX shell. On Windows, set PYTHONPATH to the absolute src directory through the environment.

~~~sh
export PYTHONPATH="$PWD/src"
python -m rakgr.analysis.paper_tables --root . --out outputs/tables
python -m unittest discover -s tests
~~~

This regenerates 15 tables without downloading a benchmark or calling a language model. At 100 triples the changes in answer-evidence sufficiency relative to SubgraphRAG are +1.54 percentage points on WebQSP and +2.26 on CWQ. Archived CSVs include confidence intervals, hop strata, validation configuration comparisons, timing, fixed-reader comparisons and paired QAS-Retriever results. The underlying rates are fractions unless the column specifies percentage points or milliseconds. For the four data figures, install Times New Roman and run:

~~~sh
python figures4papers/figure_RA_KGR/outline
~~~

## Rerun retrieval

The original full training and timing pipeline uses Windows (PowerShell or Git Bash), with Windows-specific process-memory counters. In Git Bash with a Windows Python interpreter, export PYTHONPATH as a semicolon-separated list of Windows paths; use a colon-separated list with a POSIX interpreter for statistical analysis. The reference environment uses Python 3.11 and PyTorch 2.11 with CUDA 12.8. Install a matching CUDA build of PyTorch and any PyG extensions required by SubgraphRAG for your platform. Obtain upstream code separately:

~~~sh
export RAKGR_ROOT="$PWD"
git clone https://github.com/Graph-COM/SubgraphRAG.git third_party/SubgraphRAG
git -C third_party/SubgraphRAG checkout 48eb05e56d11293fa780849512310462c45b956b
git clone https://github.com/zsk0130/QA-SubRAG.git third_party/QA-SubRAG
git -C third_party/QA-SubRAG checkout df7fb96c908b77dee6f5e181ac5592330f91d61b
python -m pip install -e third_party/QA-SubRAG
cd third_party/SubgraphRAG/retrieve
export PYTHONPATH="$RAKGR_ROOT/src:$PWD"
export WANDB_MODE=offline
~~~

Obtain WebQSP from https://huggingface.co/datasets/ml1996/webqsp and CWQ from https://huggingface.co/datasets/rmanluo/RoG-cwq under the respective providers' terms. The embedding commands below load these datasets. The encoder revision is recorded in src/rakgr/runtime.py. From the upstream retrieve directory run:

~~~sh
python -m rakgr.embed.run -d webqsp --splits val test train
python "$RAKGR_ROOT/scripts/run_official.py" train.py -d webqsp
export BASE=/absolute/path/to/the/generated/cpt.pth
export OUT="$RAKGR_ROOT/outputs/webqsp"
python -m rakgr.chain.run table -d webqsp --checkpoint "$BASE"
python -m rakgr.chain.run train -d webqsp --checkpoint "$BASE" --out "$OUT" --seed 42
python -m rakgr.analysis.chain_diagnostics --forms -d webqsp --checkpoint "$BASE" --model "$OUT" --sample 0 --out "$RAKGR_ROOT/outputs/diagnostics"
python -m rakgr.chain.run evaluate -d webqsp --checkpoint "$BASE" --model "$OUT" --resume
~~~

For CWQ, use **python -m rakgr.retrieval.run_store -d cwq** for embeddings and set RA_KGR_EMB_STORE=1 for training and evaluation. Use cwq throughout, point BASE to its trained base checkpoint and OUT to a separate directory. Set --questions-per-epoch 5000 --val-sample 500 for training and --sample 600 for validation selection. The risk estimator uses all eligible training questions. The original measurements used an RTX 3050.

The rakgr.baseline.run module contains the QAS-Retriever adapter. The rakgr.reason.run module implements the fixed Qwen-Plus reader and expects personal provider credentials and an endpoint. Repeated reader calls can incur charges and yield different responses. Recompute summary tables from the numerical archive for the reported values.

## Licensing

MIT covers the original code and generated statistical results in this repository. See LICENSE and NOTICE.md. Obtain the upstream implementations, benchmark records and embedding model directly from their providers. To obtain complete rankings and reader predictions, run the retrieval and reader stages locally.
