# LLM-Powered Interactive Graph Search

## Project Structure

```text
Applicable-IGS/
├── llm_igs/
│   ├── hierarchy.py           # DAG Hierarchy (LD layer indexing, DAG paths, overlapping labels) & HPDFSTree
│   ├── oracle.py              # Entity (image/text), OpenAIOracle, MajorityVotingOracle (EXP-4)
│   ├── similarity.py          # Cached TBS(C, phi, k) semantic similarity search
│   ├── utils.py               # SearchResult, image discovery, evaluation metrics
│   └── algorithms/
│       ├── sus.py             # SuS (Algorithms 1, 2, 3 + FI/LW/OV ablations)
│       ├── igs.py             # Conventional HPDFS binary-search IGS [45]
│       └── baselines.py       # TopDown and Global Similarity Search (GSS)
├── sus_img.py                 # CLI runner for SuS, TopDown, and GSS
├── IGS_test_img.py            # CLI runner for conventional IGS [45]
├── IGS_img.py                 # Backwards-compatible wrapper for IGS.query(...)
├── dataset/                   # ImageNet DAG JSON & HPDFS tree pickles
└── pics/                      # Case-study images (papaya.jpg, beacon.jpg)
```

## Dependencies

- Python 3.9+
- Install packages:

```bash
pip install -r requirements.txt
```

Configure your OpenAI-compatible API credentials via environment variables (or `--api-key` / `--base-url`):

```bash
export OPENAI_API_KEY="your-api-key"
# Optional custom endpoint:
# export OPENAI_BASE_URL="https://api.openai.com/v1"
```

## Usage

### Run SuS

```bash
python sus_img.py
```

### Ablation & Baseline Options

```bash
# Exact Algorithm 3 sequential Fast Initialization
python sus_img.py --k 10 --fast-init-mode sequential

# Baselines: TopDown or GSS
python sus_img.py --method topdown
python sus_img.py --method gss
```

### Run Conventional IGS Baseline

```bash
python IGS_test_img.py
```
