# RAGPatrol System Architecture Specification

> **Version:** 2.0  
> **Status:** Active  
> **Scope:** Black-Box Evaluation Harness, Contract Adapters, Pluggable Scorers, and CI Regression Gating

---

## 1. Architectural Overview & Design Philosophy

RAGPatrol is designed as an **independent, black-box evaluation and observability harness** for Retrieval-Augmented Generation (RAG) applications. Rather than coupling evaluation directly into application runtimes or proprietary vector databases, RAGPatrol operates over standard HTTP interfaces.

### Core Design Principles
1. **Black-Box Decoupling:** Evaluates RAG systems via external query endpoints (`POST /query`), observing only the returned answer, retrieved passage chunks, and wall-clock latency.
2. **Deterministic Metric Grounding:** Measures retrieval quality against curated, invariant ground-truth chunk IDs via set mathematics, independent of stochastic LLM evaluations.
3. **Multi-Signal Faithfulness Auditing:** Combines local deterministic dense embeddings (`all-MiniLM-L6-v2`) with LLM-as-a-judge reasoning (`gemini-2.5-flash` at temperature 0.0).
4. **Longitudinal Persistence & Regression Gating:** Tracks evaluation metrics across Git commits and CI/CD runs in relational storage (SQLite / PostgreSQL) to block quality degradations.
5. **Adapters:** Uses Pydantic to parse different API responses into a standard format.

---

## 2. High-Level Architecture

```mermaid
flowchart TD
    subgraph INPUT["Evaluation Inputs"]
        TESTSET["Testset Repository<br/>(questions.yaml / stub_questions.yaml)"]
        CONFIG["System Configuration<br/>(config.yaml + ENV)"]
    end

    subgraph ENGINE["RAGPatrol Evaluation Engine"]
        RUNNER["Evaluation Runner<br/>(harness/runner.py)"]
        CLIENT["Normalized HTTP Client<br/>(harness/clients/rag_client.py)"]
        ADAPTER["DTO Normalization Adapters<br/>(CiteBase / Stub / Canonical)"]
        
        subgraph SCORERS["Pluggable Scorer Hierarchy"]
            RET["Tier 1: Retrieval Scorer<br/>Precision, Recall, F1"]
            FAITH["Tier 2: Semantic Similarity<br/>MiniLM Cosine Distance"]
            JUDGE["Tier 3: LLM Judge<br/>Gemini 2.5 Flash @ 0.0"]
            LAT["Performance: Latency Profiler<br/>p50, p95, p99, Cold vs Warm"]
        end
    end

    subgraph TARGETS["Target RAG Systems"]
        CITEBASE["CiteBase Service<br/>(Port 8000)"]
        STUB["Independent Stub API<br/>(Port 8001)"]
    end

    subgraph STORAGE_REPORT["Storage & Observability"]
        DB[(Historical DB<br/>SQLite / PostgreSQL)]
        GATE["Automated Regression Gate<br/>(Exit Code 0 vs 1)"]
        REPORTS["Multi-Format Reports<br/>(HTML, Markdown, Streamlit UI)"]
    end

    INPUT --> RUNNER
    RUNNER --> CLIENT
    CLIENT <--> TARGETS
    CLIENT --> ADAPTER
    ADAPTER --> SCORERS
    SCORERS --> RUNNER
    RUNNER --> DB
    DB --> GATE
    RUNNER --> REPORTS
```

---

## 3. Pluggable Scorer Subsystems

RAGPatrol classifies evaluation signals into three explicit reliability tiers to prevent conflating objective ground truth with stochastic model outputs:

### Tier 1: Deterministic Retrieval Scorer (`harness/scorers/retrieval.py`)
- Evaluates retrieved chunk IDs against human-annotated ground-truth IDs using unranked set intersection:

$$
\text{TP} = |\text{Retrieved} \cap \text{GroundTruth}|
$$

- Computes Precision, Recall, and harmonic $F_1$. 100% reproducible with zero LLM dependence.

### Tier 2: Semantic Representation Scorer (`harness/scorers/faithfulness.py`)
- Computes local cosine similarity between answer vectors ($\mathbf{u}$) and concatenated retrieved context passages ($\mathbf{v}$) using `sentence-transformers/all-MiniLM-L6-v2`:

$$
\text{Sim}_{\text{emb}} = \max\left(0.0, \min\left(1.0, \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}\right)\right)
$$

### Tier 3: Model-Based LLM Judge (`harness/scorers/faithfulness.py`)
- Prompts Google Gemini (`gemini-2.5-flash` at `temperature: 0.0`) with structured JSON instructions to assess context groundedness (rating 1 to 5).
- Combines embedding similarity with judge ratings into composite faithfulness:

$$
\text{Faithfulness Score} = w_{\text{emb}} \cdot \text{Sim}_{\text{emb}} + w_{\text{judge}} \cdot \left(\frac{\text{Score}_{\text{judge}}}{5.0}\right)
$$

### Latency Profiling Subsystem (`harness/scorers/latency.py`)
- Profiles wall-clock query durations over two distinct passes (cold cache vs. warm cache).
- Calculates exact percentiles ($p50$, $p95$, $p99$) and cache speedup factors.

---

## 4. Contract Normalization Architecture

To support disparate target applications without scorer modifications, RAGPatrol defines canonical Pydantic v2 Data Transfer Objects in `harness/clients/contracts.py`:

```mermaid
classDiagram
    class RAGResponse {
        +str answer
        +list~RetrievedChunk~ retrieved_chunks
        +float latency_ms
        +str retrieval_mode
        +dict raw_response
    }
    class RetrievedChunk {
        +str chunk_id
        +str text
        +str source_doc
        +float score
        +dict metadata
    }
    class RAGQueryRequest {
        +str question
        +str collection_name
        +dict filters
        +dict extra_params
    }
    RAGResponse *-- RetrievedChunk
```

### Supported Adapter Implementations
1. **CiteBase Service Adapter:** Normalizes citation objects containing `chunk_id`, `rerank_score`, `section`, and `breadcrumb`. Note that while target systems like CiteBase may utilize internal hybrid ranking such as Reciprocal Rank Fusion:

$$
\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}
$$

RAGPatrol evaluates the resulting output set at the HTTP boundary.
2. **Independent Mock Stub Adapter (`fake_rag_api`):** Normalizes an alternative schema (`answer_text`, `sources: [{doc, page, content}]`, `response_time_ms`).
3. **Canonical Adapter:** Direct deserialization of native `RAGResponse` JSON schemas.

---

## 5. Storage Schema & Regression Gating Engine

Evaluation results are persisted to `eval_runs`, `run_metrics`, and `question_results` tables in SQLite (with WAL mode and foreign keys enabled) or PostgreSQL:

```mermaid
erDiagram
    EVAL_RUNS ||--o{ RUN_METRICS : "records"
    EVAL_RUNS ||--o{ QUESTION_RESULTS : "contains"
    EVAL_RUNS {
        string id PK
        datetime timestamp
        string config_name
        string git_commit_sha
        string cache_state
        string stage
        int total_queries
        int successful_queries
        int failed_queries
        string evaluation_schema_version
        string benchmark_id
        string embedding_model
        string judge_model
    }
    RUN_METRICS {
        int id PK
        string run_id FK
        string metric_name
        float value
        string category
    }
    QUESTION_RESULTS {
        int id PK
        string run_id FK
        string question_id
        float precision
        float recall
        float f1
        float faithfulness_score
        float latency_ms
        boolean hallucination_flag
        string judge_reasoning
        string error_message
    }
```

### Longitudinal Regression Gating Logic
On every CI run:
1. The harness restores the historical evaluation database from GitHub Actions cache (falling back to `fixtures/reference_eval_runs.db`).
2. Enforces configured absolute SLA floors/ceilings from `config.yaml` (`min_precision`, `min_recall`, `min_f1`, `min_score`, `max_p95_ms`, `max_p99_ms`) and execution health bounds (`max_failure_rate`, `min_successful_queries`).
3. Computes deltas between the current run and the latest stored baseline:
   - **Retrieval Regression:** Absolute drop in macro $F_1$, Recall, or Precision $> 0.05$ triggers failure.
   - **Faithfulness Regression:** Absolute drop in macro Faithfulness $> 0.10$ triggers failure.
   - **Latency Inflation:** Relative increase in $p95$ response time $> 20\%$ ($0.20$) triggers failure.
4. Exits with code `1` upon regression or threshold violation, halting downstream deployment pipelines.
