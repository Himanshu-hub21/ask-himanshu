# Ask Himanshu

An interactive data science portfolio combining a source-grounded AI assistant,
demand forecasting, model benchmarking, and time-series analytics in one
Streamlit application.

Built by **Himanshu Ramteke** to demonstrate applied data science, supply-chain
forecasting, information retrieval, and practical ML engineering. The project is
a portfolio demonstration, not a production planning or inventory-control system.

## Explore the application

| Page | Purpose |
| --- | --- |
| Home | Overview and navigation across the portfolio |
| AI Assistant | Ask questions about professional experience, projects and skills, with retrieved source references |
| Forecasting Studio | Import a dataset, configure forecasting, evaluate models and export results |
| Model Arena | Compare model accuracy, execution time, demand patterns and champion selections |
| Time Series Lab | Explore historical demand, decomposition, stationarity, outliers and rolling statistics |
| Professional Portfolio | Explore professional background, research and project experience |
| Knowledge Hub | Learn forecasting, demand classification, metrics and supply-chain analytics |

## Architecture

```mermaid
flowchart TD
    UI["Streamlit multipage application"]
    UI --> RAG["AI Assistant"]
    UI --> Forecast["Forecasting Studio / Model Arena"]
    UI --> Analytics["Time Series Lab"]
    UI --> Portfolio["Portfolio / Knowledge Hub"]

    RAG --> Guard["Input and privacy checks"]
    Guard --> E["FastEmbed: BGE-small-en-v1.5"]
    E --> V["Pinecone vector index"]
    V --> Context["Retrieved context and source IDs"]
    Context --> G["Groq language model"]
    G --> Response["Structured response and citations"]

    Forecast --> Validate["Validation and preprocessing"]
    Validate --> Split["Chronological split"]
    Split --> Backtest["Rolling-origin backtesting"]
    Backtest --> Select["Champion / challenger selection"]
    Select --> Holdout["Reserved holdout evaluation"]
    Holdout --> Future["Future forecast and reports"]

    Analytics --> Diagnostics["STL, ACF/PACF, ADF/KPSS, demand profiles"]
```

The assistant uses an externally hosted vector index and LLM service. Forecasting
and time-series diagnostics are designed to run locally within the application
process rather than sending uploaded demand datasets to those services.

## Forecasting models

The implemented model registry contains eight forecasting models.

| Family | Models |
| --- | --- |
| Baseline | Naive, Seasonal Naive, Recursive 6-period Moving Average |
| Statistical | AutoETS, AutoARIMA, Croston Classic, TSB |
| Foundation | Chronos-Bolt Tiny |

The recursive six-period moving average appends each prediction to its rolling
history before calculating the next prediction.

Model selection is performed per series using chronological validation. For
sparse demand, the selection workflow can fall back from undefined mean-fold
WMAPE to pooled WMAPE or a defined alternative metric. A final holdout is reserved
for evaluation, rather than used to choose the champion.

Supported performance measures include MAE, RMSE, MAPE, WMAPE, MASE and signed
forecast bias. The Chronos integration supports available native quantile-based
prediction intervals; unsupported interval levels are not treated as calibrated
predictions.

## Reproducible demonstration data

The repository includes synthetic demand data, not customer or employer records.

| Dataset | Rows | Series |
| --- | ---: | ---: |
| Monthly demand | 480 | 8 |
| Weekly demand | 1,248 | 8 |
| Daily demand | 5,840 | 8 |
| Single series | 60 | 1 |
| Data quality challenges | 480 | 8 |

The generated patterns include stable, trend, seasonal, trend plus seasonality,
intermittent, lumpy, outlier-affected and structural-change demand.

## Development benchmark

The following results are from a local CPU benchmark using the synthetic monthly
data. Each model was evaluated against a six-period holdout across eight series.

| Model | Pooled WMAPE |
| --- | ---: |
| AutoETS | 8.07% |
| AutoARIMA | 8.61% |
| Chronos-Bolt Tiny | 10.02% |
| Seasonal Naive | 11.08% |
| TSB | 11.64% |
| Croston Classic | 11.74% |
| Recursive 6MA | 16.80% |
| Naive | 23.85% |

- All 64 model-series executions completed in this benchmark.
- A separate three-fold rolling-origin benchmark completed 192 model-series-fold
  executions. Initially six series had a defined mean-fold WMAPE ranking.
  Metric fallback subsequently enabled champion selection for all eight series.
- Chronos-Bolt Tiny was evaluated on CPU; the six-period benchmark measured
  approximately 11 ms mean warm inference time after model loading on the
  development machine.
- The knowledge-base ingestion run verified 113 vectors from 10 source documents
  using 384-dimensional embeddings.

These are development snapshots, not claims of general model superiority or
cloud latency. Synthetic data, short validation windows, low-volume demand and
one-machine timing measurements limit their generalizability. Model accuracy and
resource usage will vary by dataset, environment and forecast horizon.

## Technology stack

| Area | Technologies |
| --- | --- |
| Language and package management | Python 3.11, uv |
| Application | Streamlit, Plotly |
| Data and diagnostics | NumPy, Pandas, SciPy, Statsmodels |
| Forecasting | StatsForecast, PyTorch, Chronos |
| RAG | FastEmbed, BGE-small-en-v1.5, Pinecone, Groq |
| Exports | CSV, JSON, Excel, ZIP |

## Run locally

Prerequisites: Python 3.11, [uv](https://docs.astral.sh/uv/), and a configured
Groq/Pinecone account if you want to use the professional assistant.

From the repository root:

```powershell
uv sync --locked
uv run --locked python run_app.py
```

The launcher initializes PyTorch before other scientific Python libraries to work
around a Windows DLL import-order issue observed during development.

On Linux, the Streamlit entrypoint is:

```bash
uv run --locked streamlit run app.py
```

The local application normally opens at `http://localhost:8501`.

### Configure the AI Assistant

Create a local `.env` file or a root-level `.streamlit/secrets.toml` file using
your own credentials and index configuration. The main variables include:

```dotenv
GROQ_API_KEY=YOUR_GROQ_KEY
PINECONE_API_KEY=YOUR_PINECONE_KEY
PINECONE_INDEX_NAME=YOUR_INDEX_NAME
PINECONE_NAMESPACE=YOUR_NAMESPACE
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_DIMENSION=384
```

The existing Pinecone index must match the embedding model and dimension. Use
your own approved knowledge documents if building a separate assistant; the
original private document corpus is not bundled. The ingestion script is intended
to be run deliberately, not automatically on application startup.

Model downloads and the AI Assistant require network access. The sample-data
forecasting and analytics modules are designed to operate independently of the
Groq and Pinecone services after required local dependencies and model weights
are available.

## Repository layout

```text
portfolio_rag/
├── app.py                     # Streamlit entrypoint
├── run_app.py                 # Local Windows-compatible launcher
├── ingest_data.py             # Knowledge-base ingestion utility
├── pages/                     # Application pages
├── src/
│   ├── analytics/             # Time-series analysis
│   ├── forecasting/           # Models, evaluation, pipeline, exports
│   ├── security/              # Security controls
│   ├── ui/                    # Shared UI components and services
│   ├── data_processing.py
│   ├── embeddings.py
│   ├── llm_handler.py
│   ├── privacy_filter.py
│   ├── rag_pipeline.py
│   └── vector_store.py
├── data/
│   └── sample_datasets/        # Synthetic datasets
├── scripts/                   # Benchmarks and regression utilities
├── tests/                     # Module and integration tests
├── .streamlit/config.toml
├── pyproject.toml
└── uv.lock
```

## Testing

Run the selected offline regression modules from the project root:

```powershell
uv run --locked python scripts/run_regression_suite.py --list
uv run --locked python scripts/run_regression_suite.py
```

For individual categories:

```powershell
uv run --locked python scripts/run_regression_suite.py --group security
uv run --locked python scripts/run_regression_suite.py --group forecasting
```

The runner excludes known live API tests by default. The optional cached-model
suite requires the necessary model files and benchmark prerequisites:

```powershell
uv run --locked python scripts/run_regression_suite.py --include-cached-models
```

The runner reports missing modules rather than silently treating them as passing.
Several individual development suites have passed, but the final complete
regression and browser smoke tests should be completed before public release.

## Privacy and security

The project incorporates restricted-PII filtering, prompt-injection checks, RAG
input/output checks, source-reference validation and request rate limiting.
Keep the original knowledge corpus, API keys and local secrets out of version
control. Only synthetic demonstration datasets are intended for inclusion by
default.

The final file-upload/export security integration and deployment verification
are release checklist items. The existing checks are defense-in-depth measures,
not a guarantee of complete protection. Do not upload confidential or
customer-identifiable datasets to a public demonstration.

## Deployment

The intended hosting platform is Streamlit Community Cloud, using `app.py` as
the application entrypoint, Python 3.11 and CPU inference. Configure credentials
through the hosting platform's private secrets settings. Do not commit
`.env` or `.streamlit/secrets.toml`.

Release preparation includes dependency compatibility on Linux, the final
security regression, and end-to-end testing of all seven pages. Hosted resource
usage must be measured independently of the local benchmark.

## Author

**Himanshu Ramteke** — Data Scientist

Areas of interest: enterprise forecasting, time-series analysis, supply-chain
optimization, machine learning engineering and applied generative AI.
