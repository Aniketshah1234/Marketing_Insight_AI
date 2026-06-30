# Marketing Insight AI

Marketing Insight AI is a production-oriented Streamlit application for customer intelligence, behavioral segmentation, promotion governance, grounded AI analysis, campaign creation, persona development, and executive PDF reporting.

The application runs immediately with deterministic demo data. Upload the Customer Shopping Behavior CSV in the sidebar or place it in `data/` to analyze real customer records. Every displayed number and every LLM prompt is computed from the active filtered dataset.

## Features

- Executive dashboard with revenue, AOV, rating, customer KPIs, and interactive Plotly analysis
- Filters for gender, category, season, location, subscription, payment, shipping, rating, and purchase frequency
- K-means customer segmentation with standardized behavioral features and a 2D PCA visualization
- Interpretable Premium, Loyal, Frequent, Seasonal, and Discount-Seeker profiles
- Transparent promotion-candidate and margin-protection rules with downloadable customer lists
- Groq/Llama 3.3 70B marketing assistant constrained to computed dataset evidence
- Cross-channel campaign briefs and evidence-based personas
- Deterministic offline mode when no API key is configured
- Executive reports in Markdown and real PDF format
- DuckDB persistence for the current analytical dataset
- CSV, model, campaign, persona, customer-list, and report downloads

## Quick start

Prerequisites: Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Open the local URL printed by Streamlit. The app starts with reproducible demo data.

## Use your dataset

Either upload a CSV from the sidebar or save one in `data/`. The loader understands the common Customer Shopping Trends schema, including columns such as:

- `Customer ID`, `Age`, `Gender`, `Item Purchased`, `Category`
- `Purchase Amount (USD)`, `Location`, `Season`, `Review Rating`
- `Subscription Status`, `Shipping Type`, `Discount Applied`
- `Previous Purchases`, `Payment Method`, `Frequency of Purchases`

Required analytical fields are customer ID, age, gender, category, and purchase amount. Optional missing fields receive explicit `Unknown` or neutral defaults. Invalid numeric rows are rejected rather than silently fabricated.

## Enable Groq

Create an API key in Groq, then edit `.env`:

```dotenv
GROQ_API_KEY=your_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

Never commit `.env`; it is ignored by Git. Without a key, dashboards, segmentation, recommendations, personas, campaigns, and PDF reports still work through deterministic analysis.

## Grounding and analytical safety

The LLM never receives an invitation to infer arbitrary rows. It receives compact computed JSON evidence: KPIs and grouped revenue/customer/AOV statistics. Prompts prohibit invented figures, causal claims, and unsupported forecasts. If Groq is unavailable, the UI returns a deterministic analysis derived directly from Pandas aggregations.

Promotion lists are decision support, not automated eligibility decisions. Validate consent, fairness, profitability, and local privacy/marketing rules before activating a campaign. Use holdout groups to measure incremental lift.

## Project structure

```text
marketing-insight-ai/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .env.example
├── .streamlit/config.toml
├── data/                  # Input CSV and optional DuckDB database
├── assets/                # Brand assets
├── models/                # Exported segmentation models
├── reports/               # Exported reports
├── notebooks/             # Exploration workspace
├── screenshots/           # Product screenshots
├── pages/
│   ├── dashboard.py
│   ├── segmentation.py
│   ├── chatbot.py
│   ├── campaign_generator.py
│   └── reports.py
├── utils/
│   ├── loader.py
│   ├── analytics.py
│   ├── charts.py
│   ├── llm.py
│   ├── prompts.py
│   ├── segmentation.py
│   ├── report_generator.py
│   └── ui.py
└── tests/
    └── test_core.py
```

## Architecture

The entry point owns navigation and global filters. Page modules only render experiences. Shared services normalize data, compute analytics, train clusters, construct evidence, call Groq, and export reports. This separation keeps calculations testable outside Streamlit and prevents UI code from becoming the business-logic layer.

## Screenshots

The application contains five responsive views: Customer Intelligence Dashboard, Customer Segmentation, AI Marketing Assistant, Campaign & Persona Studio, and Executive Business Report. Store deployment-specific captures in `screenshots/`; this avoids documenting a theme or dataset different from the environment actually deployed.

## Testing

```powershell
python -m unittest discover -s tests -v
python -m compileall -q .
```

## Production deployment

- Store `GROQ_API_KEY` in the deployment secret manager, not in source control.
- Put the app behind authentication when customer-level records are present.
- Limit export permissions and define retention rules for CSV, DuckDB, and reports.
- Pin and scan dependencies in CI, log model/data versions, and monitor segment drift.
- Add a durable object store or warehouse when datasets exceed single-node memory.

## Future improvements

- RFM features from transaction dates and true customer-level lifetime value
- Campaign exposure, cost, margin, and conversion data for uplift modeling
- Role-based access control and row-level security
- Scheduled ingestion, data-quality alerts, and segment-drift monitoring
- Experiment registry and causal lift dashboards
- Embedding-based catalog recommendations with inventory constraints

## License

Released under the MIT License. See [LICENSE](LICENSE).

