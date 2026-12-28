# AI Resume Analyzer & Job Suggester (merged)

One project made from two: the **Django + Claude** resume analyzer and the **Streamlit + scikit-learn**
job suggester. A Streamlit frontend talks to a single Django REST backend.

## What it does
- Upload a resume as **PDF, DOCX or TXT**
- **Claude AI review**: summary, score, strengths, weaknesses, improvements, ATS feedback, best-fit roles
  (automatically falls back to a built-in local analyzer if no API key is set or the API call fails)
- **Skill detection** and **resume-section check**
- **Job matching with four ML models** voting on the closest job:
  Multinomial Naive Bayes, Logistic Regression, Linear SVM and **Neural Network (MLP) - the newly added AI model**
- Match score = required skills found ÷ total required skills per job; shows matched skills and skills to learn
- **Job links** for LinkedIn, Indeed and Naukri (no scraping, no extra keys)
- **Model Test** tab: 5-fold cross-validation of all four models
- CSV export of job matches

## Project structure
```
resume_analyzer_pro/
├── backend/                     Django REST API
│   ├── manage.py
│   ├── requirements.txt
│   ├── .env.example
│   ├── config/                  settings, urls, wsgi
│   └── analyzer/
│       ├── views.py             /api/analyze/  /api/evaluate/  /api/health/
│       ├── urls.py
│       └── services/
│           ├── text_extractor.py   PDF / DOCX / TXT -> text
│           ├── skills.py           skill vocabulary + section detection
│           ├── ml_models.py        4 classifiers, TF-IDF, ranking, cross-validation
│           ├── ai_analyzer.py      Claude review + local fallback
│           └── job_links.py        LinkedIn / Indeed / Naukri links
├── frontend/                    Streamlit UI
│   ├── app.py
│   ├── requirements.txt
│   └── .streamlit/config.toml
├── requirements.txt             installs both sides
├── run_all.sh / run_all.bat     one-command start
└── README.md
```

## Quick start (Python 3.10+)
```bash
pip install -r requirements.txt
cp backend/.env.example backend/.env     # optional: add ANTHROPIC_API_KEY
.\run_all.bat          # Windows (PowerShell needs the .\ prefix)
./run_all.sh          # macOS / Linux
```
Open **http://localhost:8501**. The API runs on http://localhost:8000/api.

### Or start the two parts manually (two terminals)
```bash
# Terminal 1 - backend
cd backend
pip install -r requirements.txt
python manage.py runserver 8000

# Terminal 2 - frontend
cd frontend
pip install -r requirements.txt
python -m streamlit run app.py
```
No database setup or `migrate` is needed (the project has no models).

## Configuration (`backend/.env`)
| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Enables the Claude review. Leave empty to use the local analyzer. |
| `CLAUDE_MODEL` | Default `claude-haiku-4-5`. |
| `DJANGO_SECRET_KEY`, `DEBUG` | Standard Django settings. |

Frontend: set `BACKEND_URL` (default `http://localhost:8000/api`) if the API runs elsewhere.

## API
- `POST /api/analyze/` - multipart: `resume` (file), `location`, `top_n` -> analysis, job matches, model predictions, job links
- `GET /api/evaluate/` - cross-validation results for the four models
- `GET /api/health/` - status, whether Claude is configured

## What was fixed while merging
- Three conflicting Django settings folders (`backend/`, `core/`, `resume_project/`) -> one `config/`
- `manage.py` and `wsgi.py` pointed at different settings modules -> consistent
- Broken `resumeapp/views.py` (imported uninstalled `pdfplumber`, duplicate endpoint) -> removed
- Frontend expected `job_links` but one backend returned `jobs` -> single consistent API
- Old pinned `anthropic==0.20.0` and unused `linkedin-jobs-scraper` -> modern SDK, no scraper
- Results disappeared on any Streamlit click -> now kept in session state
- User-derived text is HTML-escaped before display

## Limitations
- The job catalogue and training data are **synthetic demos**, not real vacancies. Replace `JOB_DATA` in
  `ml_models.py` with verified job descriptions for real use. CV accuracy on this data is only a software demo.
- Match scores measure skill coverage from keywords, not hiring probability.
- Scanned (image-only) PDFs need OCR first.
- Resumes are processed in memory and not stored; add access controls before any public deployment.
