# Smart Resume-to-Job Description Matcher

A local Streamlit app that compares an uploaded resume with a job description.
It reports an explainable match estimate, skill overlap, detected resume details,
experience evidence, and suggestions tied to the supplied text. The estimate is
not an official ATS score and should not be used as the sole basis for a hiring
decision.

The root-level `app.py` is the modular app entry point. The pre-existing
`frontend/` and `backend/` folders are preserved; the new app does not use the
FastAPI service or SQLite database.

## Features

- Upload a text-based PDF or UTF-8 TXT resume and review the extracted text.
- Compare against a pasted job description.
- Extract skills from an editable CSV catalog.
- Calculate TF-IDF cosine similarity and semantic similarity with
  `all-MiniLM-L6-v2`.
- Combine semantic, skill, and TF-IDF scores with adjustable weights
  (defaults: 50%, 30%, and 20%).
- Detect candidate contact details, education, common job titles, organizations
  when spaCy NER is available, and explicitly stated years of experience.
- Produce recommendations based on missing skills and observable resume gaps.
- Keep analysis in the Streamlit session; no database is used by this app.

## Project structure

```text
Smart-Resume-JD-Matcher/
├── app.py
├── requirements.txt
├── README.md
├── modules/
│   ├── resume_parser.py
│   ├── skill_extractor.py
│   ├── similarity.py
│   ├── experience_extractor.py
│   └── recommendations.py
├── data/
│   ├── skills.csv
│   ├── sample_resume.txt
│   └── sample_job_description.txt
├── assets/
│   └── style.css
└── tests/
    ├── test_resume_matcher.py
    └── test_streamlit_app.py
```

Add or remove skill rows in `data/skills.csv` to update the skill catalog. The
CSV must have a `skill` column; `category` is included to keep the catalog
organized.

## Run locally in VS Code (Windows PowerShell)

Use Python 3.10 or newer. From the project directory:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

If `.venv` already exists, activate it and install dependencies rather than
recreating it:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

Open the localhost URL printed by Streamlit, usually
`http://localhost:8501`. On the first analysis, Sentence-Transformers may need
an internet connection to download `all-MiniLM-L6-v2`; later runs use the local
model cache.

## Sample inputs

The app's **Try the included sample files** section downloads sample inputs.
You can also use these files directly:

- Resume: `data/sample_resume.txt`
- Job description: `data/sample_job_description.txt`

The sample profile is fictional and provided only to exercise the demo.

## Run the focused tests

```powershell
python -m unittest discover -s tests -v
```

## How scoring works

Each component is expressed as a percentage:

1. **Semantic similarity** compares sentence embeddings from
   `all-MiniLM-L6-v2`.
2. **Skill coverage** is the number of job-description catalog skills found in
   the resume divided by the number of catalog skills found in the job
   description.
3. **TF-IDF similarity** compares weighted word and two-word phrase vectors
   using cosine similarity.

The default score is `0.50 × semantic + 0.30 × skill coverage + 0.20 × TF-IDF`.
The sidebar lets you change the weights; nonzero values are normalized to sum
to 100%. If no catalog skills are found in the job description, skill coverage
is set to 0 rather than assuming a match.

Experience is shown only when an explicit years-of-experience statement can be
found. Otherwise the app says **Not detected**; it does not infer a duration
from incomplete dates.

## Troubleshooting

- **spaCy model not found:** run `python -m spacy download en_core_web_sm` in
  the active virtual environment, then restart Streamlit. Rule-based extraction
  remains available without the model, but NER organizations and people will be
  limited.
- **Sentence-Transformers model download fails:** check network access and
  retry `streamlit run app.py`. The model is downloaded by the library on first
  use; resume text is not sent by this app to the model host.
- **PDF has no extracted text:** the file may be scanned or image-only. This
  app supports text-based PDFs and does not include OCR.
- **TXT encoding error:** save the file as UTF-8 and upload it again.
- **Port 8501 is already in use:** start with another port, for example
  `streamlit run app.py --server.port 8502`.
- **Missing Python packages:** ensure the project virtual environment is
  activated and run `pip install -r requirements.txt`.
