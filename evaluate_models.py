import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from scipy.stats import pearsonr
from backend.nlp_engine import analyze_resume_jd

os.makedirs("data", exist_ok=True)
os.makedirs("artifacts", exist_ok=True)

# 15 realistic Resume-JD pairs across 3 ground-truth fit tiers (0=Low, 1=Moderate, 2=Strong)
PAIRS = [
    # Strong Fit (label 2)
    ("Python NLP Engineer with 3 years experience in spaCy, Sentence-Transformers, FastAPI, Docker, and PostgreSQL.",
     "Looking for NLP Engineer with Python, spaCy, Sentence-Transformers, FastAPI, Docker, and PostgreSQL skills.", 2, 0.92),
    ("Backend Software Engineer skilled in Java, Spring Boot, Microservices, REST API, MySQL, Kubernetes, and AWS.",
     "Hiring Backend Engineer with Java, Spring Boot, Microservices, Kubernetes, AWS, and MySQL experience.", 2, 0.90),
    ("Data Scientist experienced in Machine Learning, Python, Pandas, Scikit-Learn, XGBoost, SQL, and Tableau.",
     "Data Scientist role requiring Python, Machine Learning, Scikit-Learn, Pandas, SQL, and Tableau.", 2, 0.89),
    ("Full Stack Developer proficient in React, TypeScript, Node.js, Express, MongoDB, GraphQL, and Git.",
     "Seeking Full Stack Developer with React, TypeScript, Node.js, MongoDB, and GraphQL expertise.", 2, 0.91),
    ("MLOps & Cloud Engineer with 4 years in Docker, Kubernetes, AWS, CI/CD, Linux, Terraform, and Python.",
     "Cloud MLOps Engineer needed: AWS, Docker, Kubernetes, CI/CD, Python, and Linux.", 2, 0.88),

    # Moderate Fit (label 1)
    ("Python developer with 2 years experience in Flask, Pandas, SQL, and Git looking for AI roles.",
     "Hiring NLP Engineer with Python, spaCy, Transformers, FastAPI, Docker, and AWS.", 1, 0.58),
    ("Data Analyst skilled in SQL, Excel, Power BI, Python, and Pandas.",
     "Data Scientist needed with Python, Deep Learning, PyTorch, TensorFlow, Spark, and AWS.", 1, 0.52),
    ("Frontend engineer experienced in JavaScript, HTML, CSS, and React.",
     "Full Stack Engineer requiring React, TypeScript, Node.js, PostgreSQL, Docker, and AWS.", 1, 0.60),
    ("Software developer with C++, Java, Data Structures, Algorithms, and Linux background.",
     "Backend Python Engineer with FastAPI, Django, PostgreSQL, Redis, and Kubernetes.", 1, 0.48),
    ("AI Engineer with experience in TensorFlow, Computer Vision, OpenCV, and Python.",
     "NLP Engineer specializing in LangChain, RAG, LLM, spaCy, and Hugging Face Transformers.", 1, 0.55),

    # Low Fit (label 0)
    ("Graphic designer and UI artist experienced in Photoshop, Figma, branding, and typography.",
     "Senior Backend Distributed Systems Engineer with Go, Rust, Kubernetes, and PostgreSQL.", 0, 0.12),
    ("Digital marketing specialist skilled in SEO, content writing, social media campaigns, and Google Ads.",
     "Machine Learning Engineer with PyTorch, CUDA, Deep Learning, and NLP Transformers.", 0, 0.10),
    ("HR recruiter with 5 years experience in talent acquisition, onboarding, and payroll management.",
     "Cloud DevOps Architect skilled in AWS, Kubernetes, Docker, Linux, and CI/CD pipelines.", 0, 0.14),
    ("Accountant and financial auditor experienced in taxation, bookkeeping, and corporate compliance.",
     "Full Stack React and Node.js Software Engineer with GraphQL and MongoDB.", 0, 0.11),
    ("Mechanical CAD engineer experienced in SolidWorks, AutoCAD, thermodynamics, and manufacturing.",
     "NLP Data Scientist with Python, spaCy, Sentence-Transformers, and SQL.", 0, 0.15),
]

df = pd.DataFrame(PAIRS, columns=["resume_text", "jd_text", "fit_tier", "human_score"])
df.to_csv("data/resume_jd_eval_pairs.csv", index=False)

tfidf_preds, st_preds = [], []
tfidf_scores, st_scores, human_scores = [], [], []

for _, row in df.iterrows():
    out_tfidf = analyze_resume_jd(row["resume_text"], row["jd_text"], engine_mode="tfidf_only")
    out_st = analyze_resume_jd(row["resume_text"], row["jd_text"], engine_mode="hybrid")

    s_t = out_tfidf["overall_score"] / 100.0
    s_s = out_st["overall_score"] / 100.0

    tfidf_scores.append(s_t)
    st_scores.append(s_s)
    human_scores.append(row["human_score"])

    tfidf_preds.append(2 if s_t >= 0.70 else (1 if s_t >= 0.40 else 0))
    st_preds.append(2 if s_s >= 0.70 else (1 if s_s >= 0.45 else 0))

y_true = df["fit_tier"].tolist()

metrics = {
    "dataset_size": len(df),
    "tfidf": {
        "accuracy": round(float(accuracy_score(y_true, tfidf_preds)), 4),
        "macro_f1": round(float(f1_score(y_true, tfidf_preds, average="macro")), 4),
        "pearson_r": round(float(pearsonr(human_scores, tfidf_scores)[0]), 4),
        "confusion_matrix": confusion_matrix(y_true, tfidf_preds).tolist(),
    },
    "sentence_transformer": {
        "accuracy": round(float(accuracy_score(y_true, st_preds)), 4),
        "macro_f1": round(float(f1_score(y_true, st_preds, average="macro")), 4),
        "pearson_r": round(float(pearsonr(human_scores, st_scores)[0]), 4),
        "confusion_matrix": confusion_matrix(y_true, st_preds).tolist(),
    },
}

with open("artifacts/benchmark_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("Benchmark saved to artifacts/benchmark_metrics.json:", json.dumps(metrics, indent=2))
