import os
import json
from typing import Optional
from fastapi import FastAPI, Depends, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.database import init_db, get_db, MatchRecord
from backend.nlp_engine import analyze_resume_jd, extract_text_from_pdf

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ARTIFACTS_DIR = os.path.join(ROOT_DIR, "artifacts")

app = FastAPI(title="NLP-01: Smart Resume-to-Job Description Matcher API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()


class MatchTextRequest(BaseModel):
    candidate_name: Optional[str] = "Candidate"
    job_title: Optional[str] = "Target Role"
    resume_text: str
    jd_text: str
    engine_mode: str = "hybrid"


@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok", "project": "NLP-01 Smart Resume-to-Job Description Matcher"}


@app.post("/match-text")
def match_text(req: MatchTextRequest, db: Session = Depends(get_db)):
    if not req.resume_text.strip() or not req.jd_text.strip():
        raise HTTPException(status_code=400, detail="Both Resume text and Job Description text are required.")

    result = analyze_resume_jd(req.resume_text, req.jd_text, req.engine_mode)

    rec = MatchRecord(
        candidate_name=req.candidate_name or "Candidate",
        job_title=req.job_title or "Target Role",
        engine_used=req.engine_mode,
        overall_score=result["overall_score"],
        semantic_score=result["semantic_score"],
        tfidf_score=result["tfidf_score"],
        skill_coverage=result["skill_coverage"],
        experience_years=result["resume_entities"]["experience_years"],
        matched_skills=", ".join(result["matched_skills"]),
        missing_skills=", ".join(result["missing_skills"]),
        resume_excerpt=req.resume_text[:300],
        jd_excerpt=req.jd_text[:300],
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)

    result["record_id"] = rec.id
    result["candidate_name"] = rec.candidate_name
    result["job_title"] = rec.job_title
    return result


@app.post("/match-pdf")
async def match_pdf(
    resume_file: UploadFile = File(...),
    jd_text: str = Form(...),
    candidate_name: str = Form("Candidate"),
    job_title: str = Form("Target Role"),
    engine_mode: str = Form("hybrid"),
    db: Session = Depends(get_db),
):
    content = await resume_file.read()
    filename = resume_file.filename or "resume"
    if filename.lower().endswith(".pdf"):
        resume_text = extract_text_from_pdf(content)
    else:
        resume_text = content.decode("utf-8", errors="ignore")

    if not resume_text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from uploaded resume file.")
    if not jd_text.strip():
        raise HTTPException(status_code=400, detail="Job Description text cannot be empty.")

    result = analyze_resume_jd(resume_text, jd_text, engine_mode)

    rec = MatchRecord(
        candidate_name=candidate_name or filename,
        job_title=job_title or "Target Role",
        engine_used=engine_mode,
        overall_score=result["overall_score"],
        semantic_score=result["semantic_score"],
        tfidf_score=result["tfidf_score"],
        skill_coverage=result["skill_coverage"],
        experience_years=result["resume_entities"]["experience_years"],
        matched_skills=", ".join(result["matched_skills"]),
        missing_skills=", ".join(result["missing_skills"]),
        resume_excerpt=resume_text[:300],
        jd_excerpt=jd_text[:300],
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)

    result["record_id"] = rec.id
    result["candidate_name"] = rec.candidate_name
    result["job_title"] = rec.job_title
    result["extracted_resume_text"] = resume_text
    return result


@app.get("/records")
def list_records(limit: int = 200, db: Session = Depends(get_db)):
    rows = db.query(MatchRecord).order_by(MatchRecord.id.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "candidate_name": r.candidate_name,
            "job_title": r.job_title,
            "engine_used": r.engine_used,
            "overall_score": r.overall_score,
            "semantic_score": r.semantic_score,
            "tfidf_score": r.tfidf_score,
            "skill_coverage": r.skill_coverage,
            "experience_years": r.experience_years,
            "matched_skills": r.matched_skills,
            "missing_skills": r.missing_skills,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@app.delete("/records")
def clear_records(db: Session = Depends(get_db)):
    db.query(MatchRecord).delete()
    db.commit()
    return {"message": "All candidate match logs cleared."}


@app.get("/benchmark")
def get_benchmark():
    bench_path = os.path.join(ARTIFACTS_DIR, "benchmark_metrics.json")
    if not os.path.exists(bench_path):
        raise HTTPException(status_code=404, detail="Benchmark file not found. Run evaluate_models.py first.")
    with open(bench_path, encoding="utf-8") as f:
        return json.load(f)
