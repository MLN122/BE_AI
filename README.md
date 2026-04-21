# BE_AI Deployment Guide

## 1) Deploy backend on Render

This repo includes `render.yaml` so you can deploy quickly.

Steps:
1. Push this BE_AI repo to GitHub.
2. In Render, click New + Blueprint.
3. Select this repo.
4. Set `ANTHROPIC_API_KEY` in Render dashboard.
5. Deploy.

Render will run:
- Build: `pip install -r requirements.txt`
- Start: `uvicorn api:app --host 0.0.0.0 --port $PORT`

The backend URL will look like:
- `https://be-ai.onrender.com`

## 2) Add your documents for RAG

Place documents in:
- `data/documents/` (or the path from `DATA_DIR` env)

Then call ingestion endpoint:
- `POST /ingest`
- or `POST /ingest?force=true` to rebuild all vectors.

## 3) Connect frontend (Vercel)

Set environment variable in your frontend deployment:
- `BE_AI_BASE_URL=https://be-ai.onrender.com`

Your `/api/chat` function already proxies to this backend.

## 4) Local run (optional)

If Python is installed:
1. `python -m venv .venv`
2. `.venv\\Scripts\\activate`
3. `pip install -r requirements.txt`
4. `copy .env.example .env` and set `ANTHROPIC_API_KEY`
5. `uvicorn api:app --host 0.0.0.0 --port 8000 --reload`

## 5) API quick test

- `GET /health`
- `POST /sessions`
- `POST /chat`
- `POST /ingest`
- `GET /sources`
