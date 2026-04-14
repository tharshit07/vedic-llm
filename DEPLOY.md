# Deployment Guide — VedicAstroLLM

## Stack
- **Frontend**: React + Vite → Vercel (free)
- **Backend**: FastAPI → Render or Railway (free tier)
- **Vector DB**: ChromaDB persists locally on backend server

---

## 1. Backend → Render (Free)

### Create `render.yaml` in project root:
```yaml
services:
  - type: web
    name: vedicastrollm-api
    env: python
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn src.api.main:app --host 0.0.0.0 --port $PORT
    envVars:
      - key: GROQ_API_KEY
        sync: false          # set in Render dashboard
      - key: GEMINI_API_KEY
        sync: false
      - key: LLM_BACKEND
        value: groq
      - key: CHROMA_DB_PATH
        value: /opt/render/project/data/chroma_db
```

### Steps:
1. Push project to GitHub
2. Go to render.com → New Web Service → connect repo
3. Set env vars in dashboard (GROQ_API_KEY etc.)
4. Deploy — Render gives you a URL like `https://vedicastrollm-api.onrender.com`

### Important — persistent disk on Render:
Render free tier doesn't persist disk between deploys.
For persistent ChromaDB, either:
- **Option A**: Use Render's paid disk ($7/mo)
- **Option B**: Replace ChromaDB with Qdrant Cloud free tier (1GB free)
- **Option C**: Pre-ingest and commit the chroma_db folder (small corpora only)

---

## 2. Frontend → Vercel (Free)

### Update API URL in frontend:
```js
// frontend/src/App.jsx — change API constant:
const API = import.meta.env.VITE_API_URL || "http://localhost:8000";
```

### Add `.env.production` to frontend/:
```
VITE_API_URL=https://vedicastrollm-api.onrender.com
```

### Deploy:
```bash
cd frontend
npm run build
# Then either:
vercel deploy        # Vercel CLI
# Or connect GitHub repo to vercel.com dashboard
```

Vercel auto-deploys on every git push to main.

---

## 3. Alternative Backend → Railway

Railway is often easier than Render for Python:
```bash
# Install Railway CLI
npm i -g @railway/cli
railway login
railway init
railway up
```

Set env vars in Railway dashboard. Railway gives 500 free hours/month.

---

## 4. Local Development (recommended first)

```bash
# Terminal 1: Backend
uvicorn src.api.main:app --reload --port 8000

# Terminal 2: Frontend
cd frontend
npm install
npm run dev     # → http://localhost:3000
```

---

## 5. Qdrant Cloud (for production-grade vector DB)

Replace ChromaDB with Qdrant Cloud (1GB free, no credit card):

```python
# pip install qdrant-client
from qdrant_client import QdrantClient

client = QdrantClient(
    url="https://YOUR_CLUSTER.qdrant.io",
    api_key="YOUR_QDRANT_API_KEY",
)
```

Update `src/vectordb/chroma_store.py` to use Qdrant client.
Qdrant has better performance + proper cloud persistence.
