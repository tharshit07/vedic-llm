# AGENTS.md — Vedic LLM Repository Agent Rules

This file defines how coding agents (Claude Code, GitHub Copilot Chat, Cline, Roo Code, future repo agents) should operate inside this repository.

The goal is to preserve **architecture quality, token efficiency, production readiness, and UI consistency**.

---

## 🎯 Project Context

This is a **full-stack GenAI + RAG Vedic astrology platform**.

### Backend

* FastAPI
* Python
* Swiss Ephemeris
* ChromaDB
* Groq LLM
* Fusion retrieval using RRF
* Endpoints:

  * `/parse-chart`
  * `/fusion-query`
  * `/query-chart`
  * `/query-scriptures`
  * `/stats`

### Frontend

* React
* Vite
* main UI currently in `frontend/src/App.tsx`
* premium luxury cosmic UI
* sidebar workspace navigation
* evidence cards
* responsive layout

---

## 🚨 Core Operating Rules

### 1) Surgical Patch Mode Only

Agents MUST:

* make the **smallest possible safe change**
* prefer patch/diff style responses
* avoid regenerating entire files
* preserve unchanged code

Never rewrite a full file unless:

* explicitly requested
* component extraction is the task
* the file is already broken beyond repair

---

### 2) Preserve UI Identity

The current frontend visual language is intentional.

Do NOT redesign:

* dark cosmic background
* luxury serif typography
* gold accent palette
* sidebar layout
* evidence cards
* workspace feel

Allowed:

* component extraction
* performance optimization
* accessibility improvements
* responsive fixes
* smoother transitions

Only improve without changing brand identity.

---

### 3) Backend Contract Stability

Before changing frontend API calls:

* inspect FastAPI response schema
* preserve field names when possible
* avoid breaking `chartData`, `answer`, `evidence` structures

If contract changes are required:

* update both frontend + backend together
* document the schema delta

---

### 4) Large File Handling

Never commit or generate changes that track:

* `data/chroma_db/`
* `*.sqlite3`
* raw large PDFs under `data/scriptures/`
* `frontend/node_modules/`
* virtual envs

Generated data must stay outside Git.

---

## 📂 Preferred Refactor Path

When refactoring frontend, extract components in this order:

```text
frontend/src/components/
  Sidebar.tsx
  BirthForm.tsx
  QueryPanel.tsx
  PlanetTable.tsx
  YogaBadges.tsx
  EvidenceCards.tsx
```

Rules:

* preserve props API
* keep styling tokens centralized
* do not introduce unnecessary libraries

---

## 🧠 Token Efficiency Rules

To avoid waste:

* do not restate entire architecture every turn
* inspect only touched files
* prefer targeted edits
* summarize impact in 3 bullets max
* avoid rewriting long CSS token blocks

For files >300 lines:

* propose extraction before rewrite

---

## 🐳 Deployment Rules

Preferred deployment path:

* frontend → Vercel
* backend → Railway / Render / VPS
* shared env strategy
* Docker + docker-compose preferred

Agents should optimize changes for deployment readiness.

---

## ✅ Current Priorities

1. fix frontend ↔ backend fetch/CORS
2. split `App.tsx` safely
3. add streaming response UX
4. Dockerize full stack
5. improve README with architecture visuals

---

## 💼 Quality Bar

All changes should be suitable for:

* recruiter review
* portfolio showcase
* startup MVP demo
* senior GenAI engineering interviews

Favor:

* clarity
* maintainability
* minimal diffs
* production-safe defaults
