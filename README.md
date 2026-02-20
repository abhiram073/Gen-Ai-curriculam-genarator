# CurricuForge 🚀

CurricuForge is a powerful, Generative AI-powered curriculum design system built with FastAPI. It enables educators and learners to generate structured, industry-aligned curricula with deep insights into learning outcomes and academic optimization.

## ✨ Features

- **Multi-Model AI Support**: 
  - **Local LLMs**: Optimized for performance using `qwen2:0.5b` (Ollama).
  - **Cloud LLMs**: Integrated support for **Google Gemini 2.0 Flash**.
  - **Local Embeddings**: **Hugging Face** (`sentence-transformers`) for semantic topic recommendations.
- **Academic Intelligence**:
  - **Learning Outcome Mapping**: Automatically generates action-oriented outcomes for every course.
  - **Semantic Recommendations**: Intelligent topic suggestions based on domain similarity.
  - **Curriculum Scoring**: Logic-based analysis of prerequisite ordering and workload balance.
- **Export Ready**: Instant PDF generation with a professional academic layout.
- **Modern UI**: Dark-themed, responsive dashboard with interactive optimization insights.

## 🛠️ Tech Stack

- **Backend**: FastAPI (Python)
- **Frontend**: Vanilla JS, HTML5, CSS3 (Modern Dark Theme)
- **AI/ML**: Google Gemini, Ollama, Hugging Face
- **PDF Engine**: ReportLab

## 🚀 Quick Start

### 1. Prerequisite (Optional: Local AI)
Install [Ollama](https://ollama.ai/) and pull the optimized model:
```bash
ollama pull qwen2:0.5b
```

### 2. Setup environment
Copy the template and add your Gemini API Key:
```bash
cp .env.example .env
```

### 3. Run with Docker (Recommended)
```bash
docker-compose up --build
```

### 4. Run Locally
```bash
# Create virtual environment
python -m venv venv
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Start server
uvicorn app:app --host 0.0.0.0 --port 8000
```

Access the dashboard at `http://localhost:8000`.

## 🐳 Containerization
The project includes a `Dockerfile` and `docker-compose.yml` for easy orchestration of the FastAPI app and Ollama service.

---
Built with ❤️ for GenAI Forge 2026.
