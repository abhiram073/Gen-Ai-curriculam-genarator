import os
import json
import requests
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request

# Load environment variables
load_dotenv()
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4

# ---------------------------
# Gemini Integration
# ---------------------------

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

GEMINI_API_KEY = os.environ.get("AIzaSyBIbiKr4cBMj9kKBIkoxMWj7EiWlTKUX1k", "")
if GEMINI_AVAILABLE and GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# ---------------------------
# Hugging Face Integration
# ---------------------------

try:
    from sentence_transformers import SentenceTransformer, util
    HF_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    HF_AVAILABLE = True
except Exception:
    HF_AVAILABLE = False
    HF_MODEL = None

# ---------------------------
# Predefined Topic Knowledge Base (for HF recommendations)
# ---------------------------

TOPIC_KNOWLEDGE_BASE = {
    "Data Science": [
        "Statistics & Probability", "Linear Algebra", "Python Programming",
        "Data Wrangling", "Exploratory Data Analysis", "Machine Learning",
        "Deep Learning", "Natural Language Processing", "Computer Vision",
        "Big Data Technologies", "Data Visualization", "Feature Engineering",
        "Time Series Analysis", "Reinforcement Learning", "MLOps",
        "A/B Testing", "Bayesian Statistics", "Data Ethics"
    ],
    "Web Development": [
        "HTML5 & CSS3", "JavaScript ES6+", "React.js", "Node.js",
        "RESTful APIs", "Database Design", "TypeScript", "Next.js",
        "GraphQL", "Docker & Containers", "CI/CD Pipelines",
        "Web Security", "Performance Optimization", "Responsive Design",
        "WebSocket & Real-time", "Progressive Web Apps", "Testing Frameworks"
    ],
    "Cybersecurity": [
        "Network Security", "Cryptography", "Ethical Hacking",
        "Penetration Testing", "Security Information & Event Management",
        "Incident Response", "Malware Analysis", "Cloud Security",
        "Identity & Access Management", "Vulnerability Assessment",
        "Digital Forensics", "Security Compliance", "Zero Trust Architecture",
        "Threat Intelligence", "Secure Software Development"
    ],
    "Artificial Intelligence": [
        "Linear Algebra & Calculus", "Probability & Statistics",
        "Python for AI", "Machine Learning Algorithms", "Neural Networks",
        "Deep Learning Frameworks", "Natural Language Processing",
        "Computer Vision", "Reinforcement Learning", "Generative AI",
        "Ethics in AI", "AI System Design", "Transfer Learning",
        "Transformers & Attention", "AI Deployment & Serving"
    ],
    "Cloud Computing": [
        "Cloud Architecture", "AWS/Azure/GCP Fundamentals",
        "Virtualization", "Containerization with Docker",
        "Kubernetes Orchestration", "Serverless Computing",
        "Cloud Security", "Infrastructure as Code", "DevOps Practices",
        "Microservices Architecture", "Cloud Databases",
        "Monitoring & Logging", "Cost Optimization", "Multi-cloud Strategy"
    ],
    "Mobile Development": [
        "Java/Kotlin for Android", "Swift for iOS", "React Native",
        "Flutter & Dart", "Mobile UI/UX Design", "RESTful API Integration",
        "Local Storage & SQLite", "Push Notifications", "App Security",
        "Testing & Debugging", "App Store Deployment", "Performance Tuning",
        "Cross-platform Development", "Mobile Analytics"
    ]
}

# ---------------------------
# App Configuration
# ---------------------------

app = FastAPI(title="CurricuForge", description="Generative AI-Powered Curriculum Design System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory="templates")

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2:0.5b"
PDF_FILENAME = "generated_curriculum.pdf"

# ---------------------------
# Global Exception Handler
# ---------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error": f"Internal Server Error: {str(exc)}"},
    )

# ---------------------------
# Pydantic Models
# ---------------------------

class CurriculumRequest(BaseModel):
    skill: str
    level: str
    semesters: int
    weekly_hours: int
    industry_focus: str
    ai_provider: Optional[str] = "granite"

class TopicRequest(BaseModel):
    skill: str
    count: Optional[int] = 10

class OptimizationRequest(BaseModel):
    semesters: list

# ---------------------------
# Health Check
# ---------------------------

@app.get("/health")
async def health():
    return {
        "status": "running",
        "ai_providers": {
            "granite": True,
            "gemini": GEMINI_AVAILABLE and bool(GEMINI_API_KEY),
            "huggingface": HF_AVAILABLE
        }
    }

# ---------------------------
# Utility: Build Curriculum Prompt
# ---------------------------

def build_curriculum_prompt(skill, level, semesters, weekly_hours, industry_focus):
    return f"""
You are an academic curriculum design expert.

Generate a structured semester-wise curriculum in STRICT JSON format.

Skill: {skill}
Education Level: {level}
Number of Semesters: {semesters}
Weekly Hours: {weekly_hours}
Industry Focus: {industry_focus}

Rules:
- Each semester must have 3 to 4 courses.
- Each course must have:
    course_name
    credits (always 4)
    topics (5-7 topics)
    learning_outcomes (3-4 outcomes starting with action verbs like "Analyze", "Design", "Implement", "Evaluate")
- Final semester must include a Capstone Project course.
- Maintain logical learning progression.

Return ONLY valid JSON like this:

{{
  "semesters": [
    {{
      "semester": 1,
      "courses": [
        {{
          "course_name": "Example Course",
          "credits": 4,
          "topics": ["Topic1", "Topic2"],
          "learning_outcomes": ["Analyze data using statistical methods", "Design experiments for hypothesis testing"]
        }}
      ]
    }}
  ]
}}
"""

# ---------------------------
# Utility: Build Optimization Prompt
# ---------------------------

def build_optimization_prompt(curriculum_data):
    curriculum_json = json.dumps(curriculum_data, indent=2)
    return f"""
You are an academic optimization expert.

Analyze the following curriculum and provide optimization suggestions in STRICT JSON format.

Curriculum:
{curriculum_json}

Provide analysis on:
1. Prerequisite ordering - are courses in the right sequence?
2. Workload balance - are credits evenly distributed across semesters?
3. Skill coverage - are there any gaps in the learning path?
4. Industry readiness - suggestions to improve industry alignment.

Return ONLY valid JSON like this:

{{
  "optimization": {{
    "overall_score": 85,
    "prerequisite_analysis": {{
      "score": 90,
      "suggestions": ["Move X before Y", "Add prerequisite Z"]
    }},
    "workload_balance": {{
      "score": 80,
      "suggestions": ["Semester 2 is overloaded", "Balance credits"]
    }},
    "skill_coverage": {{
      "score": 85,
      "gaps": ["Missing topic X", "Consider adding Y"],
      "suggestions": ["Add a course on Z"]
    }},
    "industry_readiness": {{
      "score": 88,
      "suggestions": ["Add more hands-on projects", "Include industry tools"]
    }}
  }}
}}
"""

# ---------------------------
# AI Provider: Granite (Ollama)
# ---------------------------

def call_granite(prompt):
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False
            },
            timeout=180
        )

        if response.status_code != 200:
            raise Exception(f"Ollama API error (status {response.status_code})")

        result = response.json()
        return result.get("response", "")

    except requests.exceptions.Timeout:
        raise Exception("Ollama request timed out")
    except Exception as e:
        raise Exception(f"Granite Error: {str(e)}")

# ---------------------------
# AI Provider: Gemini
# ---------------------------

def call_gemini(prompt):
    if not GEMINI_AVAILABLE or not GEMINI_API_KEY:
        raise Exception("Gemini API key not configured. Set GEMINI_API_KEY environment variable.")
    try:
        model = genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        raise Exception(f"Gemini Error: {str(e)}")

# ---------------------------
# Utility: Call AI (routes to provider)
# ---------------------------

def call_ai(prompt, provider="granite"):
    if provider == "gemini":
        return call_gemini(prompt)
    else:
        return call_granite(prompt)

# ---------------------------
# Utility: Extract JSON from AI response
# ---------------------------

def extract_json(text):
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        json_str = text[start:end]
        return json.loads(json_str)
    except Exception:
        raise Exception("Failed to parse AI JSON response. Please try again.")

# ---------------------------
# API: Generate Curriculum (with Learning Outcomes)
# ---------------------------

@app.post("/api/generate-curriculum")
async def generate_curriculum(req: CurriculumRequest):
    try:
        prompt = build_curriculum_prompt(
            req.skill, req.level, req.semesters,
            req.weekly_hours, req.industry_focus
        )
        ai_response = call_ai(prompt, req.ai_provider)
        structured_data = extract_json(ai_response)
        return JSONResponse(content=structured_data)

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

# ---------------------------
# API: Topic Recommendations (Hugging Face)
# ---------------------------

@app.post("/api/topic-recommendations")
async def topic_recommendations(req: TopicRequest):
    try:
        skill = req.skill.strip()
        count = req.count or 10

        # If HF is available, use semantic similarity
        if HF_AVAILABLE and HF_MODEL is not None:
            # Build a flat list of all topics with their categories
            all_topics = []
            all_categories = []
            for category, topics in TOPIC_KNOWLEDGE_BASE.items():
                for topic in topics:
                    all_topics.append(topic)
                    all_categories.append(category)

            # Encode the skill and all topics
            skill_embedding = HF_MODEL.encode(skill, convert_to_tensor=True)
            topic_embeddings = HF_MODEL.encode(all_topics, convert_to_tensor=True)

            # Compute cosine similarities
            similarities = util.cos_sim(skill_embedding, topic_embeddings)[0]

            # Get top-N results
            top_indices = similarities.argsort(descending=True)[:count]
            recommendations = []
            for idx in top_indices:
                idx = int(idx)
                recommendations.append({
                    "topic": all_topics[idx],
                    "category": all_categories[idx],
                    "relevance_score": round(float(similarities[idx].item()) * 100, 1)
                })

            return JSONResponse(content={
                "skill": skill,
                "method": "huggingface_semantic_similarity",
                "recommendations": recommendations
            })

        else:
            # Fallback: keyword matching
            recommendations = []
            skill_lower = skill.lower()
            for category, topics_list in list(TOPIC_KNOWLEDGE_BASE.items()):
                if skill_lower in str(category).lower():
                    # Cast and slice explicitly
                    active_topics = list(topics_list)
                    for topic in active_topics[:count]:
                        recommendations.append({
                            "topic": str(topic),
                            "category": str(category),
                            "relevance_score": 85.0
                        })

            if not recommendations:
                # Return from the first category as general suggestions
                first_cat = list(TOPIC_KNOWLEDGE_BASE.keys())[0]
                topics_to_rec = TOPIC_KNOWLEDGE_BASE[first_cat]
                for topic in topics_to_rec[:count]:
                    recommendations.append({
                        "topic": topic,
                        "category": first_cat,
                        "relevance_score": 50.0
                    })

            return JSONResponse(content={
                "skill": skill,
                "method": "keyword_matching",
                "recommendations": list(recommendations[:count])
            })

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

# ---------------------------
# API: Academic Optimization
# ---------------------------

@app.post("/api/academic-optimization")
async def academic_optimization(req: OptimizationRequest):
    try:
        prompt = build_optimization_prompt({"semesters": req.semesters})
        ai_response = call_ai(prompt, "granite")
        structured_data = extract_json(ai_response)
        return JSONResponse(content=structured_data)

    except Exception as e:
        # Fallback: provide rule-based optimization
        try:
            semesters = req.semesters
            total_courses = sum(len(s.get("courses", [])) for s in semesters)
            avg_courses = total_courses / len(semesters) if semesters else 0

            suggestions = []
            for sem in semesters:
                num_courses = len(sem.get("courses", []))
                if num_courses > 4:
                    suggestions.append(f"Semester {sem.get('semester', '?')} has {num_courses} courses — consider reducing to 3-4.")
                elif num_courses < 3:
                    suggestions.append(f"Semester {sem.get('semester', '?')} has only {num_courses} courses — consider adding more.")

            return JSONResponse(content={
                "optimization": {
                    "overall_score": min(95, max(60, int(85 - abs(float(avg_courses) - 3.5) * 10))),
                    "prerequisite_analysis": {
                        "score": 80,
                        "suggestions": ["Ensure foundational courses appear in earlier semesters"]
                    },
                    "workload_balance": {
                        "score": min(95, max(60, int(90 - abs(float(avg_courses) - 3.5) * 15))),
                        "suggestions": suggestions if suggestions else ["Workload appears well-balanced"]
                    },
                    "skill_coverage": {
                        "score": 82,
                        "gaps": [],
                        "suggestions": ["Consider adding hands-on lab components"]
                    },
                    "industry_readiness": {
                        "score": 78,
                        "suggestions": ["Add industry case studies", "Include capstone with real-world datasets"]
                    }
                }
            })
        except Exception as e2:
            return JSONResponse(content={"error": str(e2)}, status_code=500)

# ---------------------------
# API: Download PDF (with Learning Outcomes)
# ---------------------------

@app.post("/api/download-pdf")
async def download_pdf(request: Request):
    try:
        data = await request.json()

        doc = SimpleDocTemplate(PDF_FILENAME, pagesize=A4)
        elements = []
        styles = getSampleStyleSheet()

        # Title
        elements.append(Paragraph("<b>CurricuForge — Curriculum Plan</b>", styles["Title"]))
        elements.append(Spacer(1, 0.5 * inch))

        for semester in data["semesters"]:
            sem_title = f"Semester {semester['semester']}"
            elements.append(Paragraph(f"<b>{sem_title}</b>", styles["Heading2"]))
            elements.append(Spacer(1, 0.2 * inch))

            table_data = [["Course Name", "Credits", "Topics"]]

            for course in semester["courses"]:
                topics = ", ".join(course.get("topics", []))
                table_data.append([
                    course["course_name"],
                    str(course["credits"]),
                    Paragraph(topics, styles["Normal"])
                ])

            table = Table(table_data, colWidths=[2*inch, 0.8*inch, 3.2*inch])
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4338ca")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f5f3ff"), colors.white]),
            ]))

            elements.append(table)
            elements.append(Spacer(1, 0.15 * inch))

            # Learning Outcomes section
            for course in semester["courses"]:
                outcomes = course.get("learning_outcomes", [])
                if outcomes:
                    elements.append(Paragraph(f"<b>{course['course_name']} — Learning Outcomes:</b>", styles["Normal"]))
                    for outcome in outcomes:
                        elements.append(Paragraph(f"• {outcome}", styles["Normal"]))
                    elements.append(Spacer(1, 0.15 * inch))

            elements.append(Spacer(1, 0.3 * inch))

        doc.build(elements)
        return FileResponse(PDF_FILENAME, filename="curricuforge_curriculum.pdf", media_type="application/pdf")

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

# ---------------------------
# Route: Serve Frontend
# ---------------------------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# ---------------------------
# Main Entry
# ---------------------------

if __name__ == "__main__":
    # Get port from environment or default to 8000
    host_port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=host_port, reload=True)