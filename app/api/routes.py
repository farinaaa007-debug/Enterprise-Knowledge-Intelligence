from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from fastapi.responses import HTMLResponse
from pathlib import Path
import shutil

from app.ingestion.loader import load_document
from app.retrieval.search import (
    search_documents,
    index_document,
)
from app.retrieval.qa import answer_question


router = APIRouter()

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

conversation_memory = []


@router.get("/health")
def health_check():
    return {"status": "healthy"}


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    allowed_roles: str = Form(
        "employee,manager,admin"
    ),
):
    allowed = [
        ".pdf",
        ".docx",
        ".txt",
        ".html",
        ".htm",
        ".csv",
    ]

    extension = Path(file.filename).suffix.lower()

    if extension not in allowed:
        raise HTTPException(
            status_code=400,
            detail=(
                "Only PDF, DOCX, TXT, HTML and CSV "
                "files are supported."
            ),
        )

    file_path = UPLOAD_DIR / Path(file.filename).name

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        text = load_document(file_path)

        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="The uploaded document contains no readable text.",
            )

        roles = [
            role.strip().lower()
            for role in allowed_roles.split(",")
            if role.strip()
        ]

        valid_roles = {
            "employee",
            "manager",
            "admin",
        }

        roles = [
            role for role in roles
            if role in valid_roles
        ] or ["employee", "manager", "admin"]

        chunks = index_document(
            file_path,
            text,
            roles,
        )

        return {
            "filename": file_path.name,
            "message": "Document uploaded and indexed successfully",
            "text_preview": text[:1000],
            "characters": len(text),
            "chunks_indexed": chunks,
            "allowed_roles": roles,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {error}",
        )


@router.get("/search")
def search(
    query: str,
    role: str = "employee",
):
    if not query.strip():
        raise HTTPException(
            status_code=400,
            detail="Search query cannot be empty.",
        )

    if role not in ["employee", "manager", "admin"]:
        raise HTTPException(
            status_code=403,
            detail="Invalid user role.",
        )

    results = search_documents(
        query,
        role=role,
        top_k=5,
    )

    return {
        "query": query,
        "role": role,
        "results": results,
        "count": len(results),
    }


@router.get("/ask")
def ask_question(
    question: str,
    role: str = "employee",
):
    if not question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    if role not in ["employee", "manager", "admin"]:
        raise HTTPException(
            status_code=403,
            detail="Invalid user role.",
        )

    result = answer_question(
        question,
        role=role,
    )

    conversation_memory.append({
        "question": question,
        "role": role,
        "answer": result.get("answer", ""),
        "confidence": result.get("confidence", 0),
    })

    return {
        "question": question,
        "role": role,
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "confidence": result.get("confidence", 0),
        "multi_document": result.get(
            "multi_document",
            False,
        ),
        "conversation_memory": len(
            conversation_memory
        ),
    }


@router.get("/history")
def get_history():
    return {
        "conversation": conversation_memory,
        "count": len(conversation_memory),
    }


@router.get("/documents")
def documents():
    files = []

    for file in UPLOAD_DIR.iterdir():
        if file.is_file():
            files.append({
                "filename": file.name,
                "size": file.stat().st_size,
            })

    return {
        "documents": files,
        "count": len(files),
    }


@router.get("/analytics")
def analytics():
    total_documents = len([
        f for f in UPLOAD_DIR.iterdir()
        if f.is_file()
    ])

    return {
        "documents": total_documents,
        "questions": len(conversation_memory),
        "status": "healthy",
        "supported_formats": [
            "PDF",
            "DOCX",
            "HTML",
            "CSV",
            "TXT",
        ],
    }


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    document_count = len([
        f for f in UPLOAD_DIR.iterdir()
        if f.is_file()
    ])

    history_count = len(conversation_memory)

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Enterprise Knowledge Intelligence</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 0;
                padding: 40px;
                background: #f4f6f8;
                color: #172033;
            }}
            .container {{
                max-width: 1050px;
                margin: auto;
            }}
            h1 {{
                margin-bottom: 5px;
            }}
            .subtitle {{
                color: #64748b;
                margin-bottom: 30px;
            }}
            .cards {{
                display: flex;
                gap: 18px;
                flex-wrap: wrap;
            }}
            .card {{
                background: white;
                padding: 25px;
                flex: 1;
                min-width: 200px;
                border-radius: 14px;
                box-shadow: 0 3px 12px #d9dee7;
            }}
            .number {{
                font-size: 34px;
                font-weight: bold;
                margin-top: 10px;
            }}
            .healthy {{
                color: green;
            }}
            .panel {{
                margin-top: 25px;
                background: white;
                padding: 25px;
                border-radius: 14px;
                box-shadow: 0 3px 12px #d9dee7;
            }}
            code {{
                display: block;
                padding: 9px;
                margin: 7px 0;
                background: #f1f5f9;
                border-radius: 6px;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Enterprise Knowledge Intelligence</h1>
            <div class="subtitle">
                Document-based RAG Knowledge Platform
            </div>

            <div class="cards">
                <div class="card">
                    <h3>Documents</h3>
                    <div class="number">{document_count}</div>
                </div>

                <div class="card">
                    <h3>Questions Asked</h3>
                    <div class="number">{history_count}</div>
                </div>

                <div class="card">
                    <h3>API Status</h3>
                    <div class="number healthy">✓</div>
                    <div class="healthy">Healthy</div>
                </div>
            </div>

            <div class="panel">
                <h2>RAG Features</h2>
                <p>✓ Multi-format ingestion</p>
                <p>✓ Chunking and indexing</p>
                <p>✓ Hybrid keyword + local vector retrieval</p>
                <p>✓ Reranking</p>
                <p>✓ Role-based document access</p>
                <p>✓ Source citations and confidence</p>
                <p>✓ Multi-document evidence</p>
                <p>✓ Conversation memory</p>
            </div>

            <div class="panel">
                <h2>API Endpoints</h2>
                <code>POST /api/upload</code>
                <code>GET /api/search</code>
                <code>GET /api/ask</code>
                <code>GET /api/history</code>
                <code>GET /api/documents</code>
                <code>GET /api/analytics</code>
                <code>GET /api/health</code>
            </div>
        </div>
    </body>
    </html>
    """
