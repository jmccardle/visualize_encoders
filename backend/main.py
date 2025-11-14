"""
FastAPI application for encoder model demos.

Provides REST API for:
- Encode: Text → Vector embeddings
- Compare: Text pair → Similarity score
- Classify: Text → Label probabilities (zero-shot)
- Extract: Text → Labeled tokens/spans
- Batch: CSV upload → Performance metrics
"""
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import pandas as pd
from typing import List
import io

from models import list_available_models, get_loaded_models, unload_model
from schemas import (
    EncodeRequest, EncodeResponse,
    CompareRequest, CompareResponse,
    ClassifyRequest, ClassifyResponse,
    ExtractRequest, ExtractResponse,
    ModelListResponse
)
from capabilities.encode import encode_text, encode_batch
from capabilities.compare import compare_texts, compare_batch
from capabilities.classify import classify_text, classify_batch
from capabilities.extract import extract_entities, extract_batch


# ============================================================================
# FastAPI App Setup
# ============================================================================

app = FastAPI(
    title="Encoder Model Playground",
    description="Interactive demos for encoder-only NLP models",
    version="1.0.0",
    docs_url="/api/docs",  # Swagger UI
    redoc_url="/api/redoc"  # ReDoc
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Model Management Endpoints
# ============================================================================

@app.get("/api/models", response_model=ModelListResponse)
async def get_models():
    """List all available models with their capabilities"""
    models = list_available_models()
    return ModelListResponse(models=models)


@app.get("/api/models/loaded")
async def get_loaded():
    """Get list of currently loaded models"""
    return {"loaded_models": get_loaded_models()}


@app.post("/api/models/{model_name}/unload")
async def unload(model_name: str):
    """Unload a model from memory"""
    success = unload_model(model_name)
    if success:
        return {"message": f"Unloaded {model_name}"}
    else:
        return {"message": f"{model_name} was not loaded"}


# ============================================================================
# Core Capability Endpoints
# ============================================================================

@app.post("/api/encode", response_model=EncodeResponse)
async def encode(request: EncodeRequest):
    """
    Encode text into a dense vector embedding.

    Uses bi-encoder models (sentence-transformers).
    Returns embedding vector, tokenization, and timing.
    """
    try:
        return encode_text(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/compare", response_model=CompareResponse)
async def compare(request: CompareRequest):
    """
    Compare two texts using a cross-encoder.

    Processes both texts jointly for maximum accuracy.
    Returns similarity score [0, 1] and timing.
    """
    try:
        return compare_texts(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/classify", response_model=ClassifyResponse)
async def classify(request: ClassifyRequest):
    """
    Zero-shot classification using NLI cross-encoder.

    Transforms classification into entailment problem.
    Works with arbitrary labels - no training required!
    """
    try:
        return classify_text(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/extract", response_model=ExtractResponse)
async def extract(request: ExtractRequest):
    """
    Extract named entities or labeled spans from text.

    Supports multiple tagging schemes: BIO, binary, BIOES (future), nested (future).
    Returns entity spans and token-level labels.
    """
    try:
        return extract_entities(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Batch Processing Endpoints
# ============================================================================

@app.post("/api/batch/encode")
async def batch_encode(file: UploadFile = File(...), model_name: str = "all-MiniLM-L6-v2"):
    """
    Batch encode texts from CSV file.

    CSV should have a 'text' column.
    Returns performance metrics (throughput, avg time, etc.)
    """
    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))

        if 'text' not in df.columns:
            raise HTTPException(status_code=400, detail="CSV must have 'text' column")

        texts = df['text'].tolist()
        result = encode_batch(texts, model_name)

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/batch/compare")
async def batch_compare(file: UploadFile = File(...), model_name: str = "cross-encoder/nli-deberta-v3-base"):
    """
    Batch compare text pairs from CSV file.

    CSV should have 'text_a' and 'text_b' columns.
    Returns performance metrics.
    """
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))

        if 'text_a' not in df.columns or 'text_b' not in df.columns:
            raise HTTPException(status_code=400, detail="CSV must have 'text_a' and 'text_b' columns")

        pairs = list(zip(df['text_a'].tolist(), df['text_b'].tolist()))
        result = compare_batch(pairs, model_name)

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/batch/classify")
async def batch_classify(
    file: UploadFile = File(...),
    model_name: str = "cross-encoder/nli-deberta-v3-base",
    labels: str = "positive,negative,neutral"  # Comma-separated
):
    """
    Batch classify texts from CSV file.

    CSV should have 'text' column.
    Labels provided as comma-separated string.
    Returns performance metrics and predictions.
    """
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))

        if 'text' not in df.columns:
            raise HTTPException(status_code=400, detail="CSV must have 'text' column")

        texts = df['text'].tolist()
        label_list = [l.strip() for l in labels.split(',')]

        result = classify_batch(texts, label_list, model_name)

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/batch/extract")
async def batch_extract(
    file: UploadFile = File(...),
    model_name: str = "dslim/bert-base-NER",
    tagging_scheme: str = "BIO"
):
    """
    Batch extract entities from CSV file.

    CSV should have 'text' column.
    Returns performance metrics and entity counts.
    """
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))

        if 'text' not in df.columns:
            raise HTTPException(status_code=400, detail="CSV must have 'text' column")

        texts = df['text'].tolist()
        result = extract_batch(texts, model_name, tagging_scheme)

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Frontend Serving
# ============================================================================

# Serve static files (frontend)
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/")
async def root():
    """Serve the main frontend page"""
    return FileResponse("frontend/index.html")


# ============================================================================
# Health Check
# ============================================================================

@app.get("/api/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "loaded_models": get_loaded_models()
    }


if __name__ == "__main__":
    import uvicorn
    print("Starting Encoder Model Playground...")
    print("API docs: http://localhost:9400/api/docs")
    print("Frontend: http://localhost:9400/")
    uvicorn.run(app, host="0.0.0.0", port=9400)
