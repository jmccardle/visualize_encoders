# Encoder-Only NLP Model Playground

Interactive demos for encoder-only transformer models: bi-encoders, cross-encoders, zero-shot classification, and token classification.

## Overview

This project provides a clean, educational interface for exploring encoder-only NLP capabilities:

- **Encode**: Convert text to dense vector embeddings (bi-encoders)
- **Compare**: Measure semantic similarity between text pairs (cross-encoders)
- **Classify**: Zero-shot classification using NLI (no training required!)
- **Extract**: Named entity recognition and token classification
- **Batch**: Performance testing with CSV uploads

### Architecture

- **Backend**: FastAPI with lazy model loading
- **Frontend**: Vanilla HTML/CSS/JavaScript (no frameworks)
- **Models**: 4 encoder models from HuggingFace
  - `all-MiniLM-L6-v2` (22M params, fast bi-encoder)
  - `cross-encoder/nli-deberta-v3-base` (86M params, accurate cross-encoder)
  - `dslim/bert-base-NER` (110M params, NER model)
  - `ModernBERT-base` (149M params, 8K context, latest architecture)

## Setup

### 1. Install Dependencies

```bash
# Activate virtual environment (already created)
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 2. Start the Server

```bash
cd backend
python main.py
```

The server will start on `http://localhost:9400`

### 3. Open the UI

Navigate to: `http://localhost:9400/`

Or view API docs at: `http://localhost:9400/api/docs`

## Usage

### Web Interface

The UI has 5 tabs corresponding to different capabilities:

#### 1. Encode
- Input: Single text
- Output: 384-dim or 768-dim embedding vector
- Shows: Tokenization, embedding preview, inference time

#### 2. Compare
- Input: Two texts
- Output: Similarity score (0-1)
- Shows: Combined tokenization, similarity bar chart

#### 3. Classify
- Input: Text + custom labels (comma-separated)
- Output: Probability distribution over labels
- Features: Zero-shot (no training!), customizable hypothesis template

#### 4. Extract
- Input: Text
- Output: Named entities with labels (PER, ORG, LOC, MISC)
- Features: Multiple tagging schemes (BIO, binary)
- Shows: Color-coded entity visualization

#### 5. Batch
- Input: CSV file upload
- Output: Performance metrics (throughput, avg time)
- Purpose: Demonstrate batch processing speed

### API Endpoints

All endpoints follow the pattern: `{result, intermediate, metadata}`

**Encode**:
```bash
curl -X POST http://localhost:9400/api/encode \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello world", "model_name": "all-MiniLM-L6-v2"}'
```

**Compare**:
```bash
curl -X POST http://localhost:9400/api/compare \
  -H "Content-Type: application/json" \
  -d '{"text_a": "dog", "text_b": "puppy", "model_name": "cross-encoder/nli-deberta-v3-base"}'
```

**Classify**:
```bash
curl -X POST http://localhost:9400/api/classify \
  -H "Content-Type: application/json" \
  -d '{
    "text": "I love this product!",
    "labels": ["positive", "negative", "neutral"],
    "model_name": "cross-encoder/nli-deberta-v3-base"
  }'
```

**Extract**:
```bash
curl -X POST http://localhost:9400/api/extract \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Apple Inc. was founded by Steve Jobs in California.",
    "model_name": "dslim/bert-base-NER",
    "tagging_scheme": "BIO"
  }'
```

### Batch Processing

Example CSV files are provided in `data/examples/`:

- `encode_example.csv`: 10 texts for encoding
- `compare_example.csv`: 10 text pairs for comparison
- `classify_example.csv`: 10 texts for classification
- `extract_example.csv`: 10 texts with entities

Upload via the Batch tab or use the API:

```bash
curl -X POST "http://localhost:9400/api/batch/encode?model_name=all-MiniLM-L6-v2" \
  -F "file=@data/examples/encode_example.csv"
```

## Extensibility

### Adding New Tagging Schemes

The extract capability is designed for extension. To add BIOES or nested tagging:

1. Create a new class inheriting from `TaggingScheme` in `backend/capabilities/extract.py`
2. Implement `convert_from_bio()` and `extract_spans()` methods
3. Register in `TAGGING_SCHEMES` dict
4. Add option to frontend dropdown

Example:
```python
class BIOESScheme(TaggingScheme):
    def convert_from_bio(self, bio_tags):
        # Convert BIO to BIOES format
        pass

    def extract_spans(self, token_labels, text):
        # Extract spans using BIOES logic
        pass

# Register
TAGGING_SCHEMES["BIOES"] = BIOESScheme()
```

### Adding New Models

To add a model:

1. Add to `MODEL_REGISTRY` in `backend/models.py`:
```python
"model-name": {
    "type": "bi-encoder",  # or "cross-encoder", "token-classifier"
    "capabilities": ["encode"],
    "params": "50M",
    "max_seq_length": 512,
    "embedding_dim": 384,
    "description": "Model description",
    "loader": lambda: SentenceTransformer('model-name')
}
```

2. Add to frontend dropdowns in `frontend/index.html`

## Performance Notes

### Model Loading
- Models load on first use (lazy loading)
- First request is slower due to download/loading
- Subsequent requests use cached model
- Check loaded models at `/api/models/loaded`

### Inference Speed (approximate, on CPU)
- **all-MiniLM-L6-v2**: ~20-50ms per text
- **cross-encoder/nli-deberta-v3-base**: ~50-100ms per pair
- **dslim/bert-base-NER**: ~30-80ms per text
- **ModernBERT-base**: ~80-150ms per text

Batch processing improves throughput significantly.

### Memory Usage
- Each model: 100-600MB RAM
- All 4 models loaded: ~1.5GB RAM
- GPU usage: Automatic if CUDA available

## Design Philosophy

This project follows these principles:

1. **Transparency**: All intermediate representations exposed
2. **Extensibility**: Clean abstractions for adding capabilities
3. **Educational**: Code readability over cleverness
4. **Minimal**: No unnecessary frameworks or dependencies
5. **Honest**: Real-time performance, no pre-caching

## Project Structure

```
visualize_encoders/
├── backend/
│   ├── main.py              # FastAPI app, endpoints
│   ├── models.py            # Model registry, lazy loading
│   ├── schemas.py           # Pydantic request/response models
│   ├── utils.py             # Timing, helpers
│   └── capabilities/
│       ├── encode.py        # Bi-encoder embedding
│       ├── compare.py       # Cross-encoder similarity
│       ├── classify.py      # Zero-shot classification
│       └── extract.py       # Token classification (extensible)
├── frontend/
│   ├── index.html           # UI layout
│   ├── app.js               # API client, interactions
│   └── style.css            # Minimal styling
├── data/examples/           # Example CSV files
└── requirements.txt
```

## Troubleshooting

**Models not loading?**
- First download takes time (1-5 minutes depending on model)
- Check console for download progress
- Ensure internet connection

**Out of memory?**
- Unload models via `/api/models/{name}/unload`
- Use smaller batch sizes
- Use smaller models (all-MiniLM-L6-v2)

**CORS errors?**
- Ensure server is running on port 9400
- Check CORS middleware in `backend/main.py`

**Slow inference?**
- First request includes model loading
- Use batch endpoints for multiple items
- GPU acceleration automatic if available

## Future Extensions

Planned features for research bridge:

- **BIOES tagging scheme**: More precise span boundaries
- **Nested/overlapping entities**: Multiple labels per token
- **Attention visualization**: Heatmaps showing token interactions
- **More models**: RoBERTa, DistilBERT variants
- **Coreference resolution**: Link pronouns to entities
- **Semantic search**: Full document retrieval demo

## License

Educational project - use freely for learning and teaching.
