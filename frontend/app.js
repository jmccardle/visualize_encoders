// API client and UI logic for encoder playground

const API_BASE = 'http://localhost:9400/api';

// ============================================================================
// Tab Management
// ============================================================================

document.querySelectorAll('.tab-button').forEach(button => {
    button.addEventListener('click', () => {
        const tabName = button.dataset.tab;
        switchTab(tabName);
    });
});

function switchTab(tabName) {
    // Update buttons
    document.querySelectorAll('.tab-button').forEach(btn => {
        btn.classList.remove('active');
    });
    document.querySelector(`[data-tab="${tabName}"]`).classList.add('active');

    // Update content
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    document.getElementById(`${tabName}-tab`).classList.add('active');
}

// ============================================================================
// Model Info
// ============================================================================

async function loadModelInfo() {
    try {
        const response = await fetch(`${API_BASE}/models`);
        const data = await response.json();

        const modelList = document.getElementById('modelList');
        modelList.innerHTML = data.models.map(model => `
            <div class="model-item">
                <div class="model-name">${model.name}</div>
                <div class="model-details">
                    ${model.params} | ${model.type} | ${model.capabilities.join(', ')} | max ${model.max_seq_length} tokens
                </div>
            </div>
        `).join('');

        updateLoadedModels();
    } catch (error) {
        document.getElementById('modelList').innerHTML = `<span class="error">Error loading models: ${error.message}</span>`;
    }
}

async function updateLoadedModels() {
    try {
        const response = await fetch(`${API_BASE}/models/loaded`);
        const data = await response.json();

        const loadedDiv = document.getElementById('loadedModels');
        if (data.loaded_models.length > 0) {
            loadedDiv.innerHTML = `<strong>Loaded in memory:</strong> ${data.loaded_models.join(', ')}`;
        } else {
            loadedDiv.innerHTML = '<em>No models loaded yet</em>';
        }
    } catch (error) {
        console.error('Error updating loaded models:', error);
    }
}

// ============================================================================
// Tokenize (Tokens Tab)
// ============================================================================

let tokensVisualizer = null;

async function runTokenize() {
    const resultDiv = document.getElementById('tokens-result');
    const text = document.getElementById('tokens-text').value;
    const modelName = document.getElementById('tokens-model').value;

    if (!text.trim()) {
        resultDiv.innerHTML = '<span class="error">Please enter text</span>';
        return;
    }

    resultDiv.className = 'result loading';
    resultDiv.innerHTML = 'Tokenizing...';

    try {
        const response = await fetch(`${API_BASE}/encode`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                text: text,
                model_name: modelName,
                return_tokens: true
            })
        });

        const data = await response.json();
        resultDiv.className = 'result';

        // Build token array with dummy labels for visualizer
        const tokens = data.intermediate.tokens.map((token, i) => ({
            token: token,
            label: 'O',
            position: i,
            confidence: 1.0
        }));

        resultDiv.innerHTML = `
            <h4>Token Visualization</h4>
            <div id="tokens-viz-container"></div>

            <div class="metadata">
                <span class="metadata-item"><span class="metric">${data.metadata.sequence_length}</span> tokens</span>
                <span class="metadata-item"><span class="metric">${data.metadata.inference_time_ms.toFixed(2)}ms</span> tokenization time</span>
                <span class="metadata-item"><span class="metric">${data.metadata.tokenizer_type}</span> tokenizer</span>
                <span class="metadata-item"><span class="metric">${data.metadata.model_params}</span> parameters</span>
            </div>
        `;

        // Initialize visualizer in Mode 1 (tokens)
        tokensVisualizer = new TokenVisualizer('tokens-viz-container');
        tokensVisualizer.setData(tokens, []);
        tokensVisualizer.setMode('tokens');

        updateLoadedModels();
    } catch (error) {
        resultDiv.className = 'result error';
        resultDiv.innerHTML = `Error: ${error.message}`;
    }
}

// ============================================================================
// Encode
// ============================================================================

async function runEncode() {
    const resultDiv = document.getElementById('encode-result');
    const text = document.getElementById('encode-text').value;
    const modelName = document.getElementById('encode-model').value;

    if (!text.trim()) {
        resultDiv.innerHTML = '<span class="error">Please enter text</span>';
        return;
    }

    resultDiv.className = 'result loading';
    resultDiv.innerHTML = 'Encoding...';

    try {
        const response = await fetch(`${API_BASE}/encode`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                text: text,
                model_name: modelName,
                return_tokens: true
            })
        });

        const data = await response.json();
        resultDiv.className = 'result';

        // Display results
        const embedding = data.result.embedding;
        const embeddingPreview = embedding.slice(0, 10).map(v => v.toFixed(4)).join(', ');

        resultDiv.innerHTML = `
            <h4>Embedding Vector</h4>
            <p><strong>Dimension:</strong> ${data.result.embedding_dim}</p>
            <p><strong>Norm:</strong> ${data.result.norm.toFixed(4)}</p>
            <p><strong>First 10 values:</strong> [${embeddingPreview}, ...]</p>

            <h4>Tokenization</h4>
            <p><strong>Tokens (${data.intermediate.tokens.length}):</strong></p>
            <pre>${data.intermediate.tokens.join(' ')}</pre>

            <div class="metadata">
                <span class="metadata-item"><span class="metric">${data.metadata.inference_time_ms.toFixed(2)}ms</span> inference time</span>
                <span class="metadata-item"><span class="metric">${data.metadata.tokenizer_type}</span> tokenizer</span>
                <span class="metadata-item"><span class="metric">${data.metadata.model_params}</span> parameters</span>
                <span class="metadata-item"><span class="metric">${data.metadata.sequence_length}</span> tokens</span>
            </div>
        `;

        updateLoadedModels();
    } catch (error) {
        resultDiv.className = 'result error';
        resultDiv.innerHTML = `Error: ${error.message}`;
    }
}

// ============================================================================
// Compare
// ============================================================================

async function runCompare() {
    const resultDiv = document.getElementById('compare-result');
    const textA = document.getElementById('compare-text-a').value;
    const textB = document.getElementById('compare-text-b').value;
    const modelName = document.getElementById('compare-model').value;

    if (!textA.trim() || !textB.trim()) {
        resultDiv.innerHTML = '<span class="error">Please enter both texts</span>';
        return;
    }

    resultDiv.className = 'result loading';
    resultDiv.innerHTML = 'Comparing...';

    try {
        const response = await fetch(`${API_BASE}/compare`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                text_a: textA,
                text_b: textB,
                model_name: modelName
            })
        });

        const data = await response.json();
        resultDiv.className = 'result';

        const score = data.result.similarity_score;
        const scorePercent = (score * 100).toFixed(1);

        resultDiv.innerHTML = `
            <h4>Similarity Score</h4>
            <div class="predictions">
                <div class="prediction-item">
                    <div class="prediction-label">${data.result.label}</div>
                    <div class="prediction-bar">
                        <div class="prediction-fill" style="width: ${scorePercent}%"></div>
                        <div class="prediction-score">${scorePercent}%</div>
                    </div>
                </div>
            </div>

            <h4>Combined Input</h4>
            <pre>${data.intermediate.tokens.join(' ')}</pre>

            <div class="metadata">
                <span class="metadata-item"><span class="metric">${data.metadata.inference_time_ms.toFixed(2)}ms</span> inference time</span>
                <span class="metadata-item"><span class="metric">${data.metadata.tokenizer_type}</span> tokenizer</span>
                <span class="metadata-item"><span class="metric">${data.metadata.model_params}</span> parameters</span>
                <span class="metadata-item"><span class="metric">${data.metadata.sequence_length}</span> tokens</span>
            </div>
        `;

        updateLoadedModels();
    } catch (error) {
        resultDiv.className = 'result error';
        resultDiv.innerHTML = `Error: ${error.message}`;
    }
}

// ============================================================================
// Classify
// ============================================================================

async function runClassify() {
    const resultDiv = document.getElementById('classify-result');
    const text = document.getElementById('classify-text').value;
    const labelsInput = document.getElementById('classify-labels').value;
    const template = document.getElementById('classify-template').value;
    const modelName = document.getElementById('classify-model').value;

    if (!text.trim() || !labelsInput.trim()) {
        resultDiv.innerHTML = '<span class="error">Please enter text and labels</span>';
        return;
    }

    const labels = labelsInput.split(',').map(l => l.trim());

    resultDiv.className = 'result loading';
    resultDiv.innerHTML = 'Classifying...';

    try {
        const response = await fetch(`${API_BASE}/classify`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                text: text,
                labels: labels,
                model_name: modelName,
                hypothesis_template: template
            })
        });

        const data = await response.json();
        resultDiv.className = 'result';

        const predictions = data.result.predictions.map(p => `
            <div class="prediction-item">
                <div class="prediction-label">${p.label}</div>
                <div class="prediction-bar">
                    <div class="prediction-fill" style="width: ${(p.score * 100).toFixed(1)}%"></div>
                    <div class="prediction-score">${(p.score * 100).toFixed(1)}%</div>
                </div>
            </div>
        `).join('');

        resultDiv.innerHTML = `
            <h4>Zero-Shot Classification Results</h4>
            <p><strong>Top Prediction:</strong> ${data.result.top_label} (${(data.result.top_score * 100).toFixed(1)}%)</p>

            <div class="predictions">
                ${predictions}
            </div>

            <div class="metadata">
                <span class="metadata-item"><span class="metric">${data.metadata.inference_time_ms.toFixed(2)}ms</span> inference time</span>
                <span class="metadata-item"><span class="metric">${data.metadata.tokenizer_type}</span> tokenizer</span>
                <span class="metadata-item"><span class="metric">${data.metadata.model_params}</span> parameters</span>
                <span class="metadata-item"><span class="metric">${data.result.num_labels}</span> labels evaluated</span>
            </div>
        `;

        updateLoadedModels();
    } catch (error) {
        resultDiv.className = 'result error';
        resultDiv.innerHTML = `Error: ${error.message}`;
    }
}

// ============================================================================
// Extract
// ============================================================================

let extractVisualizer = null;

async function runExtract() {
    const resultDiv = document.getElementById('extract-result');
    const text = document.getElementById('extract-text').value;
    const modelName = document.getElementById('extract-model').value;
    const taggingScheme = document.getElementById('extract-scheme').value;

    if (!text.trim()) {
        resultDiv.innerHTML = '<span class="error">Please enter text</span>';
        return;
    }

    resultDiv.className = 'result loading';
    resultDiv.innerHTML = 'Extracting...';

    try {
        const response = await fetch(`${API_BASE}/extract`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                text: text,
                model_name: modelName,
                tagging_scheme: taggingScheme,
                return_spans: true
            })
        });

        const data = await response.json();
        resultDiv.className = 'result';

        // Entity table for mouseover interaction
        const entityDisplay = data.result.entities.map((ent, idx) =>
            `<span class="entity entity-${ent.label}" data-span-id="${idx}">
                ${ent.text}
                <span class="entity-label">${ent.label}</span>
            </span>`
        ).join(' ');

        // Build HTML with visualization modes
        resultDiv.innerHTML = `
            <h4>Token Visualization</h4>
            <div class="viz-controls">
                <button class="viz-mode-btn active" onclick="setExtractVizMode('tokens')">Mode 1: Tokens</button>
                <button class="viz-mode-btn" onclick="setExtractVizMode('labels')">Mode 2: Labels</button>
                <button class="viz-mode-btn" onclick="setExtractVizMode('spans')">Mode 3: Spans</button>
            </div>
            <div id="extract-viz-container"></div>

            <h4>Extracted Entities (${data.result.num_entities})</h4>
            <div class="entity-display">
                ${entityDisplay || '<em>No entities found</em>'}
            </div>

            <h4>Structured Output</h4>
            <pre>${JSON.stringify(data.result.entities, null, 2)}</pre>

            <div class="metadata">
                <span class="metadata-item"><span class="metric">${data.metadata.inference_time_ms.toFixed(2)}ms</span> inference time</span>
                <span class="metadata-item"><span class="metric">${data.metadata.tokenizer_type}</span> tokenizer</span>
                <span class="metadata-item"><span class="metric">${data.metadata.model_params}</span> parameters</span>
                <span class="metadata-item"><span class="metric">${taggingScheme}</span> tagging scheme</span>
            </div>
        `;

        // Initialize visualizer
        extractVisualizer = new TokenVisualizer('extract-viz-container');
        extractVisualizer.setData(data.result.tokens, data.result.entities);
        extractVisualizer.setMode('tokens');

        updateLoadedModels();
    } catch (error) {
        resultDiv.className = 'result error';
        resultDiv.innerHTML = `Error: ${error.message}`;
    }
}

function setExtractVizMode(mode) {
    if (!extractVisualizer) return;

    // Update button states
    document.querySelectorAll('.viz-mode-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    event.target.classList.add('active');

    // Update visualizer
    extractVisualizer.setMode(mode);
}

// ============================================================================
// Batch Processing
// ============================================================================

async function runBatch() {
    const resultDiv = document.getElementById('batch-result');
    const capability = document.getElementById('batch-capability').value;
    const modelName = document.getElementById('batch-model').value;
    const fileInput = document.getElementById('batch-file');

    if (!fileInput.files.length) {
        resultDiv.innerHTML = '<span class="error">Please select a CSV file</span>';
        return;
    }

    resultDiv.className = 'result loading';
    resultDiv.innerHTML = 'Processing batch...';

    try {
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);
        formData.append('model_name', modelName);

        // Add capability-specific params
        if (capability === 'classify') {
            const labels = prompt('Enter labels (comma-separated):', 'positive,negative,neutral');
            if (labels) formData.append('labels', labels);
        } else if (capability === 'extract') {
            formData.append('tagging_scheme', 'BIO');
        }

        const response = await fetch(`${API_BASE}/batch/${capability}?model_name=${modelName}`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        resultDiv.className = 'result';

        resultDiv.innerHTML = `
            <h4>Batch Processing Results</h4>
            <p><strong>Total Time:</strong> ${data.total_time_ms.toFixed(2)}ms (${(data.total_time_ms / 1000).toFixed(2)}s)</p>
            <p><strong>Average Time per Item:</strong> ${data.avg_time_ms.toFixed(2)}ms</p>
            <p><strong>Throughput:</strong> ${data.throughput_per_sec.toFixed(2)} items/second</p>
            <p><strong>Items Processed:</strong> ${data.num_texts || data.num_pairs || data.num_texts}</p>

            <h4>Full Results</h4>
            <pre>${JSON.stringify(data, null, 2)}</pre>
        `;

        updateLoadedModels();
    } catch (error) {
        resultDiv.className = 'result error';
        resultDiv.innerHTML = `Error: ${error.message}`;
    }
}

// ============================================================================
// Initialization
// ============================================================================

document.addEventListener('DOMContentLoaded', () => {
    loadModelInfo();
});
