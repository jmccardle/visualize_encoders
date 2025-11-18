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
// Encode - Token-Level Embeddings
// ============================================================================

// State for encode tab
const encodeState = {
    text1: null, // {tokens, tokenEmbeddings, selectedIdx, data}
    text2: null  // {tokens, tokenEmbeddings, selectedIdx, data}
};

async function runEncode(textNum) {
    const resultDiv = document.getElementById(`encode-result-${textNum}`);
    const text = document.getElementById(`encode-text-${textNum}`).value;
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

        // Store data in state
        const stateKey = `text${textNum}`;
        encodeState[stateKey] = {
            tokens: data.intermediate.tokens,
            tokenEmbeddings: data.result.token_embeddings,
            selectedIdx: 0,  // Auto-select [CLS] token (index 0)
            data: data
        };

        // Render the visualization
        renderEncodeResult(textNum);

        updateLoadedModels();
    } catch (error) {
        resultDiv.className = 'result error';
        resultDiv.innerHTML = `Error: ${error.message}`;
    }
}

function renderEncodeResult(textNum) {
    const stateKey = `text${textNum}`;
    const state = encodeState[stateKey];
    const resultDiv = document.getElementById(`encode-result-${textNum}`);
    const data = state.data;

    // Build token visualization with click handlers
    const tokensHtml = state.tokens.map((token, idx) => {
        const isSelected = idx === state.selectedIdx;
        const className = `token-clickable ${isSelected ? 'token-selected' : ''}`;
        return `<span class="${className}" data-text="${textNum}" data-idx="${idx}">${token}</span>`;
    }).join(' ');

    // Get selected token embedding
    const selectedEmbedding = state.tokenEmbeddings[state.selectedIdx];
    const embeddingPreview = selectedEmbedding.slice(0, 10).map(v => v.toFixed(4)).join(', ');
    const embeddingNorm = Math.sqrt(selectedEmbedding.reduce((sum, v) => sum + v * v, 0));

    resultDiv.innerHTML = `
        <h4>Token Visualization (click to select)</h4>
        <div class="token-viz-clickable">
            ${tokensHtml}
        </div>

        <h4>Selected Token: <code>${state.tokens[state.selectedIdx]}</code></h4>
        <p><strong>Token Embedding Dimension:</strong> ${selectedEmbedding.length}</p>
        <p><strong>Norm:</strong> ${embeddingNorm.toFixed(4)}</p>
        <p><strong>First 10 values:</strong> [${embeddingPreview}, ...]</p>

        <h4>Sentence Embedding (pooled)</h4>
        <p><strong>Dimension:</strong> ${data.result.embedding_dim}</p>
        <p><strong>Norm:</strong> ${data.result.norm.toFixed(4)}</p>

        <div class="metadata">
            <span class="metadata-item"><span class="metric">${data.metadata.inference_time_ms.toFixed(2)}ms</span> inference time</span>
            <span class="metadata-item"><span class="metric">${data.metadata.tokenizer_type}</span> tokenizer</span>
            <span class="metadata-item"><span class="metric">${data.metadata.model_params}</span> parameters</span>
            <span class="metadata-item"><span class="metric">${data.metadata.sequence_length}</span> tokens</span>
        </div>
    `;

    // Attach click handlers
    resultDiv.querySelectorAll('.token-clickable').forEach(span => {
        span.addEventListener('click', () => {
            const textNum = parseInt(span.dataset.text);
            const idx = parseInt(span.dataset.idx);
            selectToken(textNum, idx);
        });
    });

    // Update comparison section
    updateTokenComparison();
}

function selectToken(textNum, idx) {
    const stateKey = `text${textNum}`;
    encodeState[stateKey].selectedIdx = idx;
    renderEncodeResult(textNum);
}

function updateTokenComparison() {
    const comparisonDiv = document.getElementById('encode-comparison');

    // Check if both texts are encoded
    if (!encodeState.text1 || !encodeState.text2) {
        comparisonDiv.innerHTML = '<em>Encode both texts to compare token embeddings</em>';
        return;
    }

    const emb1 = encodeState.text1.tokenEmbeddings[encodeState.text1.selectedIdx];
    const emb2 = encodeState.text2.tokenEmbeddings[encodeState.text2.selectedIdx];
    const token1 = encodeState.text1.tokens[encodeState.text1.selectedIdx];
    const token2 = encodeState.text2.tokens[encodeState.text2.selectedIdx];

    // Calculate metrics
    const dotProduct = emb1.reduce((sum, v, i) => sum + v * emb2[i], 0);
    const norm1 = Math.sqrt(emb1.reduce((sum, v) => sum + v * v, 0));
    const norm2 = Math.sqrt(emb2.reduce((sum, v) => sum + v * v, 0));
    const cosineSimilarity = dotProduct / (norm1 * norm2);

    // L2 distance (Euclidean)
    const l2Distance = Math.sqrt(emb1.reduce((sum, v, i) => sum + Math.pow(v - emb2[i], 2), 0));

    comparisonDiv.className = 'result';
    comparisonDiv.innerHTML = `
        <h4>Comparing Tokens</h4>
        <p><strong>Token 1:</strong> <code>${token1}</code> (Text 1)</p>
        <p><strong>Token 2:</strong> <code>${token2}</code> (Text 2)</p>

        <div style="margin-top: 20px;">
            <h4>Similarity Metrics</h4>
            <p><strong>Cosine Similarity:</strong> <span class="metric">${cosineSimilarity.toFixed(4)}</span>
               <span style="color: #666;">(1.0 = identical, -1.0 = opposite)</span></p>
            <p><strong>Dot Product:</strong> <span class="metric">${dotProduct.toFixed(4)}</span></p>
            <p><strong>L2 Distance:</strong> <span class="metric">${l2Distance.toFixed(4)}</span>
               <span style="color: #666;">(0.0 = identical)</span></p>
        </div>

        <div style="margin-top: 15px; padding: 10px; background: #f5f5f5; border-radius: 4px;">
            <p style="margin: 0; color: #666; font-size: 0.9em;">
                💡 <strong>Tip:</strong> Compare [CLS] tokens to see sentence-level similarity,
                or compare the same word ("bank") in different contexts to see polysemy!
            </p>
        </div>
    `;
}

// ============================================================================
// Compare
// ============================================================================

let compareVisualizer = null;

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

        const outputType = data.result.output_type || 'nli';

        if (outputType === 'similarity') {
            // Similarity model output
            const simScore = data.result.similarity_score;
            const normScore = data.result.normalized_score;
            const label = data.result.label;

            resultDiv.innerHTML = `
                <h4>Semantic Similarity Score</h4>
                <p><strong>Similarity:</strong> <span style="font-size: 1.5em; font-weight: 600; color: #2E7D32;">${simScore.toFixed(2)}</span> / 5.0</p>
                <p><strong>Assessment:</strong> ${label}</p>

                <div class="predictions">
                    <div class="prediction-item">
                        <div class="prediction-label">Similarity</div>
                        <div class="prediction-bar">
                            <div class="prediction-fill" style="width: ${(normScore * 100).toFixed(1)}%; background: #4CAF50;"></div>
                            <div class="prediction-score">${(normScore * 100).toFixed(1)}%</div>
                        </div>
                    </div>
                </div>

                <div style="margin-top: 15px; padding: 10px; background: #f5f5f5; border-radius: 4px;">
                    <p style="margin: 0; color: #666; font-size: 0.9em;">
                        <strong>STS Benchmark Scale:</strong><br>
                        • <strong>5:</strong> Completely equivalent, same meaning<br>
                        • <strong>4:</strong> Mostly equivalent, minor differences<br>
                        • <strong>3:</strong> Roughly equivalent, some differences<br>
                        • <strong>2:</strong> Not equivalent, but share some details<br>
                        • <strong>1:</strong> Not equivalent, but on same topic<br>
                        • <strong>0:</strong> Completely different topics
                    </p>
                </div>

                <h4>Combined Input Tokens</h4>
                <div id="compare-viz-container"></div>

                <div class="metadata">
                    <span class="metadata-item"><span class="metric">${data.metadata.inference_time_ms.toFixed(2)}ms</span> inference time</span>
                    <span class="metadata-item"><span class="metric">${data.metadata.tokenizer_type}</span> tokenizer</span>
                    <span class="metadata-item"><span class="metric">${data.metadata.model_params}</span> parameters</span>
                    <span class="metadata-item"><span class="metric">${data.metadata.sequence_length}</span> tokens</span>
                </div>
            `;
        } else {
            // NLI model output
            const contradiction = data.result.contradiction;
            const neutral = data.result.neutral;
            const entailment = data.result.entailment;
            const predictedLabel = data.result.predicted_label;

            resultDiv.innerHTML = `
                <h4>Natural Language Inference (NLI) Results</h4>
                <p><strong>Predicted Relationship:</strong> <span style="font-size: 1.2em; font-weight: 600; color: #2E7D32;">${predictedLabel.toUpperCase()}</span></p>

                <div class="predictions">
                    <div class="prediction-item">
                        <div class="prediction-label">Contradiction</div>
                        <div class="prediction-bar">
                            <div class="prediction-fill" style="width: ${(contradiction * 100).toFixed(1)}%; background: #f44336;"></div>
                            <div class="prediction-score">${(contradiction * 100).toFixed(1)}%</div>
                        </div>
                    </div>
                    <div class="prediction-item">
                        <div class="prediction-label">Neutral</div>
                        <div class="prediction-bar">
                            <div class="prediction-fill" style="width: ${(neutral * 100).toFixed(1)}%; background: #FFC107;"></div>
                            <div class="prediction-score">${(neutral * 100).toFixed(1)}%</div>
                        </div>
                    </div>
                    <div class="prediction-item">
                        <div class="prediction-label">Entailment</div>
                        <div class="prediction-bar">
                            <div class="prediction-fill" style="width: ${(entailment * 100).toFixed(1)}%; background: #4CAF50;"></div>
                            <div class="prediction-score">${(entailment * 100).toFixed(1)}%</div>
                        </div>
                    </div>
                </div>

                <div style="margin-top: 15px; padding: 10px; background: #f5f5f5; border-radius: 4px;">
                    <p style="margin: 0; color: #666; font-size: 0.9em;">
                        <strong>NLI Explained:</strong><br>
                        • <strong>Entailment:</strong> Text B logically follows from Text A<br>
                        • <strong>Contradiction:</strong> Text B contradicts Text A<br>
                        • <strong>Neutral:</strong> No clear logical relationship
                    </p>
                </div>

                <h4>Combined Input Tokens</h4>
                <div id="compare-viz-container"></div>

                <div class="metadata">
                    <span class="metadata-item"><span class="metric">${data.metadata.inference_time_ms.toFixed(2)}ms</span> inference time</span>
                    <span class="metadata-item"><span class="metric">${data.metadata.tokenizer_type}</span> tokenizer</span>
                    <span class="metadata-item"><span class="metric">${data.metadata.model_params}</span> parameters</span>
                    <span class="metadata-item"><span class="metric">${data.metadata.sequence_length}</span> tokens</span>
                </div>
            `;
        }

        // Build token visualization
        // Cross-encoder formats:
        // BERT/DeBERTa: [CLS] text_a_tokens [SEP] text_b_tokens [SEP]
        // RoBERTa: <s> text_a_tokens </s></s> text_b_tokens </s>
        const tokens = data.intermediate.tokens;
        const tokenObjects = tokens.map((token, i) => {
            let label = 'O';  // Default: no label (for special tokens)

            // Detect separator tokens (both BERT and RoBERTa style)
            const isSeparator = (tok) => tok === '[SEP]' || tok === '</s>';
            const isSpecial = (tok) => tok === '[CLS]' || tok === '[SEP]' || tok === '<s>' || tok === '</s>';

            // Find separator indices
            const separatorIndices = [];
            tokens.forEach((tok, idx) => {
                if (isSeparator(tok)) {
                    separatorIndices.push(idx);
                }
            });

            const firstSepIdx = separatorIndices.length > 0 ? separatorIndices[0] : -1;
            const lastSepIdx = separatorIndices.length > 0 ? separatorIndices[separatorIndices.length - 1] : -1;

            if (isSpecial(token)) {
                label = 'O';  // Special tokens stay plain
            } else if (i > 0 && firstSepIdx !== -1 && i < firstSepIdx) {
                label = 'TEXT_A';  // Tokens from text_a (red)
            } else if (firstSepIdx !== -1 && i > firstSepIdx && lastSepIdx !== -1 && i < lastSepIdx) {
                label = 'TEXT_B';  // Tokens from text_b (blue)
            }

            return {
                token: token,
                label: label,
                position: i,
                confidence: 1.0
            };
        });

        // Initialize visualizer in Mode 2 (labels)
        compareVisualizer = new TokenVisualizer('compare-viz-container');
        compareVisualizer.setData(tokenObjects, []);
        compareVisualizer.setMode('labels');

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
