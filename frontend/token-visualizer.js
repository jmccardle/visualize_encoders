/**
 * Sophisticated token-level visualization for NER/token classification
 *
 * Three modes:
 * 1. Token visualization - colorful background for every token
 * 2. Token label visualization - only labeled tokens get backgrounds
 * 3. Labeled span visualization - badges + underlines for BIO tagging
 */

const TOKEN_COLORS = [
    '#FFE4E1', // Pastel pink
    '#FFFACD', // Canary yellow
    '#E6E6FA', // Light purple
    '#E0F4FF', // Light blue
    '#E0FFE0'  // Light green
];

const LABEL_COLORS = {
    'PER': '#FFB3BA',  // Salmon pink
    'ORG': '#BAFFC9',  // Mint green
    'LOC': '#BAE1FF',  // Sky blue
    'MISC': '#FFFFBA', // Pale yellow
    'SPAN': '#FFD4E5', // Light pink for binary
    'TEXT_A': '#FFB3BA',  // Salmon/red for first text
    'TEXT_B': '#BAE1FF'   // Sky blue for second text
};

class TokenVisualizer {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.mode = 'tokens'; // 'tokens', 'labels', 'spans'
        this.tokens = [];
        this.entities = [];
    }

    /**
     * Escape HTML special characters
     */
    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    /**
     * Set data and render
     */
    setData(tokens, entities = []) {
        this.tokens = tokens;
        this.entities = entities;
        this.render();
    }

    /**
     * Change visualization mode
     */
    setMode(mode) {
        this.mode = mode;
        this.render();
    }

    /**
     * Main render method
     */
    render() {
        if (!this.tokens || this.tokens.length === 0) {
            this.container.innerHTML = '<em>No tokens to display</em>';
            return;
        }

        const html = this.mode === 'spans'
            ? this.renderSpanMode()
            : this.renderTokenMode();

        this.container.innerHTML = html;

        // Attach event listeners for span mode
        if (this.mode === 'spans') {
            this.attachSpanHoverListeners();
        }
    }

    /**
     * Render mode 1 (tokens) and mode 2 (labels)
     */
    renderTokenMode() {
        const tokensHtml = this.tokens.map((tok, idx) => {
            const prevToken = idx > 0 ? this.tokens[idx - 1].token : null;
            const formatted = this.formatTokenText(tok.token, prevToken);
            const displayText = (formatted.hasLeadingSpace ? ' ' : '') + formatted.text;
            const escapedText = this.escapeHtml(displayText);
            const hasLabel = tok.label !== 'O' && tok.label !== '0';

            // Mode 1: all tokens get background
            // Mode 2: only labeled tokens get background
            const showBackground = this.mode === 'tokens' || hasLabel;

            if (!showBackground) {
                // No background - just plain text in grid cell
                return `<span class="token-cell token-plain">${escapedText}</span>`;
            }

            // Determine color
            let bgColor;
            if (this.mode === 'tokens') {
                // Rotating colors
                bgColor = TOKEN_COLORS[idx % TOKEN_COLORS.length];
            } else {
                // Label-based colors
                const labelType = this.extractLabelType(tok.label);
                bgColor = LABEL_COLORS[labelType] || LABEL_COLORS['MISC'];
            }

            return `<span class="token-cell token-box" style="background-color: ${bgColor};" data-position="${idx}">${escapedText}</span>`;
        }).join('');

        return `<div class="token-grid">${tokensHtml}</div>`;
    }

    /**
     * Render mode 3 (labeled spans with badges and underlines)
     * Uses vertical columns so token+underlines wrap together
     */
    renderSpanMode() {
        // Build spans from tokens
        const spans = this.groupTokensIntoSpans();

        // Calculate which "track" each span should appear on (for stacking)
        const spanTracks = this.calculateSpanTracks(spans);
        const maxTrack = Math.max(...spanTracks.map(s => s.track), -1);

        // Build underline data for each token position and track
        const underlineData = [];
        for (let track = 0; track <= maxTrack; track++) {
            const trackData = new Array(this.tokens.length).fill(null);

            spans.forEach((span, spanIdx) => {
                if (spanTracks[spanIdx].track !== track) return;

                const labelType = this.extractLabelType(span.label);
                const color = LABEL_COLORS[labelType] || LABEL_COLORS['MISC'];

                span.tokens.forEach((tokIdx, idx) => {
                    const isFirst = idx === 0;

                    trackData[tokIdx] = {
                        spanIdx,
                        labelType,
                        color,
                        isFirst
                    };
                });
            });

            underlineData.push(trackData);
        }

        // Build HTML with vertical columns
        let html = '<div class="span-visualization">';

        this.tokens.forEach((tok, idx) => {
            const prevToken = idx > 0 ? this.tokens[idx - 1].token : null;
            const formatted = this.formatTokenText(tok.token, prevToken);
            const displayText = (formatted.hasLeadingSpace ? ' ' : '') + formatted.text;
            const escapedText = this.escapeHtml(displayText);
            const spanId = this.getSpanIdForToken(idx, spans);
            const bgColor = TOKEN_COLORS[idx % TOKEN_COLORS.length];

            // Start vertical column
            html += '<div class="token-column">';

            // Token cell
            html += `<span class="token-cell token-box span-token" style="background-color: ${bgColor};" data-position="${idx}" data-span-id="${spanId}">${escapedText}</span>`;

            // Underline cells for each track
            for (let track = 0; track <= maxTrack; track++) {
                const underline = underlineData[track][idx];

                if (underline) {
                    // Has underline on this track
                    let content = '';
                    if (underline.isFirst) {
                        // First token - badge + underline
                        content = `<span class="span-badge" style="background-color: ${underline.color};">${underline.labelType}</span><span class="span-underline" style="border-color: ${underline.color};"></span>`;
                    } else {
                        // All other tokens - just underline
                        content = `<span class="span-underline" style="border-color: ${underline.color};"></span>`;
                    }
                    html += `<div class="underline-cell" data-span-id="${underline.spanIdx}">${content}</div>`;
                } else {
                    // Empty spacer
                    html += '<div class="underline-cell underline-spacer"></div>';
                }
            }

            html += '</div>'; // Close token-column
        });

        html += '</div>';
        return html;
    }

    /**
     * Group tokens into labeled spans
     */
    groupTokensIntoSpans() {
        const spans = [];
        let currentSpan = null;

        this.tokens.forEach((tok, idx) => {
            if (tok.label.startsWith('B-')) {
                // Save previous span
                if (currentSpan) {
                    spans.push(currentSpan);
                }
                // Start new span
                const labelType = tok.label.substring(2);
                currentSpan = {
                    label: labelType,
                    tokens: [idx],
                    start: idx,
                    end: idx
                };
            } else if (tok.label.startsWith('I-') && currentSpan) {
                // Continue span
                currentSpan.tokens.push(idx);
                currentSpan.end = idx;
            } else {
                // O or end of span
                if (currentSpan) {
                    spans.push(currentSpan);
                    currentSpan = null;
                }
            }
        });

        // Don't forget last span
        if (currentSpan) {
            spans.push(currentSpan);
        }

        return spans;
    }

    /**
     * Calculate which track each span should be on (for overlapping/stacking)
     */
    calculateSpanTracks(spans) {
        const tracks = [];
        const occupied = []; // Array of arrays - occupied[track] = array of ranges

        spans.forEach(span => {
            // Find first available track
            let trackIdx = 0;
            while (true) {
                if (!occupied[trackIdx]) {
                    occupied[trackIdx] = [];
                }

                // Check if this track is free for this span
                const conflicts = occupied[trackIdx].some(range =>
                    !(span.end < range.start || span.start > range.end)
                );

                if (!conflicts) {
                    // This track is free
                    occupied[trackIdx].push({ start: span.start, end: span.end });
                    tracks.push({ track: trackIdx });
                    break;
                }

                trackIdx++;
            }
        });

        return tracks;
    }

    /**
     * Get span ID for a token position
     */
    getSpanIdForToken(position, spans) {
        for (let i = 0; i < spans.length; i++) {
            if (spans[i].tokens.includes(position)) {
                return i;
            }
        }
        return -1;
    }

    /**
     * Format token text (handle word pieces, spaces)
     * Returns object with {text, hasLeadingSpace}
     */
    formatTokenText(token, prevToken = null) {
        let text = token;
        let hasLeadingSpace = false;

        // Handle subword tokens (##word -> word, no leading space)
        if (token.startsWith('##')) {
            text = token.substring(2);
            hasLeadingSpace = false;
        }
        // Handle tokens starting with ▁ (sentencepiece space marker)
        else if (token.startsWith('▁')) {
            text = token.substring(1);
            hasLeadingSpace = true;
        }
        // Handle special tokens
        else if (token.startsWith('[') && token.endsWith(']')) {
            text = token;
            hasLeadingSpace = false;
        }
        // Regular tokens get leading space if not first token and not after ##
        else {
            hasLeadingSpace = prevToken && !prevToken.startsWith('##');
        }

        return { text, hasLeadingSpace };
    }

    /**
     * Extract label type (ORG from B-ORG or I-ORG)
     */
    extractLabelType(label) {
        if (label.startsWith('B-') || label.startsWith('I-')) {
            return label.substring(2);
        }
        return label;
    }

    /**
     * Attach hover listeners for span mode
     */
    attachSpanHoverListeners() {
        const container = this.container;

        // Hover on entity in table highlights tokens
        const entityElements = document.querySelectorAll('.entity');
        entityElements.forEach(el => {
            el.addEventListener('mouseenter', (e) => {
                const spanId = el.dataset.spanId;
                if (spanId !== undefined) {
                    this.highlightSpan(spanId);
                }
            });
            el.addEventListener('mouseleave', () => {
                this.clearHighlights();
            });
        });

        // Hover on tokens highlights the span
        const tokens = container.querySelectorAll('.span-token');
        tokens.forEach(tok => {
            tok.addEventListener('mouseenter', (e) => {
                const spanId = tok.dataset.spanId;
                if (spanId !== '-1') {
                    this.highlightSpan(spanId);
                }
            });
            tok.addEventListener('mouseleave', () => {
                this.clearHighlights();
            });
        });
    }

    /**
     * Highlight all elements of a span
     */
    highlightSpan(spanId) {
        const elements = this.container.querySelectorAll(`[data-span-id="${spanId}"]`);
        elements.forEach(el => el.classList.add('highlighted'));
    }

    /**
     * Clear all highlights
     */
    clearHighlights() {
        const elements = this.container.querySelectorAll('.highlighted');
        elements.forEach(el => el.classList.remove('highlighted'));
    }
}
