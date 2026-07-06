/**
 * app.js
 * ------
 * Frontend controller for RAG Engine.
 * Handles API connections, document uploads, chat queries,
 * citations visualization, and retrieval trace debugging.
 */

const BACKEND_URL = window.location.origin && window.location.origin !== 'null' && !window.location.origin.startsWith('file:') 
    ? window.location.origin 
    : 'http://localhost:8000';
let isBackendOnline = false;
let indexedDocuments = [];
let citationsCache = {}; // Map of msgId -> citations array

// DOM Elements
const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');
const statusStats = document.getElementById('status-stats');
const uploadZone = document.getElementById('upload-zone');
const fileInput = document.getElementById('file-input');
const uploadProgressList = document.getElementById('upload-progress-list');
const documentList = document.getElementById('document-list');
const workspaceHero = document.getElementById('workspace-hero');
const chatViewport = document.getElementById('chat-viewport');
const mainContent = document.getElementById('main-content');
const chatHistory = document.getElementById('chat-history');

// Welcome state form bindings
const welcomeQueryForm = document.getElementById('welcome-query-form');
const welcomeQueryInput = document.getElementById('welcome-query-input');
const welcomeDebugToggle = document.getElementById('welcome-debug-toggle');

// Bottom chat state form bindings
const bottomInputPanel = document.getElementById('bottom-input-panel');
const queryForm = document.getElementById('query-form');
const queryInput = document.getElementById('query-input');
const debugToggle = document.getElementById('debug-toggle');
const btnSubmit = document.getElementById('btn-submit');
const btnSyncDocs = document.getElementById('btn-sync-docs');

// Citation Overlay DOM
const citationOverlay = document.getElementById('citation-overlay');
const citationSourceLabel = document.getElementById('citation-source-label');
const citationSnippetText = document.getElementById('citation-snippet-text');
const citationPageNumber = document.getElementById('citation-page-number');
const citationIdTag = document.getElementById('citation-id-tag');
const btnCloseOverlay = document.getElementById('btn-close-overlay');

// Auto-resize bottom textarea as user types
queryInput.addEventListener('input', () => {
    queryInput.style.height = 'auto';
    queryInput.style.height = (queryInput.scrollHeight) + 'px';
});

// Avoid enter causing newline unless shift key is pressed in bottom textarea
queryInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        queryForm.requestSubmit();
    }
});

// Auto-resize welcome textarea as user types
welcomeQueryInput.addEventListener('input', () => {
    welcomeQueryInput.style.height = 'auto';
    welcomeQueryInput.style.height = (welcomeQueryInput.scrollHeight) + 'px';
});

// Avoid enter causing newline unless shift key is pressed in welcome textarea
welcomeQueryInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        welcomeQueryForm.requestSubmit();
    }
});

/* ==========================================================================
   BACKEND HEALTH CHECK & POLLING
   ========================================================================== */
async function checkBackendHealth() {
    try {
        const response = await fetch(`${BACKEND_URL}/health`);
        if (response.ok) {
            const data = await response.json();
            setHealthState(true, 'Connected to API', `${data.indexed_chunks} chunks indexed`);
            if (indexedDocuments.length === 0) {
                fetchDocuments();
            }
        } else {
            setHealthState(false, 'API Error', '0 chunks indexed');
        }
    } catch (error) {
        setHealthState(false, 'API Offline (Start Backend Server)', '0 chunks indexed');
    }
}

function setHealthState(online, text, stats) {
    isBackendOnline = online;
    if (online) {
        statusDot.className = 'status-dot online';
        statusText.innerText = text;
        statusStats.innerText = stats;
        btnSubmit.disabled = false;
    } else {
        statusDot.className = 'status-dot offline';
        statusText.innerText = text;
        statusStats.innerText = stats;
        btnSubmit.disabled = true;
    }
}

// Poll health status
checkBackendHealth();
setInterval(checkBackendHealth, 5000);

/* ==========================================================================
   DOCUMENTS & INGESTION
   ========================================================================== */
async function fetchDocuments() {
    if (!isBackendOnline) return;
    try {
        const response = await fetch(`${BACKEND_URL}/api/documents`);
        if (response.ok) {
            const data = await response.json();
            indexedDocuments = data.documents || [];
            renderDocumentList();
        }
    } catch (error) {
        console.error('Failed to fetch documents:', error);
    }
}

function renderDocumentList() {
    documentList.innerHTML = '';
    if (indexedDocuments.length === 0) {
        documentList.innerHTML = `<div class="doc-item empty">No documents indexed yet.</div>`;
        return;
    }

    indexedDocuments.forEach(doc => {
        const item = document.createElement('div');
        item.className = 'doc-item';
        item.innerHTML = `
            <span class="doc-name" title="${doc}">
                <i class="fa-solid fa-file-pdf"></i>
                <span>${doc}</span>
            </span>
        `;
        documentList.appendChild(item);
    });
}

// Drag & drop logic
uploadZone.addEventListener('click', () => fileInput.click());

uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = 'var(--primary)';
    uploadZone.style.backgroundColor = 'var(--primary-glow)';
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.style.borderColor = 'var(--border-color)';
    uploadZone.style.backgroundColor = 'rgba(255, 255, 255, 0.3)';
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = 'var(--border-color)';
    uploadZone.style.backgroundColor = 'rgba(255, 255, 255, 0.3)';
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        uploadFiles(files);
    }
});

fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) {
        uploadFiles(fileInput.files);
    }
});

// Sync local backend/docs/ folder files
btnSyncDocs.addEventListener('click', async () => {
    if (!isBackendOnline) return;
    
    const syncId = 'sync_' + Math.random().toString(36).substr(2, 9);
    const item = document.createElement('div');
    item.className = 'progress-item';
    item.id = syncId;
    item.innerHTML = `
        <div class="progress-info">
            <i class="fa-solid fa-circle-notch fa-spin progress-spinner"></i>
            <span>Scanning backend/docs/...</span>
        </div>
    `;
    uploadProgressList.appendChild(item);
    btnSyncDocs.disabled = true;

    try {
        const response = await fetch(`${BACKEND_URL}/api/scan-docs`, {
            method: 'POST'
        });

        if (response.ok) {
            const data = await response.json();
            const count = data.ingested_docs ? data.ingested_docs.length : 0;
            
            item.innerHTML = `
                <div class="progress-info" style="color: var(--success)">
                    <i class="fa-solid fa-circle-check"></i>
                    <span>Synced! ${count} files ready.</span>
                </div>
            `;
            setTimeout(() => item.remove(), 4000);
            
            checkBackendHealth();
            fetchDocuments();
        } else {
            const errText = await response.text();
            throw new Error(errText || 'Sync failed');
        }
    } catch (error) {
        console.error('Sync error:', error);
        item.innerHTML = `
            <div class="progress-info" style="color: var(--danger)">
                <i class="fa-solid fa-circle-xmark"></i>
                <span>Sync failed: ${error.message}</span>
            </div>
        `;
        setTimeout(() => item.remove(), 5000);
    } finally {
        btnSyncDocs.disabled = false;
    }
});

async function uploadFiles(files) {
    if (!isBackendOnline) return;
    
    // Create status progress items
    const progressItems = [];
    const formData = new FormData();
    
    for (let i = 0; i < files.length; i++) {
        formData.append('files', files[i]);
        
        const fileId = 'upload_' + Math.random().toString(36).substr(2, 9);
        const item = document.createElement('div');
        item.className = 'progress-item';
        item.id = fileId;
        item.innerHTML = `
            <div class="progress-info">
                <i class="fa-solid fa-circle-notch fa-spin progress-spinner"></i>
                <span title="${files[i].name}">Indexing ${files[i].name}...</span>
            </div>
        `;
        uploadProgressList.appendChild(item);
        progressItems.push({ fileId, name: files[i].name, element: item });
    }

    try {
        const response = await fetch(`${BACKEND_URL}/ingest`, {
            method: 'POST',
            body: formData
        });

        if (response.ok) {
            const data = await response.json();
            // Success
            progressItems.forEach(item => {
                item.element.innerHTML = `
                    <div class="progress-info" style="color: var(--success)">
                        <i class="fa-solid fa-circle-check"></i>
                        <span title="${item.name}">${item.name} indexed!</span>
                    </div>
                `;
                // Remove progress item after 3 seconds
                setTimeout(() => item.element.remove(), 3500);
            });
            
            // Refresh data
            checkBackendHealth();
            fetchDocuments();
        } else {
            const errText = await response.text();
            throw new Error(errText || 'Ingestion failed');
        }
    } catch (error) {
        console.error('Upload error:', error);
        progressItems.forEach(item => {
            item.element.innerHTML = `
                <div class="progress-info" style="color: var(--danger)">
                    <i class="fa-solid fa-circle-xmark"></i>
                    <span title="${item.name}">Failed: ${item.name}</span>
                </div>
            `;
            setTimeout(() => item.element.remove(), 5000);
        });
    }
}

/* ==========================================================================
   CHAT WORKSPACE & QUERY SUBMISSION
   ========================================================================== */
// Suggestion chip triggers
document.querySelectorAll('.suggestion-chip').forEach(card => {
    card.addEventListener('click', () => {
        const query = card.getAttribute('data-query');
        
        if (!workspaceHero.classList.contains('hidden')) {
            welcomeQueryInput.value = query;
            welcomeQueryInput.style.height = 'auto';
            welcomeQueryInput.style.height = (welcomeQueryInput.scrollHeight) + 'px';
            welcomeQueryForm.requestSubmit();
        } else {
            queryInput.value = query;
            queryInput.style.height = 'auto';
            queryInput.style.height = (queryInput.scrollHeight) + 'px';
            queryForm.requestSubmit();
        }
    });
});

// Shared Query Ingestion & Fetch Logic
async function handleQuerySubmission(query, includeDebug) {
    // Add user bubble
    appendMessage('user', query);

    // Add assistant bubble with typing indicator
    const msgId = 'msg_' + Math.random().toString(36).substr(2, 9);
    const typingElem = appendTypingIndicator(msgId);
    
    // Auto scroll
    chatViewport.scrollTo({ top: chatViewport.scrollHeight, behavior: 'smooth' });

    try {
        const payload = {
            question: query,
            include_debug: includeDebug,
            top_k: 4,
            candidate_k: 15
        };

        const response = await fetch(`${BACKEND_URL}/ask`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (response.ok) {
            const data = await response.json();
            
            // Remove typing indicator
            typingElem.remove();

            // Cache citations for overlay lookups
            if (data.citations && data.citations.length > 0) {
                citationsCache[msgId] = data.citations;
            }

            // Append assistant response
            appendAssistantMessage(msgId, data.answer, data.citations || [], data.debug || null);
        } else {
            const errText = await response.text();
            throw new Error(errText || 'Failed to generate response');
        }
    } catch (error) {
        console.error('Query error:', error);
        typingElem.remove();
        appendMessage('assistant', `**Error**: Failed to generate answer. Details: ${error.message}`);
    }

    // Scroll to bottom
    chatViewport.scrollTo({ top: chatViewport.scrollHeight, behavior: 'smooth' });
}

// Welcome Screen Form Submit
welcomeQueryForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const query = welcomeQueryInput.value.trim();
    if (!query || !isBackendOnline) return;

    // Reset input
    welcomeQueryInput.value = '';
    welcomeQueryInput.style.height = 'auto';

    // Transition Layout: Hide welcome, show chat panel & bottom input panel
    mainContent.classList.remove('welcome-mode');
    workspaceHero.classList.add('hidden');
    chatViewport.classList.remove('hidden');
    bottomInputPanel.classList.remove('hidden');

    // Run query
    await handleQuerySubmission(query, welcomeDebugToggle.checked);
});

// Bottom Screen Form Submit
queryForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const query = queryInput.value.trim();
    if (!query || !isBackendOnline) return;

    // Reset input
    queryInput.value = '';
    queryInput.style.height = 'auto';

    // Run query
    await handleQuerySubmission(query, debugToggle.checked);
});

function appendMessage(sender, text) {
    const messageContainer = document.createElement('div');
    messageContainer.className = `chat-message ${sender}`;
    messageContainer.innerHTML = `
        <div class="chat-bubble">
            ${sender === 'user' ? escapeHtml(text) : marked.parse(text)}
        </div>
    `;
    chatHistory.appendChild(messageContainer);
    return messageContainer;
}

function appendTypingIndicator(id) {
    const messageContainer = document.createElement('div');
    messageContainer.className = 'chat-message assistant';
    messageContainer.id = id;
    messageContainer.innerHTML = `
        <div class="chat-bubble" style="background: var(--bg-card); box-shadow: var(--shadow-sm);">
            <div class="typing-indicator">
                <span class="typing-dot"></span>
                <span class="typing-dot"></span>
                <span class="typing-dot"></span>
            </div>
        </div>
    `;
    chatHistory.appendChild(messageContainer);
    return messageContainer;
}

function appendAssistantMessage(msgId, answerText, citations, debugInfo) {
    const messageContainer = document.createElement('div');
    messageContainer.className = 'chat-message assistant';
    
    // Process markdown answer
    let bubbleContent = `
        <div class="chat-bubble">
            <div class="answer-text">${marked.parse(answerText)}</div>
    `;

    // Render citations row
    if (citations && citations.length > 0) {
        bubbleContent += `<div class="message-citations">`;
        citations.forEach((citation, idx) => {
            bubbleContent += `
                <button class="citation-chip" onclick="showCitationOverlay('${msgId}', ${idx})">
                    <i class="fa-solid fa-quote-left"></i>
                    <span>[${idx + 1}] ${escapeHtml(citation.source_name)}</span>
                </button>
            `;
        });
        bubbleContent += `</div>`;
    }

    // Render trace log toggle + table
    if (debugInfo) {
        // Build tables comparison
        let traceRows = '';
        
        // Reranked output details
        const rerankedList = debugInfo.reranked_top10 || [];
        const denseList = debugInfo.dense_top10 || [];
        const lexicalList = debugInfo.lexical_top10 || [];
        const fusedList = debugInfo.fused_top10 || [];

        // Map dense scores, lexical scores, and fused ranks to lookups
        const denseMap = Object.fromEntries(denseList);
        const lexicalMap = Object.fromEntries(lexicalList);
        const fusedMap = Object.fromEntries(fusedList.map((id, index) => [id, index + 1]));

        rerankedList.forEach(([chunkId, rerankScore]) => {
            const isSelected = debugInfo.selected_ids && debugInfo.selected_ids.includes(chunkId);
            const denseVal = denseMap[chunkId] !== undefined ? denseMap[chunkId].toFixed(4) : '-';
            const lexicalVal = lexicalMap[chunkId] !== undefined ? lexicalMap[chunkId].toFixed(4) : '-';
            const fusedRank = fusedMap[chunkId] !== undefined ? fusedMap[chunkId] : '-';
            
            traceRows += `
                <tr class="${isSelected ? 'selected' : ''}">
                    <td>${chunkId.substring(0, 12)}...</td>
                    <td class="score-value">${denseVal}</td>
                    <td class="score-value">${lexicalVal}</td>
                    <td>#${fusedRank}</td>
                    <td class="score-value" style="color: var(--primary); font-weight: bold;">${rerankScore.toFixed(4)}</td>
                    <td>${isSelected ? '✔' : ''}</td>
                </tr>
            `;
        });

        bubbleContent += `
            <div class="message-debug-toggle">
                <button class="btn-debug-toggle" onclick="toggleDebugTrace(this, '${msgId}_trace')">
                    <i class="fa-solid fa-chevron-right"></i> View Retrieval Pipeline Trace
                </button>
            </div>
            
            <div class="debug-trace-box hidden" id="${msgId}_trace">
                <div class="debug-trace-header">
                    <i class="fa-solid fa-sliders"></i> Hybrid Scoring Comparison (Dense Semantic vs Lexical BM25 vs Reranker)
                </div>
                <div class="debug-trace-table-container">
                    <table class="debug-trace-table">
                        <thead>
                            <tr>
                                <th>Chunk ID</th>
                                <th>Dense (Semantic)</th>
                                <th>Lexical (BM25)</th>
                                <th>RRF Rank</th>
                                <th>Reranker Score</th>
                                <th>Used</th>
                            </tr>
                        </thead>
                        <tbody>
                            ${traceRows || '<tr><td colspan="6" style="text-align: center;">No debug records returned.</td></tr>'}
                        </tbody>
                    </table>
                </div>
            </div>
        `;
    }

    bubbleContent += `</div>`;
    messageContainer.innerHTML = bubbleContent;
    chatHistory.appendChild(messageContainer);
}

// Global functions for inline action events
window.toggleDebugTrace = function(btn, traceId) {
    const traceBox = document.getElementById(traceId);
    if (traceBox.classList.contains('hidden')) {
        traceBox.classList.remove('hidden');
        btn.classList.add('active');
        btn.querySelector('i').className = 'fa-solid fa-chevron-down';
    } else {
        traceBox.classList.add('hidden');
        btn.classList.remove('active');
        btn.querySelector('i').className = 'fa-solid fa-chevron-right';
    }
};

window.showCitationOverlay = function(msgId, citationIdx) {
    const citations = citationsCache[msgId];
    if (!citations || !citations[citationIdx]) return;
    
    const citation = citations[citationIdx];
    citationSourceLabel.innerText = citation.source_name || 'Source Reference';
    citationSnippetText.innerText = citation.snippet || 'Snippet content unavailable.';
    citationPageNumber.innerText = citation.page ? `Page ${citation.page}` : 'Metadata: Text Source';
    citationIdTag.innerText = citation.chunk_id;
    
    citationOverlay.classList.remove('hidden');
};

btnCloseOverlay.addEventListener('click', () => {
    citationOverlay.classList.add('hidden');
});

// Close overlay on clicking outside card
citationOverlay.addEventListener('click', (e) => {
    if (e.target === citationOverlay) {
        citationOverlay.classList.add('hidden');
    }
});

/* ==========================================================================
   HELPERS
   ========================================================================== */
function escapeHtml(text) {
    return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}
