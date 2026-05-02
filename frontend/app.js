/**
 * NeuralShield AI — Dashboard Application
 * Real-time data visualization, anomaly detection, and API playground.
 */

// ── Configuration ─────────────────────────────────────────────
const CONFIG = {
    API_BASE: window.location.origin,
    API_KEY: 'neuralshield-dev-key-2024',
    STREAM_INTERVAL: 1500,     // ms between data points
    MAX_CHART_POINTS: 80,
    ANOMALY_THRESHOLD: 0.65,
};

// ── State ─────────────────────────────────────────────────────
const state = {
    isPaused: false,
    dataPoints: [],
    anomalyScores: [],
    timestamps: [],
    totalProcessed: 0,
    totalAnomalies: 0,
    latencies: [],
    streamInterval: null,
    liveChart: null,
    forecastChart: null,
    events: [],
};

// ── Initialization ────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    initCharts();
    initPlayground();
    checkSystemHealth();
    startDataStream();
    startUptimeCounter();
});

// ── Charts ────────────────────────────────────────────────────
function initCharts() {
    // Main live chart
    const ctx = document.getElementById('liveChart').getContext('2d');

    const gradientLine = ctx.createLinearGradient(0, 0, ctx.canvas.width, 0);
    gradientLine.addColorStop(0, '#06d6a0');
    gradientLine.addColorStop(1, '#6c63ff');

    const gradientFill = ctx.createLinearGradient(0, 0, 0, 300);
    gradientFill.addColorStop(0, 'rgba(6, 214, 160, 0.15)');
    gradientFill.addColorStop(1, 'rgba(6, 214, 160, 0)');

    state.liveChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Data Stream',
                    data: [],
                    borderColor: gradientLine,
                    backgroundColor: gradientFill,
                    borderWidth: 2,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    pointHoverBackgroundColor: '#06d6a0',
                },
                {
                    label: 'Anomalies',
                    data: [],
                    borderColor: 'transparent',
                    backgroundColor: '#ff4757',
                    pointRadius: [],
                    pointHoverRadius: 8,
                    pointStyle: 'triangle',
                    showLine: false,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 300 },
            interaction: {
                intersect: false,
                mode: 'index',
            },
            plugins: {
                legend: {
                    display: true,
                    position: 'top',
                    labels: {
                        color: '#94a3b8',
                        font: { family: 'Inter', size: 11 },
                        usePointStyle: true,
                        pointStyle: 'circle',
                        padding: 20,
                    },
                },
                tooltip: {
                    backgroundColor: 'rgba(17, 24, 39, 0.9)',
                    titleColor: '#f0f4f8',
                    bodyColor: '#94a3b8',
                    borderColor: 'rgba(255, 255, 255, 0.1)',
                    borderWidth: 1,
                    padding: 12,
                    titleFont: { family: 'Inter', weight: '600' },
                    bodyFont: { family: 'JetBrains Mono', size: 12 },
                    cornerRadius: 8,
                },
            },
            scales: {
                x: {
                    display: true,
                    grid: {
                        color: 'rgba(255, 255, 255, 0.03)',
                        drawBorder: false,
                    },
                    ticks: {
                        color: '#64748b',
                        font: { family: 'JetBrains Mono', size: 10 },
                        maxTicksLimit: 10,
                    },
                },
                y: {
                    display: true,
                    grid: {
                        color: 'rgba(255, 255, 255, 0.03)',
                        drawBorder: false,
                    },
                    ticks: {
                        color: '#64748b',
                        font: { family: 'JetBrains Mono', size: 10 },
                    },
                },
            },
        },
    });

    // Forecast mini chart
    const fCtx = document.getElementById('forecastMiniChart').getContext('2d');
    state.forecastChart = new Chart(fCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                data: [],
                borderColor: '#6c63ff',
                backgroundColor: 'rgba(108, 99, 255, 0.1)',
                borderWidth: 2,
                fill: true,
                tension: 0.4,
                pointRadius: 0,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 200 },
            plugins: { legend: { display: false }, tooltip: { enabled: false } },
            scales: {
                x: { display: false },
                y: { display: false },
            },
        },
    });
}

// ── Data Stream ───────────────────────────────────────────────
function startDataStream() {
    let t = 0;

    state.streamInterval = setInterval(() => {
        if (state.isPaused) return;

        // Generate realistic data point
        const baseValue = 50;
        const dailyCycle = 10 * Math.sin(2 * Math.PI * t / 100);
        const noise = (Math.random() - 0.5) * 3;
        let value = baseValue + dailyCycle + noise;

        // Randomly inject anomalies (~5% chance)
        let isInjectedAnomaly = false;
        if (Math.random() < 0.05) {
            const spike = (Math.random() > 0.5 ? 1 : -1) * (15 + Math.random() * 15);
            value += spike;
            isInjectedAnomaly = true;
        }

        t++;

        // Add to state
        const now = new Date();
        const timeLabel = now.toLocaleTimeString('en-US', { hour12: false });

        state.dataPoints.push(value);
        state.timestamps.push(timeLabel);
        state.totalProcessed++;

        // Simple anomaly scoring (client-side simulation)
        const recentValues = state.dataPoints.slice(-20);
        const mean = recentValues.reduce((a, b) => a + b, 0) / recentValues.length;
        const std = Math.sqrt(recentValues.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / recentValues.length);
        const zScore = Math.abs((value - mean) / (std + 0.001));
        const anomalyScore = Math.min(zScore / 4, 1);
        const isAnomaly = anomalyScore > CONFIG.ANOMALY_THRESHOLD;

        state.anomalyScores.push(anomalyScore);

        if (isAnomaly) {
            state.totalAnomalies++;
            addAnomalyEvent(value, anomalyScore, timeLabel);
        }

        // Trim data to max points
        if (state.dataPoints.length > CONFIG.MAX_CHART_POINTS) {
            state.dataPoints.shift();
            state.timestamps.shift();
            state.anomalyScores.shift();
        }

        // Update chart
        updateLiveChart(isAnomaly);
        updateMetrics(anomalyScore, isAnomaly);
        updateForecastChart();

    }, CONFIG.STREAM_INTERVAL);

    // Controls
    document.getElementById('btnPause').addEventListener('click', togglePause);
    document.getElementById('btnReset').addEventListener('click', resetStream);
}

function togglePause() {
    state.isPaused = !state.isPaused;
    const btn = document.getElementById('btnPause');
    btn.innerHTML = state.isPaused
        ? '<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><polygon points="5,3 19,12 5,21"/></svg> Resume'
        : '<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg> Pause';
}

function resetStream() {
    state.dataPoints = [];
    state.timestamps = [];
    state.anomalyScores = [];
    state.totalProcessed = 0;
    state.totalAnomalies = 0;
    state.events = [];
    state.latencies = [];

    state.liveChart.data.labels = [];
    state.liveChart.data.datasets[0].data = [];
    state.liveChart.data.datasets[1].data = [];
    state.liveChart.data.datasets[1].pointRadius = [];
    state.liveChart.update('none');

    document.getElementById('eventsList').innerHTML = '<div class="event-empty">No anomalies detected yet</div>';
    updateCounters();
}

function updateLiveChart(isAnomaly) {
    const chart = state.liveChart;
    chart.data.labels = [...state.timestamps];
    chart.data.datasets[0].data = [...state.dataPoints];

    // Anomaly overlay
    const anomalyData = state.dataPoints.map((v, i) =>
        state.anomalyScores[i] > CONFIG.ANOMALY_THRESHOLD ? v : null
    );
    chart.data.datasets[1].data = anomalyData;
    chart.data.datasets[1].pointRadius = anomalyData.map(v => v !== null ? 6 : 0);

    chart.update('none');
}

function updateForecastChart() {
    if (state.dataPoints.length < 10) return;

    // Simple moving average forecast
    const last10 = state.dataPoints.slice(-10);
    const forecast = [];
    let current = last10.reduce((a, b) => a + b, 0) / last10.length;
    const trend = (last10[last10.length - 1] - last10[0]) / last10.length;

    for (let i = 0; i < 8; i++) {
        current += trend + (Math.random() - 0.5) * 0.5;
        forecast.push(current);
    }

    state.forecastChart.data.labels = forecast.map((_, i) => `+${i + 1}`);
    state.forecastChart.data.datasets[0].data = forecast;
    state.forecastChart.update('none');

    document.getElementById('nextPrediction').textContent = forecast[0].toFixed(2);
}

// ── Metrics Updates ───────────────────────────────────────────
function updateMetrics(anomalyScore, isAnomaly) {
    // Anomaly score display
    const scoreEl = document.getElementById('currentAnomalyScore');
    scoreEl.textContent = anomalyScore.toFixed(3);

    if (anomalyScore > 0.8) {
        scoreEl.style.color = '#ff4757';
    } else if (anomalyScore > 0.5) {
        scoreEl.style.color = '#ff9f43';
    } else {
        scoreEl.style.color = '#06d6a0';
    }

    // Anomaly bar
    const barFill = document.getElementById('anomalyBarFill');
    barFill.style.width = `${anomalyScore * 100}%`;
    barFill.className = anomalyScore > 0.65 ? 'anomaly-bar-fill danger' : 'anomaly-bar-fill';

    // Risk badge
    const badge = document.getElementById('riskBadge');
    if (anomalyScore > 0.8) {
        badge.textContent = 'Critical';
        badge.className = 'metric-badge badge-danger';
    } else if (anomalyScore > 0.65) {
        badge.textContent = 'High Risk';
        badge.className = 'metric-badge badge-warning';
    } else if (anomalyScore > 0.4) {
        badge.textContent = 'Medium';
        badge.className = 'metric-badge badge-info';
    } else {
        badge.textContent = 'Low Risk';
        badge.className = 'metric-badge badge-success';
    }

    updateCounters();
}

function updateCounters() {
    animateCounter('statProcessed', state.totalProcessed);
    animateCounter('statAnomalies', state.totalAnomalies);
    document.getElementById('eventCount').textContent = `${state.events.length} Events`;

    // Simulated latency
    const latency = Math.floor(5 + Math.random() * 15);
    state.latencies.push(latency);
    if (state.latencies.length > 50) state.latencies.shift();
    const avgLatency = Math.round(state.latencies.reduce((a, b) => a + b, 0) / state.latencies.length);
    document.getElementById('statLatency').textContent = `${avgLatency}ms`;
}

function animateCounter(elementId, targetValue) {
    document.getElementById(elementId).textContent = targetValue.toLocaleString();
}

// ── Anomaly Events ────────────────────────────────────────────
function addAnomalyEvent(value, score, time) {
    const severity = score > 0.9 ? 'critical' : score > 0.8 ? 'high' : 'medium';

    const event = { value, score, time, severity };
    state.events.unshift(event);
    if (state.events.length > 20) state.events.pop();

    const eventsList = document.getElementById('eventsList');
    const emptyMsg = eventsList.querySelector('.event-empty');
    if (emptyMsg) emptyMsg.remove();

    const eventEl = document.createElement('div');
    eventEl.className = `event-item severity-${severity}`;
    eventEl.innerHTML = `
        <span class="event-time">${time}</span>
        <span class="event-text">Anomaly detected — value: <strong>${value.toFixed(2)}</strong></span>
        <span class="event-score" style="color: ${score > 0.8 ? '#ff4757' : '#ff9f43'}">${score.toFixed(3)}</span>
    `;

    eventsList.insertBefore(eventEl, eventsList.firstChild);

    // Limit displayed events
    while (eventsList.children.length > 10) {
        eventsList.removeChild(eventsList.lastChild);
    }
    
    // Trigger AI Diagnostics for severe anomalies
    if (score > 0.8 && !state.isAiDiagnosing) {
        runAiDiagnostics(score, severity);
    }
}

async function runAiDiagnostics(score, severity) {
    state.isAiDiagnosing = true;
    const aiCard = document.getElementById('aiDiagnosticsCard');
    const diagText = document.getElementById('aiDiagnosisText');
    const scriptCode = document.getElementById('aiScriptCode');
    
    aiCard.style.display = 'block';
    diagText.textContent = 'Calling Gemini AIOps Agent...';
    scriptCode.textContent = '// Please wait...';
    
    try {
        const response = await fetch(`${CONFIG.API_BASE}/api/v1/diagnose`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'X-API-Key': CONFIG.API_KEY,
            },
            body: JSON.stringify({
                anomaly_score: score,
                severity: severity,
                recent_values: state.dataPoints.slice(-30)
            })
        });
        
        if (response.ok) {
            const data = await response.json();
            diagText.textContent = data.diagnosis;
            scriptCode.textContent = data.remediation_script;
        } else {
            diagText.textContent = 'Failed to get diagnosis from AI.';
        }
    } catch (err) {
        diagText.textContent = `Error: ${err.message}`;
    }
    
    // Reset after 45 seconds so it can trigger again (respects Gemini free-tier rate limits)
    setTimeout(() => {
        state.isAiDiagnosing = false;
        aiCard.style.display = 'none';
    }, 45000);
}

// ── System Health ─────────────────────────────────────────────
async function checkSystemHealth() {
    const statusDot = document.getElementById('statusDot');
    const statusText = document.getElementById('statusText');

    try {
        const response = await fetch(`${CONFIG.API_BASE}/health`);
        const data = await response.json();

        if (data.status === 'healthy') {
            statusDot.classList.add('connected');
            statusText.textContent = data.model_loaded ? 'Model Active' : 'No Model';

            if (data.model_loaded) {
                fetchModelHealth();
            }
        }
    } catch (err) {
        statusText.textContent = 'Offline';
        statusDot.classList.remove('connected');
    }
}

async function fetchModelHealth() {
    try {
        const response = await fetch(`${CONFIG.API_BASE}/api/v1/model/health`, {
            headers: { 'X-API-Key': CONFIG.API_KEY },
        });

        if (response.ok) {
            const data = await response.json();
            document.getElementById('modelVersion').textContent = data.active_version || '--';
            document.getElementById('totalVersions').textContent = data.total_versions || '--';
            document.getElementById('modelStatusBadge').textContent = data.status === 'healthy' ? 'Healthy' : data.status;

            if (data.metrics) {
                const forecasterMetrics = data.metrics.forecaster || {};
                document.getElementById('modelMAE').textContent =
                    forecasterMetrics.mae ? forecasterMetrics.mae.toFixed(4) : '--';
                document.getElementById('modelRMSE').textContent =
                    forecasterMetrics.rmse ? forecasterMetrics.rmse.toFixed(4) : '--';
            }
        }
    } catch (err) {
        console.log('Could not fetch model health:', err.message);
    }
}

// ── Uptime Counter ────────────────────────────────────────────
function startUptimeCounter() {
    const startTime = Date.now();
    setInterval(() => {
        const elapsed = Math.floor((Date.now() - startTime) / 1000);
        const hours = Math.floor(elapsed / 3600);
        const minutes = Math.floor((elapsed % 3600) / 60);
        const seconds = elapsed % 60;

        let uptimeStr;
        if (hours > 0) {
            uptimeStr = `${hours}h ${minutes}m`;
        } else if (minutes > 0) {
            uptimeStr = `${minutes}m ${seconds}s`;
        } else {
            uptimeStr = `${seconds}s`;
        }

        document.getElementById('statUptime').textContent = uptimeStr;
    }, 1000);
}

// ── API Playground ────────────────────────────────────────────
function initPlayground() {
    const endpointSelect = document.getElementById('endpointSelect');
    const bodyGroup = document.getElementById('bodyGroup');
    const requestBody = document.getElementById('requestBody');
    const btnSend = document.getElementById('btnSendRequest');

    // Update body template when endpoint changes
    endpointSelect.addEventListener('change', () => {
        const endpoint = endpointSelect.value;

        switch (endpoint) {
            case 'detect':
                bodyGroup.style.display = 'flex';
                requestBody.value = JSON.stringify({
                    values: [50.1, 51.3, 49.8, 52.1, 50.5, 48.9, 51.7, 50.2, 49.5, 85.0,
                             51.1, 50.8, 49.2, 51.4, 50.6, 48.7, 52.3, 50.1, 49.8, 51.0,
                             50.3, 49.1, 51.5, 50.7, 48.5, 52.0, 50.4, 49.6, 51.2, 50.9]
                }, null, 2);
                break;
            case 'forecast':
                bodyGroup.style.display = 'flex';
                requestBody.value = JSON.stringify({
                    values: Array.from({ length: 50 }, (_, i) =>
                        50 + 10 * Math.sin(2 * Math.PI * i / 50) + (Math.random() - 0.5) * 2
                    ).map(v => Math.round(v * 100) / 100),
                    horizon: 12
                }, null, 2);
                break;
            case 'analyze':
                bodyGroup.style.display = 'flex';
                requestBody.value = JSON.stringify({
                    values: Array.from({ length: 50 }, (_, i) =>
                        50 + 10 * Math.sin(2 * Math.PI * i / 50) + (Math.random() - 0.5) * 2
                    ).map(v => Math.round(v * 100) / 100),
                    forecast_horizon: 10
                }, null, 2);
                break;
            case 'health':
                bodyGroup.style.display = 'none';
                requestBody.value = '';
                break;
        }
    });

    // Send request
    btnSend.addEventListener('click', sendPlaygroundRequest);
}

async function sendPlaygroundRequest() {
    const endpoint = document.getElementById('endpointSelect').value;
    const apiKey = document.getElementById('apiKeyInput').value;
    const bodyText = document.getElementById('requestBody').value;
    const responseBody = document.getElementById('responseBody');
    const responseStatus = document.getElementById('responseStatus');
    const responseTime = document.getElementById('responseTime');

    responseBody.innerHTML = '<code>Sending request...</code>';
    responseStatus.textContent = '';
    responseStatus.className = 'response-status';
    responseTime.textContent = '';

    const startTime = performance.now();

    try {
        const endpointMap = {
            detect: '/api/v1/detect',
            forecast: '/api/v1/forecast',
            analyze: '/api/v1/analyze',
            health: '/api/v1/model/health',
        };

        const url = `${CONFIG.API_BASE}${endpointMap[endpoint]}`;
        const isGet = endpoint === 'health';

        const fetchOptions = {
            method: isGet ? 'GET' : 'POST',
            headers: {
                'Content-Type': 'application/json',
                'X-API-Key': apiKey,
            },
        };

        if (!isGet && bodyText) {
            fetchOptions.body = bodyText;
        }

        const response = await fetch(url, fetchOptions);
        const elapsed = (performance.now() - startTime).toFixed(0);
        const data = await response.json();

        responseStatus.textContent = `${response.status} ${response.statusText}`;
        responseStatus.className = `response-status ${response.ok ? 'status-200' : 'status-error'}`;
        responseTime.textContent = `${elapsed}ms`;
        responseBody.innerHTML = `<code>${syntaxHighlight(JSON.stringify(data, null, 2))}</code>`;

    } catch (err) {
        const elapsed = (performance.now() - startTime).toFixed(0);
        responseStatus.textContent = 'Error';
        responseStatus.className = 'response-status status-error';
        responseTime.textContent = `${elapsed}ms`;
        responseBody.innerHTML = `<code style="color: #ff4757">Error: ${err.message}\n\nMake sure the NeuralShield AI server is running.\nRun: uvicorn app.main:app --reload</code>`;
    }
}

// ── Syntax Highlighting ───────────────────────────────────────
function syntaxHighlight(json) {
    json = json.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    return json.replace(/("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g, function (match) {
        let cls = 'color: #ffd93d'; // number
        if (/^"/.test(match)) {
            if (/:$/.test(match)) {
                cls = 'color: #6c63ff'; // key
            } else {
                cls = 'color: #06d6a0'; // string
            }
        } else if (/true|false/.test(match)) {
            cls = 'color: #4cc9f0'; // boolean
        } else if (/null/.test(match)) {
            cls = 'color: #ff9f43'; // null
        }
        return '<span style="' + cls + '">' + match + '</span>';
    });
}

// ── Smooth Scroll ─────────────────────────────────────────────
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }

        // Update active nav link
        document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
        this.classList.add('active');
    });
});
