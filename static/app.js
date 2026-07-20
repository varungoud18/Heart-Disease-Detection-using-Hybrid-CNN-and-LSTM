// ECG Arrhythmia Diagnostic Engine - Frontend Logic
let ecgChart = null;
let sampleBeatsData = [];
let currentSelectedFile = null;

document.addEventListener('DOMContentLoaded', () => {
    initChart();
    loadSampleBeats();
    setupDragAndDrop();
});

// Initialize Chart.js for 300-point ECG Waveform
function initChart() {
    const ctx = document.getElementById('ecgChart').getContext('2d');
    
    // Create gradient fill for waveform area
    const gradient = ctx.createLinearGradient(0, 0, 0, 250);
    gradient.addColorStop(0, 'rgba(0, 242, 254, 0.25)');
    gradient.addColorStop(1, 'rgba(0, 242, 254, 0.0)');

    ecgChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: Array.from({ length: 300 }, (_, i) => i),
            datasets: [{
                label: 'Normalized Voltage (mV)',
                data: Array(300).fill(0),
                borderColor: '#00f2fe',
                borderWidth: 2,
                pointRadius: 0,
                pointHoverRadius: 5,
                fill: true,
                backgroundColor: gradient,
                tension: 0.2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: {
                duration: 600
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    mode: 'index',
                    intersect: false,
                    callbacks: {
                        title: (items) => `Sample Point: ${items[0].label}`,
                        label: (item) => `Voltage: ${parseFloat(item.formattedValue).toFixed(3)} mV`
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#64748b', maxTicksLimit: 10 },
                    title: { display: true, text: 'Time Samples (300 points)', color: '#64748b', font: { size: 11 } }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#64748b' },
                    title: { display: true, text: 'Amplitude (Z-Score)', color: '#64748b', font: { size: 11 } }
                }
            }
        }
    });
}

// Fetch Sample Beats from Server
async function loadSampleBeats() {
    const container = document.getElementById('preset-buttons');
    try {
        const response = await fetch('/api/sample-beats');
        const data = await response.json();

        if (data.samples && data.samples.length > 0) {
            sampleBeatsData = data.samples;
            container.innerHTML = '';

            sampleBeatsData.forEach((sample, idx) => {
                const card = document.createElement('div');
                card.className = `preset-card ${idx === 0 ? 'active' : ''}`;
                card.onclick = () => selectSampleBeat(idx);

                card.innerHTML = `
                    <div class="preset-info">
                        <div class="code-pill" style="background: ${sample.color}20; color: ${sample.color}; border: 1px solid ${sample.color}50;">
                            ${sample.code}
                        </div>
                        <div>
                            <div class="preset-name">${sample.name}</div>
                            <span class="desc-text">Class ${sample.class_id} • MIT-BIH Beat</span>
                        </div>
                    </div>
                    <span class="preset-risk" style="background: ${getRiskColor(sample.risk)}20; color: ${getRiskColor(sample.risk)};">
                        ${sample.risk} Risk
                    </span>
                `;
                container.appendChild(card);
            });

            // Auto select first sample
            selectSampleBeat(0);
        } else {
            container.innerHTML = '<div class="loading-spinner">No sample beats found. Run Phase 2 first.</div>';
        }
    } catch (err) {
        console.error('Failed to load sample beats:', err);
        container.innerHTML = '<div class="loading-spinner">Error connecting to server.</div>';
    }
}

// Select Preset Sample Beat
async function selectSampleBeat(index) {
    const cards = document.querySelectorAll('.preset-card');
    cards.forEach((c, i) => c.classList.toggle('active', i === index));

    const sample = sampleBeatsData[index];
    if (!sample) return;

    document.getElementById('signal-source-badge').textContent = `MIT-BIH Test Sample (${sample.code})`;

    // Run prediction via API
    try {
        const res = await fetch('/api/predict-signal', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ signal: sample.signal })
        });
        const result = await res.json();
        updateDashboard(result);
    } catch (err) {
        console.error('Prediction failed:', err);
    }
}

// Update Dashboard UI with Prediction Results
function updateDashboard(data) {
    // 1. Update Chart Waveform
    if (data.signal && ecgChart) {
        ecgChart.data.datasets[0].data = data.signal;
        ecgChart.data.datasets[0].borderColor = data.color;
        
        const ctx = ecgChart.ctx;
        const gradient = ctx.createLinearGradient(0, 0, 0, 250);
        gradient.addColorStop(0, `${data.color}35`);
        gradient.addColorStop(1, `${data.color}00`);
        ecgChart.data.datasets[0].backgroundColor = gradient;
        
        ecgChart.update();
    }

    // 2. Update Diagnosis Card Header
    document.getElementById('pred-title').textContent = data.predicted_name;
    document.getElementById('pred-title').style.color = data.color;
    document.getElementById('pred-desc').textContent = data.description;
    
    document.getElementById('pred-confidence').textContent = `${data.confidence}%`;
    document.getElementById('pred-confidence').style.color = data.color;

    const riskEl = document.getElementById('risk-level');
    riskEl.textContent = `${data.risk.toUpperCase()} RISK`;
    riskEl.style.color = getRiskColor(data.risk);

    // 3. Update 5 Progress Bars
    const barsContainer = document.getElementById('probability-bars');
    barsContainer.innerHTML = '';

    if (data.breakdown) {
        data.breakdown.forEach(item => {
            const isPredicted = item.class_id === data.predicted_class_id;
            const barItem = document.createElement('div');
            barItem.className = 'bar-item';

            barItem.innerHTML = `
                <div class="bar-meta">
                    <span class="bar-name" style="color: ${isPredicted ? item.color : '#94a3b8'}; font-weight: ${isPredicted ? '700' : '400'}">
                        ${item.code} — ${item.name}
                    </span>
                    <span class="bar-pct" style="color: ${isPredicted ? item.color : '#94a3b8'}">${item.probability}%</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill" style="width: ${item.probability}%; background-color: ${item.color};"></div>
                </div>
            `;
            barsContainer.appendChild(barItem);
        });
    }
}

// Tab Switcher
function switchTab(tabName) {
    document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));

    if (tabName === 'presets') {
        document.getElementById('tab-presets-btn').classList.add('active');
        document.getElementById('tab-presets').classList.add('active');
    } else {
        document.getElementById('tab-image-btn').classList.add('active');
        document.getElementById('tab-image').classList.add('active');
    }
}

// File Selection & Drag-and-Drop
function setupDragAndDrop() {
    const dropZone = document.getElementById('drop-zone');

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.style.borderColor = '#00f2fe';
            dropZone.style.background = 'rgba(0, 242, 254, 0.08)';
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.style.borderColor = 'rgba(255, 255, 255, 0.08)';
            dropZone.style.background = 'rgba(0, 0, 0, 0.2)';
        }, false);
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });
}

function handleFileSelect(event) {
    const files = event.target.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

function handleFile(file) {
    currentSelectedFile = file;
    document.getElementById('file-name').textContent = file.name;

    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById('preview-img').src = e.target.result;
        document.getElementById('file-preview').style.display = 'flex';
    };
    reader.readAsDataURL(file);
}

// Upload and Digitize Image via Computer Vision Engine
async function uploadAndDigitize() {
    if (!currentSelectedFile) return;

    const btn = document.getElementById('digitize-btn');
    btn.disabled = true;
    btn.textContent = 'Digitizing with OpenCV...';

    const formData = new FormData();
    formData.append('file', currentSelectedFile);

    document.getElementById('signal-source-badge').textContent = `CV Digitized Scan (${currentSelectedFile.name})`;

    try {
        const response = await fetch('/api/predict-image', {
            method: 'POST',
            body: formData
        });
        const result = await response.json();

        if (result.error) {
            alert(result.error);
        } else {
            updateDashboard(result);
        }
    } catch (err) {
        console.error('CV Digitization upload error:', err);
        alert('Failed to digitize image scan.');
    } finally {
        btn.disabled = false;
        btn.textContent = 'Run CV Engine & Classify';
    }
}

// Helper: Risk Level to Color
function getRiskColor(risk) {
    switch (risk.toLowerCase()) {
        case 'low': return '#10b981';
        case 'moderate': return '#f59e0b';
        case 'high': return '#ef4444';
        default: return '#94a3b8';
    }
}
