// Main Javascript Controller for FL Simulation Dashboard

// DOM Elements
const numClientsInput = document.getElementById('num_clients');
const numClientsVal = document.getElementById('num_clients_val');
const partitionModeSelect = document.getElementById('partition_mode');
const attackerRatioInput = document.getElementById('attacker_ratio');
const attackerRatioVal = document.getElementById('attacker_ratio_val');
const attackTypeSelect = document.getElementById('attack_type');
const learningRateInput = document.getElementById('learning_rate');
const learningRateVal = document.getElementById('learning_rate_val');
const localEpochsInput = document.getElementById('local_epochs');
const localEpochsVal = document.getElementById('local_epochs_val');
const numRoundsInput = document.getElementById('num_rounds');
const numRoundsVal = document.getElementById('num_rounds_val');

const btnInitialize = document.getElementById('btn-initialize');
const btnStep = document.getElementById('btn-step');
const btnRun = document.getElementById('btn-run');
const btnPause = document.getElementById('btn-pause');
const btnReset = document.getElementById('btn-reset');
const statusIndicator = document.getElementById('status-indicator');

// Metric Elements
const metricAccuracy = document.getElementById('metric-accuracy');
const metricPrecision = document.getElementById('metric-precision');
const metricRecall = document.getElementById('metric-recall');
const metricF1 = document.getElementById('metric-f1');
const roundIndicator = document.getElementById('round-indicator');

// Confusion Matrix Elements
const cmTn = document.getElementById('cm-tn');
const cmFp = document.getElementById('cm-fp');
const cmFn = document.getElementById('cm-fn');
const cmTp = document.getElementById('cm-tp');
const rateFar = document.getElementById('rate-far');
const rateTpr = document.getElementById('rate-tpr');

const vehiclesGrid = document.getElementById('vehicles-grid');

// Chart instance
let convergenceChart = null;
let statusInterval = null;

// Initialize range slider text display bindings
function initSliders() {
    numClientsInput.addEventListener('input', (e) => numClientsVal.textContent = e.target.value);
    attackerRatioInput.addEventListener('input', (e) => attackerRatioVal.textContent = Math.round(e.target.value * 100) + '%');
    learningRateInput.addEventListener('input', (e) => learningRateVal.textContent = e.target.value);
    localEpochsInput.addEventListener('input', (e) => localEpochsVal.textContent = e.target.value);
    numRoundsInput.addEventListener('input', (e) => numRoundsVal.textContent = e.target.value);
}

// Reset UI Metrics
function resetUIMetrics() {
    metricAccuracy.textContent = '0.00%';
    metricPrecision.textContent = '0.00%';
    metricRecall.textContent = '0.00%';
    metricF1.textContent = '0.00%';
    roundIndicator.textContent = '0';
    
    cmTn.textContent = '0';
    cmFp.textContent = '0';
    cmFn.textContent = '0';
    cmTp.textContent = '0';
    rateFar.textContent = '0.00%';
    rateTpr.textContent = '0.00%';
    
    if (convergenceChart) {
        convergenceChart.data.labels = [];
        convergenceChart.data.datasets[0].data = [];
        convergenceChart.update();
    }
}

// Setup Chart.js
function setupChart() {
    const ctx = document.getElementById('convergenceChart').getContext('2d');
    
    // Clear any previous chart instance
    if (convergenceChart) {
        convergenceChart.destroy();
    }
    
    convergenceChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Global Test Accuracy',
                data: [],
                borderColor: '#00f2fe',
                backgroundColor: 'rgba(0, 242, 254, 0.05)',
                borderWidth: 2,
                fill: true,
                tension: 0.25,
                pointRadius: 3,
                pointBackgroundColor: '#00f2fe'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: false
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: 'Communication Round',
                        color: '#94a3b8'
                    },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#94a3b8' }
                },
                y: {
                    title: {
                        display: true,
                        text: 'Accuracy',
                        color: '#94a3b8'
                    },
                    min: 0.5,
                    max: 1.0,
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { 
                        color: '#94a3b8',
                        callback: function(value) {
                            return (value * 100).toFixed(0) + '%';
                        }
                    }
                }
            }
        }
    });
}

// Fetch and update dashboard status
async function updateStatus() {
    try {
        const response = await fetch('/api/status');
        const data = await response.json();
        
        if (!data.is_initialized) {
            updateStatusIndicator('disconnected');
            setControlsEnabled(false);
            return;
        }
        
        // Update status indicator
        if (data.is_running) {
            updateStatusIndicator('running');
        } else {
            updateStatusIndicator('connected');
        }
        
        // Update control button state
        const maxRoundsReached = data.current_round >= data.config.num_rounds;
        btnStep.disabled = data.is_running || maxRoundsReached;
        btnRun.disabled = data.is_running || maxRoundsReached;
        btnPause.disabled = !data.is_running;
        btnReset.disabled = data.is_running;
        
        // Update round numbers
        roundIndicator.textContent = data.current_round;
        
        // Update history / charts
        if (data.history && data.history.length > 0) {
            const latestRound = data.history[data.history.length - 1];
            const gm = latestRound.global_metrics;
            
            // Update metric cards
            metricAccuracy.textContent = (gm.accuracy * 100).toFixed(2) + '%';
            metricPrecision.textContent = (gm.spoofed.precision * 100).toFixed(2) + '%';
            metricRecall.textContent = (gm.spoofed.recall * 100).toFixed(2) + '%';
            metricF1.textContent = (gm.spoofed.f1 * 100).toFixed(2) + '%';
            
            // Update Confusion Matrix
            cmTn.textContent = gm.confusion_matrix.tn;
            cmFp.textContent = gm.confusion_matrix.fp;
            cmFn.textContent = gm.confusion_matrix.fn;
            cmTp.textContent = gm.confusion_matrix.tp;
            
            // Rates
            const far = gm.confusion_matrix.fp / (gm.confusion_matrix.fp + gm.confusion_matrix.tn);
            rateFar.textContent = isNaN(far) ? '0.00%' : (far * 100).toFixed(2) + '%';
            rateTpr.textContent = (gm.spoofed.recall * 100).toFixed(2) + '%';
            
            // Update Chart datasets
            const labels = data.history.map(h => h.round);
            const accuracies = data.history.map(h => h.global_metrics.accuracy);
            
            convergenceChart.data.labels = labels;
            convergenceChart.data.datasets[0].data = accuracies;
            convergenceChart.update();
            
            // Update fleet client grid
            renderClients(data.clients, latestRound.client_metrics);
        } else {
            // Initialized but no rounds run yet
            renderClients(data.clients, null);
        }
        
    } catch (err) {
        console.error("Failed to update status: ", err);
    }
}

// Render fleet client grid
function renderClients(clients, clientMetricsMap) {
    vehiclesGrid.innerHTML = '';
    
    clients.forEach(client => {
        const div = document.createElement('div');
        div.className = `vehicle-node ${client.is_attacker ? 'attacker' : 'normal'}`;
        
        let clientMetricText = '--';
        if (clientMetricsMap) {
            const m = clientMetricsMap.find(item => item.client_id === client.client_id);
            if (m) {
                clientMetricText = (m.accuracy * 100).toFixed(1) + '%';
            }
        }
        
        div.innerHTML = `
            <div class="node-header">
                <span>CAV #${client.client_id + 1}</span>
                <span class="node-badge ${client.is_attacker ? 'attacker' : 'normal'}">
                    ${client.is_attacker ? client.attack_type : 'genuine'}
                </span>
            </div>
            <div class="node-metric">${clientMetricText}</div>
            <div class="node-size">Samples: ${client.size}</div>
        `;
        vehiclesGrid.appendChild(div);
    });
}

function updateStatusIndicator(status) {
    statusIndicator.className = 'pulse-indicator';
    if (status === 'disconnected') {
        statusIndicator.classList.add('status-disconnected');
    } else if (status === 'connected') {
        statusIndicator.classList.add('status-connected');
    } else if (status === 'running') {
        statusIndicator.classList.add('status-running');
    }
}

function setControlsEnabled(enabled) {
    btnStep.disabled = !enabled;
    btnRun.disabled = !enabled;
    btnPause.disabled = true; // only when running
    btnReset.disabled = !enabled;
}

// Event Listeners
btnInitialize.addEventListener('click', async () => {
    btnInitialize.disabled = true;
    btnInitialize.textContent = "Configuring...";
    
    const payload = {
        num_clients: parseInt(numClientsInput.value),
        learning_rate: parseFloat(learningRateInput.value),
        local_epochs: parseInt(localEpochsInput.value),
        batch_size: parseInt(localEpochsInput.value) * 64, // scale slightly
        attacker_ratio: parseFloat(attackerRatioInput.value),
        attack_type: attackTypeSelect.value,
        partition_mode: partitionModeSelect.value,
        num_rounds: parseInt(numRoundsInput.value)
    };
    
    // Scale batch size logic cleanly
    payload.batch_size = 64; // static standard
    
    try {
        const response = await fetch('/api/configure', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const res = await response.json();
        
        if (response.ok) {
            setupChart();
            resetUIMetrics();
            await updateStatus();
            setControlsEnabled(true);
        } else {
            alert("Initialization failed: " + res.detail);
        }
    } catch (err) {
        alert("Network error occurred during initialization.");
    } finally {
        btnInitialize.disabled = false;
        btnInitialize.textContent = "Initialize Environment";
    }
});

btnStep.addEventListener('click', async () => {
    btnStep.disabled = true;
    try {
        const response = await fetch('/api/step', { method: 'POST' });
        await updateStatus();
    } catch (err) {
        console.error("Step execution failed:", err);
    }
});

btnRun.addEventListener('click', async () => {
    try {
        await fetch('/api/run', { method: 'POST' });
        // Start polling status rapidly while running
        if (statusInterval) clearInterval(statusInterval);
        statusInterval = setInterval(updateStatus, 500);
    } catch (err) {
        console.error("Autotrain run failed:", err);
    }
});

btnPause.addEventListener('click', async () => {
    try {
        await fetch('/api/pause', { method: 'POST' });
        if (statusInterval) {
            clearInterval(statusInterval);
            statusInterval = setInterval(updateStatus, 2000); // slow down polling
        }
        await updateStatus();
    } catch (err) {
        console.error("Pause failed:", err);
    }
});

btnReset.addEventListener('click', async () => {
    if (!confirm("Are you sure you want to reset simulation weights? Current history will be cleared.")) return;
    
    // Trigger reset by re-initializing with current configurations
    btnInitialize.click();
});

// App Startup
document.addEventListener('DOMContentLoaded', () => {
    initSliders();
    setupChart();
    
    // Initial fetch
    updateStatus();
    
    // Continuous slow polling for connection status
    statusInterval = setInterval(updateStatus, 2000);
});
