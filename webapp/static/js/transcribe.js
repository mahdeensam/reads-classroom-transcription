let currentJobId = null;
let statusCheckInterval = null;

document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
});

function setupEventListeners() {
    // File input handling
    const fileInput = document.getElementById('fileInput');
    const fileName = document.getElementById('fileName');
    const fileLabel = document.querySelector('.file-label');
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            const file = e.target.files[0];
            fileName.textContent = file.name;
            
            // Check file size
            const maxSize = 500 * 1024 * 1024; // 500MB
            if (file.size > maxSize) {
                alert('File size exceeds 500MB limit!');
                fileInput.value = '';
                fileName.textContent = 'Choose audio or video file';
            }
        }
    });

    // Drag and drop
    fileLabel.addEventListener('dragover', (e) => {
        e.preventDefault();
        fileLabel.style.borderColor = 'var(--primary)';
        fileLabel.style.background = '#f1f5f9';
    });

    fileLabel.addEventListener('dragleave', () => {
        fileLabel.style.borderColor = '';
        fileLabel.style.background = '';
    });

    fileLabel.addEventListener('drop', (e) => {
        e.preventDefault();
        fileLabel.style.borderColor = '';
        fileLabel.style.background = '';
        
        if (e.dataTransfer.files.length > 0) {
            fileInput.files = e.dataTransfer.files;
            fileName.textContent = e.dataTransfer.files[0].name;
        }
    });

    // Form submission
    const uploadForm = document.getElementById('uploadForm');
    uploadForm.addEventListener('submit', handleUpload);
}

function handleUpload(e) {
    e.preventDefault();

    const formData = new FormData(e.target);
    const submitBtn = document.getElementById('submitBtn');
    
    // Disable submit button
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"></circle></svg> Uploading...';

    // Hide upload section, show progress
    document.getElementById('uploadSection').style.display = 'none';
    document.getElementById('progressSection').style.display = 'block';
    
    updateDetailedProgress({
        progress: 0,
        stage: 'Uploading file...',
        stage_name: 'upload'
    });

    fetch('/upload', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.error) {
            throw new Error(data.error);
        }
        
        currentJobId = data.job_id;
        
        // Start checking status - check every 500ms for smoother updates
        statusCheckInterval = setInterval(checkStatus, 500);
    })
    .catch(error => {
        alert('Upload failed: ' + error.message);
        resetToUpload();
    });
}

function checkStatus() {
    if (!currentJobId) return;

    fetch(`/status/${currentJobId}`)
        .then(response => response.json())
        .then(data => {
            updateDetailedProgress(data);
            
            if (data.status === 'completed') {
                clearInterval(statusCheckInterval);
                setTimeout(() => {
                    window.location.href = `/transcription/${data.transcription_id}`;
                }, 1000);
            } else if (data.status === 'failed') {
                clearInterval(statusCheckInterval);
                alert('Transcription failed: ' + (data.error || 'Unknown error'));
                resetToUpload();
            }
        })
        .catch(error => {
            console.error('Error checking status:', error);
        });
}

function updateDetailedProgress(data) {
    const progress = data.progress || 0;
    const stage = data.stage || 'Processing...';
    const stageName = data.stage_name || 'processing';
    const substage = data.substage || null;
    const substageProgress = data.substage_progress || 0;
    
    // Update main progress bar
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');
    progressFill.style.width = Math.round(progress) + '%';
    progressText.textContent = Math.round(progress) + '%';
    
    // Update status text
    document.getElementById('statusText').textContent = stage;
    
    // Update stage indicators
    updateStageIndicators(stageName);
    
    // Update detailed stage breakdown
    updateStageBreakdown(stageName, substage, substageProgress);
}

function updateStageIndicators(stageName) {
    // Define stage mapping
    const stageMap = {
        'upload': 0,
        'loading': 1,
        'transcription': 2,
        'ai_analysis': 3,
        'saving': 4,
        'complete': 5
    };
    
    const currentStageIndex = stageMap[stageName] || 0;
    
    // Update visual stage indicators (the 3 main stages)
    const stages = ['stage1', 'stage2', 'stage3'];
    stages.forEach((stageId, index) => {
        const element = document.getElementById(stageId);
        if (element) {
            if (index < Math.floor(currentStageIndex / 2)) {
                element.classList.add('active', 'completed');
            } else if (index === Math.floor(currentStageIndex / 2)) {
                element.classList.add('active');
                element.classList.remove('completed');
            } else {
                element.classList.remove('active', 'completed');
            }
        }
    });
}

function updateStageBreakdown(stageName, substage, substageProgress) {
    // Update detailed breakdown section
    const breakdownElement = document.getElementById('stageBreakdown');
    if (!breakdownElement) return;
    
    let breakdownHTML = '';
    
    // Transcription stage
    if (stageName === 'transcription' || stageName === 'ai_analysis' || stageName === 'saving' || stageName === 'complete') {
        const transcriptionPercent = stageName === 'transcription' ? substageProgress : 100;
        breakdownHTML += createStageItem('Transcription', transcriptionPercent, stageName === 'transcription');
    }
    
    // AI Analysis stage
    if (stageName === 'ai_analysis' || stageName === 'saving' || stageName === 'complete') {
        const aiPercent = stageName === 'ai_analysis' ? substageProgress : (stageName === 'saving' || stageName === 'complete' ? 100 : 0);
        const aiLabel = substage ? `AI Analysis (${substage})` : 'AI Analysis';
        breakdownHTML += createStageItem(aiLabel, aiPercent, stageName === 'ai_analysis');
    }
    
    // Saving stage
    if (stageName === 'saving' || stageName === 'complete') {
        const savingPercent = stageName === 'saving' ? substageProgress : 100;
        breakdownHTML += createStageItem('Saving Files', savingPercent, stageName === 'saving');
    }
    
    breakdownElement.innerHTML = breakdownHTML || '<p style="text-align: center; color: var(--text-secondary); padding: 1rem;">Initializing...</p>';
}

function createStageItem(label, percent, isActive) {
    const statusIcon = percent === 100 ? '✅' : (isActive ? '⏳' : '⏸️');
    const statusClass = percent === 100 ? 'completed' : (isActive ? 'active' : 'pending');
    
    return `
        <div class="stage-breakdown-item ${statusClass}">
            <div class="stage-breakdown-header">
                <span class="stage-breakdown-icon">${statusIcon}</span>
                <span class="stage-breakdown-label">${label}</span>
                <span class="stage-breakdown-percent">${Math.round(percent)}%</span>
            </div>
            <div class="stage-breakdown-bar">
                <div class="stage-breakdown-fill" style="width: ${percent}%"></div>
            </div>
        </div>
    `;
}

function updateProgress(progress) {
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');
    
    progressFill.style.width = Math.round(progress) + '%';
    progressText.textContent = Math.round(progress) + '%';
}

function updateStage(text) {
    document.getElementById('statusText').textContent = text;
}

function setStageActive(stageNum) {
    for (let i = 1; i <= 3; i++) {
        const stage = document.getElementById(`stage${i}`);
        if (i <= stageNum) {
            stage.classList.add('active');
        } else {
            stage.classList.remove('active');
        }
    }
}

function resetToUpload() {
    if (statusCheckInterval) {
        clearInterval(statusCheckInterval);
    }
    
    document.getElementById('uploadSection').style.display = 'block';
    document.getElementById('progressSection').style.display = 'none';
    
    document.getElementById('uploadForm').reset();
    document.getElementById('fileName').textContent = 'Choose audio or video file';
    document.getElementById('submitBtn').disabled = false;
    document.getElementById('submitBtn').innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="17 8 12 3 7 8"></polyline><line x1="12" y1="3" x2="12" y2="15"></line></svg> Start Transcription';
    
    document.getElementById('progressFill').style.width = '0%';
    document.getElementById('progressText').textContent = '0%';
    
    const breakdownElement = document.getElementById('stageBreakdown');
    if (breakdownElement) {
        breakdownElement.innerHTML = '';
    }
    
    currentJobId = null;
}