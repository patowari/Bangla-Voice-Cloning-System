// API Configuration
const API_BASE = 'http://localhost:8000';

// State
let uploadedFiles = [];
let recordedBlob = null;
let mediaRecorder = null;
let recordingStartTime = null;
let recordingInterval = null;
let registeredVoiceId = null;

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const audioFileInput = document.getElementById('audioFile');
const uploadedFilesContainer = document.getElementById('uploadedFiles');
const recordBtn = document.getElementById('recordBtn');
const recordIcon = document.getElementById('recordIcon');
const recordText = document.getElementById('recordText');
const recordTime = document.getElementById('recordTime');
const voiceNameInput = document.getElementById('voiceName');
const registerBtn = document.getElementById('registerBtn');
const voiceSelect = document.getElementById('voiceSelect');
const banglaText = document.getElementById('banglaText');
const speedSlider = document.getElementById('speed');
const speedValue = document.getElementById('speedValue');
const synthesizeBtn = document.getElementById('synthesizeBtn');
const loadingDiv = document.getElementById('loading');
const playerSection = document.getElementById('playerSection');
const audioPlayer = document.getElementById('audioPlayer');
const downloadBtn = document.getElementById('downloadBtn');
const newSynthBtn = document.getElementById('newSynthBtn');
const step2 = document.getElementById('step2');
const voiceIdSpan = document.getElementById('voiceId');
const registeredNameSpan = document.getElementById('registeredName');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    initUpload();
    initRecorder();
    initSynthesis();
    loadVoices();
    checkVoiceCloningStatus();
});

// ============ Upload Functionality ============
function initUpload() {
    uploadArea.addEventListener('click', () => audioFileInput.click());
    
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        handleFiles(e.dataTransfer.files);
    });
    
    audioFileInput.addEventListener('change', (e) => {
        handleFiles(e.target.files);
    });
}

function handleFiles(files) {
    for (const file of files) {
        if (file.type.startsWith('audio/')) {
            uploadedFiles.push(file);
        }
    }
    updateFileList();
    updateRegisterButton();
}

function updateFileList() {
    uploadedFilesContainer.innerHTML = '';
    
    uploadedFiles.forEach((file, index) => {
        const item = document.createElement('div');
        item.className = 'file-item';
        item.innerHTML = `
            <span class="name">🎵 ${file.name}</span>
            <span class="size">${formatSize(file.size)}</span>
            <button class="remove" onclick="removeFile(${index})">✕</button>
        `;
        uploadedFilesContainer.appendChild(item);
    });
    
    // Add recorded audio if exists
    if (recordedBlob) {
        const item = document.createElement('div');
        item.className = 'file-item';
        item.innerHTML = `
            <span class="name">🎤 রেকর্ডেড অডিও</span>
            <span class="size">${formatSize(recordedBlob.size)}</span>
            <button class="remove" onclick="removeRecording()">✕</button>
        `;
        uploadedFilesContainer.appendChild(item);
    }
}

function removeFile(index) {
    uploadedFiles.splice(index, 1);
    updateFileList();
    updateRegisterButton();
}

function removeRecording() {
    recordedBlob = null;
    updateFileList();
    updateRegisterButton();
}

function formatSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function updateRegisterButton() {
    const hasFiles = uploadedFiles.length > 0 || recordedBlob;
    registerBtn.disabled = !hasFiles;
}

// ============ Recording Functionality ============
function initRecorder() {
    recordBtn.addEventListener('click', toggleRecording);
}

async function toggleRecording() {
    if (mediaRecorder && mediaRecorder.state === 'recording') {
        stopRecording();
    } else {
        await startRecording();
    }
}

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream);
        const chunks = [];
        
        mediaRecorder.ondataavailable = (e) => chunks.push(e.data);
        
        mediaRecorder.onstop = () => {
            recordedBlob = new Blob(chunks, { type: 'audio/webm' });
            stream.getTracks().forEach(track => track.stop());
            updateFileList();
            updateRegisterButton();
        };
        
        mediaRecorder.start();
        recordingStartTime = Date.now();
        
        recordBtn.classList.add('recording');
        recordIcon.textContent = '⏹️';
        recordText.textContent = 'রেকর্ড বন্ধ';
        
        recordingInterval = setInterval(updateRecordingTime, 100);
        
    } catch (err) {
        console.error('Recording error:', err);
        alert('মাইক্রোফোন অ্যাক্সেস করতে পারছি না। অনুগ্রহ করে অনুমতি দিন।');
    }
}

function stopRecording() {
    if (mediaRecorder) {
        mediaRecorder.stop();
        clearInterval(recordingInterval);
        
        recordBtn.classList.remove('recording');
        recordIcon.textContent = '🔴';
        recordText.textContent = 'রেকর্ড শুরু';
    }
}

function updateRecordingTime() {
    const elapsed = Date.now() - recordingStartTime;
    const seconds = Math.floor(elapsed / 1000);
    const minutes = Math.floor(seconds / 60);
    const secs = seconds % 60;
    recordTime.textContent = `${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

// ============ Voice Registration ============
registerBtn.addEventListener('click', registerVoice);

async function registerVoice() {
    const voiceName = voiceNameInput.value.trim() || 'My Voice';
    
    registerBtn.disabled = true;
    registerBtn.textContent = '⏳ প্রসেসিং... ভয়েস বিশ্লেষণ চলছে';
    
    try {
        const formData = new FormData();
        formData.append('name', voiceName);
        
        // Add uploaded files
        uploadedFiles.forEach((file, i) => {
            formData.append('audio_files', file);
        });
        
        // Add recorded audio
        if (recordedBlob) {
            formData.append('audio_files', recordedBlob, 'recording.webm');
        }
        
        const response = await fetch(`${API_BASE}/api/v1/voices/register`, {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error('Registration failed');
        }
        
        const data = await response.json();
        registeredVoiceId = data.voice_id;
        
        // Show success
        step2.style.display = 'block';
        voiceIdSpan.textContent = registeredVoiceId;
        registeredNameSpan.textContent = voiceName;
        
        // Show voice profile info if available
        if (data.voice_profile && data.voice_profile.pitch_mean) {
            const pitch = data.voice_profile.pitch_mean.toFixed(1);
            const profileInfo = document.createElement('p');
            profileInfo.innerHTML = `<strong>পিচ:</strong> ${pitch} Hz`;
            document.querySelector('.voice-info').appendChild(profileInfo);
        }
        
        // Add training button if voice cloning is not available
        const voiceInfoDiv = document.querySelector('.voice-info');
        if (voiceInfoDiv) {
            const trainBtn = document.createElement('button');
            trainBtn.id = `train-btn-${registeredVoiceId}`;
            trainBtn.className = 'train-voice-btn';
            trainBtn.style.cssText = `
                margin-top: 10px;
                padding: 10px 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                border-radius: 8px;
                cursor: pointer;
                font-size: 14px;
                display: block;
                width: 100%;
            `;
            trainBtn.textContent = '🎯 ভয়েস ট্রেন করুন (উন্নত মানের জন্য)';
            trainBtn.onclick = () => trainVoice(registeredVoiceId);
            voiceInfoDiv.appendChild(trainBtn);
            
            // Show training info
            const trainInfo = document.createElement('p');
            trainInfo.style.cssText = 'font-size: 12px; color: #666; margin-top: 5px;';
            trainInfo.innerHTML = '💡 ভয়েস ট্রেন করলে আরও সঠিক কণ্ঠস্বর পাবেন';
            voiceInfoDiv.appendChild(trainInfo);
        }
        
        // Add to voice select
        const option = document.createElement('option');
        option.value = registeredVoiceId;
        option.textContent = `🎤 ${voiceName} (আপনার কণ্ঠ)`;
        option.selected = true;
        voiceSelect.appendChild(option);
        
        // Reset
        uploadedFiles = [];
        recordedBlob = null;
        updateFileList();
        
        alert('✅ আপনার ভয়েস সফলভাবে রেজিস্টার হয়েছে! এখন টেক্সট লিখে স্পিচ তৈরি করুন।');
        
    } catch (err) {
        console.error('Registration error:', err);
        alert('ভয়েস রেজিস্ট্রেশন ব্যর্থ হয়েছে। আবার চেষ্টা করুন।');
    } finally {
        registerBtn.disabled = false;
        registerBtn.textContent = '🔄 ভয়েস রেজিস্টার করুন';
        updateRegisterButton();
    }
}

// ============ Synthesis ============
function initSynthesis() {
    speedSlider.addEventListener('input', () => {
        speedValue.textContent = speedSlider.value + 'x';
    });
    
    synthesizeBtn.addEventListener('click', synthesize);
    downloadBtn.addEventListener('click', downloadAudio);
    newSynthBtn.addEventListener('click', () => {
        playerSection.style.display = 'none';
        banglaText.value = '';
    });
}

async function loadVoices() {
    try {
        const response = await fetch(`${API_BASE}/api/v1/voices`);
        if (response.ok) {
            const voices = await response.json();
            voices.forEach(voice => {
                const option = document.createElement('option');
                option.value = voice.id;
                option.textContent = `🎤 ${voice.name}`;
                voiceSelect.appendChild(option);
            });
        }
    } catch (err) {
        console.log('Could not load voices:', err);
    }
}

async function synthesize() {
    const text = banglaText.value.trim();
    if (!text) {
        alert('অনুগ্রহ করে বাংলা টেক্সট লিখুন');
        return;
    }
    
    const voiceId = voiceSelect.value;
    const speed = parseFloat(speedSlider.value);
    
    synthesizeBtn.disabled = true;
    loadingDiv.style.display = 'block';
    playerSection.style.display = 'none';
    
    try {
        const response = await fetch(`${API_BASE}/api/v1/synthesize`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                text: text,
                voice_id: voiceId || null,
                speaking_rate: speed
            })
        });
        
        if (!response.ok) {
            throw new Error('Synthesis failed');
        }
        
        const blob = await response.blob();
        const url = URL.createObjectURL(blob);
        
        audioPlayer.src = url;
        playerSection.style.display = 'block';
        audioPlayer.play();
        
    } catch (err) {
        console.error('Synthesis error:', err);
        alert('স্পিচ তৈরি ব্যর্থ হয়েছে। সার্ভার চালু আছে কিনা দেখুন।');
    } finally {
        synthesizeBtn.disabled = false;
        loadingDiv.style.display = 'none';
    }
}

function downloadAudio() {
    const url = audioPlayer.src;
    if (!url) return;
    
    const a = document.createElement('a');
    a.href = url;
    a.download = 'bangla_speech.wav';
    a.click();
}

// ============ Voice Cloning Status ============
let voiceCloningAvailable = false;

async function checkVoiceCloningStatus() {
    try {
        const response = await fetch(`${API_BASE}/api/v1/voices/status/cloning`);
        if (response.ok) {
            const status = await response.json();
            voiceCloningAvailable = status.voice_cloning_available;
            
            // Show status banner
            const banner = document.createElement('div');
            banner.id = 'cloning-status-banner';
            banner.style.cssText = `
                padding: 15px 20px;
                margin: 10px 0;
                border-radius: 8px;
                font-size: 14px;
                line-height: 1.6;
            `;
            
            if (status.voice_cloning_available) {
                banner.style.backgroundColor = '#d4edda';
                banner.style.border = '1px solid #c3e6cb';
                banner.style.color = '#155724';
                banner.innerHTML = `
                    <strong>✅ ভয়েস ক্লোনিং সক্রিয়!</strong><br>
                    আপনার ভয়েস স্যাম্পল ব্যবহার করে আপনার কণ্ঠস্বরে বাংলা স্পিচ তৈরি করতে পারবেন।<br>
                    <small>TTS ব্যাকএন্ড: ${status.tts_backend}</small>
                `;
            } else {
                banner.style.backgroundColor = '#fff3cd';
                banner.style.border = '1px solid #ffeeba';
                banner.style.color = '#856404';
                banner.innerHTML = `
                    <strong>⚠️ সতর্কতা: ভয়েস ক্লোনিং বর্তমানে নিষ্ক্রিয়</strong><br>
                    আপনার ভয়েস স্যাম্পল গ্রহণ করা হচ্ছে কিন্তু ডিফল্ট Microsoft ভয়েস ব্যবহার হবে।<br>
                    <strong>প্রকৃত ভয়েস ক্লোনিং চালু করতে:</strong><br>
                    ${status.recommendations.map(r => `• ${r}`).join('<br>')}
                    <br><br>
                    <em>অথবা "ভয়েস ট্রেন করুন" বাটনে ক্লিক করুন উন্নত ফলাফলের জন্য।</em>
                `;
            }
            
            // Insert in status container
            const container = document.getElementById('cloning-status-container');
            if (container) {
                container.appendChild(banner);
            }
        }
    } catch (err) {
        console.log('Could not check voice cloning status:', err);
    }
}

// ============ Voice Training ============
async function trainVoice(voiceId) {
    const trainBtn = document.getElementById(`train-btn-${voiceId}`);
    if (trainBtn) {
        trainBtn.disabled = true;
        trainBtn.textContent = '⏳ ট্রেনিং শুরু হচ্ছে...';
    }
    
    try {
        const response = await fetch(`${API_BASE}/api/v1/voices/${voiceId}/train`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                epochs: 50,
                mode: 'speaker_adaptation'
            })
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Training failed');
        }
        
        const data = await response.json();
        alert(`✅ ${data.message}`);
        
    } catch (err) {
        console.error('Training error:', err);
        alert(`❌ ট্রেনিং ব্যর্থ: ${err.message}`);
    } finally {
        if (trainBtn) {
            trainBtn.disabled = false;
            trainBtn.textContent = '🎯 ভয়েস ট্রেন করুন';
        }
    }
}
