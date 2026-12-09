"""
Filename: app.py
Main Flask application with authentication, dashboard, transcription management, speaker diarization, and educational analytics
Enhanced with detailed progress tracking
"""

import os
import json
import sqlite3
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for, session, flash
from werkzeug.utils import secure_filename
from functools import wraps
import secrets
from ai_transcriber import TranscriptionService, AIAnalyzer, HF_TOKEN
from educational_analyzer import EducationalAnalyzer
import threading


app = Flask(__name__)

# Security Configuration - Use environment variables in production
app.secret_key = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production-' + secrets.token_hex(16))

# Configuration
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
DATABASE_FOLDER = 'database'
ALLOWED_EXTENSIONS = {'mp3', 'wav', 'm4a', 'flac', 'ogg', 'mp4', 'avi', 'mov', 'mkv'}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB

# Authorized user - Use environment variables in production
AUTHORIZED_EMAIL = os.getenv('ADMIN_EMAIL', 'user@example.com')
AUTHORIZED_PASSWORD = os.getenv('ADMIN_PASSWORD', 'transcribe2024')

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(DATABASE_FOLDER, exist_ok=True)

# Initialize services
transcription_service = TranscriptionService()
ai_analyzer = AIAnalyzer()
educational_analyzer = EducationalAnalyzer()

# Store job status
jobs = {}
jobs_lock = threading.Lock()


# Database initialization
def init_db():
    """Initialize SQLite database"""
    conn = sqlite3.connect(os.path.join(DATABASE_FOLDER, 'transcriptions.db'))
    c = conn.cursor()
    
    # Check if diarization columns exist, if not add them
    c.execute("PRAGMA table_info(transcriptions)")
    columns = [column[1] for column in c.fetchall()]
    
    c.execute('''CREATE TABLE IF NOT EXISTS transcriptions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  filename TEXT NOT NULL,
                  original_filename TEXT NOT NULL,
                  duration REAL,
                  language TEXT,
                  model TEXT,
                  status TEXT,
                  created_at TIMESTAMP,
                  completed_at TIMESTAMP,
                  txt_path TEXT,
                  json_path TEXT,
                  segments_count INTEGER,
                  processing_time REAL,
                  summary TEXT,
                  action_items TEXT,
                  keywords TEXT,
                  sentiment TEXT,
                  auto_title TEXT)''')
    
    # Add diarization columns if they don't exist
    if 'diarization_enabled' not in columns:
        c.execute('ALTER TABLE transcriptions ADD COLUMN diarization_enabled BOOLEAN DEFAULT 0')
    if 'num_speakers' not in columns:
        c.execute('ALTER TABLE transcriptions ADD COLUMN num_speakers INTEGER')
    
    conn.commit()
    conn.close()

init_db()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def login_required(f):
    """Decorator to require login"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def get_db():
    """Get database connection"""
    conn = sqlite3.connect(os.path.join(DATABASE_FOLDER, 'transcriptions.db'))
    conn.row_factory = sqlite3.Row
    return conn

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        if email == AUTHORIZED_EMAIL and password == AUTHORIZED_PASSWORD:
            session['logged_in'] = True
            session['email'] = email
            flash('Successfully logged in!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid credentials or unauthorized access', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Successfully logged out', 'success')
    return redirect(url_for('login'))

@app.route('/')
@login_required
def dashboard():
    """Main dashboard showing all transcriptions"""
    conn = get_db()
    transcriptions = conn.execute(
        'SELECT * FROM transcriptions ORDER BY created_at DESC'
    ).fetchall()
    conn.close()
    
    # Return dashboard HTML
    trans_list = []
    for t in transcriptions:
        trans_list.append({
            'id': t['id'],
            'title': t['auto_title'] or t['original_filename'],
            'filename': t['original_filename'],
            'status': t['status'],
            'duration': t['duration'],
            'segments': t['segments_count'],
            'created': t['created_at'][:10] if t['created_at'] else '-',
            'summary': t['summary'][:150] + '...' if t['summary'] and len(t['summary']) > 150 else t['summary'],
            'sentiment': json.loads(t['sentiment'])['sentiment'] if t['sentiment'] else None,
            'diarization_enabled': t['diarization_enabled'] if 'diarization_enabled' in t.keys() else 0,
            'num_speakers': t['num_speakers'] if 'num_speakers' in t.keys() else None
        })
    
    return render_template('dashboard.html', transcriptions=trans_list)

@app.route('/transcribe')
@login_required
def transcribe_page():
    """Transcription upload page"""
    return render_template('transcribe.html')

@app.route('/upload', methods=['POST'])
@login_required
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']

        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400

        # Save file
        original_filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{original_filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        try:
            file.save(filepath)
        except Exception as e:
            return jsonify({'error': f'Failed to save file: {str(e)}'}), 500

        # Audio validation
        enable_diarization = request.form.get('enable_diarization', 'false').lower() == 'true'
        
        if hasattr(transcription_service, 'validate_audio'):
            is_valid, error_msg, info = transcription_service.validate_audio(
                filepath, 
                check_diarization=enable_diarization
            )
            
            if not is_valid:
                try:
                    os.remove(filepath)
                except:
                    pass
                return jsonify({'error': f'Validation Failed: {error_msg}'}), 400
        else:
            print("⚠️ validate_audio method missing in TranscriptionService. Skipping pre-check.")

        # Get other options
        language = request.form.get('language', 'en')
        model_name = request.form.get('model', 'large-v3')
        enable_vad = request.form.get('enable_vad', 'true').lower() == 'true'
        merge_segments = request.form.get('merge_segments', 'true').lower() == 'true'
        enable_ai_analysis = request.form.get('enable_ai_analysis', 'true').lower() == 'true'

        min_speakers = request.form.get('min_speakers', None)
        max_speakers = request.form.get('max_speakers', None)

        if min_speakers:
            try: min_speakers = int(min_speakers)
            except: min_speakers = None

        if max_speakers:
            try: max_speakers = int(max_speakers)
            except: max_speakers = None

        # Create DB entry
        conn = get_db()
        c = conn.cursor()
        c.execute(
            '''INSERT INTO transcriptions 
               (filename, original_filename, language, model, status, created_at, diarization_enabled)
               VALUES (?, ?, ?, ?, ?, ?, ?)''',
            (filename, original_filename, language, model_name, 'processing', datetime.now(), enable_diarization)
        )
        transcription_id = c.lastrowid
        conn.commit()
        conn.close()

        job_id = str(transcription_id)

        with jobs_lock:
            jobs[job_id] = {
                'status': 'processing',
                'progress': 0,
                'transcription_id': transcription_id,
                'stage': 'Starting...',
                'stage_name': 'upload',
                'substage': None,
                'substage_progress': 0
            }

        def process_transcription():
            """Background transcription processing with detailed progress"""
            try:
                start_time = datetime.now()
                
                # Stage 1: Initialization
                update_job_status(job_id, 0, 'Initializing...', stage_name='upload')
                
                update_job_status(job_id, 5, 'Loading audio file...', stage_name='loading')
                
                update_job_status(job_id, 10, 'Validating audio...', stage_name='loading')
                
                # Get audio duration for progress calculation
                try:
                    audio = transcription_service.load_audio(filepath)
                    duration_seconds = len(audio) / 16000
                    update_job_status(job_id, 15, f'Audio loaded: {duration_seconds:.1f}s', stage_name='transcription')
                except:
                    duration_seconds = 0
                
                # Stage 2: Transcription with detailed progress
                update_job_status(job_id, 20, 'Starting transcription...', stage_name='transcription', substage_progress=0)
                
                def transcription_progress(progress_percent):
                    """Called during transcription with progress 0-100"""
                    # Map 0-100 to 20-65 range
                    overall_progress = 20 + int(progress_percent * 0.45)
                    update_job_status(
                        job_id, 
                        overall_progress, 
                        f'Transcribing audio: {int(progress_percent)}%',
                        stage_name='transcription',
                        substage_progress=progress_percent
                    )
                
                result = transcription_service.transcribe(
                    filepath,
                    model_name=model_name,
                    language=language if language else None,
                    enable_vad=enable_vad,
                    merge_segments_flag=merge_segments,
                    enable_diarization=enable_diarization,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    progress_callback=transcription_progress
                )
                
                segments_count = len(result['segments'])
                update_job_status(
                    job_id, 
                    65, 
                    f'Transcription complete: {segments_count} segments',
                    stage_name='transcription',
                    substage_progress=100
                )

                # Stage 3: AI Analysis with substages
                ai_results = {}
                if enable_ai_analysis:
                    update_job_status(job_id, 70, 'Starting AI analysis...', stage_name='ai_analysis', substage='initializing', substage_progress=0)
                    
                    update_job_status(job_id, 72, 'Generating summary...', stage_name='ai_analysis', substage='summary', substage_progress=20)
                    ai_results = ai_analyzer.analyze_full(result['text'])
                    
                    update_job_status(job_id, 80, 'Extracting keywords...', stage_name='ai_analysis', substage='keywords', substage_progress=60)
                    
                    update_job_status(job_id, 85, 'Analyzing sentiment...', stage_name='ai_analysis', substage='sentiment', substage_progress=80)
                    
                    update_job_status(job_id, 90, 'AI analysis complete', stage_name='ai_analysis', substage_progress=100)
                else:
                    update_job_status(job_id, 90, 'Skipping AI analysis', stage_name='processing')

                # Stage 4: File Generation
                update_job_status(job_id, 92, 'Generating text file...', stage_name='saving', substage_progress=30)
                
                base_filename = filename.rsplit('.', 1)[0]
                txt_path = os.path.join(OUTPUT_FOLDER, f"{base_filename}_transcript.txt")
                json_path = os.path.join(OUTPUT_FOLDER, f"{base_filename}_transcript.json")

                # Save TXT
                with open(txt_path, 'w', encoding='utf-8') as f:
                    for seg in result['segments']:
                        speaker_label = f"[{seg['speaker']}] " if 'speaker' in seg and seg['speaker'] else ""
                        timestamp = f"[{seg['start']:.2f}s - {seg['end']:.2f}s]"
                        f.write(f"{speaker_label}{timestamp} {seg['text']}\n")
                
                update_job_status(job_id, 95, 'Generating JSON file...', stage_name='saving', substage_progress=60)
                
                # Save JSON
                output_data = {
                    'text': result['text'],
                    'segments': result['segments'],
                    'language': result.get('language', language),
                    'duration': result['duration'],
                    'ai_analysis': ai_results if enable_ai_analysis else None,
                }

                if enable_diarization and 'num_speakers' in result:
                    output_data['num_speakers'] = result['num_speakers']

                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(output_data, f, indent=2, ensure_ascii=False)
                
                update_job_status(job_id, 97, 'Updating database...', stage_name='saving', substage_progress=90)
                
                # Update database
                conn = get_db()
                c = conn.cursor()
                
                update_dict = {
                    'status': 'completed',
                    'completed_at': datetime.now(),
                    'duration': result['duration'],
                    'language': result.get('language', language),
                    'txt_path': txt_path,
                    'json_path': json_path,
                    'segments_count': len(result['segments']),
                    'processing_time': (datetime.now() - start_time).total_seconds()
                }

                if enable_ai_analysis:
                    update_dict['summary'] = ai_results.get('summary', '')
                    update_dict['action_items'] = json.dumps(ai_results.get('action_items', []))
                    update_dict['keywords'] = json.dumps(ai_results.get('keywords', []))
                    update_dict['sentiment'] = json.dumps(ai_results.get('sentiment', {}))
                    update_dict['auto_title'] = ai_results.get('title', '')

                if enable_diarization and 'num_speakers' in result:
                    update_dict['num_speakers'] = result['num_speakers']

                set_clause = ', '.join([f"{k} = ?" for k in update_dict.keys()])
                values = list(update_dict.values()) + [transcription_id]
                
                c.execute(f'UPDATE transcriptions SET {set_clause} WHERE id = ?', values)
                conn.commit()
                conn.close()

                update_job_status(job_id, 100, 'Complete!', stage_name='complete', substage_progress=100)

                with jobs_lock:
                    jobs[job_id]['status'] = 'completed'
                    jobs[job_id]['transcription_id'] = transcription_id

            except Exception as e:
                print(f"❌ Processing error: {str(e)}")
                import traceback
                traceback.print_exc()
                
                conn = get_db()
                c = conn.cursor()
                c.execute('UPDATE transcriptions SET status = ? WHERE id = ?', ('failed', transcription_id))
                conn.commit()
                conn.close()

                with jobs_lock:
                    jobs[job_id]['status'] = 'failed'
                    jobs[job_id]['error'] = str(e)

        thread = threading.Thread(target=process_transcription)
        thread.daemon = True
        thread.start()

        return jsonify({'job_id': job_id, 'transcription_id': transcription_id})

    except Exception as e:
        print(f"Upload error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500

def update_progress(job_id, progress):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id]['progress'] = progress

def update_job_status(job_id, progress=None, stage=None, stage_name=None, substage=None, substage_progress=None):
    """
    Update job status with detailed information
    
    Args:
        job_id: The job ID
        progress: Overall progress (0-100)
        stage: Human-readable stage description
        stage_name: Machine-readable stage name (upload, loading, transcription, ai_analysis, saving, complete)
        substage: Current substage within the stage
        substage_progress: Progress within current substage (0-100)
    """
    with jobs_lock:
        if job_id in jobs:
            if progress is not None:
                jobs[job_id]['progress'] = progress
            if stage is not None:
                jobs[job_id]['stage'] = stage
            if stage_name is not None:
                jobs[job_id]['stage_name'] = stage_name
            if substage is not None:
                jobs[job_id]['substage'] = substage
            if substage_progress is not None:
                jobs[job_id]['substage_progress'] = substage_progress

@app.route('/status/<job_id>')
@login_required
def get_status(job_id):
    with jobs_lock:
        if job_id not in jobs:
            return jsonify({'error': 'Job not found'}), 404
        return jsonify(jobs[job_id])

@app.route('/transcription/<int:transcription_id>')
@login_required
def view_transcription(transcription_id):
    """View detailed transcription page"""
    conn = get_db()
    transcription = conn.execute(
        'SELECT * FROM transcriptions WHERE id = ?', (transcription_id,)
    ).fetchone()
    conn.close()
    
    if not transcription:
        flash('Transcription not found', 'error')
        return redirect(url_for('dashboard'))
    
    # Load segments from JSON file
    segments = []
    if transcription['json_path'] and os.path.exists(transcription['json_path']):
        with open(transcription['json_path'], 'r', encoding='utf-8') as f:
            data = json.load(f)
            segments = data.get('segments', [])
    
    # Parse JSON strings from database
    action_items = []
    if transcription['action_items']:
        try:
            action_items = json.loads(transcription['action_items'])
        except:
            action_items = []
    
    keywords = []
    if transcription['keywords']:
        try:
            keywords = json.loads(transcription['keywords'])
        except:
            keywords = []
    
    sentiment = None
    if transcription['sentiment']:
        try:
            sentiment = json.loads(transcription['sentiment'])
        except:
            sentiment = None
    
    return render_template('view_transcription.html', 
                          transcription=transcription, 
                          segments=segments,
                          action_items=action_items,
                          keywords=keywords,
                          sentiment=sentiment)

@app.route('/player/<int:transcription_id>')
@login_required
def interactive_player(transcription_id):
    """View interactive synchronized player"""
    conn = get_db()
    transcription = conn.execute(
        'SELECT * FROM transcriptions WHERE id = ?', (transcription_id,)
    ).fetchone()
    conn.close()
    
    if not transcription:
        flash('Transcription not found', 'error')
        return redirect(url_for('dashboard'))
    
    if transcription['status'] != 'completed':
        flash('Transcription not yet completed', 'error')
        return redirect(url_for('dashboard'))
    
    json_filename = os.path.basename(transcription['json_path']) if transcription['json_path'] else None
    audio_filename = transcription['filename']
    
    return render_template('interactive_player.html',
                          transcription_id=transcription_id,
                          json_filename=json_filename,
                          audio_filename=audio_filename,
                          title=transcription['auto_title'] or transcription['original_filename'])

@app.route('/outputs/<path:filename>')
def serve_output(filename):
    """Serve output files"""
    return send_file(os.path.join(OUTPUT_FOLDER, filename))

@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    """Serve uploaded audio files"""
    return send_file(os.path.join(UPLOAD_FOLDER, filename))

@app.route('/download/<int:transcription_id>/<file_type>')
@login_required
def download_file(transcription_id, file_type):
    conn = get_db()
    transcription = conn.execute(
        'SELECT * FROM transcriptions WHERE id = ?', (transcription_id,)
    ).fetchone()
    conn.close()
    
    if not transcription:
        return jsonify({'error': 'Transcription not found'}), 404
    
    if transcription['status'] != 'completed':
        return jsonify({'error': 'Transcription not completed'}), 400
    
    try:
        if file_type == 'txt' and transcription['txt_path']:
            return send_file(transcription['txt_path'], as_attachment=True)
        elif file_type == 'json' and transcription['json_path']:
            return send_file(transcription['json_path'], as_attachment=True)
        else:
            return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': f'Error downloading file: {str(e)}'}), 500

@app.route('/delete/<int:transcription_id>', methods=['POST'])
@login_required
def delete_transcription(transcription_id):
    """Delete a transcription"""
    conn = get_db()
    transcription = conn.execute(
        'SELECT * FROM transcriptions WHERE id = ?', (transcription_id,)
    ).fetchone()
    
    if transcription:
        try:
            if transcription['txt_path'] and os.path.exists(transcription['txt_path']):
                os.remove(transcription['txt_path'])
        except OSError as e:
            print(f"Error deleting TXT file: {e}")
        
        try:
            if transcription['json_path'] and os.path.exists(transcription['json_path']):
                os.remove(transcription['json_path'])
        except OSError as e:
            print(f"Error deleting JSON file: {e}")
        
        try:
            audio_path = os.path.join(UPLOAD_FOLDER, transcription['filename'])
            if os.path.exists(audio_path):
                os.remove(audio_path)
        except OSError as e:
            print(f"Error deleting audio file: {e}")
        
        conn.execute('DELETE FROM transcriptions WHERE id = ?', (transcription_id,))
        conn.commit()
        flash('Transcription deleted successfully', 'success')
    
    conn.close()
    return redirect(url_for('dashboard'))

@app.route('/model-info')
@login_required
def model_info():
    info = transcription_service.get_model_info()
    return jsonify(info)

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    })

# ============================================================================
# EDUCATIONAL ANALYTICS ROUTES
# ============================================================================

@app.route('/transcription/<int:transcription_id>/analytics')
@login_required
def educational_analytics(transcription_id):
    """View educational analytics for a transcription"""
    conn = sqlite3.connect(os.path.join(DATABASE_FOLDER, 'transcriptions.db'))
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    c.execute('SELECT * FROM transcriptions WHERE id = ?', (transcription_id,))
    row = c.fetchone()
    conn.close()
    
    if not row:
        flash('Transcription not found', 'error')
        return redirect(url_for('dashboard'))
    
    transcription = dict(row)
    
    segments = []
    if transcription['json_path'] and os.path.exists(transcription['json_path']):
        with open(transcription['json_path'], 'r', encoding='utf-8') as f:
            data = json.load(f)
            segments = data.get('segments', [])
    
    if not transcription.get('diarization_enabled') or not segments:
        return render_template('educational_analytics.html',
                             transcription=transcription,
                             educational_data=None)
    
    teacher_speakers, student_speakers = _auto_detect_roles(segments)
    
    educational_data = educational_analyzer.analyze_educational_conversation(
        segments,
        teacher_speakers=teacher_speakers,
        student_speakers=student_speakers
    )
    
    return render_template('educational_analytics.html',
                         transcription=transcription,
                         segments=segments,
                         educational_data=educational_data)

@app.route('/api/transcription/<int:transcription_id>/educational-analysis')
@login_required
def get_educational_analysis(transcription_id):
    """API endpoint to get educational analysis data as JSON"""
    conn = sqlite3.connect(os.path.join(DATABASE_FOLDER, 'transcriptions.db'))
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    c.execute('SELECT * FROM transcriptions WHERE id = ?', (transcription_id,))
    row = c.fetchone()
    conn.close()
    
    if not row:
        return jsonify({'error': 'Transcription not found'}), 404
    
    transcription = dict(row)
    
    segments = []
    if transcription['json_path'] and os.path.exists(transcription['json_path']):
        with open(transcription['json_path'], 'r', encoding='utf-8') as f:
            data = json.load(f)
            segments = data.get('segments', [])
    
    if not transcription.get('diarization_enabled') or not segments:
        return jsonify({
            'error': 'Speaker diarization is required for educational analysis'
        }), 400
    
    teacher_speakers, student_speakers = _auto_detect_roles(segments)
    
    educational_data = educational_analyzer.analyze_educational_conversation(
        segments,
        teacher_speakers=teacher_speakers,
        student_speakers=student_speakers
    )
    
    return jsonify(educational_data)

@app.route('/api/transcription/<int:transcription_id>/educational-analysis/custom', methods=['POST'])
@login_required
def custom_educational_analysis(transcription_id):
    """
    API endpoint for custom educational analysis with user-specified roles
    
    POST body:
    {
        "teacher_speakers": ["SPEAKER_00"],
        "student_speakers": ["SPEAKER_01", "SPEAKER_02"]
    }
    """
    conn = sqlite3.connect(os.path.join(DATABASE_FOLDER, 'transcriptions.db'))
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    c.execute('SELECT * FROM transcriptions WHERE id = ?', (transcription_id,))
    row = c.fetchone()
    conn.close()
    
    if not row:
        return jsonify({'error': 'Transcription not found'}), 404
    
    transcription = dict(row)
    
    segments = []
    if transcription['json_path'] and os.path.exists(transcription['json_path']):
        with open(transcription['json_path'], 'r', encoding='utf-8') as f:
            data = json.load(f)
            segments = data.get('segments', [])
    
    if not segments:
        return jsonify({'error': 'No segments found'}), 400
    
    data = request.get_json()
    teacher_speakers = data.get('teacher_speakers', [])
    student_speakers = data.get('student_speakers', [])
    
    if not teacher_speakers and not student_speakers:
        teacher_speakers, student_speakers = _auto_detect_roles(segments)
    
    educational_data = educational_analyzer.analyze_educational_conversation(
        segments,
        teacher_speakers=teacher_speakers,
        student_speakers=student_speakers
    )
    
    return jsonify(educational_data)

def _auto_detect_roles(segments):
    """Helper function to auto-detect teacher vs student speakers"""
    from collections import Counter
    
    speaker_counts = Counter(seg.get('speaker') for seg in segments if seg.get('speaker'))
    
    if not speaker_counts:
        return [], []
    
    most_common = speaker_counts.most_common()
    teacher = [most_common[0][0]] if most_common else []
    students = [speaker for speaker, _ in most_common[1:]] if len(most_common) > 1 else []
    
    return teacher, students


if __name__ == '__main__':
    print("=" * 60)
    print("🎙️  AI-Powered Transcription Service with Educational Analytics")
    print("=" * 60)
    print(f"📧 Authorized: {AUTHORIZED_EMAIL}")
    print(f"🚀 Starting server on http://localhost:5011")
    print(f"💡 Tip: Set SECRET_KEY environment variable for production")
    
    model_info_data = transcription_service.get_model_info()
    if model_info_data.get('pyannote_available'):
        print(f"✅ Speaker diarization: Available")
        token = os.getenv('HF_TOKEN') or HF_TOKEN
        if token and token != "your-hf-token-here":
            print(f"✅ HuggingFace token: Set ({token[:10]}...)")
        else:
            print(f"⚠️  HuggingFace token: Not set")
            print(f"   Set HF_TOKEN in ai_transcriber.py or environment variable")
    else:
        print(f"ℹ️  Speaker diarization: Not available")
        print(f"   Fix PyTorch compatibility to enable")
    
    if model_info_data.get('whisperx_available'):
        print(f"✅ WhisperX: Available (better word alignment)")
    else:
        print(f"ℹ️  WhisperX: Not available (optional)")
    
    print(f"📊 Educational Analytics: Enabled")
    print(f"⚡ Enhanced Progress Tracking: Enabled")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5011)