"""
Filename: educational_analyzer.py
Educational conversation analyzer for teacher-student interactions
Implements 5 core analyses:
1. Teacher-Student Talk Ratio
2. Question Type and Cognitive Demand
3. Emotion and Sentiment Flow
4. Discourse Moves and Interaction Sequences
5. Participation and Equity Mapping
"""

import re
from collections import Counter, defaultdict
from typing import List, Dict, Any, Tuple
import json


class EducationalAnalyzer:
    """Analyzes educational conversations for teaching quality insights"""
    
    def __init__(self):
        # Question type patterns (from research on classroom discourse)
        self.question_patterns = {
            'recall': [
                r'\bwhat is\b', r'\bwho is\b', r'\bwhen did\b', r'\bwhere is\b',
                r'\bdefine\b', r'\bname\b', r'\blist\b', r'\bidentify\b',
                r'\bstate\b', r'\brecall\b'
            ],
            'reasoning': [
                r'\bwhy\b', r'\bhow does\b', r'\bhow would\b', r'\bexplain\b',
                r'\bcompare\b', r'\bcontrast\b', r'\banalyze\b', r'\brelate\b',
                r'\bcause\b', r'\beffect\b', r'\breason\b'
            ],
            'open_inquiry': [
                r'\bwhat if\b', r'\bwhat do you think\b', r'\bhow might\b',
                r'\bcould you\b', r'\bwould you\b', r'\bshould we\b',
                r'\blet\'s explore\b', r'\bimagine\b', r'\bpredict\b',
                r'\bpropose\b', r'\bcreate\b', r'\bdesign\b'
            ]
        }
        
        # Discourse move patterns
        self.discourse_patterns = {
            'teacher_prompt': [
                r'\bcan you\b', r'\bwill you\b', r'\btell me\b', r'\bthink about\b',
                r'\blook at\b', r'\bconsider\b', r'\blet\'s\b'
            ],
            'student_claim': [
                r'\bi think\b', r'\bmy answer is\b', r'\bit is\b', r'\bthe answer\b',
                r'\bi believe\b', r'\bin my opinion\b'
            ],
            'teacher_feedback': [
                r'\bgood\b', r'\bexcellent\b', r'\bright\b', r'\bcorrect\b',
                r'\bnot quite\b', r'\btry again\b', r'\bclose\b', r'\blet me explain\b'
            ],
            'teacher_elaboration': [
                r'\bso what this means\b', r'\bin other words\b', r'\bto clarify\b',
                r'\bthink of it like\b', r'\bfor example\b', r'\blet me show\b'
            ],
            'student_justification': [
                r'\bbecause\b', r'\bsince\b', r'\bthe reason is\b', r'\bthat\'s why\b',
                r'\bthis shows\b', r'\bevidence\b'
            ]
        }
        
        # Emotion indicators
        self.emotion_keywords = {
            'excitement': ['wow', 'amazing', 'great', 'awesome', 'cool', 'excellent', 'fantastic'],
            'confusion': ['confused', 'don\'t understand', 'not sure', 'what', 'huh', 'unclear'],
            'frustration': ['frustrated', 'difficult', 'hard', 'can\'t', 'stuck', 'impossible'],
            'curiosity': ['wonder', 'curious', 'interesting', 'why', 'how', 'what if'],
            'confidence': ['know', 'understand', 'sure', 'certain', 'got it', 'makes sense'],
            'engagement': ['think', 'believe', 'agree', 'see', 'realize', 'notice']
        }
    
    def analyze_educational_conversation(self, segments: List[Dict], 
                                        teacher_speakers: List[str] = None,
                                        student_speakers: List[str] = None) -> Dict[str, Any]:
        """
        Main analysis function - performs all 5 core analyses
        
        Args:
            segments: List of transcript segments with speaker and text
            teacher_speakers: List of speaker IDs that are teachers (e.g., ['SPEAKER_00'])
            student_speakers: List of speaker IDs that are students
            
        Returns:
            Dictionary with all 5 analysis results
        """
        
        # Auto-detect teacher if not specified (assume first speaker)
        if not teacher_speakers and not student_speakers:
            teacher_speakers, student_speakers = self._auto_detect_roles(segments)
        
        results = {
            'talk_ratio': self.analyze_talk_ratio(segments, teacher_speakers, student_speakers),
            'question_analysis': self.analyze_questions(segments, teacher_speakers),
            'sentiment_flow': self.analyze_sentiment_flow(segments, teacher_speakers, student_speakers),
            'discourse_moves': self.analyze_discourse_moves(segments, teacher_speakers, student_speakers),
            'participation_equity': self.analyze_participation(segments, teacher_speakers, student_speakers),
            'metadata': {
                'total_segments': len(segments),
                'teacher_speakers': teacher_speakers,
                'student_speakers': student_speakers,
                'total_duration': segments[-1]['end'] if segments else 0
            }
        }
        
        return results
    
    def _auto_detect_roles(self, segments: List[Dict]) -> Tuple[List[str], List[str]]:
        """Auto-detect teacher vs students based on patterns"""
        # Count segments per speaker
        speaker_counts = Counter(seg.get('speaker') for seg in segments if seg.get('speaker'))
        
        if not speaker_counts:
            return [], []
        
        # Heuristic: speaker with most segments is likely teacher
        most_common = speaker_counts.most_common()
        teacher = [most_common[0][0]] if most_common else []
        students = [speaker for speaker, _ in most_common[1:]] if len(most_common) > 1 else []
        
        return teacher, students
    
    # ============================================================================
    # ANALYSIS 1: Teacher-Student Talk Ratio
    # ============================================================================
    
    def analyze_talk_ratio(self, segments: List[Dict], 
                          teacher_speakers: List[str],
                          student_speakers: List[str]) -> Dict[str, Any]:
        """
        Calculate teacher vs student talk time and turn-taking patterns
        """
        teacher_time = 0
        student_time = 0
        teacher_turns = 0
        student_turns = 0
        teacher_words = 0
        student_words = 0
        
        # Timeline data for visualization (30-second windows)
        timeline = defaultdict(lambda: {'teacher': 0, 'student': 0})
        
        for seg in segments:
            speaker = seg.get('speaker', '')
            duration = seg.get('end', 0) - seg.get('start', 0)
            word_count = len(seg.get('text', '').split())
            
            # Get time window (30-second buckets)
            time_bucket = int(seg.get('start', 0) // 30) * 30
            
            if speaker in teacher_speakers:
                teacher_time += duration
                teacher_turns += 1
                teacher_words += word_count
                timeline[time_bucket]['teacher'] += duration
                
            elif speaker in student_speakers:
                student_time += duration
                student_turns += 1
                student_words += word_count
                timeline[time_bucket]['student'] += duration
        
        total_time = teacher_time + student_time
        
        # Calculate ratios
        teacher_ratio = (teacher_time / total_time * 100) if total_time > 0 else 0
        student_ratio = (student_time / total_time * 100) if total_time > 0 else 0
        
        # Convert timeline to sorted list
        timeline_data = [
            {
                'time': time,
                'teacher': round(data['teacher'], 2),
                'student': round(data['student'], 2)
            }
            for time, data in sorted(timeline.items())
        ]
        
        # Calculate turn-taking frequency (avg time between turns)
        total_turns = teacher_turns + student_turns
        avg_turn_duration = total_time / total_turns if total_turns > 0 else 0
        
        return {
            'teacher_time': round(teacher_time, 2),
            'student_time': round(student_time, 2),
            'teacher_ratio': round(teacher_ratio, 1),
            'student_ratio': round(student_ratio, 1),
            'teacher_turns': teacher_turns,
            'student_turns': student_turns,
            'teacher_words': teacher_words,
            'student_words': student_words,
            'avg_turn_duration': round(avg_turn_duration, 2),
            'timeline': timeline_data,
            'interpretation': self._interpret_talk_ratio(teacher_ratio)
        }
    
    def _interpret_talk_ratio(self, teacher_ratio: float) -> str:
        """Interpret talk ratio for teaching quality"""
        if teacher_ratio > 75:
            return "Teacher-centered: High teacher talk time suggests more lecture-style instruction"
        elif teacher_ratio > 60:
            return "Moderately teacher-centered: Balanced but teacher-dominated discourse"
        elif teacher_ratio > 40:
            return "Student-centered: Good balance promoting student voice and inquiry"
        else:
            return "Highly student-centered: Students drive most of the conversation"
    
    # ============================================================================
    # ANALYSIS 2: Question Type and Cognitive Demand
    # ============================================================================
    
    def analyze_questions(self, segments: List[Dict],
                         teacher_speakers: List[str]) -> Dict[str, Any]:
        """
        Analyze question types and cognitive demand levels
        """
        questions = {
            'recall': [],
            'reasoning': [],
            'open_inquiry': []
        }
        
        question_timeline = []
        
        for seg in segments:
            speaker = seg.get('speaker', '')
            text = seg.get('text', '').lower()
            start_time = seg.get('start', 0)
            
            # Only analyze teacher questions
            if speaker not in teacher_speakers:
                continue
            
            # Check if contains question mark
            if '?' not in seg.get('text', ''):
                continue
            
            # Classify question type
            q_type = self._classify_question(text)
            if q_type:
                questions[q_type].append({
                    'text': seg.get('text', ''),
                    'time': start_time,
                    'timestamp': f"{int(start_time//60):02d}:{int(start_time%60):02d}"
                })
                
                question_timeline.append({
                    'time': start_time,
                    'type': q_type
                })
        
        # Calculate cognitive demand distribution
        total_questions = sum(len(q_list) for q_list in questions.values())
        
        distribution = {
            'recall': len(questions['recall']),
            'reasoning': len(questions['reasoning']),
            'open_inquiry': len(questions['open_inquiry'])
        }
        
        percentages = {
            'recall': round(len(questions['recall']) / total_questions * 100, 1) if total_questions > 0 else 0,
            'reasoning': round(len(questions['reasoning']) / total_questions * 100, 1) if total_questions > 0 else 0,
            'open_inquiry': round(len(questions['open_inquiry']) / total_questions * 100, 1) if total_questions > 0 else 0
        }
        
        return {
            'total_questions': total_questions,
            'questions_by_type': questions,
            'distribution': distribution,
            'percentages': percentages,
            'timeline': sorted(question_timeline, key=lambda x: x['time']),
            'cognitive_level': self._interpret_cognitive_demand(percentages),
            'interpretation': self._interpret_question_quality(percentages)
        }
    
    def _classify_question(self, text: str) -> str:
        """Classify question into cognitive demand category"""
        # Check open inquiry first (highest level)
        for pattern in self.question_patterns['open_inquiry']:
            if re.search(pattern, text):
                return 'open_inquiry'
        
        # Then reasoning
        for pattern in self.question_patterns['reasoning']:
            if re.search(pattern, text):
                return 'reasoning'
        
        # Finally recall
        for pattern in self.question_patterns['recall']:
            if re.search(pattern, text):
                return 'recall'
        
        # Default to reasoning if we can't classify but it's a question
        return 'reasoning'
    
    def _interpret_cognitive_demand(self, percentages: Dict[str, float]) -> str:
        """Determine overall cognitive demand level"""
        if percentages['open_inquiry'] > 40:
            return "High"
        elif percentages['reasoning'] > 50:
            return "Medium-High"
        elif percentages['recall'] > 60:
            return "Low"
        else:
            return "Medium"
    
    def _interpret_question_quality(self, percentages: Dict[str, float]) -> str:
        """Interpret question quality for pedagogy"""
        if percentages['open_inquiry'] > 30:
            return "Excellent: High levels of open inquiry promote critical thinking and creativity"
        elif percentages['reasoning'] > 50:
            return "Good: Emphasis on reasoning questions supports deeper understanding"
        elif percentages['recall'] > 70:
            return "Needs improvement: Over-reliance on recall questions limits cognitive challenge"
        else:
            return "Moderate: Mix of question types with room for more higher-order thinking"
    
    # ============================================================================
    # ANALYSIS 3: Emotion and Sentiment Flow
    # ============================================================================
    
    def analyze_sentiment_flow(self, segments: List[Dict],
                               teacher_speakers: List[str],
                               student_speakers: List[str]) -> Dict[str, Any]:
        """
        Analyze emotional tone and sentiment flow over time
        """
        # Timeline of emotions (10-second windows)
        emotion_timeline = []
        current_emotions = defaultdict(int)
        current_window_start = 0
        window_size = 10  # seconds
        
        teacher_emotions = defaultdict(int)
        student_emotions = defaultdict(int)
        
        for seg in segments:
            speaker = seg.get('speaker', '')
            text = seg.get('text', '').lower()
            start_time = seg.get('start', 0)
            
            # Check if we've moved to a new time window
            if start_time >= current_window_start + window_size:
                # Save current window
                if current_emotions:
                    emotion_timeline.append({
                        'time': current_window_start,
                        'emotions': dict(current_emotions),
                        'dominant': max(current_emotions, key=current_emotions.get) if current_emotions else 'neutral'
                    })
                
                # Reset for next window
                current_window_start = int(start_time // window_size) * window_size
                current_emotions = defaultdict(int)
            
            # Detect emotions in text
            detected = self._detect_emotions(text)
            for emotion in detected:
                current_emotions[emotion] += 1
                
                if speaker in teacher_speakers:
                    teacher_emotions[emotion] += 1
                elif speaker in student_speakers:
                    student_emotions[emotion] += 1
        
        # Add final window
        if current_emotions:
            emotion_timeline.append({
                'time': current_window_start,
                'emotions': dict(current_emotions),
                'dominant': max(current_emotions, key=current_emotions.get) if current_emotions else 'neutral'
            })
        
        # Calculate overall sentiment
        total_emotions = sum(teacher_emotions.values()) + sum(student_emotions.values())
        
        # Categorize as positive/negative/neutral
        positive_emotions = ['excitement', 'curiosity', 'confidence', 'engagement']
        negative_emotions = ['confusion', 'frustration']
        
        positive_count = sum(teacher_emotions[e] + student_emotions[e] for e in positive_emotions)
        negative_count = sum(teacher_emotions[e] + student_emotions[e] for e in negative_emotions)
        
        return {
            'timeline': emotion_timeline,
            'teacher_emotions': dict(teacher_emotions),
            'student_emotions': dict(student_emotions),
            'overall_sentiment': {
                'positive': positive_count,
                'negative': negative_count,
                'neutral': total_emotions - positive_count - negative_count
            },
            'emotional_arc': self._describe_emotional_arc(emotion_timeline),
            'interpretation': self._interpret_emotions(teacher_emotions, student_emotions)
        }
    
    def _detect_emotions(self, text: str) -> List[str]:
        """Detect emotions in text"""
        detected = []
        for emotion, keywords in self.emotion_keywords.items():
            if any(keyword in text for keyword in keywords):
                detected.append(emotion)
        return detected
    
    def _describe_emotional_arc(self, timeline: List[Dict]) -> str:
        """Describe the emotional progression"""
        if not timeline:
            return "No emotional patterns detected"
        
        start_emotion = timeline[0]['dominant']
        end_emotion = timeline[-1]['dominant']
        
        if start_emotion == end_emotion:
            return f"Consistent {start_emotion} throughout"
        else:
            return f"Progression from {start_emotion} to {end_emotion}"
    
    def _interpret_emotions(self, teacher_emotions: Dict, student_emotions: Dict) -> str:
        """Interpret emotional climate"""
        student_total = sum(student_emotions.values())
        if student_total == 0:
            return "Insufficient data for emotional analysis"
        
        confusion_ratio = student_emotions.get('confusion', 0) / student_total
        engagement_ratio = student_emotions.get('engagement', 0) / student_total
        
        if confusion_ratio > 0.3:
            return "High confusion levels suggest need for clarification and scaffolding"
        elif engagement_ratio > 0.3:
            return "Strong engagement indicators suggest effective teaching"
        else:
            return "Moderate emotional engagement with room for improvement"
    
    # ============================================================================
    # ANALYSIS 4: Discourse Moves and Interaction Sequences
    # ============================================================================
    
    def analyze_discourse_moves(self, segments: List[Dict],
                               teacher_speakers: List[str],
                               student_speakers: List[str]) -> Dict[str, Any]:
        """
        Analyze discourse move patterns and interaction sequences
        """
        moves = []
        sequences = []
        current_sequence = []
        
        move_counts = Counter()
        transition_matrix = defaultdict(Counter)
        
        prev_move = None
        
        for seg in segments:
            speaker = seg.get('speaker', '')
            text = seg.get('text', '').lower()
            time = seg.get('start', 0)
            
            # Classify discourse move
            move_type = self._classify_discourse_move(text, speaker, teacher_speakers, student_speakers)
            
            if move_type:
                moves.append({
                    'time': time,
                    'speaker': speaker,
                    'move': move_type,
                    'text': seg.get('text', '')[:100]  # First 100 chars
                })
                
                move_counts[move_type] += 1
                current_sequence.append(move_type)
                
                # Track transitions
                if prev_move:
                    transition_matrix[prev_move][move_type] += 1
                
                prev_move = move_type
                
                # Detect complete IRE/IRF sequences (Initiate-Response-Evaluate/Feedback)
                if len(current_sequence) >= 3:
                    if self._is_teaching_sequence(current_sequence[-3:]):
                        sequences.append({
                            'type': ' → '.join(current_sequence[-3:]),
                            'time': time
                        })
        
        # Calculate most common sequences
        sequence_patterns = Counter([seq['type'] for seq in sequences])
        
        return {
            'total_moves': len(moves),
            'move_counts': dict(move_counts),
            'moves_timeline': moves[:50],  # Limit for display
            'common_sequences': [
                {'pattern': pattern, 'count': count}
                for pattern, count in sequence_patterns.most_common(10)
            ],
            'transition_matrix': {k: dict(v) for k, v in transition_matrix.items()},
            'interpretation': self._interpret_discourse_patterns(move_counts, sequences)
        }
    
    def _classify_discourse_move(self, text: str, speaker: str,
                                teacher_speakers: List[str],
                                student_speakers: List[str]) -> str:
        """Classify discourse move type"""
        if speaker in teacher_speakers:
            # Check teacher moves
            for move_type, patterns in self.discourse_patterns.items():
                if 'teacher' in move_type:
                    for pattern in patterns:
                        if re.search(pattern, text):
                            return move_type
            return 'teacher_other'
            
        elif speaker in student_speakers:
            # Check student moves
            for move_type, patterns in self.discourse_patterns.items():
                if 'student' in move_type:
                    for pattern in patterns:
                        if re.search(pattern, text):
                            return move_type
            return 'student_response'
        
        return None
    
    def _is_teaching_sequence(self, sequence: List[str]) -> bool:
        """Check if sequence represents an IRE/IRF teaching pattern"""
        teaching_patterns = [
            ['teacher_prompt', 'student_claim', 'teacher_feedback'],
            ['teacher_prompt', 'student_response', 'teacher_feedback'],
            ['teacher_prompt', 'student_justification', 'teacher_elaboration']
        ]
        return sequence in teaching_patterns
    
    def _interpret_discourse_patterns(self, move_counts: Counter, sequences: List[Dict]) -> str:
        """Interpret discourse quality"""
        total_moves = sum(move_counts.values())
        if total_moves == 0:
            return "Insufficient discourse data"
        
        feedback_ratio = move_counts.get('teacher_feedback', 0) / total_moves
        elaboration_ratio = move_counts.get('teacher_elaboration', 0) / total_moves
        
        if len(sequences) > 10 and elaboration_ratio > 0.15:
            return "Strong dialogic teaching: Rich feedback and elaboration patterns"
        elif feedback_ratio > 0.2:
            return "Good feedback practices with room for more elaboration"
        else:
            return "Limited discourse patterns: Consider more structured feedback loops"
    
    # ============================================================================
    # ANALYSIS 5: Participation and Equity Mapping
    # ============================================================================
    
    def analyze_participation(self, segments: List[Dict],
                             teacher_speakers: List[str],
                             student_speakers: List[str]) -> Dict[str, Any]:
        """
        Analyze participation equity across students
        """
        student_stats = defaultdict(lambda: {
            'turns': 0,
            'time': 0,
            'words': 0,
            'interruptions': 0,
            'timeline': []
        })
        
        prev_speaker = None
        
        for seg in segments:
            speaker = seg.get('speaker', '')
            
            if speaker in student_speakers:
                duration = seg.get('end', 0) - seg.get('start', 0)
                word_count = len(seg.get('text', '').split())
                time = seg.get('start', 0)
                
                student_stats[speaker]['turns'] += 1
                student_stats[speaker]['time'] += duration
                student_stats[speaker]['words'] += word_count
                student_stats[speaker]['timeline'].append({
                    'time': time,
                    'duration': duration
                })
                
                # Detect interruption (same speaker speaks again immediately)
                if prev_speaker and prev_speaker != speaker and prev_speaker in student_speakers:
                    student_stats[prev_speaker]['interruptions'] += 1
            
            prev_speaker = speaker
        
        # Calculate equity metrics
        if not student_stats:
            return {
                'error': 'No student participation detected',
                'students': [],
                'num_students': 0,
                'equity_score': 0,
                'gini_coefficient': 0,
                'heatmap': [],
                'interpretation': 'No student participation detected'
            }
        
        total_student_time = sum(stats['time'] for stats in student_stats.values())
        total_student_turns = sum(stats['turns'] for stats in student_stats.values())
        
        students_data = []
        for speaker, stats in student_stats.items():
            time_share = (stats['time'] / total_student_time * 100) if total_student_time > 0 else 0
            turn_share = (stats['turns'] / total_student_turns * 100) if total_student_turns > 0 else 0
            
            students_data.append({
                'speaker': speaker,
                'turns': stats['turns'],
                'time': round(stats['time'], 2),
                'words': stats['words'],
                'time_share': round(time_share, 1),
                'turn_share': round(turn_share, 1),
                'interruptions': stats['interruptions'],
                'timeline': stats['timeline']
            })
        
        # Sort by participation
        students_data.sort(key=lambda x: x['time'], reverse=True)
        
        # Calculate Gini coefficient for equity
        gini = self._calculate_gini([s['time'] for s in students_data])
        
        # Participation heatmap data (student x time)
        heatmap_data = self._create_participation_heatmap(students_data, segments[-1]['end'] if segments else 0)
        
        return {
            'students': students_data,
            'num_students': len(students_data),
            'equity_score': round((1 - gini) * 100, 1),  # Convert to 0-100 scale
            'gini_coefficient': round(gini, 3),
            'heatmap': heatmap_data,
            'interpretation': self._interpret_equity(gini, students_data)
        }
    
    def _calculate_gini(self, values: List[float]) -> float:
        """Calculate Gini coefficient for equity (0 = perfect equality, 1 = perfect inequality)"""
        if not values or sum(values) == 0:
            return 0.0
        
        sorted_values = sorted(values)
        n = len(sorted_values)
        cumsum = []
        current = 0
        for val in sorted_values:
            current += val
            cumsum.append(current)
        
        total = sum(sorted_values)
        gini_sum = sum((2 * (i + 1) - n - 1) * val for i, val in enumerate(sorted_values))
        
        return gini_sum / (n * total)
    
    def _create_participation_heatmap(self, students_data: List[Dict], total_duration: float) -> List[Dict]:
        """Create heatmap of participation over time"""
        time_buckets = 20  # Divide into 20 time segments
        bucket_size = total_duration / time_buckets
        
        heatmap = []
        for student in students_data:
            student_heatmap = [0] * time_buckets
            
            for event in student['timeline']:
                bucket = min(int(event['time'] / bucket_size), time_buckets - 1)
                student_heatmap[bucket] += event['duration']
            
            heatmap.append({
                'speaker': student['speaker'],
                'values': [round(v, 2) for v in student_heatmap]
            })
        
        return heatmap
    
    def _interpret_equity(self, gini: float, students_data: List[Dict]) -> str:
        """Interpret equity metrics"""
        equity_score = (1 - gini) * 100
        
        if equity_score > 80:
            return "Excellent equity: All students have relatively equal participation"
        elif equity_score > 60:
            return "Good equity: Most students participate, with some imbalance"
        elif equity_score > 40:
            return "Moderate equity concerns: Some students dominate the conversation"
        else:
            # Check for silent students
            silent = sum(1 for s in students_data if s['turns'] < 3)
            return f"Significant equity concerns: {silent} students with very low participation"


# Utility function for standalone usage
def analyze_transcript(segments: List[Dict], 
                      teacher_speakers: List[str] = None,
                      student_speakers: List[str] = None) -> Dict[str, Any]:
    """
    Convenience function to analyze a transcript
    
    Args:
        segments: List of transcript segments
        teacher_speakers: Optional list of teacher speaker IDs
        student_speakers: Optional list of student speaker IDs
    
    Returns:
        Complete educational analysis results
    """
    analyzer = EducationalAnalyzer()
    return analyzer.analyze_educational_conversation(segments, teacher_speakers, student_speakers)