# READS Classroom Transcription and WER Evaluation

Source code for the classroom-audio transcription pipeline and its evaluation, developed by **Sameer Khan (Mahdeen Ahmed Khan)** as Research Assistant – Quantitative Analysis at the **READS Lab, Harvard Graduate School of Education** (2025–2026).

The pipeline turns elementary-classroom recordings into accurate, timestamped transcripts. Each transcript is then compared with a human reference transcript, so that classroom language can be studied with known measurement accuracy.

## Results reported for this code

From the Research Outcomes & WER Metrics Report (February 2026), teacher-only condition, 43 read-aloud lesson recordings:

| Measure | Median |
|---|---|
| Word accuracy | 90.06% |
| Word error rate (WER) | 22.96% |
| Cosine similarity to human transcript | 0.99 |
| BLEU-1 | 0.90 |

Adding student speech raised WER by about 1 point and lowered word accuracy by about 3.5 points. Insertions were the dominant error type.

## What is in this repository

| Folder | Contents |
|---|---|
| `notebooks/1_transcriber/` | Two-phase pipeline (v9). Phase 1 transcribes the teacher: preprocessing, Silero VAD, Whisper large-v3, confidence filtering and hallucination removal. Phase 2 recovers student speech through gap recovery, quiet-voice recovery and question-triggered windows. Single-file and batch versions. |
| `notebooks/2_wer_analysis/` | Evaluation against human reference transcripts with 20+ metrics: WER, word accuracy, CER, MER, WIL/WIP, bag-of-words WER, precision/recall/F1, Jaccard, cosine, BLEU, a composite quality score and quality gates. |
| `notebooks/3_performance_landscape/` | Project 02 prototype: mapping classroom language onto a concept graph (GraphRAG direction). |
| `webapp/` | READS AI, a Flask web application that wraps the transcriber: upload, transcription, interactive player, educational analytics dashboard. |

## Data and privacy

**No data is included.** The classroom recordings, transcripts and any student or teacher information belong to the READS Lab research study and are not distributed. Notebook outputs have been cleared. All credentials have been removed, and the code reads them from environment variables.

## Running

```bash
cd webapp
pip install -r requirements.txt
export OPENAI_API_KEY=...        # optional: transcript clean-up / analysis
export HF_TOKEN=...              # optional: diarization models
export FLASK_SECRET_KEY=...      # any random string
python app.py
```

The notebooks were written for Google Colab with a GPU. Point the input paths at your own audio and reference transcripts.

## Citation

Khan, S. (2026). *Research Outcomes & WER Metrics Report: Project 01, Transcriber and Advanced-WER Analysis.* READS Lab, Harvard Graduate School of Education.
