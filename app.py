import streamlit as st
import whisper
from pyannote.audio import Pipeline
from transformers import pipeline as hf_pipeline
import noisereduce as nr
import librosa
import soundfile as sf
import pandas as pd
import os
import tempfile

# ────────────────────────────────────────────────
# 🌍 READ HF TOKEN FROM ENVIRONMENT
# (Set this in Streamlit Cloud → Settings → Secrets)
# ────────────────────────────────────────────────
HF_TOKEN = os.getenv("HF_TOKEN")

# ────────────────────────────────────────────────
# 🎨 PAGE CONFIG
# ────────────────────────────────────────────────
st.set_page_config(page_title="🎧 Sales Call Sentiment Analyzer", layout="wide")
st.title("🎙️ Sales Call Sentiment Analysis Dashboard")
st.write("Upload a sales call audio (.wav) file to automatically transcribe, detect speakers, and analyze emotions.")

uploaded_file = st.file_uploader("Upload a .wav file (max ~10 minutes recommended)", type=["wav"])

if uploaded_file:
    if not HF_TOKEN:
        st.error("❌ Hugging Face token not found! Please set it in Streamlit Secrets.")
    else:
        with st.spinner("Processing your audio... please wait ⏳"):
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(uploaded_file.read())
                audio_path = tmp.name

            # ────────────── Noise Reduction ──────────────
            st.subheader("🔊 Noise Reduction")
            y, sr = librosa.load(audio_path, sr=16000)
            noise_sample = y[:int(0.5 * sr)]
            y_denoised = nr.reduce_noise(y=y, y_noise=noise_sample, sr=sr,
                                         freq_mask_smooth_hz=40, time_mask_smooth_ms=20)
            denoised_path = "denoised.wav"
            sf.write(denoised_path, y_denoised, sr)
            st.success("Noise reduction complete ✅")

            # ────────────── Speaker Diarization ──────────────
            st.subheader("🗣️ Speaker Diarization")
            try:
                diarization_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=HF_TOKEN)
                diarization = diarization_pipeline(denoised_path)
                diarization_turns = [(turn.start, turn.end, speaker)
                                     for turn, _, speaker in diarization.itertracks(yield_label=True)]
                speakers_detected = set(sp for _, _, sp in diarization_turns)
                st.success(f"Detected {len(speakers_detected)} speakers: {', '.join(speakers_detected)}")
            except Exception as e:
                st.warning(f"Diarization failed — proceeding without speaker separation.\nError: {e}")
                diarization = None

            # ────────────── Transcription ──────────────
            st.subheader("📝 Transcription (Whisper - medium)")
            model = whisper.load_model("medium")
            asr_result = model.transcribe(denoised_path)
            transcript = asr_result["text"].strip()
            st.text_area("Transcript Preview", transcript[:800] + "…")
            with open("full_transcript.txt", "w", encoding="utf-8") as f:
                f.write(transcript)

            # ────────────── Emotion Classification ──────────────
            st.subheader("😊 Emotion & Sentiment Detection")
            emotion_pipeline = hf_pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                tokenizer="j-hartmann/emotion-english-distilroberta-base",
                return_all_scores=True
            )

            positive_set = {"admiration","amusement","approval","caring","desire","excitement",
                            "gratitude","joy","love","optimism","pride","relief","surprise"}
            negative_set = {"anger","annoyance","disappointment","disapproval","disgust",
                            "embarrassment","fear","grief","nervousness","remorse","sadness"}
            neutral_set  = {"neutral","confusion","curiosity","realization"}

            results = []
            for seg in asr_result["segments"]:
                txt = seg["text"].strip()
                if len(txt) < 2:
                    continue
                scores = emotion_pipeline(txt[:512])[0]
                top = max(scores, key=lambda x: x["score"])
                emo_label = top["label"]
                emo_score = top["score"]

                if emo_label in positive_set:
                    sentiment = "POSITIVE"
                    signed = emo_score
                elif emo_label in negative_set:
                    sentiment = "NEGATIVE"
                    signed = -emo_score
                else:
                    sentiment = "NEUTRAL"
                    signed = 0.0

                results.append({
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": txt,
                    "emotion": emo_label,
                    "score": round(emo_score, 3),
                    "sentiment": sentiment,
                    "signed_score": round(signed, 3)
                })

            df = pd.DataFrame(results)
            st.dataframe(df.head(10), use_container_width=True)
            st.download_button("⬇️ Download Segment Sentiments (CSV)", df.to_csv(index=False),
                               "sentiment_segments.csv", "text/csv")

            # ────────────── Overall Sentiment Summary ──────────────
            st.subheader("📊 Overall Summary")
            pos = (df["sentiment"] == "POSITIVE").sum()
            neg = (df["sentiment"] == "NEGATIVE").sum()
            neu = (df["sentiment"] == "NEUTRAL").sum()
            total = len(df)

            pct_pos, pct_neg, pct_neu = [x / total * 100 for x in [pos, neg, neu]]

            if pct_pos > pct_neg and pct_pos > pct_neu:
                overall = "POSITIVE"
            elif pct_neg > pct_pos and pct_neg > pct_neu:
                overall = "NEGATIVE"
            else:
                overall = "NEUTRAL"

            st.metric(label="Overall Conversation Sentiment", value=overall)
            st.write(f"**Positive:** {pct_pos:.1f}%  |  **Neutral:** {pct_neu:.1f}%  |  **Negative:** {pct_neg:.1f}%")

            st.bar_chart(pd.DataFrame({
                "Sentiment": ["Positive", "Neutral", "Negative"],
                "Percentage": [pct_pos, pct_neu, pct_neg]
            }).set_index("Sentiment"))

            # ────────────── Text Report ──────────────
            report = f"""
            🎧 **Sales Call Sentiment Report**
            ====================================
            • Total Segments: {total}
            • Positive: {pos} ({pct_pos:.1f}%)
            • Neutral:  {neu} ({pct_neu:.1f}%)
            • Negative: {neg} ({pct_neg:.1f}%)
            • Overall Sentiment: {overall}
            """

            st.download_button("📄 Download Summary Report", report, "sentiment_report.txt")
            st.success("✅ Analysis complete!")

else:
    st.info("Please upload a `.wav` file to start analysis.")
