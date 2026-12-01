"""
Deepfake Detection Assistant — Multi-Modal AI Detection Platform
Flask Backend Service
==============================================================
Provides REST APIs for:
- Text AI stylometric detection
- Video deepfake detection (PyTorch EfficientNet-B0 + OpenCV)
- Image manipulation detection
- Persistent SQLite detection history
- Telemetry & Analytics
- Downloadable PDF report generation via ReportLab
"""
from __future__ import annotations

import io
import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

from database import (
    delete_analysis,
    get_all_analyses,
    get_analysis_by_id,
    get_stats,
    save_analysis,
)
from detector import DeepfakeDetector, ModelNotReadyError, VideoAnalysisError
from image_detector import image_detector
from report_generator import REPORTLAB_AVAILABLE, generate_pdf
from text_detector import analyse_text

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "deepfake_efficientnet_b0.pth"
if not MODEL_PATH.exists() and (BASE_DIR / "model" / "deepfake_efficientnet_b0.pth").exists():
    MODEL_PATH = BASE_DIR / "model" / "deepfake_efficientnet_b0.pth"

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_VIDEO_SIZE = 100 * 1024 * 1024  # 100 MB
MAX_IMAGE_SIZE = 20 * 1024 * 1024   # 20 MB
MAX_TEXT_LENGTH = 50_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_VIDEO_SIZE
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Initialize video detector
video_detector = DeepfakeDetector(model_path=MODEL_PATH)


def _check_ext(filename: str, allowed: set[str]) -> bool:
    return Path(filename).suffix.lower() in allowed


def _ensure_models_loaded() -> None:
    """Reloads models if checkpoints were saved recently."""
    if not video_detector.is_ready:
        video_detector.reload_model()
    if not image_detector.is_ready:
        image_detector.reload_model()


# ── Web UI ───────────────────────────────────────────────────────────────────

@app.get("/")
def index():
    """Serves the single-page application dashboard."""
    _ensure_models_loaded()
    return render_template(
        "index.html",
        video_model_ready=video_detector.is_ready,
        image_model_ready=image_detector.is_ready,
    )


# ── System Health & Model Telemetry ──────────────────────────────────────────

@app.get("/api/health")
def health():
    """System health check and loaded model diagnostics."""
    _ensure_models_loaded()
    return jsonify({
        "status": "online",
        "video_model_ready": video_detector.is_ready,
        "image_model_ready": image_detector.is_ready,
        "face_swap_model_ready": image_detector.face_swap_ready,
        "ai_image_model_ready": image_detector.ai_gen_ready,
        "text_model_ready": False,  # Heuristic mode
        "reportlab_available": REPORTLAB_AVAILABLE,
        "supported_video_formats": sorted(list(ALLOWED_VIDEO_EXTS)),
        "supported_image_formats": sorted(list(ALLOWED_IMAGE_EXTS)),
    })


@app.get("/api/stats")
def stats():
    """Returns persistent analytics computed from actual SQLite records."""
    return jsonify(get_stats())


# ── Text Detection API ───────────────────────────────────────────────────────

@app.post("/api/text/analyze")
def api_analyze_text():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "No text provided for analysis."}), 400

    if len(text) > MAX_TEXT_LENGTH:
        return jsonify({"error": f"Text exceeds maximum permitted length of {MAX_TEXT_LENGTH} characters."}), 400

    result = analyse_text(text)

    # Format sentence breakdowns for JSON serialization
    sentences_payload = [
        {
            "text": s.text,
            "word_count": s.word_count,
            "ai_score": s.ai_score,
            "is_suspicious": s.is_suspicious,
            "flags": s.flags,
        }
        for s in result.sentences
    ]

    # Save to SQLite history
    snippet = text[:90] + ("..." if len(text) > 90 else "")
    telemetry_details = (
        f"Words: {result.word_count}, Sentences: {result.sentence_count}, "
        f"Burstiness CV: {result.burstiness_score}, Lexical Diversity (TTR): {result.lexical_diversity}"
    )

    aid = save_analysis(
        type_="text",
        input_name=snippet,
        prediction=result.classification,
        score=result.ai_probability,
        model_ready=False,  # Heuristic model
        details=telemetry_details,
    )

    return jsonify({
        "analysis_id": aid,
        "ai_probability": result.ai_probability,
        "human_probability": result.human_probability,
        "classification": result.classification,
        "confidence_level": result.confidence_level,
        "word_count": result.word_count,
        "sentence_count": result.sentence_count,
        "avg_sentence_length": result.avg_sentence_length,
        "burstiness_score": result.burstiness_score,
        "lexical_diversity": result.lexical_diversity,
        "sentences": sentences_payload,
        "model_status": result.model_status,
        "warnings": result.warnings,
        "summary_report": result.summary_report,
    })


# ── Video Detection API ──────────────────────────────────────────────────────

@app.post("/api/video/analyze")
def api_analyze_video():
    if "video" not in request.files:
        return jsonify({"error": "No video file attached. Please select a video to upload."}), 400

    video_file = request.files["video"]
    if not video_file.filename:
        return jsonify({"error": "No file selected."}), 400

    if not _check_ext(video_file.filename, ALLOWED_VIDEO_EXTS):
        return jsonify({
            "error": f"Unsupported video container. Allowed formats: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}"
        }), 400

    if not video_detector.is_ready:
        return jsonify({
            "error": "The AI deepfake detection model is not trained yet.",
            "details": "Train the model using train_model.py and place deepfake_efficientnet_b0.pth in the model/ directory.",
            "code": "MODEL_NOT_READY",
        }), 503

    original_name = secure_filename(video_file.filename) or "uploaded_video.mp4"
    ext = Path(original_name).suffix.lower()
    temp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"

    try:
        video_file.save(temp_path)
        analysis = video_detector.analyze_video(temp_path)
        analysis["filename"] = original_name

        # Save to SQLite history
        telemetry = (
            f"Manipulated: {analysis['manipulated_likelihood']}%, Authentic: {analysis['authentic_likelihood']}%, "
            f"Frames: {analysis['frames_analysed']}, Faces: {analysis['face_crops_analysed']}, "
            f"Duration: {analysis['duration_seconds']}s"
        )
        if analysis.get("suspicious_timestamps"):
            telemetry += f", Suspicious timestamps: {', '.join(analysis['suspicious_timestamps'])}"

        aid = save_analysis(
            type_="video",
            input_name=original_name,
            prediction=analysis["label"],
            score=analysis["primary_score"],
            model_ready=True,
            details=telemetry,
        )
        analysis["analysis_id"] = aid
        return jsonify(analysis)

    except VideoAnalysisError as err:
        return jsonify({"error": str(err)}), 422
    except Exception as exc:
        app.logger.exception("Video processing failed unexpectedly")
        return jsonify({"error": f"An unexpected error occurred during video analysis: {exc}"}), 500
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


# ── Image Detection API ──────────────────────────────────────────────────────

@app.post("/api/image/analyze")
def api_analyze_image():
    if "image" not in request.files:
        return jsonify({"error": "No image file attached. Please select an image."}), 400

    img_file = request.files["image"]
    if not img_file.filename:
        return jsonify({"error": "No image selected."}), 400

    if not _check_ext(img_file.filename, ALLOWED_IMAGE_EXTS):
        return jsonify({
            "error": f"Unsupported image format. Allowed formats: {', '.join(sorted(ALLOWED_IMAGE_EXTS))}"
        }), 400

    original_name = secure_filename(img_file.filename) or "uploaded_image.jpg"
    ext = Path(original_name).suffix.lower()
    temp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"

    try:
        img_file.save(temp_path)
        if temp_path.stat().st_size > MAX_IMAGE_SIZE:
            return jsonify({"error": "Image file exceeds maximum limit of 20 MB."}), 413

        analysis = image_detector.analyze_image(temp_path)
        analysis["filename"] = original_name

        if analysis.get("error"):
            status_code = 503 if analysis.get("code") == "MODEL_NOT_READY" else 422
            return jsonify(analysis), status_code

        # Save to SQLite history
        telemetry = (
            f"AI-Gen: {analysis.get('ai_generated_likelihood')}%, "
            f"Authentic: {analysis.get('authentic_likelihood')}%, "
            f"Face-swap: {analysis.get('face_swap_likelihood') if analysis.get('face_swap_likelihood') is not None else 'N/A'}, "
            f"Faces: {analysis.get('faces_found', 0)}"
        )
        aid = save_analysis(
            type_="image",
            input_name=original_name,
            prediction=analysis.get("label"),
            score=analysis.get("primary_score"),
            model_ready=image_detector.is_ready,
            details=telemetry,
        )
        analysis["analysis_id"] = aid
        return jsonify(analysis)

    except Exception as exc:
        app.logger.exception("Image analysis failed")
        return jsonify({"error": f"An unexpected error occurred during image processing: {exc}"}), 500
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


# ── History & Record Management ──────────────────────────────────────────────

@app.get("/api/history")
def api_history():
    """Retrieve history records with optional type filter."""
    type_filter = request.args.get("type", "").strip().lower() or None
    limit = min(int(request.args.get("limit", 150)), 500)
    records = get_all_analyses(limit=limit, type_filter=type_filter)
    return jsonify(records)


@app.delete("/api/history/<aid>")
def api_delete_history(aid: str):
    """Delete an analysis record from SQLite."""
    if delete_analysis(aid):
        return jsonify({"success": True, "deleted_id": aid})
    return jsonify({"error": f"Record with ID '{aid}' was not found."}), 404


# ── PDF Report Generation ────────────────────────────────────────────────────

@app.get("/api/report/<aid>")
def api_download_report(aid: str):
    """Generate and stream a publication-grade PDF analysis report."""
    record = get_analysis_by_id(aid)
    if not record:
        return jsonify({"error": f"Analysis with ID '{aid}' not found."}), 404

    if not REPORTLAB_AVAILABLE:
        return jsonify({
            "error": "PDF report generation engine is unavailable. Install reportlab using 'pip install reportlab'."
        }), 503

    pdf_bytes = generate_pdf(record)
    if not pdf_bytes:
        return jsonify({"error": "Failed to compile PDF document."}), 500

    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"Deepfake_Report_{aid}.pdf",
    )


# ── Error Handlers ───────────────────────────────────────────────────────────

@app.errorhandler(413)
def error_payload_too_large(_):
    return jsonify({"error": "Uploaded payload is too large. Maximum file size is 100 MB."}), 413


@app.errorhandler(404)
def error_not_found(_):
    if request.path.startswith("/api/"):
        return jsonify({"error": "API route not found."}), 404
    return render_template(
        "index.html",
        video_model_ready=video_detector.is_ready,
        image_model_ready=image_detector.is_ready,
    ), 404


# ── Main Entrypoint ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 64)
    print("  Deepfake Detection Assistant — Multi-Modal AI Suite")
    print("  University Academic Project")
    print(f"  Video Detection (EfficientNet-B0) : {'Ready' if video_detector.is_ready else 'Pending Checkpoint'}")
    print(f"  Image Detection (EfficientNet-B0) : {'Ready' if image_detector.is_ready else 'Pending Checkpoint'}")
    print(f"  Text Detection (Linguistic Stylometry): Active")
    print(f"  PDF Report Generator (ReportLab)  : {'Installed' if REPORTLAB_AVAILABLE else 'Missing'}")
    print("  Local Dashboard                   : http://127.0.0.1:5000")
    print("=" * 64)
    app.run(host="127.0.0.1", port=5000, debug=True)
