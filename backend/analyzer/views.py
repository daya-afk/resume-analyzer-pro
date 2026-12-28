from django.conf import settings
from rest_framework import status
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from .services import ai_analyzer, job_links, ml_models, skills, text_extractor

ALLOWED_EXT = (".pdf", ".docx", ".txt")


class HealthCheckView(APIView):
    """GET /api/health/"""

    def get(self, request):
        return Response({
            "status": "ok",
            "claude_configured": bool(settings.ANTHROPIC_API_KEY),
            "ml_models": ml_models.MODEL_NAMES,
        })


class AnalyzeResumeView(APIView):
    """POST /api/analyze/  (multipart: resume, location, top_n)"""

    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        upload = request.FILES.get("resume")
        location = (request.data.get("location") or "India").strip() or "India"
        try:
            top_n = max(1, min(10, int(request.data.get("top_n", 5))))
        except (TypeError, ValueError):
            top_n = 5

        if not upload:
            return Response({"error": "No resume uploaded. Please upload a PDF, DOCX or TXT file."},
                            status=status.HTTP_400_BAD_REQUEST)
        if not upload.name.lower().endswith(ALLOWED_EXT):
            return Response({"error": "Unsupported file type. Upload a PDF, DOCX or TXT file."},
                            status=status.HTTP_400_BAD_REQUEST)
        if upload.size > settings.MAX_UPLOAD_SIZE:
            return Response({"error": "File too large (max 10 MB)."},
                            status=status.HTTP_400_BAD_REQUEST)

        try:
            text = text_extractor.extract_text(upload.name, upload.read())
            if len(text.strip()) < 30:
                return Response(
                    {"error": "Could not extract text. If this is a scanned/image PDF, run OCR first "
                              "or upload a text-based PDF/DOCX/TXT."},
                    status=status.HTTP_400_BAD_REQUEST)

            detected = skills.find_skills(text)
            sections = skills.detect_sections(text)
            analysis = ai_analyzer.analyze_resume(text)
            matches = ml_models.recommend_jobs(text, top_n=top_n)

            # Roles for job links: Claude's roles first, else the ML top matches.
            roles = analysis.get("job_roles") or [m["title"] for m in matches["suggestions"][:5]]
            analysis["job_roles"] = roles

            return Response({
                "success": True,
                "stats": {
                    "words": len(text.split()),
                    "skills_detected": len(detected),
                    "sections_found": sum(sections.values()),
                    "sections_total": len(sections),
                },
                "skills": detected,
                "sections": sections,
                "analysis": analysis,
                "job_matches": matches["suggestions"],
                "model_predictions": matches["predictions"],
                "job_links": job_links.build_job_links(roles, location),
                "text_preview": text[:6000],
            })
        except ValueError as exc:
            return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except Exception as exc:
            return Response({"error": f"Analysis failed: {exc}"},
                            status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class EvaluateModelsView(APIView):
    """GET /api/evaluate/ - 5-fold CV on the demo dataset."""

    def get(self, request):
        try:
            return Response({"results": ml_models.evaluate_models()})
        except Exception as exc:
            return Response({"error": f"Evaluation failed: {exc}"},
                            status=status.HTTP_500_INTERNAL_SERVER_ERROR)
