from django.urls import path

from .views import AnalyzeResumeView, EvaluateModelsView, HealthCheckView

urlpatterns = [
    path("analyze/", AnalyzeResumeView.as_view(), name="analyze-resume"),
    path("evaluate/", EvaluateModelsView.as_view(), name="evaluate-models"),
    path("health/", HealthCheckView.as_view(), name="health-check"),
]
