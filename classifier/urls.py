from django.urls import path
from . import views

app_name = "classifier"

urlpatterns = [
    path("", views.index, name="index"),
    path("download-csv/", views.download_csv, name="download_csv"),
    path("download-assignment-csv/", views.download_assignment_csv, name="download_assignment_csv"),
    path("historique/", views.history, name="history"),
    path("historique/download-csv/", views.download_history_csv, name="download_history_csv"),
]
