import os
import csv
import io

import numpy as np
from django.shortcuts import render, redirect
from django.http import HttpResponse

import ml_utils
from .forms import CVUploadForm
from . import skills_extractor
from . import assignment as assignment_module
from .models import ClassificationRecord


def _model_status():
    dataset_exists = os.path.isdir(ml_utils.DATASET_PATH)
    pipeline = ml_utils.load_saved_pipeline()
    return {
        "dataset_exists": dataset_exists,
        "pipeline": pipeline,
    }


class _FakeUpload:
    """Adaptateur pour réutiliser _process_files() avec un fichier lu
    depuis le disque (bouton 'Tester avec un CV exemple')."""
    def __init__(self, name, data):
        self.name = name
        self._data = data

    def read(self):
        return self._data


def _process_files(file_objs, pipeline, top_n=3):
    """Traite une liste de fichiers uploadés : extraction, classification,
    et extraction de compétences. Retourne aussi le score complet sur tous
    les postes (nécessaire pour l'affectation optimale)."""
    results = []
    for f in file_objs:
        file_bytes = f.read()
        raw_text = ml_utils.extract_text_from_pdf(file_bytes)

        if not raw_text.strip():
            results.append({
                "filename": f.name,
                "error": "Impossible d'extraire du texte de ce fichier (PDF scanné et OCR indisponible ?).",
            })
            continue

        best_job, best_score, top_results = ml_utils.predict_job(
            raw_text, pipeline["vectorizer"], pipeline["model"], top_n=top_n
        )
        proba_all = ml_utils.predict_proba_all(raw_text, pipeline["vectorizer"], pipeline["model"])
        skills = skills_extractor.extract_skills(raw_text)

        results.append({
            "filename": f.name,
            "best_job": best_job,
            "best_score": best_score,
            "confidence_pct": round(best_score * 100, 1),
            "top_results": [
                {"job": job, "score": score, "pct": round(score * 100, 1)}
                for job, score in top_results
            ],
            "proba_all": proba_all,
            "skills": skills,
            "skills_flat": skills_extractor.flatten_skills(skills),
        })
    return results


def index(request):
    status = _model_status()
    pipeline = status["pipeline"]
    form = CVUploadForm()
    results = None
    summary_rows = None
    assignment_results = None
    assignment_unassigned = None
    classes = list(pipeline["classes"]) if pipeline else []

    if request.method == "POST":
        action = request.POST.get("action")

        # -----------------------------------------------------------
        # Étape 0 : vider la liste actuelle (garde l'historique intact)
        # -----------------------------------------------------------
        if action == "clear":
            for key in ("summary_rows", "candidates_full", "assignment_results", "assignment_unassigned"):
                request.session.pop(key, None)
            return redirect("classifier:index")

        # -----------------------------------------------------------
        # Étape 1 : classification individuelle (upload ou CV exemple)
        # -----------------------------------------------------------
        if action in ("classify", "sample_test"):
            if not pipeline:
                results = [{"filename": "-", "error": "Aucun modèle disponible. Exécutez train_offline.py d'abord."}]

            elif action == "sample_test":
                sample_path = ml_utils.find_sample_pdf()
                if not sample_path:
                    results = [{"filename": "-", "error": "Aucun CV exemple trouvé dans le dataset."}]
                else:
                    with open(sample_path, "rb") as fh:
                        fake_file = _FakeUpload(os.path.basename(sample_path) + " (exemple)", fh.read())
                    results = _process_files([fake_file], pipeline)

            elif action == "classify":
                form = CVUploadForm(request.POST, request.FILES)
                if form.is_valid():
                    files = form.cleaned_data["cv_files"]
                    results = _process_files(files, pipeline)

            if results:
                summary_rows = [
                    {
                        "candidat": r["filename"],
                        "poste": r.get("best_job", "-"),
                        "confiance": f"{r['confidence_pct']}%" if "confidence_pct" in r else "-",
                    }
                    for r in results
                ]
                request.session["summary_rows"] = summary_rows

                # Historique persistant : chaque classification réussie est
                # ajoutée (jamais écrasée), contrairement au récapitulatif de
                # session qui ne montre que la dernière liste déposée.
                for r in results:
                    if "confidence_pct" in r:
                        ClassificationRecord.objects.create(
                            filename=r["filename"],
                            job=r["best_job"],
                            confidence=r["best_score"] * 100,
                        )

                # On garde en session le score complet par poste de chaque
                # candidat valide, pour pouvoir lancer l'affectation
                # optimale à l'étape suivante sans re-uploader les fichiers.
                candidates_full = [
                    {"filename": r["filename"], "proba_by_job": r["proba_all"]}
                    for r in results if "proba_all" in r
                ]
                request.session["candidates_full"] = candidates_full
                # Nouveaux candidats -> une affectation optimale précédente
                # ne serait plus pertinente, on la retire de la session.
                request.session.pop("assignment_results", None)
                request.session.pop("assignment_unassigned", None)

        # -----------------------------------------------------------
        # Étape 2 : affectation optimale (algorithme hongrois)
        # -----------------------------------------------------------
        elif action == "optimize":
            candidates_full = request.session.get("candidates_full")
            summary_rows = request.session.get("summary_rows")

            if not candidates_full:
                assignment_results = []
            else:
                capacity = {}
                for job in classes:
                    try:
                        cap = int(request.POST.get(f"capacity_{job}", 0))
                    except (TypeError, ValueError):
                        cap = 0
                    if cap > 0:
                        capacity[job] = cap

                if not capacity:
                    assignment_results = []
                else:
                    candidate_names = [c["filename"] for c in candidates_full]
                    jobs_active = list(capacity.keys())
                    score_matrix = np.array([
                        [c["proba_by_job"].get(job, 0.0) for job in jobs_active]
                        for c in candidates_full
                    ])

                    raw_results = assignment_module.optimal_assignment(
                        candidate_names, capacity, score_matrix
                    )
                    assignment_results = [
                        {"candidat": name, "poste": poste, "score_pct": round(score * 100, 1)}
                        for name, poste, score in raw_results
                    ]
                    assigned_names = {r["candidat"] for r in assignment_results}
                    assignment_unassigned = [n for n in candidate_names if n not in assigned_names]
                    request.session["assignment_results"] = assignment_results
                    request.session["assignment_unassigned"] = assignment_unassigned

    # En dehors d'un POST "classify"/"sample_test", on récupère les
    # données de la session pour garder les résultats visibles à l'écran
    # (par exemple après avoir soumis le formulaire d'affectation optimale).
    if summary_rows is None:
        summary_rows = request.session.get("summary_rows")

    if assignment_results is None:
        assignment_results = request.session.get("assignment_results")
        assignment_unassigned = request.session.get("assignment_unassigned")

    candidates_full_session = request.session.get("candidates_full")
    show_assignment_panel = bool(candidates_full_session)

    context = {
        "dataset_exists": status["dataset_exists"],
        "pipeline": pipeline,
        "form": form,
        "results": results,
        "summary_rows": summary_rows,
        "show_assignment_panel": show_assignment_panel,
        "classes": classes,
        "assignment_results": assignment_results,
        "assignment_unassigned": assignment_unassigned,
        "n_candidates": len(candidates_full_session) if candidates_full_session else 0,
    }
    return render(request, "classifier/index.html", context)


def download_csv(request):
    summary_rows = request.session.get("summary_rows")
    if not summary_rows:
        return HttpResponse("Aucune donnée à exporter. Classifiez d'abord des CV.", status=400)

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Candidat (fichier)", "Poste affecté", "Confiance"])
    for row in summary_rows:
        writer.writerow([row["candidat"], row["poste"], row["confiance"]])

    response = HttpResponse(buffer.getvalue(), content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = "attachment; filename=affectations_stagiaires_ocp.csv"
    return response


def download_assignment_csv(request):
    assignment_results = request.session.get("assignment_results")
    if not assignment_results:
        return HttpResponse("Aucune affectation optimale à exporter. Lancez d'abord le calcul.", status=400)

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Candidat (fichier)", "Poste affecté (optimal)", "Score de compatibilité"])
    for row in assignment_results:
        writer.writerow([row["candidat"], row["poste"], f"{row['score_pct']}%"])

    response = HttpResponse(buffer.getvalue(), content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = "attachment; filename=affectation_optimale_ocp.csv"
    return response


def history(request):
    """Historique persistant de toutes les classifications effectuées
    (contrairement au récapitulatif de session, jamais écrasé ni vidé
    par le bouton 'Vider la liste')."""
    if request.method == "POST" and request.POST.get("action") == "clear_history":
        ClassificationRecord.objects.all().delete()
        return redirect("classifier:history")

    records = ClassificationRecord.objects.all()
    return render(request, "classifier/history.html", {"records": records})


def download_history_csv(request):
    records = ClassificationRecord.objects.all()
    if not records:
        return HttpResponse("Historique vide.", status=400)

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Date", "Candidat (fichier)", "Poste affecté", "Confiance"])
    for r in records:
        writer.writerow([r.created_at.strftime("%Y-%m-%d %H:%M"), r.filename, r.job, f"{r.confidence:.1f}%"])

    response = HttpResponse(buffer.getvalue(), content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = "attachment; filename=historique_classifications_ocp.csv"
    return response
