from django.db import models


class ClassificationRecord(models.Model):
    """
    Historique persistant des classifications effectuées.
    Contrairement au récapitulatif affiché à l'écran (stocké en session,
    donc écrasé à chaque nouvelle classification), chaque ligne ici est
    conservée durablement pour consultation ultérieure.
    """
    filename = models.CharField(max_length=255)
    job = models.CharField(max_length=255)
    confidence = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.filename} -> {self.job} ({self.confidence:.1f}%)"
