from django.db import models


class SimulationState(models.Model):
    """Lưu trạng thái simulation — offset hiện tại trong dataset"""
    name    = models.CharField(max_length=50, unique=True, default='main')
    offset  = models.IntegerField(default=0)
    total   = models.IntegerField(default=0)
    updated = models.DateTimeField(auto_now=True)

    @property
    def progress_pct(self):
        if self.total == 0:
            return 0
        return round(self.offset / self.total * 100, 1)

    @property
    def remaining(self):
        return max(self.total - self.offset, 0)

    def __str__(self):
        return f'Simulation [{self.offset}/{self.total}] ({self.progress_pct}%)'
