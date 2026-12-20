from django.urls import path
from . import views

app_name = 'simulation'

urlpatterns = [
    path('',           views.index,      name='index'),
    path('predict/',   views.predict,    name='predict'),
    path('batch/',     views.batch_run,  name='batch_run'),
    path('reset/',     views.batch_reset,name='batch_reset'),
    path('status/',    views.sim_status, name='status'),
    path('upload/',    views.upload_csv, name='upload_csv'),
]
