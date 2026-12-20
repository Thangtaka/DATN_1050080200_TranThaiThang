from django.urls import path
from . import views

app_name = 'api'

urlpatterns = [
    path('predict/', views.predict, name='predict'),
    path('stats/',   views.stats,   name='stats'),
    path('recent/',  views.recent,  name='recent'),
]
