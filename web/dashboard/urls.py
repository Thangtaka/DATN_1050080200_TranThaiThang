from django.urls import path
from . import views

app_name = 'dashboard'

urlpatterns = [
    path('',                      views.index,         name='index'),
    path('transactions/',                    views.transactions,         name='transactions'),
    path('transactions/<str:transaction_id>/', views.transaction_detail,  name='transaction_detail'),
    path('alerts/',               views.alerts,        name='alerts'),
    path('alerts/<int:pk>/resolve/', views.resolve_alert, name='resolve_alert'),
    path('alerts/<int:pk>/false/',   views.false_alarm,   name='false_alarm'),
    path('models/',               views.models_view,   name='models'),
]
