import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_bool(name, default):
    return os.environ.get(name, str(default)).strip().lower() in ('1', 'true', 'yes', 'on')


# Cấu hình qua biến môi trường; giá trị mặc định chỉ dành cho chạy demo trên máy cá nhân.
#   DJANGO_SECRET_KEY      khóa bí mật (bắt buộc đặt khi DEBUG=False)
#   DJANGO_DEBUG           True/False (mặc định True)
#   DJANGO_ALLOWED_HOSTS   danh sách host, cách nhau bởi dấu phẩy
#   FRAUD_REQUIRE_LOGIN    False để tắt đăng nhập/phân quyền (mặc định True: bắt buộc đăng nhập)
DEBUG = _env_bool('DJANGO_DEBUG', True)

SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY', '')
if not SECRET_KEY:
    if not DEBUG:
        raise RuntimeError('Cần đặt biến môi trường DJANGO_SECRET_KEY khi DJANGO_DEBUG=False')
    SECRET_KEY = 'django-insecure-dev-only-fraud-detection-datn'

_hosts = os.environ.get('DJANGO_ALLOWED_HOSTS', '*' if DEBUG else 'localhost,127.0.0.1')
ALLOWED_HOSTS = [h.strip() for h in _hosts.split(',') if h.strip()]

REQUIRE_LOGIN = _env_bool('FRAUD_REQUIRE_LOGIN', True)
LOGIN_URL = '/accounts/login/'
LOGIN_REDIRECT_URL = '/'
LOGOUT_REDIRECT_URL = '/accounts/login/'

# messages.error -> class Bootstrap 'alert-danger' (mặc định là 'alert-error', không có màu)
from django.contrib.messages import constants as _message_constants  # noqa: E402
MESSAGE_TAGS = {_message_constants.ERROR: 'danger'}

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'rest_framework',
    'rest_framework.authtoken',
    'dashboard',
    'simulation',
    'api',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'fraud_system.middleware.LoginRequiredMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'fraud_system.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
                'dashboard.context_processors.access',
            ],
        },
    },
]

WSGI_APPLICATION = 'fraud_system.wsgi.application'

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

LANGUAGE_CODE = 'vi'
TIME_ZONE = 'Asia/Ho_Chi_Minh'
USE_I18N = True
USE_TZ = True

STATIC_URL = '/static/'
STATICFILES_DIRS = [BASE_DIR / 'static']

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# Đường dẫn models ML
ML_MODELS_DIR  = BASE_DIR.parent / 'fraud_detection_datn' / 'models'
TRAINING_DATA  = BASE_DIR.parent / 'fraud_detection_datn' / 'data' / 'training.csv'
