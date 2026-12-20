"""
Bắt buộc đăng nhập cho toàn bộ hệ thống khi settings.REQUIRE_LOGIN = True.

- Trang web: chuyển hướng về trang đăng nhập (LOGIN_URL) kèm ?next=.
- REST API (/api/...): trả JSON 401 thay vì chuyển hướng.
Tạo tài khoản bằng: python manage.py createsuperuser
"""
from django.conf import settings
from django.contrib.auth.views import redirect_to_login
from django.http import JsonResponse

PUBLIC_PREFIXES = ('/admin/', '/static/')


class LoginRequiredMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if (getattr(settings, 'REQUIRE_LOGIN', False)
                and not request.user.is_authenticated
                and not request.path.startswith(PUBLIC_PREFIXES)):
            if request.path.startswith('/api/'):
                return JsonResponse({'error': 'Authentication required'}, status=401)
            return redirect_to_login(request.get_full_path(), settings.LOGIN_URL)
        return self.get_response(request)
