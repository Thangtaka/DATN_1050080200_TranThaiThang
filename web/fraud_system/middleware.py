"""
Bắt buộc đăng nhập cho toàn bộ hệ thống khi settings.REQUIRE_LOGIN = True.

- Trang web: chuyển hướng về trang đăng nhập (LOGIN_URL) kèm ?next=.
- REST API (/api/...): xác thực bằng header "Authorization: Token <key>"
  (token tạo bằng: python manage.py drf_create_token <username>) hoặc phiên đăng nhập web;
  không hợp lệ thì trả JSON 401 thay vì chuyển hướng.
Quyền chi tiết theo vai trò: dashboard/permissions.py
"""
from django.conf import settings
from django.contrib.auth.views import redirect_to_login
from django.http import JsonResponse

PUBLIC_PREFIXES = ('/admin/', '/static/', '/accounts/')


def _token_user(request):
    """Trả về (user, lỗi). Không có header Token -> (None, None)."""
    header = request.META.get('HTTP_AUTHORIZATION', '')
    if not header.startswith('Token '):
        return None, None
    from rest_framework.authtoken.models import Token
    key = header[len('Token '):].strip()
    token = Token.objects.select_related('user').filter(key=key).first()
    if token is None or not token.user.is_active:
        return None, 'Invalid token'
    return token.user, None


class LoginRequiredMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if not getattr(settings, 'REQUIRE_LOGIN', False):
            return self.get_response(request)

        if request.path.startswith('/api/'):
            user, error = _token_user(request)
            if error:
                return JsonResponse({'error': error}, status=401)
            if user is not None:
                request.user = user
            if not request.user.is_authenticated:
                return JsonResponse({'error': 'Authentication required'}, status=401)
            return self.get_response(request)

        if not request.user.is_authenticated and not request.path.startswith(PUBLIC_PREFIXES):
            return redirect_to_login(request.get_full_path(), settings.LOGIN_URL)
        return self.get_response(request)
