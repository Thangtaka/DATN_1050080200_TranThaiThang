"""
Phân quyền theo vai trò (RBAC) dùng Group + Permission có sẵn của Django.

Ba vai trò:
  - Quản trị viên : mọi quyền, vào được /admin/ (is_staff + is_superuser)
  - Kiểm duyệt viên: xử lý cảnh báo, dùng trang Mô phỏng (nhập tay, upload CSV),
                     xem đầy đủ mã tài khoản/khách hàng
  - Người xem      : chỉ xem; mã tài khoản/khách hàng bị che một phần

Phân quyền chỉ có hiệu lực khi settings.REQUIRE_LOGIN = True (biến môi trường
FRAUD_REQUIRE_LOGIN). Khi tắt (mặc định, dùng cho demo) mọi người dùng đều có đủ quyền.
"""
from functools import wraps

from django.conf import settings
from django.contrib.auth.views import redirect_to_login
from django.core.exceptions import PermissionDenied

PERM_REVIEW_ALERT    = 'dashboard.review_alert'
PERM_RUN_SIMULATION  = 'dashboard.run_simulation'
PERM_RUN_BATCH       = 'dashboard.run_batch_simulation'
PERM_VIEW_SENSITIVE  = 'dashboard.view_sensitive'

ROLE_ADMIN    = 'admin'
ROLE_REVIEWER = 'reviewer'
ROLE_VIEWER   = 'viewer'

# Tên nhóm hiển thị trong trang /admin/ và trên thanh menu
ROLE_GROUPS = {
    ROLE_ADMIN   : 'Quản trị viên',
    ROLE_REVIEWER: 'Kiểm duyệt viên',
    ROLE_VIEWER  : 'Người xem',
}

ROLE_PERMISSIONS = {
    ROLE_ADMIN   : [PERM_REVIEW_ALERT, PERM_RUN_SIMULATION, PERM_RUN_BATCH, PERM_VIEW_SENSITIVE],
    ROLE_REVIEWER: [PERM_REVIEW_ALERT, PERM_RUN_SIMULATION, PERM_VIEW_SENSITIVE],
    ROLE_VIEWER  : [],
}


def auth_enabled():
    return bool(getattr(settings, 'REQUIRE_LOGIN', False))


def user_can(user, perm):
    """True nếu người dùng có quyền perm (luôn True khi tắt phân quyền)."""
    if not auth_enabled():
        return True
    return bool(user and user.is_authenticated and user.has_perm(perm))


def user_role_name(user):
    """Tên vai trò hiển thị của người dùng (None nếu chưa đăng nhập)."""
    if not user or not user.is_authenticated:
        return None
    if user.is_superuser:
        return ROLE_GROUPS[ROLE_ADMIN]
    names = set(user.groups.values_list('name', flat=True))
    for key in (ROLE_ADMIN, ROLE_REVIEWER, ROLE_VIEWER):
        if ROLE_GROUPS[key] in names:
            return ROLE_GROUPS[key]
    return 'Chưa gán vai trò'


def permission_required(perm):
    """Decorator cho view: chưa đăng nhập -> trang đăng nhập; thiếu quyền -> 403."""
    def decorator(view):
        @wraps(view)
        def wrapper(request, *args, **kwargs):
            if user_can(request.user, perm):
                return view(request, *args, **kwargs)
            if not request.user.is_authenticated:
                return redirect_to_login(request.get_full_path(), settings.LOGIN_URL)
            raise PermissionDenied
        return wrapper
    return decorator


def mask_identifier(value):
    """Che mã định danh, giữ phần tiền tố và 2 ký tự cuối: AccountId_3957 -> AccountId_••57."""
    if value is None:
        return ''
    text = str(value)
    prefix, sep, tail = text.rpartition('_')
    if sep and len(tail) > 2:
        return f'{prefix}_{"•" * (len(tail) - 2)}{tail[-2:]}'
    if len(text) > 2:
        return '•' * (len(text) - 2) + text[-2:]
    return '•' * len(text)
