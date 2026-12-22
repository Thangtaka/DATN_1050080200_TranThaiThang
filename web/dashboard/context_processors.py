from .permissions import (PERM_REVIEW_ALERT, PERM_RUN_BATCH, PERM_RUN_SIMULATION,
                          PERM_VIEW_SENSITIVE, auth_enabled, user_can, user_role_name)


def access(request):
    """Biến `can` và `auth_enabled` cho mọi template (ẩn/hiện nút theo quyền)."""
    user = getattr(request, 'user', None)
    return {
        'auth_enabled': auth_enabled(),
        'user_role'   : user_role_name(user),
        'can': {
            'review_alert'  : user_can(user, PERM_REVIEW_ALERT),
            'run_simulation': user_can(user, PERM_RUN_SIMULATION),
            'run_batch'     : user_can(user, PERM_RUN_BATCH),
            'view_sensitive': user_can(user, PERM_VIEW_SENSITIVE),
        },
    }
