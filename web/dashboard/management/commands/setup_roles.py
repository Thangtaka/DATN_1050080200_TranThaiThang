"""
Tạo 3 nhóm vai trò và gán quyền:  python manage.py setup_roles
Tạo thêm 3 tài khoản demo:         python manage.py setup_roles --demo-password <mật khẩu>
  (quantri / kiemduyet / nguoixem). Chạy lại nhiều lần không bị trùng.
"""
from django.contrib.auth.models import Group, Permission, User
from django.core.management.base import BaseCommand

from dashboard.permissions import ROLE_ADMIN, ROLE_GROUPS, ROLE_PERMISSIONS, ROLE_REVIEWER, ROLE_VIEWER

DEMO_USERS = [('quantri', ROLE_ADMIN), ('kiemduyet', ROLE_REVIEWER), ('nguoixem', ROLE_VIEWER)]


def get_permission(perm):
    app_label, codename = perm.split('.')
    return Permission.objects.get(content_type__app_label=app_label, codename=codename)


def apply_role(user, role):
    """Gán đúng một vai trò cho người dùng (xóa vai trò cũ)."""
    user.groups.remove(*Group.objects.filter(name__in=ROLE_GROUPS.values()))
    user.groups.add(Group.objects.get(name=ROLE_GROUPS[role]))
    is_admin = role == ROLE_ADMIN
    user.is_staff = is_admin          # vào được /admin/
    user.is_superuser = is_admin      # quản lý tài khoản, token
    user.save()


class Command(BaseCommand):
    help = 'Tạo các nhóm vai trò (Quản trị viên, Kiểm duyệt viên, Người xem) và gán quyền'

    def add_arguments(self, parser):
        parser.add_argument('--demo-password', help='Tạo/cập nhật 3 tài khoản demo với mật khẩu này')

    def handle(self, *args, **options):
        for role, group_name in ROLE_GROUPS.items():
            group, created = Group.objects.get_or_create(name=group_name)
            group.permissions.set([get_permission(p) for p in ROLE_PERMISSIONS[role]])
            self.stdout.write(f"{'Tạo' if created else 'Cập nhật'} nhóm {group_name}: "
                              f"{len(ROLE_PERMISSIONS[role])} quyền")

        password = options.get('demo_password')
        if password:
            for username, role in DEMO_USERS:
                user, _ = User.objects.get_or_create(username=username)
                user.set_password(password)
                apply_role(user, role)
                self.stdout.write(f'Tài khoản demo {username} -> {ROLE_GROUPS[role]}')
        self.stdout.write(self.style.SUCCESS('Xong.'))
