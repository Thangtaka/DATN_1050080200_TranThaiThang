"""
Gán vai trò cho một tài khoản:  python manage.py assign_role <username> <admin|reviewer|viewer>
Tài khoản phải tồn tại (tạo bằng createsuperuser hoặc trong /admin/).
"""
from django.contrib.auth.models import User
from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError

from dashboard.permissions import ROLE_GROUPS

from .setup_roles import apply_role


class Command(BaseCommand):
    help = 'Gán vai trò admin / reviewer / viewer cho một tài khoản'

    def add_arguments(self, parser):
        parser.add_argument('username')
        parser.add_argument('role', choices=list(ROLE_GROUPS))

    def handle(self, *args, **options):
        try:
            user = User.objects.get(username=options['username'])
        except User.DoesNotExist:
            raise CommandError(f"Không có tài khoản '{options['username']}'")
        call_command('setup_roles', stdout=self.stdout)
        apply_role(user, options['role'])
        self.stdout.write(self.style.SUCCESS(
            f"{user.username} -> {ROLE_GROUPS[options['role']]}"))
