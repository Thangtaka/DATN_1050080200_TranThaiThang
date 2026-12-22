"""Kiểm tra phân quyền 3 vai trò khi bật FRAUD_REQUIRE_LOGIN."""
from django.contrib.auth.models import User
from django.core.management import call_command
from django.test import TestCase, override_settings
from rest_framework.authtoken.models import Token

from .models import FraudAlert, Transaction
from .permissions import ROLE_ADMIN, ROLE_REVIEWER, ROLE_VIEWER, mask_identifier
from .management.commands.setup_roles import apply_role
from .tests import make_transactions

FORM = {
    'account_id': 'AccountId_T', 'product_category': 'airtime', 'provider_id': 'ProviderId_6',
    'channel_id': 'ChannelId_3', 'product_id': 'ProductId_10',
    'amount': '1000', 'value': '1000', 'pricing_strategy': '2',
}


@override_settings(REQUIRE_LOGIN=True)
class RoleAccessTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        call_command('setup_roles', verbosity=0, stdout=open('/dev/null', 'w'))
        cls.users = {}
        for role in (ROLE_ADMIN, ROLE_REVIEWER, ROLE_VIEWER):
            user = User.objects.create(username=f'u_{role}')
            apply_role(user, role)
            cls.users[role] = user
        cls.txn = make_transactions(1, fraud_result=1, fraud_probability=0.9, is_flagged=True)[0]

    def setUp(self):
        self.alert = FraudAlert.objects.create(transaction=self.txn, severity='high',
                                               status='open', fraud_probability=0.9)

    def login(self, role):
        self.client.force_login(self.users[role])

    # ── Chưa đăng nhập ──
    def test_anonymous_redirected_to_login(self):
        r = self.client.get('/')
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r.url.startswith('/accounts/login/'))
        self.assertEqual(self.client.get('/accounts/login/').status_code, 200)

    # ── Người xem ──
    def test_viewer_can_read_but_not_act(self):
        self.login(ROLE_VIEWER)
        for url in ('/', '/transactions/', '/alerts/', '/models/', f'/transactions/{self.txn.transaction_id}/'):
            self.assertEqual(self.client.get(url).status_code, 200, url)
        self.assertEqual(self.client.post(f'/alerts/{self.alert.pk}/resolve/').status_code, 403)
        self.assertEqual(self.client.get('/simulation/').status_code, 403)
        self.alert.refresh_from_db()
        self.assertEqual(self.alert.status, 'open')

    def test_viewer_sees_masked_ids_and_no_action_buttons(self):
        self.login(ROLE_VIEWER)
        r = self.client.get(f'/transactions/{self.txn.transaction_id}/')
        self.assertContains(r, mask_identifier('AccountId_T'))
        self.assertNotContains(r, '>AccountId_T<')
        self.assertNotContains(r, 'False Alarm')
        self.assertNotContains(self.client.get('/'), "href=\"/simulation/\"")

    # ── Kiểm duyệt viên ──
    def test_reviewer_resolves_alert_and_is_recorded(self):
        self.login(ROLE_REVIEWER)
        r = self.client.post(f'/alerts/{self.alert.pk}/resolve/')
        self.assertEqual(r.status_code, 302)
        self.alert.refresh_from_db()
        self.assertEqual((self.alert.status, self.alert.reviewed_by), ('resolved', self.users[ROLE_REVIEWER]))

    def test_reviewer_uses_simulation_but_not_batch(self):
        self.login(ROLE_REVIEWER)
        self.assertEqual(self.client.get('/simulation/').status_code, 200)
        self.assertEqual(self.client.post('/simulation/batch/').status_code, 403)
        self.assertEqual(self.client.post('/simulation/reset/').status_code, 403)

    def test_simulated_transaction_records_creator(self):
        self.login(ROLE_REVIEWER)
        self.assertEqual(self.client.post('/simulation/predict/', FORM).status_code, 200)
        txn = Transaction.objects.get(transaction_id__startswith='SIM_')
        self.assertEqual(txn.created_by, self.users[ROLE_REVIEWER])

    def test_reviewer_sees_full_ids(self):
        self.login(ROLE_REVIEWER)
        self.assertContains(self.client.get(f'/transactions/{self.txn.transaction_id}/'), 'AccountId_T')

    # ── Quản trị viên ──
    def test_admin_has_admin_site_and_batch(self):
        self.login(ROLE_ADMIN)
        self.assertEqual(self.client.get('/admin/').status_code, 200)
        self.assertNotEqual(self.client.post('/simulation/reset/').status_code, 403)
        self.assertEqual(self.client.get('/admin/').status_code, 200)

    # ── API ──
    def test_api_requires_token_or_session(self):
        self.assertEqual(self.client.get('/api/stats/').status_code, 401)
        self.assertEqual(self.client.get('/api/stats/', HTTP_AUTHORIZATION='Token sai').status_code, 401)
        token = Token.objects.create(user=self.users[ROLE_VIEWER])
        auth = {'HTTP_AUTHORIZATION': f'Token {token.key}'}
        self.assertEqual(self.client.get('/api/stats/', **auth).status_code, 200)

    def test_api_recent_masks_ids_for_viewer(self):
        from .models import ModelPredictionLog
        ModelPredictionLog.objects.create(transaction=self.txn, model_name='rf', model_version='1',
                                          fraud_probability=0.9, threshold_used=0.37, prediction_label=1)
        viewer = Token.objects.create(user=self.users[ROLE_VIEWER])
        reviewer = Token.objects.create(user=self.users[ROLE_REVIEWER])
        get = lambda t: self.client.get('/api/recent/', HTTP_AUTHORIZATION=f'Token {t.key}').json()
        self.assertEqual(get(viewer)['results'][0]['account_id'], mask_identifier('AccountId_T'))
        self.assertEqual(get(reviewer)['results'][0]['account_id'], 'AccountId_T')


class DefaultSettingTest(TestCase):
    def test_login_required_by_default(self):
        from django.conf import settings
        self.assertTrue(settings.REQUIRE_LOGIN)
        r = self.client.get('/')
        self.assertEqual(r.status_code, 302)
        self.assertTrue(r.url.startswith('/accounts/login/'))


class RoleCommandTest(TestCase):
    def test_setup_roles_is_idempotent_and_assign_role_works(self):
        from django.contrib.auth.models import Group
        out = open('/dev/null', 'w')
        call_command('setup_roles', stdout=out)
        call_command('setup_roles', stdout=out)
        self.assertEqual(Group.objects.count(), 3)
        user = User.objects.create(username='a')
        call_command('assign_role', 'a', 'reviewer', stdout=out)
        call_command('assign_role', 'a', 'viewer', stdout=out)
        user.refresh_from_db()
        self.assertEqual(list(user.groups.values_list('name', flat=True)), ['Người xem'])
        self.assertFalse(user.is_staff)

    def test_mask_identifier(self):
        self.assertEqual(mask_identifier('AccountId_3957'), 'AccountId_••57')
        self.assertEqual(mask_identifier('ABC'), '•BC')
        self.assertEqual(mask_identifier(None), '')
