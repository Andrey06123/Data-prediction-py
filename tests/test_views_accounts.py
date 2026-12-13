"""Accounts, the home page and login requirements."""

import pytest
from django.contrib.auth.models import User
from django.urls import reverse

from .factories import PASSWORD

PROTECTED = [
    ("datasets:list", []),
    ("datasets:upload", []),
    ("datasets:detail", [1]),
    ("datasets:delete", [1]),
    ("ml:models", []),
    ("ml:wizard_start", []),
    ("ml:wizard_target", [1]),
    ("ml:wizard_features", [1]),
    ("ml:wizard_options", [1]),
    ("ml:job", [1]),
    ("ml:model", [1]),
    ("ml:download", [1]),
    ("ml:card", [1]),
    ("predictions:history", []),
    ("predictions:single", [1]),
    ("predictions:batch", [1]),
    ("predictions:batch_download", [1]),
    ("forecasting:list", []),
    ("forecasting:create", [1]),
    ("forecasting:detail", [1]),
    ("forecasting:download", [1]),
]


@pytest.mark.django_db
@pytest.mark.parametrize(("name", "args"), PROTECTED)
def test_login_is_required(client, name, args):
    url = reverse(name, args=args)
    response = client.get(url)
    assert response.status_code == 302
    assert response.url == f"{reverse('accounts:login')}?next={url}"


@pytest.mark.django_db
def test_landing_page_and_health_check(client):
    assert "Predict from your own data" in client.get(reverse("core:home")).content.decode()
    assert client.get(reverse("core:health")).content == b"ok"


def test_dashboard_lists_recent_work(owner_client, house_model):
    html = owner_client.get(reverse("core:home")).content.decode()
    assert house_model.job.dataset.name in html
    assert house_model.job.get_absolute_url() in html


@pytest.mark.django_db
def test_register_logs_the_user_in(client):
    data = {
        "username": "maria",
        "email": "Maria@Example.com",
        "password1": PASSWORD,
        "password2": PASSWORD,
    }
    response = client.post(reverse("accounts:register"), data, follow=True)
    assert response.context["user"].username == "maria"
    assert User.objects.get().email == "maria@example.com"


def test_register_rejects_a_used_email(client, user):
    data = {
        "username": "another",
        "email": user.email.upper(),
        "password1": PASSWORD,
        "password2": PASSWORD,
    }
    response = client.post(reverse("accounts:register"), data)
    assert "email" in response.context["form"].errors


def test_login_and_logout(client, user):
    url = reverse("accounts:login")
    response = client.post(url, {"username": user.username, "password": PASSWORD}, follow=True)
    assert response.context["user"] == user
    response = client.post(reverse("accounts:logout"), follow=True)
    assert not response.context["user"].is_authenticated
