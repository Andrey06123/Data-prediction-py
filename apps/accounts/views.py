"""Registration view. Login and logout use Django's built-in views."""

from django.contrib import messages
from django.contrib.auth import login
from django.http import HttpRequest, HttpResponse
from django.shortcuts import redirect
from django.urls import reverse_lazy
from django.views.generic import CreateView

from .forms import RegisterForm


class RegisterView(CreateView):
    """Create an account and log the new user in."""

    form_class = RegisterForm
    template_name = "accounts/register.html"
    success_url = reverse_lazy("core:home")

    def dispatch(self, request: HttpRequest, *args: object, **kwargs: object) -> HttpResponse:
        """Send users who already have a session to their dashboard."""
        if request.user.is_authenticated:
            return redirect("core:home")
        return super().dispatch(request, *args, **kwargs)

    def form_valid(self, form: RegisterForm) -> HttpResponse:
        """Save the user, start a session and greet them."""
        response = super().form_valid(form)
        login(self.request, self.object)
        messages.success(self.request, f"Welcome to PredictLab, {self.object.username}!")
        return response
