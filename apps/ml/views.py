"""Training wizard, results and model management."""

from typing import Any

from django.contrib import messages
from django.contrib.auth.mixins import LoginRequiredMixin
from django.db.models import QuerySet
from django.http import FileResponse, HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect
from django.urls import reverse, reverse_lazy
from django.views import View
from django.views.generic import DeleteView, DetailView, FormView, ListView, UpdateView
from django.views.generic.detail import SingleObjectMixin

from apps.core.charts import render_figures
from apps.core.exceptions import UserFacingError
from apps.core.files import download_response, safe_filename
from apps.core.jobs import enqueue
from apps.core.mixins import AutoRefreshMixin, OwnedQuerysetMixin
from apps.datasets.models import ColumnProfile, Dataset

from .charts import evaluation_figures
from .forms import (
    DatasetChoiceForm,
    FeaturesForm,
    ModelRenameForm,
    TargetForm,
    TrainingOptionsForm,
)
from .models import TrainedModel, TrainingJob
from .registry import algorithms_for
from .services import (
    activate_model,
    create_training_job,
    suggest_features,
    suggest_problem_type,
    target_candidates,
)
from .summary import cv_text, cv_title, describe_model, metric_columns, metric_list, model_card
from .tasks import train_models_task


class WizardStartView(LoginRequiredMixin, FormView):
    """Choose a dataset before step 1."""

    form_class = DatasetChoiceForm
    template_name = "ml/wizard_start.html"

    def get_form_kwargs(self) -> dict[str, Any]:
        """Offer only the user's own datasets."""
        return {**super().get_form_kwargs(), "user": self.request.user}

    def form_valid(self, form: DatasetChoiceForm) -> HttpResponse:
        """Continue with step 1."""
        return redirect("ml:wizard_target", form.cleaned_data["dataset"].pk)


class WizardStepView(LoginRequiredMixin, FormView):
    """Base of the three steps. Choices are kept in the session per dataset."""

    template_name = "ml/wizard.html"
    step = 1
    title = ""
    previous_url_name = ""
    dataset: Dataset

    def dispatch(self, request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        """Load the dataset and go back when an earlier step is missing."""
        if not request.user.is_authenticated:
            return self.handle_no_permission()
        self.dataset = get_object_or_404(Dataset, pk=kwargs["pk"], owner=request.user)
        if not self.dataset.is_completed:
            messages.warning(request, "This dataset is not ready for training.")
            return redirect(self.dataset)
        return self.check_state() or super().dispatch(request, *args, **kwargs)

    def check_state(self) -> HttpResponse | None:
        """Return a redirect when this step cannot be shown yet."""
        return None

    @property
    def state(self) -> dict[str, Any]:
        """Choices made so far for this dataset."""
        return self.request.session.get("training_wizard", {}).get(str(self.dataset.pk), {})

    def save_state(self, **values: Any) -> None:
        """Remember choices for the next step."""
        wizard = self.request.session.get("training_wizard", {})
        wizard[str(self.dataset.pk)] = {**self.state, **values}
        self.request.session["training_wizard"] = wizard

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Add the step header."""
        previous = self.previous_url_name
        return super().get_context_data(
            dataset=self.dataset,
            step=self.step,
            title=self.title,
            previous_url=reverse(previous, args=[self.dataset.pk]) if previous else "",
            **kwargs,
        )


class WizardTargetView(WizardStepView):
    """Step 1: choose the target column."""

    form_class = TargetForm
    title = "Choose what to predict"

    def get_form_kwargs(self) -> dict[str, Any]:
        """Pass the dataset to the form."""
        return {**super().get_form_kwargs(), "dataset": self.dataset}

    def get_initial(self) -> dict[str, Any]:
        """Preselect the earlier choice, or the last usable column."""
        candidates = target_candidates(self.dataset)
        default = candidates[-1].name if candidates else None
        return {"target": self.state.get("target") or default}

    def form_valid(self, form: TargetForm) -> HttpResponse:
        """Store the target. A new target resets the features."""
        target = form.cleaned_data["target"]
        if target != self.state.get("target"):
            self.save_state(target=target, features=None)
        return redirect("ml:wizard_features", self.dataset.pk)


class WizardFeaturesView(WizardStepView):
    """Step 2: choose the feature columns."""

    form_class = FeaturesForm
    step = 2
    title = "Choose the input columns"
    previous_url_name = "ml:wizard_target"

    def check_state(self) -> HttpResponse | None:
        """Require a target."""
        if not self.state.get("target"):
            return redirect("ml:wizard_target", self.dataset.pk)
        return None

    def get_form_kwargs(self) -> dict[str, Any]:
        """Pass the dataset and target to the form."""
        return {
            **super().get_form_kwargs(),
            "dataset": self.dataset,
            "target": self.state["target"],
        }

    def get_initial(self) -> dict[str, Any]:
        """Preselect every useful column."""
        features = self.state.get("features")
        return {"features": features or suggest_features(self.dataset, self.state["target"])}

    def form_valid(self, form: FeaturesForm) -> HttpResponse:
        """Store the features."""
        self.save_state(features=form.cleaned_data["features"])
        return redirect("ml:wizard_options", self.dataset.pk)


class WizardOptionsView(WizardStepView):
    """Step 3: confirm the problem type and start training."""

    form_class = TrainingOptionsForm
    step = 3
    title = "Check the options"
    previous_url_name = "ml:wizard_features"

    def check_state(self) -> HttpResponse | None:
        """Require the first two steps."""
        if not self.state.get("target"):
            return redirect("ml:wizard_target", self.dataset.pk)
        if not self.state.get("features"):
            return redirect("ml:wizard_features", self.dataset.pk)
        return None

    def get_target(self) -> ColumnProfile:
        """Profile of the chosen target column."""
        return get_object_or_404(self.dataset.columns, name=self.state["target"])

    def get_form_kwargs(self) -> dict[str, Any]:
        """Pass the target profile to the form."""
        return {**super().get_form_kwargs(), "target": self.get_target()}

    def get_initial(self) -> dict[str, Any]:
        """Preselect the detected problem type."""
        return {"problem_type": suggest_problem_type(self.get_target())}

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Show the earlier choices and the detected type."""
        return super().get_context_data(
            target=self.state["target"],
            features=self.state["features"],
            detected=suggest_problem_type(self.get_target()).label,
            **kwargs,
        )

    def form_valid(self, form: TrainingOptionsForm) -> HttpResponse:
        """Create the job, queue it and show its status page."""
        try:
            job = create_training_job(
                self.request.user,
                self.dataset,
                target=self.state["target"],
                features=self.state["features"],
                **form.cleaned_data,
            )
        except UserFacingError as error:
            form.add_error(None, str(error))
            return self.form_invalid(form)
        enqueue(train_models_task, job)
        wizard = self.request.session.get("training_wizard", {})
        wizard.pop(str(self.dataset.pk), None)
        self.request.session["training_wizard"] = wizard
        return redirect(job)


class JobDetailView(OwnedQuerysetMixin, AutoRefreshMixin, DetailView):
    """Status page while training, leaderboard afterwards."""

    model = TrainingJob
    template_name = "ml/job.html"
    context_object_name = "job"

    def get_queryset(self) -> QuerySet[TrainingJob]:
        """Load the dataset with the job."""
        return super().get_queryset().select_related("dataset")

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Add progress or results."""
        context = super().get_context_data(**kwargs)
        job = self.object
        models = list(job.models.select_related("job"))
        context.update(done=len(models), total=len(algorithms_for(job.problem_type)))
        if not job.is_completed or not models:
            return context
        # RMSE is better when lower, F1 when higher.
        models.sort(key=lambda model: model.metrics["cv_mean"], reverse=not job.is_regression)
        best = next((model for model in models if model.is_best), None)
        context.update(
            titles=[cv_title(job), *(title for _, title, _ in metric_columns(job))],
            leaderboard=[
                (model, [cv_text(model), *(value for _, value in metric_list(model))])
                for model in models
            ],
            best=best,
        )
        if best:
            context.update(
                summary=describe_model(best), charts=render_figures(evaluation_figures(best))
            )
        return context


class JobDeleteView(OwnedQuerysetMixin, DeleteView):
    """Delete a job with all its models."""

    model = TrainingJob
    template_name = "core/confirm_delete.html"

    def get_success_url(self) -> str:
        """Return to the dataset."""
        return self.object.dataset.get_absolute_url()

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Explain what else is deleted."""
        return super().get_context_data(
            warning="This also deletes its models and their predictions. It cannot be undone.",
            cancel_url=self.object.get_absolute_url(),
            **kwargs,
        )


class OwnedModelMixin(OwnedQuerysetMixin):
    """Views of one trained model. Ownership comes from the training job."""

    model = TrainedModel
    owner_field = "job__owner"
    context_object_name = "model"

    def get_queryset(self) -> QuerySet[TrainedModel]:
        """Load the job and dataset with the model."""
        return super().get_queryset().select_related("job__dataset")


class ModelListView(OwnedModelMixin, ListView):
    """All trained models of the user."""

    paginate_by = 25
    template_name = "ml/model_list.html"
    context_object_name = "models"


class ModelDetailView(OwnedModelMixin, DetailView):
    """Metrics, charts and actions of one model."""

    template_name = "ml/model_detail.html"

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Add the evaluation."""
        model = self.object
        return super().get_context_data(
            job=model.job,
            summary=describe_model(model),
            metrics=[*metric_list(model), (cv_title(model.job), cv_text(model))],
            parameters=model.metrics.get("parameters") or {},
            charts=render_figures(evaluation_figures(model)),
            **kwargs,
        )


class ModelRenameView(OwnedModelMixin, UpdateView):
    """Rename a model."""

    form_class = ModelRenameForm
    template_name = "ml/model_rename.html"

    def form_valid(self, form: ModelRenameForm) -> HttpResponse:
        """Save and confirm."""
        messages.success(self.request, "The model was renamed.")
        return super().form_valid(form)


class ModelDeleteView(OwnedModelMixin, DeleteView):
    """Delete a model."""

    template_name = "core/confirm_delete.html"
    success_url = reverse_lazy("ml:models")

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Explain what else is deleted."""
        return super().get_context_data(
            warning="This also deletes the predictions made with it. It cannot be undone.",
            cancel_url=self.object.get_absolute_url(),
            **kwargs,
        )

    def form_valid(self, form: Any) -> HttpResponse:
        """Delete and confirm."""
        messages.success(self.request, f"“{self.object.name}” was deleted.")
        return super().form_valid(form)


class ModelActivateView(OwnedModelMixin, SingleObjectMixin, View):
    """Make a model the active one of its dataset."""

    http_method_names = ["post"]

    def post(self, request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        """Activate and return to the model page."""
        model = self.get_object()
        activate_model(model)
        messages.success(
            request, f"“{model.name}” is now the active model for {model.job.dataset.name}."
        )
        return redirect(model)


class ModelDownloadView(OwnedModelMixin, SingleObjectMixin, View):
    """Download the fitted pipeline."""

    def get(self, request: HttpRequest, *args: Any, **kwargs: Any) -> FileResponse:
        """Send the joblib file."""
        model = self.get_object()
        return download_response(model.model_file, safe_filename(model.name, "joblib"))


class ModelCardView(OwnedModelMixin, SingleObjectMixin, View):
    """Download the model card."""

    def get(self, request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        """Send the card as a Markdown file."""
        model = self.get_object()
        response = HttpResponse(model_card(model), content_type="text/markdown; charset=utf-8")
        filename = safe_filename(f"{model.name}_card", "md")
        response["Content-Disposition"] = f'attachment; filename="{filename}"'
        return response
