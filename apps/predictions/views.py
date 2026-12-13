"""Single predictions, batch predictions and the history."""

from typing import Any

from django.contrib import messages
from django.contrib.auth.mixins import LoginRequiredMixin
from django.db.models import QuerySet
from django.http import FileResponse, HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect
from django.views import View
from django.views.generic import DetailView, FormView, ListView
from django.views.generic.detail import SingleObjectMixin

from apps.core.exceptions import UserFacingError
from apps.core.files import download_response, safe_filename
from apps.core.jobs import enqueue
from apps.core.mixins import AutoRefreshMixin, OwnedQuerysetMixin
from apps.ml.models import TrainedModel

from .forms import BatchPredictionForm, SinglePredictionForm
from .models import BatchPrediction, Prediction
from .services import create_batch, predict_one
from .tasks import predict_batch_task


class ModelFormView(LoginRequiredMixin, FormView):
    """Base of the forms that belong to one of the user's trained models."""

    trained_model: TrainedModel

    def dispatch(self, request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        """Load the model, or answer 404 when it belongs to someone else."""
        if not request.user.is_authenticated:
            return self.handle_no_permission()
        self.trained_model = get_object_or_404(
            TrainedModel.objects.select_related("job__dataset"),
            pk=kwargs["pk"],
            job__owner=request.user,
        )
        return super().dispatch(request, *args, **kwargs)

    def get_form_kwargs(self) -> dict[str, Any]:
        """Build the form from the training schema."""
        return {**super().get_form_kwargs(), "schema": self.trained_model.schema}

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Add the model."""
        return super().get_context_data(model=self.trained_model, **kwargs)


class SinglePredictionView(ModelFormView):
    """Enter one row by hand."""

    form_class = SinglePredictionForm
    template_name = "predictions/single.html"

    def form_valid(self, form: SinglePredictionForm) -> HttpResponse:
        """Predict and show the result."""
        try:
            prediction = predict_one(
                self.request.user, self.trained_model, form.feature_values()
            )
        except UserFacingError as error:
            form.add_error(None, str(error))
            return self.form_invalid(form)
        return redirect(prediction)


class BatchPredictionView(ModelFormView):
    """Upload a file with many rows."""

    form_class = BatchPredictionForm
    template_name = "predictions/batch.html"

    def form_valid(self, form: BatchPredictionForm) -> HttpResponse:
        """Store the file, queue the job and show its status."""
        batch = create_batch(self.request.user, self.trained_model, form.cleaned_data["file"])
        if form.extra_columns:
            messages.warning(
                self.request,
                "The model does not use these columns. They are copied to the result unchanged: "
                f"{', '.join(form.extra_columns)}.",
            )
        enqueue(predict_batch_task, batch)
        return redirect(batch)


class PredictionDetailView(OwnedQuerysetMixin, DetailView):
    """Result of a single prediction."""

    model = Prediction
    template_name = "predictions/detail.html"

    def get_queryset(self) -> QuerySet[Prediction]:
        """Load the model and job with the prediction."""
        return super().get_queryset().select_related("trained_model__job")


class BatchDetailView(OwnedQuerysetMixin, AutoRefreshMixin, DetailView):
    """Status and download link of a batch prediction."""

    model = BatchPrediction
    template_name = "predictions/batch_detail.html"
    context_object_name = "batch"


class BatchDownloadView(OwnedQuerysetMixin, SingleObjectMixin, View):
    """Download the result file."""

    model = BatchPrediction

    def get(self, request: HttpRequest, *args: Any, **kwargs: Any) -> FileResponse:
        """Send the CSV file."""
        batch = self.get_object()
        stem = batch.original_name.rsplit(".", 1)[0]
        return download_response(batch.output_file, safe_filename(f"{stem}_predictions", "csv"))


class HistoryView(OwnedQuerysetMixin, ListView):
    """All single predictions and the latest batch predictions."""

    model = Prediction
    paginate_by = 25
    template_name = "predictions/history.html"
    context_object_name = "predictions"
    batch_limit = 20

    def get_queryset(self) -> QuerySet[Prediction]:
        """Load the model and job with each prediction."""
        return super().get_queryset().select_related("trained_model__job")

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Add the batches."""
        batches = BatchPrediction.objects.filter(owner=self.request.user)
        return super().get_context_data(
            batches=batches.select_related("trained_model")[: self.batch_limit], **kwargs
        )
