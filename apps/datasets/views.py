"""Views of the datasets app."""

from typing import Any

import pandas as pd
from django.contrib import messages
from django.contrib.auth.mixins import LoginRequiredMixin
from django.core.paginator import Paginator
from django.http import HttpResponse
from django.shortcuts import redirect
from django.urls import reverse_lazy
from django.views.generic import DeleteView, DetailView, FormView, ListView

from apps.core.charts import render_figures
from apps.core.jobs import enqueue
from apps.core.mixins import AutoRefreshMixin, OwnedQuerysetMixin
from apps.ml.models import TrainedModel

from .charts import correlation_figure, correlation_targets, distribution_figure
from .forms import CorrelationTargetForm, DatasetUploadForm
from .models import Dataset
from .services import create_dataset, load_frame
from .tasks import profile_dataset_task


class DatasetListView(OwnedQuerysetMixin, ListView):
    """All datasets of the current user."""

    model = Dataset
    paginate_by = 20
    template_name = "datasets/list.html"


class DatasetUploadView(LoginRequiredMixin, FormView):
    """Upload a new dataset."""

    form_class = DatasetUploadForm
    template_name = "datasets/upload.html"

    def form_valid(self, form: DatasetUploadForm) -> HttpResponse:
        """Store the file and show its page while it is being profiled."""
        dataset = create_dataset(
            self.request.user, form.cleaned_data["name"], form.cleaned_data["file"]
        )
        enqueue(profile_dataset_task, dataset)
        if not dataset.is_failed:
            messages.success(self.request, f"“{dataset.name}” was uploaded.")
        return redirect(dataset)


class DatasetDetailView(OwnedQuerysetMixin, AutoRefreshMixin, DetailView):
    """Preview, column profile and charts of one dataset."""

    model = Dataset
    template_name = "datasets/detail.html"
    rows_per_page = 25
    sections = {"preview": "Preview", "columns": "Columns", "charts": "Charts"}

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Add the data of the selected section."""
        context = super().get_context_data(**kwargs)
        section = self.request.GET.get("section", "preview")
        if section not in self.sections:
            section = "preview"
        context.update(sections=self.sections, section=section)
        if not self.object.is_completed:
            return context
        context["jobs"] = self.object.training_jobs.all()[:5]
        context["active_model"] = TrainedModel.objects.filter(
            job__dataset=self.object, is_active=True
        ).first()
        if section == "preview":
            context.update(self._preview(load_frame(self.object)))
        elif section == "columns":
            context["columns"] = self.object.columns.all()
        else:
            context.update(self._charts(load_frame(self.object)))
        return context

    def _preview(self, frame: pd.DataFrame) -> dict[str, Any]:
        """One page of rows, formatted for display."""
        paginator = Paginator(range(len(frame)), self.rows_per_page)
        page = paginator.get_page(self.request.GET.get("page"))
        rows = frame.iloc[list(page.object_list)].to_numpy(dtype=object)
        return {
            "page_obj": page,
            "query_prefix": "section=preview&",
            "header": list(frame.columns),
            "rows": [[display_value(value) for value in row] for row in rows],
        }

    def _charts(self, frame: pd.DataFrame) -> dict[str, Any]:
        """Histograms and the correlation heatmap."""
        id_columns = self.object.columns.filter(is_id_like=True).values_list("name", flat=True)
        frame = frame.drop(columns=list(id_columns))
        targets = correlation_targets(frame)
        form = None
        heatmap = None
        if len(targets) > 1:
            chosen = self.request.GET.get("target")
            target = chosen if chosen in targets else targets[-1]
            form = CorrelationTargetForm(initial={"target": target}, columns=targets)
            heatmap = correlation_figure(frame, target)
        figures = {"distributions": distribution_figure(frame), "correlation": heatmap}
        return {"charts": render_figures(figures), "target_form": form}


class DatasetDeleteView(OwnedQuerysetMixin, DeleteView):
    """Delete a dataset together with its models, predictions and forecasts."""

    model = Dataset
    template_name = "core/confirm_delete.html"
    success_url = reverse_lazy("datasets:list")

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        """Explain what else is deleted."""
        return super().get_context_data(
            warning="This also deletes every model, prediction and forecast made from it. "
            "It cannot be undone.",
            cancel_url=self.object.get_absolute_url(),
            **kwargs,
        )

    def form_valid(self, form: Any) -> HttpResponse:
        """Delete and confirm."""
        messages.success(self.request, f"“{self.object.name}” was deleted.")
        return super().form_valid(form)


def display_value(value: Any) -> str:
    """Format one cell of the preview table, close to how it was uploaded."""
    if pd.isna(value):
        return "–"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d" if value == value.normalize() else "%Y-%m-%d %H:%M")
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(round(value, 4))
    return str(value)
