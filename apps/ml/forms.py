"""Forms of the training wizard and model management."""

from typing import Any

from django import forms
from django.conf import settings
from django.contrib.auth.models import AbstractBaseUser

from apps.core.models import JobStatus
from apps.datasets.models import ColumnProfile, Dataset

from .models import ProblemType, TrainedModel
from .services import target_candidates
from .training import MAX_CLASSES

MAX_SEED = 2**31 - 1


class DatasetChoiceForm(forms.Form):
    """Choose the dataset when the wizard is started from the dashboard."""

    dataset = forms.ModelChoiceField(queryset=Dataset.objects.none(), empty_label=None)

    def __init__(self, *args: Any, user: AbstractBaseUser, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.fields["dataset"].queryset = Dataset.objects.filter(
            owner=user, status=JobStatus.COMPLETED
        )


class TargetForm(forms.Form):
    """Step 1: what to predict."""

    target = forms.ChoiceField(
        label="Which column do you want to predict?",
        help_text="Dates, identifiers and columns with a single value are not listed.",
    )

    def __init__(self, *args: Any, dataset: Dataset, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.fields["target"].choices = [
            (column.name, f"{column.name} ({column.kind.lower()})")
            for column in target_candidates(dataset)
        ]


class FeaturesForm(forms.Form):
    """Step 2: which columns the models may use."""

    features = forms.MultipleChoiceField(
        label="Which columns should the models learn from?",
        widget=forms.CheckboxSelectMultiple,
        help_text="Leave out anything you will not know at the time of a prediction.",
    )

    def __init__(self, *args: Any, dataset: Dataset, target: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.fields["features"].choices = [
            (column.name, self._label(column))
            for column in dataset.columns.all()
            if column.name != target
        ]

    @staticmethod
    def _label(column: ColumnProfile) -> str:
        """Name, type and the reason why a column is not preselected."""
        details = column.kind.lower()
        if column.is_id_like:
            details += ", looks like an identifier"
        elif column.is_constant:
            details += ", same value everywhere"
        return f"{column.name} ({details})"


class TrainingOptionsForm(forms.Form):
    """Step 3: problem type and training options."""

    problem_type = forms.ChoiceField(
        label="Problem type", choices=ProblemType.choices, widget=forms.RadioSelect
    )
    test_size = forms.TypedChoiceField(
        label="Rows kept aside for testing",
        choices=[("0.1", "10%"), ("0.2", "20%"), ("0.25", "25%"), ("0.3", "30%"), ("0.4", "40%")],
        coerce=float,
        initial="0.2",
    )
    random_seed = forms.IntegerField(
        min_value=0, max_value=MAX_SEED, help_text="The same seed gives the same results again."
    )
    tune_hyperparameters = forms.BooleanField(
        label="Tune hyperparameters",
        required=False,
        help_text="Tries ten settings per algorithm. Takes about ten times longer.",
    )

    def __init__(self, *args: Any, target: ColumnProfile, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.target = target
        self.fields["random_seed"].initial = settings.ML_RANDOM_SEED

    def clean_problem_type(self) -> str:
        """Reject a problem type that the target column does not allow."""
        problem_type = self.cleaned_data["problem_type"]
        if problem_type == ProblemType.REGRESSION and not self.target.is_numeric:
            raise forms.ValidationError(
                f"{self.target.name} holds text, so only classification is possible."
            )
        if (
            problem_type == ProblemType.CLASSIFICATION
            and self.target.is_numeric
            and self.target.unique_count > MAX_CLASSES
        ):
            raise forms.ValidationError(
                f"{self.target.name} has {self.target.unique_count:,} different values. "
                f"Classification supports up to {MAX_CLASSES}, so choose regression."
            )
        return problem_type


class ModelRenameForm(forms.ModelForm):
    """Rename a trained model."""

    class Meta:
        model = TrainedModel
        fields = ["name"]
