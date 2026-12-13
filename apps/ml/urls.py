"""URLs of the ml app."""

from django.urls import path

from . import views

app_name = "ml"

urlpatterns = [
    path("", views.ModelListView.as_view(), name="models"),
    path("new/", views.WizardStartView.as_view(), name="wizard_start"),
    path("new/<int:pk>/target/", views.WizardTargetView.as_view(), name="wizard_target"),
    path("new/<int:pk>/features/", views.WizardFeaturesView.as_view(), name="wizard_features"),
    path("new/<int:pk>/options/", views.WizardOptionsView.as_view(), name="wizard_options"),
    path("jobs/<int:pk>/", views.JobDetailView.as_view(), name="job"),
    path("jobs/<int:pk>/delete/", views.JobDeleteView.as_view(), name="job_delete"),
    path("<int:pk>/", views.ModelDetailView.as_view(), name="model"),
    path("<int:pk>/rename/", views.ModelRenameView.as_view(), name="rename"),
    path("<int:pk>/delete/", views.ModelDeleteView.as_view(), name="delete"),
    path("<int:pk>/activate/", views.ModelActivateView.as_view(), name="activate"),
    path("<int:pk>/download/", views.ModelDownloadView.as_view(), name="download"),
    path("<int:pk>/card/", views.ModelCardView.as_view(), name="card"),
]
