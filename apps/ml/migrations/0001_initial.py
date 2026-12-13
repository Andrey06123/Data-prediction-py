import django.db.models.deletion
from django.conf import settings
from django.db import migrations, models

import apps.ml.models


class Migration(migrations.Migration):
    initial = True

    dependencies = [
        ("datasets", "0001_initial"),
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.CreateModel(
            name="TrainingJob",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True, primary_key=True, serialize=False, verbose_name="ID"
                    ),
                ),
                (
                    "status",
                    models.CharField(
                        choices=[
                            ("pending", "Pending"),
                            ("running", "Running"),
                            ("completed", "Completed"),
                            ("failed", "Failed"),
                        ],
                        db_index=True,
                        default="pending",
                        max_length=10,
                    ),
                ),
                ("error_message", models.TextField(blank=True, default="")),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("started_at", models.DateTimeField(blank=True, null=True)),
                ("finished_at", models.DateTimeField(blank=True, null=True)),
                ("target_column", models.CharField(max_length=200)),
                ("feature_columns", models.JSONField(default=list)),
                (
                    "problem_type",
                    models.CharField(
                        choices=[
                            ("regression", "Regression (predict a number)"),
                            ("classification", "Classification (predict a category)"),
                        ],
                        max_length=20,
                    ),
                ),
                ("test_size", models.FloatField(default=0.2)),
                ("random_seed", models.PositiveBigIntegerField(default=42)),
                ("tune_hyperparameters", models.BooleanField(default=False)),
                ("feature_schema", models.JSONField(blank=True, default=list)),
                ("train_rows", models.PositiveIntegerField(default=0)),
                ("test_rows", models.PositiveIntegerField(default=0)),
                ("notes", models.JSONField(blank=True, default=list)),
                (
                    "dataset",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="training_jobs",
                        to="datasets.dataset",
                    ),
                ),
                (
                    "owner",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="training_jobs",
                        to=settings.AUTH_USER_MODEL,
                    ),
                ),
            ],
            options={"ordering": ["-created_at", "-pk"]},
        ),
        migrations.CreateModel(
            name="TrainedModel",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True, primary_key=True, serialize=False, verbose_name="ID"
                    ),
                ),
                ("name", models.CharField(max_length=150)),
                ("algorithm", models.CharField(max_length=100)),
                ("metrics", models.JSONField(default=dict)),
                ("evaluation", models.JSONField(blank=True, default=dict)),
                ("is_best", models.BooleanField(default=False)),
                ("is_active", models.BooleanField(default=False)),
                (
                    "model_file",
                    models.FileField(max_length=255, upload_to=apps.ml.models.model_path),
                ),
                ("feature_importance", models.JSONField(blank=True, default=list)),
                ("training_seconds", models.FloatField(default=0)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                (
                    "job",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="models",
                        to="ml.trainingjob",
                    ),
                ),
            ],
            options={"ordering": ["-created_at", "-pk"]},
        ),
    ]
