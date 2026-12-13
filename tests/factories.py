"""factory_boy factories."""

import factory
from django.contrib.auth import get_user_model

from apps.core.models import JobStatus
from apps.datasets.models import Dataset

PASSWORD = "correct-horse-battery"


class UserFactory(factory.django.DjangoModelFactory):
    """A user with a known password."""

    class Meta:
        model = get_user_model()
        skip_postgeneration_save = True

    username = factory.Sequence(lambda number: f"user{number}")
    email = factory.LazyAttribute(lambda user: f"{user.username}@example.com")
    password = factory.django.Password(PASSWORD)


class DatasetFactory(factory.django.DjangoModelFactory):
    """An uploaded dataset that has not been profiled."""

    class Meta:
        model = Dataset

    owner = factory.SubFactory(UserFactory)
    name = factory.Sequence(lambda number: f"Dataset {number}")
    status = JobStatus.PENDING
    file = factory.django.FileField(filename="data.csv", data=b"a,b\n1,2\n3,4\n")
