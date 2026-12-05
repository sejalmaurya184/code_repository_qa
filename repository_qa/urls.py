from django.urls import path

from . import views

app_name = "repository_qa"

urlpatterns = [
    path("", views.home, name="home"),
    path("repositories/", views.create_repository, name="create"),
    path("repositories/<int:pk>/", views.repository_detail, name="detail"),
    path("repositories/<int:pk>/reindex/", views.reindex, name="reindex"),
    path("repositories/<int:pk>/delete/", views.delete_repository, name="delete"),
    path("repositories/<int:pk>/status/", views.indexing_status, name="status"),
    path("repositories/<int:pk>/status.json", views.status_json, name="status_json"),
    path("repositories/<int:pk>/chat/", views.chat, name="chat"),
    path("repositories/<int:pk>/ask/", views.ask, name="ask"),
]
