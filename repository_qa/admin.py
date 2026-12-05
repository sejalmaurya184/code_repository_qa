from django.contrib import admin

from .models import ChatMessage, ChatSession, IndexRun, Repository


@admin.register(Repository)
class RepositoryAdmin(admin.ModelAdmin):
    list_display = ("__str__", "status", "current_commit_sha", "license_spdx", "created_at")


@admin.register(IndexRun)
class IndexRunAdmin(admin.ModelAdmin):
    list_display = ("id", "repository", "commit_sha", "status", "chunks_count", "started_at", "completed_at")
    list_filter = ("status",)


admin.site.register(ChatSession)
admin.site.register(ChatMessage)
