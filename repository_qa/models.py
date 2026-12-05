from django.db import models


class Repository(models.Model):
    class Status(models.TextChoices):
        NEW = "new", "New"
        INDEXING = "indexing", "Indexing"
        READY = "ready", "Ready"
        FAILED = "failed", "Failed"
        INVALID = "invalid", "Index invalid - rebuild needed"

    owner = models.CharField(max_length=100)
    name = models.CharField(max_length=100)
    url = models.URLField(unique=True)
    default_branch = models.CharField(max_length=200, blank=True)
    license_spdx = models.CharField(max_length=100, blank=True)
    current_commit_sha = models.CharField(max_length=40, blank=True)
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.NEW)
    active_index = models.ForeignKey(
        "IndexRun", null=True, blank=True, on_delete=models.SET_NULL, related_name="+"
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name_plural = "repositories"

    def __str__(self):
        return f"{self.owner}/{self.name}"

    @property
    def slug(self):
        return f"{self.owner}__{self.name}"


class IndexRun(models.Model):
    class Status(models.TextChoices):
        QUEUED = "queued", "Queued"
        PROCESSING = "processing", "Processing"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    repository = models.ForeignKey(Repository, on_delete=models.CASCADE, related_name="index_runs")
    commit_sha = models.CharField(max_length=40, blank=True)
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.QUEUED)
    stage = models.CharField(max_length=200, blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    error_message = models.TextField(blank=True)
    log = models.TextField(blank=True)  # diagnostic log for this run (NFR-02)
    config_json = models.JSONField(default=dict, blank=True)
    files_count = models.IntegerField(default=0)
    chunks_count = models.IntegerField(default=0)
    languages_json = models.JSONField(default=dict, blank=True)
    skipped_json = models.JSONField(default=dict, blank=True)
    index_dir = models.CharField(max_length=500, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"IndexRun {self.pk} ({self.repository} @ {self.commit_sha[:8]}) {self.status}"

    def add_log(self, line):
        from django.utils import timezone

        stamp = timezone.now().strftime("%H:%M:%S")
        self.log += f"[{stamp}] {line}\n"


class ChatSession(models.Model):
    repository = models.ForeignKey(Repository, on_delete=models.CASCADE, related_name="chat_sessions")
    title = models.CharField(max_length=200, default="Conversation")
    created_at = models.DateTimeField(auto_now_add=True)


class ChatMessage(models.Model):
    session = models.ForeignKey(ChatSession, on_delete=models.CASCADE, related_name="messages")
    role = models.CharField(max_length=20)  # "user" | "assistant"
    content = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    retrieval_metadata_json = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["created_at", "id"]
