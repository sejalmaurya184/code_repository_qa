from django import forms

from .services.github_service import RepositoryValidationError, parse_github_url


class RepositoryForm(forms.Form):
    github_url = forms.CharField(
        label="Public GitHub repository URL",
        max_length=300,
        widget=forms.TextInput(attrs={"placeholder": "https://github.com/OWNER/REPOSITORY", "class": "form-control form-control-lg"}),
    )

    def clean_github_url(self):
        try:
            self.identity = parse_github_url(self.cleaned_data["github_url"])
        except RepositoryValidationError as exc:
            raise forms.ValidationError(str(exc))
        return self.identity.url
