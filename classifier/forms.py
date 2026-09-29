from django import forms


class MultipleFileInput(forms.ClearableFileInput):
    allow_multiple_selected = True


class MultipleFileField(forms.FileField):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("widget", MultipleFileInput())
        super().__init__(*args, **kwargs)

    def clean(self, data, initial=None):
        single_file_clean = super().clean
        if isinstance(data, (list, tuple)):
            return [single_file_clean(d, initial) for d in data]
        return single_file_clean(data, initial)


class CVUploadForm(forms.Form):
    cv_files = MultipleFileField(
        label="Déposez un ou plusieurs CV au format PDF",
        required=True,
    )

    def clean_cv_files(self):
        files = self.files.getlist("cv_files")
        for f in files:
            if not f.name.lower().endswith(".pdf"):
                raise forms.ValidationError(f"'{f.name}' n'est pas un fichier PDF.")
        return files
