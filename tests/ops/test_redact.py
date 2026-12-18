import pytest

from ml_orch.ops.redact import (
    SecretRedactor,
    detect_suspicious_secrets,
    redact_data,
    redact_text,
)


@pytest.mark.parametrize(
    "pattern",
    [
        "Bearer {}",
        "ya29.{}",
        "1//{}",
        "hf_{}",
        "ghp_{}",
        "github_pat_{}",
        "sk-{}",
        "AIza{}",
        "-----BEGIN RSA PRIVATE KEY-----\n{}\n-----END RSA PRIVATE KEY-----",
        "refresh_token={}",
        "client_secret={}",
        'ML_ORCH_DRIVE_JSON={{"client_secret": "{}"}}',
        "ML_ORCH_STORAGE_TOKEN={}",
        "password='{}'",
    ],
)
def test_patterns(pattern):
    value = pattern.format("sensitive")
    assert "sensitive" not in redact_text(value)
    assert detect_suspicious_secrets({"nested": [value]})


def test_recursive():
    scrub = SecretRedactor()
    scrub.register("runtime")
    assert scrub.redact_data({"runtime": ["before runtime"]}) == {
        "runtime": ["before [REDACTED]"]
    }
    assert "private" not in str(redact_data({"items": [{"password": "private"}]}))
    assert detect_suspicious_secrets({"entrypoint": ["run", "--api-key", "123"]})
    assert not detect_suspicious_secrets({"batch": 8, "entrypoint": ["train.py"]})


@pytest.mark.parametrize(
    "text",
    [
        "Basic abcdefgh",
        "Authorization: Basic abcdefgh",
        "socks5h://me:abcdefgh@host/path",
        "ftp://me:abcdefgh@host",
    ],
)
def test_extended_auth(text):
    assert "abcdefgh" not in redact_text(text)
    for key in (
        "credential_ref",
        "handoff_token",
        "cookie",
        "signed_url",
        "private_key",
        "api_key",
    ):
        assert redact_data({key: "abcdefgh"}) == {key: "[REDACTED]"}
