import hashlib
import json
from importlib import resources


def test_bundled_report_models_and_checksum():
    model_dir = resources.files("recomb_eval").joinpath("models060")
    filenames = (
        "locked.json",
        "conditional.json",
        "final-adaptive.json",
        "focused.json",
    )
    payloads = {name: model_dir.joinpath(name).read_bytes() for name in filenames}
    models = {name: json.loads(payload) for name, payload in payloads.items()}
    for name, model in models.items():
        assert isinstance(model, dict) and model, name

    assert models["conditional.json"]["model_sha256"] == hashlib.sha256(
        payloads["locked.json"]
    ).hexdigest()
