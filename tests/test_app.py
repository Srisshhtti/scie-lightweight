"""Flask app tests: missing-model state, validation, JSON schema, real (fixture) models."""
import pytest

from app.app import create_app
from src.config import MAX_INPUT_CHARS


class StubPipeline:
    """Returns a fixed, obviously fake answer so routing/schema can be tested."""
    meta = {"ner": "stub", "re": "stub", "synthetic_fixture": True}

    def extract(self, text):
        from src.pipeline import validate_text
        validate_text(text)
        return {"entities": [{"id": "T1", "text": "x", "type": "Task", "confidence": 0.5,
                              "start_char": 0, "end_char": 1, "sentence": 0, "token_span": [0, 1]}],
                "relations": [], "meta": {"sentences": 1, "elapsed_ms": 0.1, **self.meta}}


@pytest.fixture
def missing_client(tmp_path):
    return create_app(models_dir=tmp_path).test_client()


@pytest.fixture
def stub_client():
    return create_app(pipeline=StubPipeline()).test_client()


def test_missing_models_page_says_train_first(missing_client):
    r = missing_client.get("/")
    assert r.status_code == 200 and b"Train the models first" in r.data


def test_missing_models_extract_503(missing_client):
    r = missing_client.post("/extract", json={"text": "hello"})
    assert r.status_code == 503 and "Train the models first" in r.get_json()["error"]


def test_health(missing_client):
    assert missing_client.get("/health").get_json()["models_loaded"] is False


@pytest.mark.parametrize("payload,code", [
    (None, 400), ({"txt": "a"}, 400), ({"text": ""}, 400), ({"text": "   "}, 400),
    ({"text": 123}, 400), ({"text": "a" * (MAX_INPUT_CHARS + 1)}, 413),
])
def test_validation(stub_client, payload, code):
    kw = {"json": payload} if payload is not None else {"data": "not json"}
    assert stub_client.post("/extract", **kw).status_code == code


def test_body_too_large(stub_client):
    r = stub_client.post("/extract", data="x" * 70000, content_type="application/json")
    assert r.status_code == 413


def test_schema(stub_client):
    data = stub_client.post("/extract", json={"text": "some text"}).get_json()
    assert set(data) == {"entities", "relations", "meta"}
    assert {"text", "type", "confidence", "start_char", "end_char"} <= set(data["entities"][0])


def test_real_pipeline_on_fixture_models(tmp_path, fixture_dir):
    """Train real models on the synthetic fixture, then serve them (code check only)."""
    from src.benchmark import run
    assert run(fixture_dir, tmp_path / "models", tmp_path / "results",
               ner_names=["A_tfidf_lr"], re_names=["RE_tfidf_lr"]) == 0
    client = create_app(models_dir=tmp_path / "models").test_client()
    assert b"synthetic test fixture" in client.get("/").data
    r = client.post("/extract", json={"text": "We propose a neural network for machine translation."})
    assert r.status_code == 200
    body = r.get_json()
    for e in body["entities"]:
        assert body["meta"]["synthetic_fixture"] is True
        assert "We propose a neural network for machine translation."[e["start_char"]:e["end_char"]] == e["text"]
    for rel in body["relations"]:
        assert {"head", "tail", "label", "confidence"} <= set(rel)
