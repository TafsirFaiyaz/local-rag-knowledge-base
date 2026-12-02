"""FastAPI endpoint tests."""

from __future__ import annotations

from rag.text_utils import citation_contract_ok


def test_fastapi_ask_and_upload(env):
    settings, embedder, index = env
    (settings.docs_dir / "a.md").write_text(
        "The ingestion pipeline uses sentence-boundary chunking with a target "
        "size of 512 tokens and an overlap of 64 tokens.\n",
        encoding="utf-8",
    )
    index.sync()

    from app import create_app

    app = create_app(
        settings, embedder=embedder, index=index, enable_llm=False
    )
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        resp = client.post(
            "/api/ask",
            json={
                "question": "What chunk size and overlap does ingestion use?",
                "use_llm": False,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["insufficient"] is False
        assert citation_contract_ok(data["answer"])

        upload = client.post(
            "/api/upload",
            files={
                "files": (
                    "new.txt",
                    b"Audit logs are retained for 365 days in write-once storage.",
                    "text/plain",
                )
            },
        )
        assert upload.status_code == 200
        assert upload.json()["ingest"]["scanned_files"] >= 2

        # The uploaded document must be queryable immediately, without a restart.
        uploaded_answer = client.post(
            "/api/ask",
            json={"question": "How long are audit logs retained?", "use_llm": False},
        )
        assert uploaded_answer.status_code == 200
        uploaded_data = uploaded_answer.json()
        assert uploaded_data["insufficient"] is False
        assert citation_contract_ok(uploaded_data["answer"])
        assert "[new.txt, p. 1]" in uploaded_data["answer"]
