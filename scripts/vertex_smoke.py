#!/usr/bin/env python3
"""Live smoke check against Vertex AI OpenAI-compatible endpoint for Gemma 4 26B MaaS."""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import google.auth
import google.auth.transport.requests
from openai import OpenAI

CANDIDATE_IDS = [
    "google/gemma-4-26b-a4b-it-maas",
    "gemma-4-26b-a4b-it-maas",
]

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "Verdict",
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["Supports", "Does not support"],
                }
            },
            "required": ["verdict"],
        },
    },
}


def _get_token(project: str, use_gcloud_cli: bool = False) -> str:
    if use_gcloud_cli:
        import subprocess

        tok = subprocess.check_output(
            ["gcloud", "auth", "print-access-token"], text=True
        ).strip()
        if not tok:
            raise RuntimeError("gcloud auth print-access-token returned an empty token")
        return tok
    creds, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    if (
        not getattr(creds, "quota_project_id", None)
        and hasattr(creds, "with_quota_project")
    ):
        creds = creds.with_quota_project(project)
    creds.refresh(google.auth.transport.requests.Request())
    if not creds.token:
        raise RuntimeError("google.auth.default() returned an empty token after refresh")
    return creds.token


def _run_call(
    client: OpenAI,
    model_id: str,
    mode: str,
    messages: list[dict[str, str]],
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.0,
    }
    if response_format is not None:
        kwargs["response_format"] = response_format
    try:
        resp = client.chat.completions.create(**kwargs)
        elapsed = round(time.perf_counter() - t0, 3)
        content = (resp.choices[0].message.content or "") if resp.choices else ""
        ok = bool(content.strip())
        err = ""
        if mode in ("json_schema", "json_object"):
            try:
                parsed = json.loads(content)
                ok = isinstance(parsed, dict) and parsed.get("verdict") in (
                    "Supports",
                    "Does not support",
                )
                if not ok:
                    err = f"parsed JSON missing valid verdict: {parsed!r}"
            except Exception as parse_exc:
                ok = False
                err = f"JSON parse error: {parse_exc}"
        return {
            "id": model_id,
            "mode": mode,
            "ok": ok,
            "seconds": elapsed,
            "content": content[:200],
            "error": err[:200],
        }
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 3)
        return {
            "id": model_id,
            "mode": mode,
            "ok": False,
            "seconds": elapsed,
            "content": "",
            "error": str(exc)[:200],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project",
        default=os.environ.get("VERTEX_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT"),
        required=False,
        help="GCP project ID (or set VERTEX_PROJECT / GOOGLE_CLOUD_PROJECT).",
    )
    parser.add_argument(
        "--location",
        default="global",
        help="Vertex AI location (default: global).",
    )
    parser.add_argument(
        "--use-gcloud-token",
        action="store_true",
        help="Use `gcloud auth print-access-token` instead of ADC (useful when ADC points to another account).",
    )
    args = parser.parse_args()
    if not args.project:
        parser.error("--project is required (or set VERTEX_PROJECT)")

    token = _get_token(args.project, use_gcloud_cli=args.use_gcloud_token)
    base_url = (
        f"https://aiplatform.googleapis.com/v1/projects/{args.project}"
        f"/locations/{args.location}/endpoints/openapi"
    )
    client = OpenAI(base_url=base_url, api_key=token, timeout=60.0)

    plain_msgs = [{"role": "user", "content": "Reply with the single word: ok"}]
    struct_msgs = [
        {
            "role": "user",
            "content": (
                'Does "The sample superconducting Tc is 9.2 K" support '
                '"Tc is 9.2 K"? Respond strictly as JSON: {"verdict": "Supports"} '
                'or {"verdict": "Does not support"}.'
            ),
        }
    ]

    any_plain_ok = False
    for model_id in CANDIDATE_IDS:
        for mode, msgs, fmt in (
            ("plain", plain_msgs, None),
            ("json_schema", struct_msgs, VERDICT_SCHEMA),
            ("json_object", struct_msgs, {"type": "json_object"}),
        ):
            row = _run_call(client, model_id, mode, msgs, fmt)
            if mode == "plain" and row["ok"]:
                any_plain_ok = True
            print(json.dumps(row, ensure_ascii=False), flush=True)

    return 0 if any_plain_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
