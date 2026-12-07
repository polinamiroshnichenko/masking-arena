"""Механика решателя на придуманных примерах с локальной заглушкой gateway.

Реального gateway у исследователя нет: тесты поднимают http.server на 127.0.0.1,
отдают заранее заданные ответы и проверяют, что solve.py вызывает модель по
контракту, повторяет только технически неудачные попытки, не повторяет корректный
ответ и всегда строит маску с точным round-trip (проверяется метрикой pii-mask-v2).

Запуск из каталога кандидата:
    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

CANDIDATE_DIR = Path(__file__).resolve().parents[1]
SOLVE = CANDIDATE_DIR / "solve.py"
METRIC_DIR = Path(__file__).resolve().parents[3] / "campaigns" / "mask3" / "metric"
if not METRIC_DIR.is_dir():
    raise RuntimeError(f"metric not found: {METRIC_DIR}")
sys.path.insert(0, str(METRIC_DIR))
import pii_metric  # type: ignore[reportMissingImports]  # noqa: E402

MODEL = "deepseek/deepseek-v4.1-flash-1017"


def _envelope(content: str) -> bytes:
    return json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": content}}]},
        ensure_ascii=False,
    ).encode("utf-8")


def _as_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    raise TypeError(f"script body must be str or bytes, got {type(value)!r}")


class Gateway:
    """Одноразовые сценарии ответов: ('ok', content) | ('raw', body) | ('status', code, body)."""

    def __init__(self, script: list[tuple[Any, ...]]) -> None:
        self.script = list(script)
        self.requests: list[dict] = []
        self.lock = threading.Lock()
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802 - имя задаёт http.server
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw)
                except json.JSONDecodeError:
                    body = {"_bad_body": raw.decode("utf-8", "replace")}
                with gateway.lock:
                    gateway.requests.append(body)
                    if gateway.script:
                        step = gateway.script.pop(0)
                    else:
                        step = ("status", 500, b"script exhausted")
                if step[0] == "ok":
                    if not isinstance(step[1], str):
                        raise TypeError("ok response content must be str")
                    self._send(200, _envelope(step[1]))
                elif step[0] == "raw":
                    self._send(200, _as_bytes(step[1]))
                else:
                    self._send(int(step[1]), _as_bytes(step[2]))

            def _send(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class SolverMechanicsTest(unittest.TestCase):
    policy = pii_metric.load_policy()

    def gateway(self, script: list[tuple[Any, ...]]) -> Gateway:
        server = Gateway(script)
        self.addCleanup(server.close)
        return server

    def _run(self, payload: dict) -> dict:
        with tempfile.TemporaryDirectory() as workdir:
            proc = subprocess.run(
                [sys.executable, "-E", "-s", str(SOLVE)],
                input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                capture_output=True,
                cwd=workdir,
                timeout=90,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        output = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(set(output), {"answer"})
        self.assertIsInstance(output["answer"], str)
        return json.loads(output["answer"])

    def run_mask(self, text: str, gateway: Gateway | None, *, timeout: float = 3.0,
                 with_model: bool = True, model: str = MODEL) -> dict:
        payload = {
            "input": json.dumps({"task": "mask", "text": text}, ensure_ascii=False),
            "assets_dir": "/assets",
            "parameters": {},
            "model_request_timeout": timeout,
        }
        if with_model:
            payload["model"] = model
            payload["model_base_url"] = gateway.url if gateway else "http://127.0.0.1:9"
        return self._run(payload)

    def validate(self, text: str, answer: dict) -> list[tuple[int, int, str]]:
        self.assertEqual(set(answer), {"masked_text", "replacements"})
        intervals = pii_metric.reconstruct(
            text, json.dumps(answer, ensure_ascii=False), self.policy
        )
        self.assertEqual(len(intervals), len(answer["replacements"]))
        return intervals

    def test_full_pipeline_exact_array(self) -> None:
        gateway = self.gateway([("ok", json.dumps([
            {"text": "Эмиль Тимофеевич Царёв", "label": "ФИО"},
            {"text": "+7 983 704-16-52", "label": "ТЕЛЕФОН"},
            {"text": "emil.tsarev@example.org", "label": "EMAIL"},
            {"text": "г. Вятка, ул. Каштановая, д. 84, кв. 4", "label": "АДРЕС"},
            {"text": "83 46", "label": "ПАСПОРТ"},
            {"text": "740519", "label": "ПАСПОРТ"},
            {"text": "070-972-449 44", "label": "СНИЛС"},
            {"text": "284878260687", "label": "ИНН"},
            {"text": "7304 9162 5508 8841", "label": "КАРТА"},
            {"text": "40820244418521867264", "label": "СЧЕТ"},
            {"text": "08.02.1974", "label": "ДАТА_РОЖДЕНИЯ"},
        ], ensure_ascii=False))])
        text = (
            "Добрый день! Меня зовут Эмиль Тимофеевич Царёв, телефон +7 983 704-16-52, "
            "почта emil.tsarev@example.org.\nАдрес: г. Вятка, ул. Каштановая, д. 84, кв. 4. "
            "Паспорт: серия 83 46 № 740519,\nСНИЛС 070-972-449 44, ИНН 284878260687. "
            "Карта 7304 9162 5508 8841, счёт 40820244418521867264.\n"
            "Дата рождения: 08.02.1974."
        )
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        body = gateway.requests[0]
        self.assertEqual(set(body), {"model", "messages"})
        self.assertEqual(body["model"], MODEL)
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertIn("JSON", body["messages"][0]["content"])
        self.assertIn(text, body["messages"][1]["content"])
        pairs = [
            ("Эмиль Тимофеевич Царёв", "ФИО"),
            ("+7 983 704-16-52", "ТЕЛЕФОН"),
            ("emil.tsarev@example.org", "EMAIL"),
            ("г. Вятка, ул. Каштановая, д. 84, кв. 4", "АДРЕС"),
            ("83 46", "ПАСПОРТ"),
            ("740519", "ПАСПОРТ"),
            ("070-972-449 44", "СНИЛС"),
            ("284878260687", "ИНН"),
            ("7304 9162 5508 8841", "КАРТА"),
            ("40820244418521867264", "СЧЕТ"),
            ("08.02.1974", "ДАТА_РОЖДЕНИЯ"),
        ]
        expected = {
            (text.find(value), text.find(value) + len(value), label)
            for value, label in pairs
        }
        self.assertEqual(set(intervals), expected)
        for original, _ in pairs:
            self.assertNotIn(original, answer["masked_text"])

    def test_fenced_json_parsed_once(self) -> None:
        content = '```json\n[{"text": "emil.tsarev@example.org", "label": "EMAIL"}]\n```'
        gateway = self.gateway([("ok", content)])
        text = "Почта: emil.tsarev@example.org."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        email = "emil.tsarev@example.org"
        self.assertEqual(intervals, [(text.find(email),
                                      text.find(email) + len(email),
                                      "EMAIL")])

    def test_prose_wrapped_array_parsed_once(self) -> None:
        content = 'Найденные данные:\n[{"text": "Эмиль Царёв", "label": "ФИО"}]\nГотово.'
        gateway = self.gateway([("ok", content)])
        text = "Заявитель: Эмиль Царёв."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual([label for _, _, label in intervals], ["ФИО"])

    def test_truncated_then_complete_retries_same_request(self) -> None:
        partial = '[{"text": "Эмиль", "label": "ФИО"}, {"text": "Царёв", "label": "ФИ'
        full = '[{"text": "Эмиль", "label": "ФИО"}, {"text": "Царёв", "label": "ФИО"}]'
        gateway = self.gateway([("ok", partial), ("ok", full)])
        text = "Эмиль Царёв пришёл."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual(gateway.requests[0], gateway.requests[1])
        self.assertEqual(len(intervals), 2)
        self.assertEqual({label for _, _, label in intervals}, {"ФИО"})

    def test_http_error_then_success(self) -> None:
        gateway = self.gateway([("status", 500, "boom"), ("ok", "[]")])
        text = "Обычный текст без персональных данных."
        answer = self.run_mask(text, gateway)
        self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual(answer["replacements"], [])

    def test_valid_empty_array_not_retried(self) -> None:
        gateway = self.gateway([("ok", "[]")])
        text = "Сегодня хорошая погода, но мы работаем."
        answer = self.run_mask(text, gateway)
        self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(answer["replacements"], [])

    def test_invalid_prose_then_valid(self) -> None:
        gateway = self.gateway([
            ("ok", "Не могу выделить сущности."),
            ("ok", '[{"text": "emil.tsarev@example.org", "label": "EMAIL"}]'),
        ])
        text = "Контакт: emil.tsarev@example.org."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual([label for _, _, label in intervals], ["EMAIL"])

    def test_invalid_label_treated_as_technical_retry(self) -> None:
        gateway = self.gateway([
            ("ok", '[{"text": "Эмиль", "label": "НЕИЗВЕСТНЫЙ_КЛАСС"}]'),
            ("ok", '[{"text": "Эмиль", "label": "ФИО"}]'),
        ])
        text = "Эмиль пришёл."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual([label for _, _, label in intervals], ["ФИО"])

    def test_bad_envelope_then_success(self) -> None:
        gateway = self.gateway([("raw", '{"unexpected": true}'), ("ok", "[]")])
        text = "Текст без сущностей."
        answer = self.run_mask(text, gateway)
        self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)

    def test_hallucinated_substring_ignored(self) -> None:
        gateway = self.gateway([("ok", json.dumps([
            {"text": "Несуществующее Имя", "label": "ФИО"},
            {"text": "client@example.org", "label": "EMAIL"},
        ], ensure_ascii=False))])
        text = "Почта: client@example.org."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0][2], "EMAIL")

    def test_duplicate_occurrences_masked_in_order(self) -> None:
        gateway = self.gateway([("ok", json.dumps([
            {"text": "Царёв", "label": "ФИО"},
            {"text": "Царёв", "label": "ФИО"},
        ], ensure_ascii=False))])
        text = "Царёв сказал, что Царёв сделал."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(len(intervals), 2)
        self.assertEqual([text[a:b] for a, b, _ in intervals], ["Царёв", "Царёв"])
        self.assertTrue(all(label == "ФИО" for _, _, label in intervals))

    def test_fuzzy_yo_and_obfuscated_email_located(self) -> None:
        gateway = self.gateway([("ok", json.dumps([
            {"text": "Эмиль Тимофеевич Царев", "label": "ФИО"},
            {"text": "emil.tsarev@example.org", "label": "EMAIL"},
        ], ensure_ascii=False))])
        text = "Эмиль Тимофеевич Царёв, почта emil . tsarev @ example . org."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        found = {(text[a:b], label) for a, b, label in intervals}
        self.assertEqual(
            found,
            {("Эмиль Тимофеевич Царёв", "ФИО"), ("emil . tsarev @ example . org", "EMAIL")},
        )

    def test_structural_regex_fallback_without_model(self) -> None:
        text = "Телефон +7 983 704-16-52, почта emil.tsarev@example.org."
        answer = self.run_mask(text, None, with_model=False)
        intervals = self.validate(text, answer)
        self.assertEqual({label for _, _, label in intervals}, {"ТЕЛЕФОН", "EMAIL"})
        self.assertEqual([text[a:b] for a, b, _ in intervals],
                         ["+7 983 704-16-52", "emil.tsarev@example.org"])

    def test_long_text_not_truncated(self) -> None:
        filler = ("Совещание прошло спокойно, обсудили планы на следующий квартал. " * 45)
        text = filler + "\nКонтакт: long.contact@example.org."
        self.assertGreater(len(text), 2500)
        gateway = self.gateway([("ok", '[{"text": "long.contact@example.org", "label": "EMAIL"}]')])
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(len(intervals), 1)
        self.assertIn("long.contact@example.org", [text[a:b] for a, b, _ in intervals])

    def test_unmask_task_without_model(self) -> None:
        payload = {
            "input": json.dumps({
                "task": "unmask",
                "reply": "Здравствуйте, [ФИО_1]!",
                "mapping": {"[ФИО_1]": "Эмиль Царёв"},
            }, ensure_ascii=False),
            "assets_dir": "/assets",
            "parameters": {},
        }
        answer = self._run(payload)
        self.assertEqual(answer, {"text": "Здравствуйте, Эмиль Царёв!"})


if __name__ == "__main__":
    unittest.main()
