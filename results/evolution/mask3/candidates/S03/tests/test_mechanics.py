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
            {"text": "Пётр Сергеевич Волков", "label": "ФИО"},
            {"text": "+7 900 123-45-67", "label": "ТЕЛЕФОН"},
            {"text": "p.volkov@example.ru", "label": "EMAIL"},
            {"text": "г. Самара, ул. Лесная, д. 10, кв. 5", "label": "АДРЕС"},
            {"text": "45 08", "label": "ПАСПОРТ"},
            {"text": "123456", "label": "ПАСПОРТ"},
            {"text": "123-456-789 00", "label": "СНИЛС"},
            {"text": "123456789012", "label": "ИНН"},
            {"text": "4111 1111 1111 1111", "label": "КАРТА"},
            {"text": "40817810099910004312", "label": "СЧЕТ"},
            {"text": "12.03.1990", "label": "ДАТА_РОЖДЕНИЯ"},
        ], ensure_ascii=False))])
        text = (
            "Добрый день! Меня зовут Пётр Сергеевич Волков, телефон +7 900 123-45-67, "
            "почта p.volkov@example.ru.\nАдрес: г. Самара, ул. Лесная, д. 10, кв. 5. "
            "Паспорт: серия 45 08 № 123456,\nСНИЛС 123-456-789 00, ИНН 123456789012. "
            "Карта 4111 1111 1111 1111, счёт 40817810099910004312.\n"
            "Дата рождения: 12.03.1990."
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
            ("Пётр Сергеевич Волков", "ФИО"),
            ("+7 900 123-45-67", "ТЕЛЕФОН"),
            ("p.volkov@example.ru", "EMAIL"),
            ("г. Самара, ул. Лесная, д. 10, кв. 5", "АДРЕС"),
            ("45 08", "ПАСПОРТ"),
            ("123456", "ПАСПОРТ"),
            ("123-456-789 00", "СНИЛС"),
            ("123456789012", "ИНН"),
            ("4111 1111 1111 1111", "КАРТА"),
            ("40817810099910004312", "СЧЕТ"),
            ("12.03.1990", "ДАТА_РОЖДЕНИЯ"),
        ]
        expected = {
            (text.find(value), text.find(value) + len(value), label)
            for value, label in pairs
        }
        self.assertEqual(set(intervals), expected)
        for original, _ in pairs:
            self.assertNotIn(original, answer["masked_text"])

    def test_fenced_json_parsed_once(self) -> None:
        content = '```json\n[{"text": "ivan@example.ru", "label": "EMAIL"}]\n```'
        gateway = self.gateway([("ok", content)])
        text = "Почта: ivan@example.ru."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(intervals, [(text.find("ivan@example.ru"),
                                      text.find("ivan@example.ru") + len("ivan@example.ru"),
                                      "EMAIL")])

    def test_prose_wrapped_array_parsed_once(self) -> None:
        content = 'Найденные данные:\n[{"text": "Иван Петров", "label": "ФИО"}]\nГотово.'
        gateway = self.gateway([("ok", content)])
        text = "Заявитель: Иван Петров."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual([label for _, _, label in intervals], ["ФИО"])

    def test_truncated_then_complete_retries_same_request(self) -> None:
        partial = '[{"text": "Иван", "label": "ФИО"}, {"text": "Петров", "label": "ФИ'
        full = '[{"text": "Иван", "label": "ФИО"}, {"text": "Петров", "label": "ФИО"}]'
        gateway = self.gateway([("ok", partial), ("ok", full)])
        text = "Иван Петров пришёл."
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
            ("ok", '[{"text": "ivan@example.ru", "label": "EMAIL"}]'),
        ])
        text = "Контакт: ivan@example.ru."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual([label for _, _, label in intervals], ["EMAIL"])

    def test_invalid_label_treated_as_technical_retry(self) -> None:
        gateway = self.gateway([
            ("ok", '[{"text": "Иван", "label": "НЕИЗВЕСТНЫЙ_КЛАСС"}]'),
            ("ok", '[{"text": "Иван", "label": "ФИО"}]'),
        ])
        text = "Иван пришёл."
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
            {"text": "user@example.ru", "label": "EMAIL"},
        ], ensure_ascii=False))])
        text = "Почта: user@example.ru."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0][2], "EMAIL")

    def test_duplicate_occurrences_masked_in_order(self) -> None:
        gateway = self.gateway([("ok", json.dumps([
            {"text": "Иванов", "label": "ФИО"},
            {"text": "Иванов", "label": "ФИО"},
        ], ensure_ascii=False))])
        text = "Иванов сказал, что Иванов сделал."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(len(intervals), 2)
        self.assertEqual([text[a:b] for a, b, _ in intervals], ["Иванов", "Иванов"])
        self.assertTrue(all(label == "ФИО" for _, _, label in intervals))

    def test_fuzzy_yo_and_obfuscated_email_located(self) -> None:
        gateway = self.gateway([("ok", json.dumps([
            {"text": "Петр Иванов", "label": "ФИО"},
            {"text": "ivan.petrov@mail.ru", "label": "EMAIL"},
        ], ensure_ascii=False))])
        text = "Пётр Иванов, почта ivan . petrov @ mail . ru."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        found = {(text[a:b], label) for a, b, label in intervals}
        self.assertEqual(found, {("Пётр Иванов", "ФИО"), ("ivan . petrov @ mail . ru", "EMAIL")})

    def test_structural_regex_fallback_without_model(self) -> None:
        text = "Телефон +7 900 123-45-67, почта ivan@example.ru."
        answer = self.run_mask(text, None, with_model=False)
        intervals = self.validate(text, answer)
        self.assertEqual({label for _, _, label in intervals}, {"ТЕЛЕФОН", "EMAIL"})
        self.assertEqual([text[a:b] for a, b, _ in intervals],
                         ["+7 900 123-45-67", "ivan@example.ru"])

    def test_long_text_not_truncated(self) -> None:
        filler = ("Совещание прошло спокойно, обсудили планы на следующий квартал. " * 45)
        text = filler + "\nКонтакт: long.text@example.ru."
        self.assertGreater(len(text), 2500)
        gateway = self.gateway([("ok", '[{"text": "long.text@example.ru", "label": "EMAIL"}]')])
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(len(intervals), 1)
        self.assertIn("long.text@example.ru", [text[a:b] for a, b, _ in intervals])

    def test_unmask_task_without_model(self) -> None:
        payload = {
            "input": json.dumps({
                "task": "unmask",
                "reply": "Здравствуйте, [ФИО_1]!",
                "mapping": {"[ФИО_1]": "Иван Петров"},
            }, ensure_ascii=False),
            "assets_dir": "/assets",
            "parameters": {},
        }
        answer = self._run(payload)
        self.assertEqual(answer, {"text": "Здравствуйте, Иван Петров!"})


if __name__ == "__main__":
    unittest.main()
