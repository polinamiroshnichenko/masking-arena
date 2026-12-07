"""Механика двухпроходного решателя на придуманных примерах с заглушкой gateway.

Реального gateway у исследователя нет: тесты поднимают http.server на 127.0.0.1,
отдают заранее заданные ответы и проверяют, что solve.py делает основной проход и
аудит по контракту, повторяет только технически неудачные попытки, не повторяет
корректный ответ (включая []), отбрасывает галлюцинации, дубли, пересечения и
служебные слова, не удаляет спаны первого прохода и всегда строит маску с точным
round-trip (проверяется метрикой pii-mask-v2).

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
sys.path.insert(0, str(CANDIDATE_DIR))
import pii_metric  # type: ignore[reportMissingImports]  # noqa: E402
import prompt  # noqa: E402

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

    @staticmethod
    def system_prompts(gateway: Gateway) -> list[str]:
        return [body["messages"][0]["content"] for body in gateway.requests]

    def assert_two_passes(self, gateway: Gateway) -> None:
        systems = self.system_prompts(gateway)
        self.assertEqual(systems[0], prompt.SYSTEM_PROMPT)
        self.assertEqual(systems[1], prompt.AUDIT_SYSTEM_PROMPT)

    def test_both_passes_full_pipeline(self) -> None:
        gateway = self.gateway([
            ("ok", json.dumps([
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
            ], ensure_ascii=False)),
            ("ok", "[]"),
        ])
        text = (
            "Добрый день! Меня зовут Эмиль Тимофеевич Царёв, телефон +7 983 704-16-52, "
            "почта emil.tsarev@example.org.\nАдрес: г. Вятка, ул. Каштановая, д. 84, кв. 4. "
            "Паспорт: серия 83 46 № 740519,\nСНИЛС 070-972-449 44, ИНН 284878260687. "
            "Карта 7304 9162 5508 8841, счёт 40820244418521867264.\n"
            "Дата рождения: 08.02.1974."
        )
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assert_two_passes(gateway)
        body = gateway.requests[0]
        self.assertEqual(set(body), {"model", "messages"})
        self.assertEqual(body["model"], MODEL)
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertIn(text, body["messages"][1]["content"])
        audit_user = gateway.requests[1]["messages"][1]["content"]
        self.assertIn("Уже найдено и будет замаскировано", audit_user)
        self.assertIn(text, audit_user)
        self.assertIn("Эмиль Тимофеевич Царёв", audit_user)
        self.assertIn("ДАТА_РОЖДЕНИЯ", prompt.AUDIT_SYSTEM_PROMPT)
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

    def test_audit_adds_missed_entities_and_keeps_first_pass(self) -> None:
        gateway = self.gateway([
            ("ok", '[{"text": "emil.tsarev@example.org", "label": "EMAIL"}]'),
            ("ok", json.dumps([
                {"text": "Эмиль Царёв", "label": "ФИО"},
                {"text": "г. Вятка, ул. Каштановая, д. 84", "label": "АДРЕС"},
            ], ensure_ascii=False)),
        ])
        text = (
            "Заявитель Эмиль Царёв, адрес: г. Вятка, ул. Каштановая, д. 84. "
            "Почта emil.tsarev@example.org."
        )
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assert_two_passes(gateway)
        found = {(text[a:b], label) for a, b, label in intervals}
        self.assertEqual(
            found,
            {
                ("emil.tsarev@example.org", "EMAIL"),
                ("Эмиль Царёв", "ФИО"),
                ("г. Вятка, ул. Каштановая, д. 84", "АДРЕС"),
            },
        )

    def test_audit_duplicate_of_first_pass_not_added(self) -> None:
        gateway = self.gateway([
            ("ok", '[{"text": "Эмиль Царёв", "label": "ФИО"}]'),
            ("ok", '[{"text": "Эмиль Царёв", "label": "ФИО"}]'),
        ])
        text = "Эмиль Царёв пришёл."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0][2], "ФИО")

    def test_audit_hallucinations_and_foreign_classes_ignored(self) -> None:
        gateway = self.gateway([
            ("ok", "[]"),
            ("ok", json.dumps([
                {"text": "Несуществующее Имя", "label": "ФИО"},
                {"text": "почта-собака", "label": "EMAIL"},
            ], ensure_ascii=False)),
        ])
        text = "Напишите почта-собака сегодня."
        answer = self.run_mask(text, gateway)
        self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual(answer["replacements"], [])

    def test_valid_empty_audit_not_retried(self) -> None:
        gateway = self.gateway([("ok", "[]"), ("ok", "[]")])
        text = "Сегодня хорошая погода, но мы работаем."
        answer = self.run_mask(text, gateway)
        self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assert_two_passes(gateway)
        self.assertEqual(answer["replacements"], [])

    def test_audit_http_error_then_success_retried_same_request(self) -> None:
        gateway = self.gateway([
            ("ok", "[]"),
            ("status", 500, "boom"),
            ("ok", "[]"),
        ])
        text = "Текст без персональных данных."
        answer = self.run_mask(text, gateway)
        self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 3)
        self.assertEqual(gateway.requests[1], gateway.requests[2])
        self.assertEqual(answer["replacements"], [])

    def test_audit_truncated_then_complete_retried(self) -> None:
        gateway = self.gateway([
            ("ok", "[]"),
            ("ok", '[{"text": "Эмиль Царёв", "label": "ФИ'),
            ("ok", '[{"text": "Эмиль Царёв", "label": "ФИО"}]'),
        ])
        text = "Эмиль Царёв пришёл."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 3)
        self.assertEqual(gateway.requests[1], gateway.requests[2])
        self.assertEqual([(text[a:b], label) for a, b, label in intervals],
                         [("Эмиль Царёв", "ФИО")])

    def test_audit_invalid_prose_then_valid(self) -> None:
        gateway = self.gateway([
            ("ok", "[]"),
            ("ok", "Не могу выделить пропуски."),
            ("ok", "[]"),
        ])
        text = "Обычный текст без персональных данных."
        answer = self.run_mask(text, gateway)
        self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 3)
        self.assertEqual(gateway.requests[1], gateway.requests[2])
        self.assertEqual(answer["replacements"], [])

    def test_audit_overlap_with_first_pass_rejected(self) -> None:
        gateway = self.gateway([
            ("ok", '[{"text": "Эмиль Царёв", "label": "ФИО"}]'),
            ("ok", '[{"text": "Царёв", "label": "ФИО"}]'),
        ])
        text = "Эмиль Царёв пришёл."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(text[intervals[0][0]:intervals[0][1]], "Эмиль Царёв")

    def test_audit_service_word_and_fuzzy_variant_rejected(self) -> None:
        gateway = self.gateway([
            ("ok", "[]"),
            ("ok", json.dumps([
                {"text": "Номер", "label": "ФИО"},
                {"text": "Эмиль Царев", "label": "ФИО"},
            ], ensure_ascii=False)),
        ])
        text = "Номер документа 42. Эмиль Царёв пришёл."
        answer = self.run_mask(text, gateway)
        self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual(answer["replacements"], [])

    def test_audit_overlong_span_rejected(self) -> None:
        value = "Это длинное нейтральное предложение без персональных данных. " * 4
        self.assertGreater(len(value), 160)
        gateway = self.gateway([
            ("ok", "[]"),
            ("ok", json.dumps([{"text": value, "label": "АДРЕС"}], ensure_ascii=False)),
        ])
        text = "Начало. " + value + " Конец."
        answer = self.run_mask(text, gateway)
        self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual(answer["replacements"], [])

    def test_audit_fenced_json_parsed_once(self) -> None:
        content = '```json\n[{"text": "Эмиль Царёв", "label": "ФИО"}]\n```'
        gateway = self.gateway([("ok", "[]"), ("ok", content)])
        text = "Заявитель Эмиль Царёв."
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual([(text[a:b], label) for a, b, label in intervals],
                         [("Эмиль Царёв", "ФИО")])

    def test_audit_skipped_when_first_pass_is_dense(self) -> None:
        emails = [f"user{index:02d}@example.org" for index in range(20)]
        text = ", ".join(emails) + "."
        gateway = self.gateway([
            ("ok", json.dumps([{"text": email, "label": "EMAIL"} for email in emails],
                              ensure_ascii=False)),
        ])
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(len(intervals), 20)
        self.assertEqual({label for _, _, label in intervals}, {"EMAIL"})

    def test_audit_skip_boundary(self) -> None:
        emails = [f"user{index:02d}@example.org" for index in range(19)]
        text = ", ".join(emails) + "."
        gateway = self.gateway([
            ("ok", json.dumps([{"text": email, "label": "EMAIL"} for email in emails],
                              ensure_ascii=False)),
            ("ok", "[]"),
        ])
        answer = self.run_mask(text, gateway)
        self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
        self.assert_two_passes(gateway)

    def test_structural_regex_and_no_model_calls_without_model(self) -> None:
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
        gateway = self.gateway([
            ("ok", '[{"text": "long.contact@example.org", "label": "EMAIL"}]'),
            ("ok", "[]"),
        ])
        answer = self.run_mask(text, gateway)
        intervals = self.validate(text, answer)
        self.assertEqual(len(gateway.requests), 2)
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
