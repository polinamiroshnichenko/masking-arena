"""Генератор v3 (ADR-0011): v2 + пробелы, найденные внешней проверкой на redmadrobot pii_benchmark.

Что добавлено к v2 (Pools2 не меняется — данные v2 воспроизводимы):
- иностранные и смешанные ФИО: латиница (Harold Cromwell), фамилия-имя латиницей + русское отчество,
  транслит русских ФИО капсом и полностью, «случайный регистр»;
- паспорт словами, серия и номер в любом порядке («номер 445566, а серия — 7788»);
- адреса латиницей (G. ALMATY UL. DOSTYK D. 15 KV. 20), «грязный» регистр, сокращения и формы из логов;
- программный код (Python/JS/SQL/HTML/JSON/логи) — отрицательные примеры и ПДн внутри строк кода;
- «токенизированный» текст с пробелами вокруг пунктуации (как в логах), см. render.py `space_tok_prob`.
Форматы v3 делятся по split 2:1:1 тем же механизмом, что в v2 (партиция по секрету v3).
"""

from __future__ import annotations

import random
from dataclasses import fields

from . import values as V
from .v2 import (  # noqa: F401
    ADDR_STYLES,
    PATTERN,
    SPLITS,
    Address2,
    Person2,
    Pools2,
    distractor2,
    latin,
    make_person2,
    partition,
)

VERSION = "v3"

FOREIGN_FIRST_M = [
    "James",
    "John",
    "Robert",
    "Michael",
    "William",
    "David",
    "Richard",
    "Joseph",
    "Thomas",
    "Charles",
    "Christopher",
    "Daniel",
    "Matthew",
    "Anthony",
    "Mark",
    "Donald",
    "Steven",
    "Paul",
    "Andrew",
    "Joshua",
    "Kenneth",
    "Kevin",
    "Brian",
    "George",
    "Timothy",
    "Ronald",
    "Edward",
    "Jason",
    "Jeffrey",
    "Ryan",
    "Jacob",
    "Gary",
    "Nicholas",
    "Eric",
    "Jonathan",
    "Stephen",
    "Larry",
    "Justin",
    "Scott",
    "Brandon",
    "Benjamin",
    "Samuel",
    "Gregory",
    "Alexander",
    "Frank",
    "Patrick",
    "Raymond",
    "Jack",
    "Dennis",
    "Jerry",
    "Tyler",
    "Aaron",
    "Henry",
    "Douglas",
    "Peter",
    "Adam",
    "Nathan",
    "Zachary",
    "Walter",
    "Harold",
    "Oliver",
    "Lucas",
    "Liam",
    "Noah",
    "Ethan",
    "Mason",
    "Logan",
    "Hans",
    "Klaus",
    "Pierre",
    "Luca",
    "Marco",
    "Diego",
    "Carlos",
    "Ahmed",
    "Omar",
    "Ali",
    "Yusuf",
    "Kenji",
    "Hiroshi",
    "Wei",
    "Min-jun",
]
FOREIGN_FIRST_F = [
    "Mary",
    "Patricia",
    "Jennifer",
    "Linda",
    "Elizabeth",
    "Barbara",
    "Susan",
    "Jessica",
    "Sarah",
    "Karen",
    "Lisa",
    "Nancy",
    "Betty",
    "Margaret",
    "Sandra",
    "Ashley",
    "Kimberly",
    "Emily",
    "Donna",
    "Michelle",
    "Carol",
    "Amanda",
    "Dorothy",
    "Melissa",
    "Deborah",
    "Stephanie",
    "Rebecca",
    "Sharon",
    "Laura",
    "Cynthia",
    "Kathleen",
    "Amy",
    "Angela",
    "Shirley",
    "Anna",
    "Brenda",
    "Pamela",
    "Emma",
    "Nicole",
    "Helen",
    "Samantha",
    "Katherine",
    "Christine",
    "Debra",
    "Rachel",
    "Carolyn",
    "Janet",
    "Catherine",
    "Maria",
    "Heather",
    "Diane",
    "Ruth",
    "Julie",
    "Olivia",
    "Joyce",
    "Virginia",
    "Victoria",
    "Kelly",
    "Lauren",
    "Christina",
    "Joan",
    "Evelyn",
    "Judith",
    "Megan",
    "Andrea",
    "Cheryl",
    "Hannah",
    "Jacqueline",
    "Martha",
    "Gloria",
    "Teresa",
    "Ann",
    "Sara",
    "Madison",
    "Frances",
    "Kathryn",
    "Janice",
    "Jean",
    "Abigail",
    "Alice",
    "Judy",
    "Sophia",
    "Grace",
    "Denise",
    "Amber",
    "Doris",
    "Marilyn",
    "Danielle",
    "Beverly",
    "Isabella",
    "Theresa",
    "Diana",
    "Natalie",
    "Brittany",
    "Charlotte",
    "Marie",
    "Kayla",
    "Alexis",
    "Lori",
    "Josephine",
    "Mildred",
    "Jasmine",
    "Ingrid",
    "Greta",
    "Sofia",
    "Chiara",
    "Yuki",
    "Fatima",
    "Aisha",
    "Mei",
]
FOREIGN_SURNAMES = [
    "Smith",
    "Johnson",
    "Williams",
    "Brown",
    "Jones",
    "Garcia",
    "Miller",
    "Davis",
    "Rodriguez",
    "Martinez",
    "Hernandez",
    "Lopez",
    "Gonzalez",
    "Wilson",
    "Anderson",
    "Thomas",
    "Taylor",
    "Moore",
    "Jackson",
    "Martin",
    "Lee",
    "Perez",
    "Thompson",
    "White",
    "Harris",
    "Sanchez",
    "Clark",
    "Ramirez",
    "Lewis",
    "Robinson",
    "Walker",
    "Young",
    "Allen",
    "King",
    "Wright",
    "Scott",
    "Torres",
    "Nguyen",
    "Hill",
    "Flores",
    "Green",
    "Adams",
    "Nelson",
    "Baker",
    "Hall",
    "Rivera",
    "Campbell",
    "Mitchell",
    "Carter",
    "Roberts",
    "Gomez",
    "Phillips",
    "Evans",
    "Turner",
    "Diaz",
    "Parker",
    "Cruz",
    "Edwards",
    "Collins",
    "Reyes",
    "Stewart",
    "Morris",
    "Morales",
    "Murphy",
    "Cook",
    "Rogers",
    "Gutierrez",
    "Ortiz",
    "Morgan",
    "Cooper",
    "Peterson",
    "Bailey",
    "Reed",
    "Kelly",
    "Howard",
    "Ramos",
    "Kim",
    "Cox",
    "Ward",
    "Richardson",
    "Watson",
    "Brooks",
    "Chavez",
    "Wood",
    "James",
    "Bennett",
    "Gray",
    "Mendoza",
    "Ruiz",
    "Hughes",
    "Price",
    "Alvarez",
    "Castillo",
    "Sanders",
    "Patel",
    "Myers",
    "Long",
    "Ross",
    "Foster",
    "Jimenez",
    "Powell",
    "Jenkins",
    "Perry",
    "Russell",
    "Sullivan",
    "Bell",
    "Coleman",
    "Butler",
    "Henderson",
    "Barnes",
    "Gonzales",
    "Fisher",
    "Vasquez",
    "Simmons",
    "Romero",
    "Jordan",
    "Patterson",
    "Alexander",
    "Hamilton",
    "Graham",
    "Reynolds",
    "Griffin",
    "Wallace",
    "Moreno",
    "West",
    "Cole",
    "Hayes",
    "Bryant",
    "Herrera",
    "Gibson",
    "Ellis",
    "Tran",
    "Medina",
    "Aguilar",
    "Stevens",
    "Murray",
    "Ford",
    "Castro",
    "Marshall",
    "Owens",
    "Harrison",
    "Fernandez",
    "Mcdonald",
    "Woods",
    "Washington",
    "Kennedy",
    "Wells",
    "Vargas",
    "Henry",
    "Chen",
    "Freeman",
    "Webb",
    "Tucker",
    "Guzman",
    "Burns",
    "Crawford",
    "Olson",
    "Simpson",
    "Porter",
    "Hunter",
    "Gordon",
    "Mendez",
    "Silva",
    "Shaw",
    "Snyder",
    "Mason",
    "Dixon",
    "Munoz",
    "Hunt",
    "Hicks",
    "Holmes",
    "Palmer",
    "Wagner",
    "Black",
    "Robertson",
    "Boyd",
    "Rose",
    "Stone",
    "Salazar",
    "Fox",
    "Warren",
    "Mills",
    "Meyer",
    "Rice",
    "Schmidt",
    "Garza",
    "Daniels",
    "Ferguson",
    "Nichols",
    "Stephens",
    "Soto",
    "Weaver",
    "Ryan",
    "Gardner",
    "Payne",
    "Grant",
    "Dunn",
    "Kelley",
    "Spencer",
    "Hawkins",
    "Arnold",
    "Pierce",
    "Vazquez",
    "Hansen",
    "Peters",
    "Santos",
    "Hart",
    "Bradley",
    "Knight",
    "Elliott",
    "Cunningham",
    "Duncan",
    "Armstrong",
    "Hudson",
    "Carroll",
    "Lane",
    "Riley",
    "Andrews",
    "Ray",
    "Berry",
    "Perkins",
    "Hoffman",
    "Johnston",
    "Matthews",
    "Pena",
    "Richards",
    "Contreras",
    "Willis",
    "Carpenter",
    "Lawrence",
    "Sandoval",
    "Guerrero",
    "George",
    "Chapman",
    "Rios",
    "Estrada",
    "Ortega",
    "Watkins",
    "Greene",
    "Nunez",
    "Wheeler",
    "Valdez",
    "Harper",
    "Burke",
    "Larson",
    "Santiago",
    "Maldonado",
    "Morrison",
    "Franklin",
    "Carlson",
    "Austin",
    "Dominguez",
    "Carr",
    "Lawson",
    "Jacobs",
    "Obrien",
    "Lynch",
    "Singh",
    "Vega",
    "Bishop",
    "Montgomery",
    "Oliver",
    "Jensen",
    "Harvey",
    "Williamson",
    "Gilbert",
    "Dean",
    "Sims",
    "Espinoza",
    "Howell",
    "Li",
    "Wong",
    "Reid",
    "Hanson",
    "Le",
    "Mccoy",
    "Garrett",
    "Burton",
    "Fuller",
    "Wang",
    "Weber",
    "Welch",
    "Rojas",
    "Lucas",
    "Marquez",
    "Fields",
    "Park",
    "Yang",
    "Little",
    "Banks",
    "Padilla",
    "Day",
    "Walsh",
    "Cromwell",
    "Eastwood",
    "Ashworth",
    "Greenwood",
    "Underwood",
    "Whitaker",
    "Fitzgerald",
    "Brandt",
    "Becker",
    "Schneider",
    "Fischer",
    "Muller",
    "Rossi",
    "Bianchi",
    "Dubois",
    "Lefebvre",
    "Tanaka",
    "Suzuki",
    "Yamamoto",
    "Kowalski",
    "Novak",
    "Horvath",
    "Jansen",
    "Andersen",
    "Nielsen",
    "Larsen",
]
CASES = ("nom", "gen", "dat", "acc", "ins", "prep")


def rand_case(rng: random.Random, s: str) -> str:
    """«КаМЕнСК-урАльСкий» — случайный регистр букв, как в логах с ошибками ввода."""
    return "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in s)


class Person3(Person2):
    """Person2 + форматы v3; иностранец — несклоняемые имя и фамилия латиницей, отчество по желанию."""

    foreign = False

    @classmethod
    def from_v2(cls, p: Person2) -> Person3:
        q = cls.__new__(cls)
        q.__dict__.update(p.__dict__)
        return q

    @classmethod
    def foreign_person(cls, rng: random.Random, pools: Pools3, gender: str, patr: dict | None) -> Person3:
        first = rng.choice(pools.foreign_first[gender])
        sur = rng.choice(pools.foreign_sur)
        q = cls.__new__(cls)
        q.gender, q.foreign = gender, True
        q.sur = dict.fromkeys(CASES, sur)
        q.first = dict.fromkeys(CASES, first)
        q.patr = patr  # смешанное ФИО: «Eastwood Josephine Фёдоровна»
        q.surname_key, q.first_nom = sur, first
        q.initials = f"{first[0]}." + (f"{patr['nom'][0]}." if patr else "")
        q.surname_paradigm = "indecl"
        return q

    def _rng(self) -> random.Random:
        return random.Random(f"{self.sur['nom']}|{self.first_nom}")

    def form(self, fmt: str, case: str = "nom") -> str:
        s, f, ini = self.sur[case], self.first[case], self.initials
        p = self.patr[case] if self.patr else ""
        sp = f" {p}" if p else ""
        tr_full = f"{latin(self.sur['nom'])} {latin(self.first_nom)}" + (
            f" {latin(self.patr['nom'])}" if self.patr and not self.foreign else ""
        )
        v3 = {
            "latin_caps": (f"{s} {f}" if self.foreign else tr_full).upper(),
            "latin_full": f"{s} {f}{sp}" if self.foreign else tr_full,
            "rand_case": rand_case(self._rng(), f"{s} {f}{sp}"),
        }
        if fmt in v3:
            return v3[fmt]
        if not self.foreign:
            return super().form(fmt, case)
        base = {
            "full": f"{s} {f}{sp}" if p else f"{f} {s}",
            "full_io": f"{f}{sp} {s}",
            "short": f"{s} {ini}",
            "io_short": f"{ini} {s}",
            "name_patr": f"{f}{sp}",
            "name_surn": f"{f} {s}",
            "surname": s,
            "name": f,
            "patr": p or f,
            "full_caps": (f"{s} {f}{sp}" if p else f"{f} {s}").upper(),
            "short_caps": f"{s} {ini}".upper(),
            "full_nl": f"{s} {f}\n{p}" if p else f"{f}\n{s}",
            "full_nl2": f"{s}\n{f}" + (f"\n{p}" if p else ""),
            "latin": f"{f} {s}",
            "dimin": f,
            "lower_name_surn": f"{f} {s}".lower(),
        }
        return base[fmt]

    def restorable_from(self, fmt: str) -> bool:
        return True


FIO_STYLES_V3 = ["latin_caps", "latin_full", "rand_case"]

# ---------------------------------------------------------------- адрес

_TR_ABBR = {
    "ул": "UL.",
    "пр-кт": "PR-KT",
    "пер": "PER.",
    "ш": "SH.",
    "б-р": "B-R",
    "наб": "NAB.",
    "пр-д": "PR-D",
    "пл": "PL.",
    "мкр": "MKR",
    "туп": "TUP.",
    "аллея": "ALLEYA",
    "линия": "LINIYA",
    "тракт": "TRAKT",
}
ADDR_STYLES_V3 = ["latin_caps", "rand_case", "logs_abbr", "city_street_bare", "latin_lower"]


class Address3(Address2):
    @classmethod
    def from_v2(cls, a: Address2) -> Address3:
        return cls(**{f.name: getattr(a, f.name) for f in fields(a)})

    def render(self, rng: random.Random, style: str | None = None, office: bool = False) -> str:
        if style not in ADDR_STYLES + ADDR_STYLES_V3:
            style = self.pools.style(rng, "addr")
        if style not in ADDR_STYLES_V3:
            return super().render(rng, style, office)
        ab, full = self.stype
        apt = None if office else self.apt
        k = f", korp. {self.korp}" if self.korp else ""
        if style in ("latin_caps", "latin_lower"):
            reg = (
                ""
                if self.region == self.city
                else f"{latin(self.region).upper()} "
                f"{('OBLAST' if self.region_type == 'обл' else latin(self.region_type).upper())}, "
            )
            out = (
                f"{reg}G. {latin(self.city).upper()} {_TR_ABBR.get(ab, latin(ab).upper())} "
                f"{latin(self.street).upper()} "
                f"D. {latin(self.house).upper()}"
                + (f" KORP. {self.korp}" if self.korp else "")
                + (f" KV. {apt}" if apt else "")
            )
            return out.lower().capitalize() if style == "latin_lower" else out
        if style == "rand_case":
            return rand_case(
                rng, f"г. {self.city}, {ab}. {self.street}, д. {self.house}" + (f", кв. {apt}" if apt else "")
            )
        if style == "logs_abbr":  # «Адрес: г. Невинномысск, ш. Люблинская, дом 177»
            return (
                f"{self.city_type}. {self.city}, {ab}. {self.street}, дом {self.house}{k.replace('korp.', 'корп.')}"
                + (f", кв.{apt}" if apt else "")
            )
        if style == "city_street_bare":  # «SAMARA, LENINA 25» / «Самара, Ленина 25-14»
            s = f"{self.city}, {self.street} {self.house}" + (f"-{apt}" if apt else "")
            return s.upper() if rng.random() < 0.4 else s
        raise KeyError(style)


# ---------------------------------------------------------------- паспорт словами

PASSPORT_STYLES_V3 = [
    "words_sn",
    "words_ns",
    "words_colon",
    "words_dash_series",
    "pasport_no",
    "accusative",
    "spaced_series_words",
    "number_then_series_dash",
]


def passport_words(rng: random.Random, series: str, number: str, style: str) -> list[V.Piece]:
    s_sp = f"{series[:2]} {series[2:]}"
    s_dash = f"{series[:2]} - {series[2:]}" if rng.random() < 0.5 else f"{series[:2]}-{series[2:]}"
    S, N = "ПАСПОРТ", "ПАСПОРТ"
    if style == "words_sn":
        return [("серия ", None), (series, S), (", номер ", None), (number, N)]
    if style == "words_ns":
        return [("номер ", None), (number, N), (", а серия — ", None), (series, S)]
    if style == "words_colon":
        return [("Серия: ", None), (s_sp, S), (", номер: ", None), (number, N)]
    if style == "words_dash_series":
        return [("Серия: ", None), (s_dash, S), (", номер: ", None), (number, N)]
    if style == "pasport_no":
        return [("паспорт ", None), (series, S), (" №", None), (number, N)]
    if style == "accusative":
        return [("серию ", None), (series, S), (" и номер ", None), (number, N)]
    if style == "spaced_series_words":
        return [("серия ", None), (s_sp, S), (" номер ", None), (number, N)]
    if style == "number_then_series_dash":
        return [("№ ", None), (number, N), (", серия ", None), (s_dash, S)]
    raise KeyError(style)


# ---------------------------------------------------------------- программный код (не ПДн)

_IDENT = [
    "user",
    "item",
    "config",
    "data",
    "result",
    "response",
    "payload",
    "menu",
    "submenu",
    "order",
    "parser",
    "handler",
    "client",
    "session",
    "token",
    "cache",
    "buffer",
    "frame",
    "widget",
    "router",
    "query",
    "row",
]
_FUNCS = ["init", "load", "parse", "render", "update", "fetch", "process", "validate", "build", "setup", "toggle"]


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def code_block(rng: random.Random) -> str:
    """Фрагмент кода без ПДн: числа, версии, цвета, хэши, порты, даты сборки — всё это маскировать нельзя."""
    a, b = rng.sample(_IDENT, 2)
    f = rng.choice(_FUNCS)
    n1, n2 = rng.randint(2, 999), rng.randint(100, 9999)
    kind = rng.choice(["py", "js", "sql", "html", "json", "log", "css", "cs"])
    if kind == "py":
        return (
            f"def {f}_{a}({b}, retries={rng.randint(1, 9)}):\n    for i in range({n1}):\n"
            f"        if {b}.status == {rng.choice([200, 404, 500])}:\n            return {b}.json()['{a}']\n"
            f"    raise TimeoutError('{f} failed after {n2} ms')"
        )
    if kind == "js":
        return (
            f"function {f}{a.capitalize()}() {{\n  const {b} = document.querySelectorAll('.{a}-item');\n"
            f"  {b}.forEach(el => {{ if (window.innerWidth > {rng.choice([768, 1024, 1280])}) "
            f"el.classList.add('{a}-visible'); }});\n  setTimeout({f}, {n2});\n}}"
        )
    if kind == "sql":
        return (
            f"SELECT id, {a}_id, created_at FROM {b}s WHERE status = {rng.randint(0, 5)} AND amount > {n2} "
            f"ORDER BY created_at DESC LIMIT {n1};"
        )
    if kind == "html":
        return (
            f'<link rel="stylesheet" href="../css/{a}.css?v={rng.randint(1, 9)}.{rng.randint(0, 20)}">\n'
            f'<div class="{a}-wrap" data-id="{n2}"><span>{n1} шт.</span></div>'
        )
    if kind == "json":
        return (
            f'{{"{a}": {{"id": {n2}, "version": "{rng.randint(1, 5)}.{rng.randint(0, 30)}.{rng.randint(0, 99)}", '
            f'"build": "{_hex(rng, 12)}", "timeout_ms": {n1 * 10}, '
            f'"port": {rng.choice([80, 443, 5432, 6379, 8080])}}}}}'
        )
    if kind == "css":
        r, g, bb = rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)
        return (
            f".{a}-panel {{ border: 1px solid rgba({r}, {g}, {bb}, 0.{rng.randint(1, 9)}); "
            f"padding: {rng.randint(2, 40)}px {rng.randint(2, 40)}px; z-index: {n2}; }}"
        )
    if kind == "cs":
        return (
            f"string Get{a.capitalize()}(string lang, int {b}) => ({b} % {n1}) switch {{\n"
            f'    0 => "{f}",\n    _ => "{a}-{n2}"\n}};'
        )
    return (
        f"[{rng.randint(10, 23)}:{rng.randint(10, 59)}:{rng.randint(10, 59)}] INFO {a}.{f}: processed {n2} rows "
        f"in {n1} ms (build {_hex(rng, 8)}, pid {rng.randint(1000, 65000)})"
    )


def ip(rng: random.Random) -> str:
    return ".".join(str(rng.randint(1, 254)) for _ in range(4))


def distractor3(rng: random.Random, kind: str, pools) -> list[V.Piece] | None:
    if kind == "CODE":
        return [(code_block(rng), None)]
    if kind == "HEX":
        return [(_hex(rng, rng.choice([8, 12, 40])), None)]
    if kind == "IP":  # IP-адрес не входит в классы кейса: нейтральная зона, как реквизиты
        return [(ip(rng), "~IP")]
    if kind == "VERSION":
        return [(f"{rng.randint(1, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 99)}", None)]
    if kind == "BRANCH":
        return [
            (
                rng.choice(
                    [
                        "dev",
                        "main",
                        "release/2.4",
                        "feature/" + rng.choice(_IDENT),
                        "hotfix-" + str(rng.randint(10, 999)),
                    ]
                ),
                None,
            )
        ]
    return distractor2(rng, kind, pools)


# ---------------------------------------------------------------- пулы v3


class Pools3(Pools2):
    """Pools2 + форматы и персоны v3. `foreign_prob` выставляет generate3 по типу документа."""

    def __init__(self, base, lex: dict, secret: str, split: str):
        super().__init__(base, lex, secret, split)
        from .generate import partition_pool

        self.foreign_prob = 0.15
        self.foreign_first = {
            "m": partition_pool(sorted(FOREIGN_FIRST_M), "v3ffm", secret, split),
            "f": partition_pool(sorted(FOREIGN_FIRST_F), "v3fff", secret, split),
        }
        self.foreign_sur = partition_pool(sorted(FOREIGN_SURNAMES), "v3fs", secret, split)
        for kind, extra in (("fio", FIO_STYLES_V3), ("addr", ADDR_STYLES_V3)):
            self.styles[kind] = sorted(set(self.styles[kind]) | set(partition(extra, f"v3{kind}", secret)[split]))
        self.styles["passport"] = partition(PASSPORT_STYLES_V3, "v3passport", secret)[split]

    def make_person(self, rng: random.Random, _pools=None) -> V.PersonData:
        p = make_person2(rng, self)
        if rng.random() < self.foreign_prob:
            mixed = rng.random() < 0.3  # иностранные имя и фамилия + русское отчество
            pm, pf = rng.choice(self.common_patr)
            patr = (pm if p.gender == "m" else pf) if mixed else None
            p.person = Person3.foreign_person(rng, self, p.gender, patr)
            fl, sl = p.person.first_nom.lower(), p.person.sur["nom"].lower()
            p.email = f"{rng.choice([fl, fl[0]])}{rng.choice(['.', '_', ''])}{sl}@{rng.choice(self.email_domains)}"
        else:
            p.person = Person3.from_v2(p.person)
        p.address = Address3.from_v2(p.address)
        return p

    def distractor(self, rng: random.Random, kind: str):
        return distractor3(rng, kind, self)

    def fio_format(self, rng: random.Random, fmt: str, style: str, case: str) -> str:
        if fmt in FIO_STYLES_V3:
            return fmt if fmt in self.styles["fio"] else super().fio_format(rng, "any", style, case)
        out = super().fio_format(rng, fmt, style, case)
        v3 = [f for f in self.styles["fio"] if f in FIO_STYLES_V3]
        if v3 and case == "nom" and rng.random() < 0.12:
            return rng.choice(v3)
        return out

    def render_passport(self, rng, p, arg, style):
        if arg == "words" or (self.styles["passport"] and rng.random() < 0.5):
            st = arg if arg in PASSPORT_STYLES_V3 else rng.choice(self.styles["passport"] or PASSPORT_STYLES_V3)
            if st not in self.styles["passport"] and self.styles["passport"]:
                st = rng.choice(self.styles["passport"])
            return passport_words(rng, p.pass_series, p.pass_number, st)
        return V.r_passport(rng, p)
