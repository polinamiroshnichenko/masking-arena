"""Генератор v2 (ADR-0009): трудные и правдоподобные значения поверх механизма v1 (render.py).

Что добавлено к v1:
- ФИО из словаря OpenCorpora (формы падежей — из словаря), омонимы обычных слов (Вера, Мороз, Соловей),
  уменьшительные формы, латиница, капс, перенос строки внутри ФИО;
- адреса городов и регионов из hflabs/city, типы улиц ФИАС; служебные форматы реальных документов: капс,
  тип после названия, официальная иерархия, слипшиеся при OCR, описательные «в доме 5 по улице …», с переносом;
- телефоны словами, с пробелами между цифрами, с добавочным, с тонкими и неразрывными пробелами;
  замаскированные почты; даты рождения словами;
- отвлекающие не-ПДн: эпонимы «им. М. В. Ломоносова», полные названия учреждений капсом, должности,
  номера в форматах СНИЛС и карты с неверной контрольной суммой, серия/номер бланков.
Форматы значений делятся по split «семействами форматов» так же, как шаблоны (2:1:1, секретный сид).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from . import sources as S
from . import values as V

LEX_CACHE = S.DATA / "derived" / "lexicon_v2.json"
SPLITS = ("train", "public", "private")
PATTERN = ("train", "public", "private", "train")
VERSION = "v2"

# ---------------------------------------------------------------- лексикон

COMMON_M = ["Иван", "Александр", "Сергей", "Андрей", "Алексей", "Дмитрий", "Михаил", "Николай", "Владимир", "Евгений",
            "Павел", "Максим", "Артём", "Игорь", "Олег", "Юрий", "Виктор", "Роман", "Денис", "Антон", "Илья", "Кирилл",
            "Никита", "Василий", "Константин", "Пётр", "Григорий", "Тимур", "Руслан", "Вячеслав", "Станислав", "Лев",
            "Борис", "Степан", "Фёдор", "Глеб", "Ярослав", "Матвей", "Арсений", "Тимофей"]
COMMON_F = ["Анна", "Елена", "Ольга", "Татьяна", "Наталья", "Ирина", "Светлана", "Мария", "Екатерина", "Юлия",
            "Анастасия", "Марина", "Людмила", "Галина", "Дарья", "Ксения", "Виктория", "Алёна", "Полина", "Валентина",
            "Вера", "Надежда", "Любовь", "Роза", "Лилия", "Майя", "Нина", "Тамара", "Оксана", "Евгения", "Софья",
            "Александра", "Елизавета", "Кристина", "Алина", "Зоя", "Лариса", "Жанна", "Яна", "Диана"]
# фамилии-омонимы обычных слов: регулярка «Слово с заглавной» их не отличит от начала предложения
HOMONYM_SURNAMES = ["Мороз", "Соловей", "Орёл", "Волк", "Заяц", "Король", "Лебедь", "Ворона", "Гроза", "Сокол",
                    "Медведь", "Кузнец", "Голубь", "Синица", "Дуб", "Баран", "Карась"]
# несклоняемые и на согласный, которых нет в словаре
EXTRA_SURNAMES = ["Шевченко", "Бондаренко", "Коваленко", "Лысенко", "Черных", "Седых", "Белых", "Долгих", "Мельник",
                  "Ким", "Пак", "Цой", "Шмидт", "Миллер", "Гусак", "Литвак"]
DIMIN = {"Владимир": "Вова", "Александр": "Саша", "Алексей": "Лёша", "Дмитрий": "Дима", "Михаил": "Миша",
         "Николай": "Коля", "Сергей": "Серёжа", "Евгений": "Женя", "Павел": "Паша", "Иван": "Ваня",
         "Татьяна": "Таня", "Наталья": "Наташа", "Екатерина": "Катя", "Мария": "Маша", "Елена": "Лена",
         "Ольга": "Оля", "Анастасия": "Настя", "Юлия": "Юля", "Ирина": "Ира", "Светлана": "Света",
         "Вячеслав": "Слава", "Станислав": "Стас", "Анна": "Аня", "Дарья": "Даша"}
HOMONYM_FIRST = {"m": ["Лев", "Роман", "Марат"], "f": ["Вера", "Надежда", "Любовь", "Роза", "Лилия", "Майя"]}
COMMON_PATR = {"Иванович", "Сергеевич", "Андреевич", "Алексеевич", "Николаевич", "Дмитриевич", "Владимирович",
               "Александрович", "Михайлович", "Петрович", "Викторович", "Юрьевич", "Игоревич", "Олегович",
               "Евгеньевич", "Павлович", "Васильевич", "Анатольевич", "Борисович", "Романович", "Геннадьевич",
               "Валерьевич", "Константинович", "Григорьевич", "Фёдорович", "Леонидович"}
# уменьшительные и разговорные формы в словаре (Наташка, Вовчик) — не берём как редкие имена
DIMIN_SUFFIXES = ("ка", "ик", "ок", "ня", "ся", "ша", "ля", "уся", "юша", "ечка", "очка", "ёк", "ец")
_TR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
               ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t",
                "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya"], strict=True))


def latin(word: str) -> str:
    out = "".join(_TR.get(c.lower(), c) for c in word)
    return out[:1].upper() + out[1:]


def _flat_decl(word: str) -> dict:
    return dict.fromkeys(S.CASES, word)


def build_lexicon(path: Path = LEX_CACHE) -> dict:
    """Один раз собирает лексикон с падежными формами из OpenCorpora и кэширует в JSON (~1–3 мин)."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    sur = {}
    for w in list(S.lexicon("Surn")) + [s.lower() for s in HOMONYM_SURNAMES]:
        m, f = S.declension(w, "Surn", "m"), S.declension(w, "Surn", "f")
        if m and f:
            sur[m["nom"]] = {"m": m, "f": f}
    for w in EXTRA_SURNAMES:
        indecl = w.endswith(("ко", "их", "ых"))
        if w in sur:
            continue
        m = _flat_decl(w) if indecl else S.declension(w, "Surn", "m") or {
            "nom": w, "gen": w + "а", "dat": w + "у", "acc": w + "а", "ins": w + "ом", "prep": w + "е"}
        sur[w] = {"m": m, "f": _flat_decl(w)}
    first = {"m": {}, "f": {}}
    for g, pool in (("m", S.first_names("m")), ("f", S.first_names("f"))):
        for w in pool:
            d = S.declension(w, "Name", g)
            if d:
                first[g][w] = d
    patr = []
    for pm, pf in S.patronymic_pairs():
        dm, df = S.declension(pm, "Patr", "m"), S.declension(pf, "Patr", "f")
        if dm and df:
            patr.append([dm, df])
    lex = {"surnames": sur, "first": first, "patronymics": patr}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lex, ensure_ascii=False), encoding="utf-8")
    return lex


# ---------------------------------------------------------------- ФИО

class Person2:
    """Интерфейс как у morph.Person (form, restorable_from, initials) + трудные форматы."""

    def __init__(self, sur: dict, first: dict, patr: dict, gender: str, surname_key: str, first_nom: str,
                 initials_style: str):
        self.gender, self.sur, self.first, self.patr = gender, sur, first, patr
        self.surname_key, self.first_nom = surname_key, first_nom
        fi, pi = first["nom"][0], patr["nom"][0]
        self.initials = {"И.И.": f"{fi}.{pi}.", "И. И.": f"{fi}. {pi}."}[initials_style]
        self.surname_paradigm = "ov" if sur["nom"] != sur["gen"] else "indecl"

    def form(self, fmt: str, case: str = "nom") -> str:
        s, f, p, ini = self.sur[case], self.first[case], self.patr[case], self.initials
        base = {
            "full": f"{s} {f} {p}", "full_io": f"{f} {p} {s}", "short": f"{s} {ini}", "io_short": f"{ini} {s}",
            "name_patr": f"{f} {p}", "name_surn": f"{f} {s}", "surname": s, "name": f, "patr": p,
            "full_caps": f"{s} {f} {p}".upper(), "short_caps": f"{s} {ini}".upper(),
            "full_nl": f"{s} {f}\n{p}", "full_nl2": f"{s}\n{f}\n{p}",
            "latin": f"{latin(self.first_nom)} {latin(self.sur['nom'])}",
            "dimin": DIMIN.get(self.first_nom, f), "lower_name_surn": f"{f} {s}".lower(),
        }
        return base[fmt]

    def restorable_from(self, fmt: str) -> bool:
        return fmt in ("full", "full_io", "name_patr", "name_surn", "name") or self.surname_paradigm == "ov"


# ---------------------------------------------------------------- адрес

STREET_ADJ = ["Садовая", "Центральная", "Молодёжная", "Школьная", "Лесная", "Новая", "Советская", "Полевая",
              "Набережная", "Луговая", "Заречная", "Октябрьская", "Комсомольская", "Первомайская", "Северная",
              "Южная", "Рабочая", "Спортивная", "Берёзовая", "Солнечная", "Зелёная", "Заводская", "Парковая"]
STREET_FIXED = ["Мира", "Победы", "8 Марта", "1 Мая", "Строителей", "Энтузиастов", "Космонавтов", "Труда",
                "Дружбы", "Свободы", "1-я Парковая", "2-я Хуторская", "Красных Зорь", "Героев Панфиловцев"]


@dataclass
class Address2:
    index: str
    region: str
    region_type: str
    area: str
    city: str
    city_type: str
    street: str
    stype: tuple[str, str]
    house: str
    korp: str | None
    apt: str | None
    pools: object

    def render(self, rng: random.Random, style: str | None = None, office: bool = False) -> str:
        if style not in ADDR_STYLES:  # стиль v1 из шаблона (street_only, region, ...) → стиль split
            style = "chat" if style == "street_only" else self.pools.style(rng, "addr")
        ab, full = self.stype
        apt = None if office else self.apt
        k = f", корп. {self.korp}" if self.korp else ""
        city, ct, street, h, idx = self.city, self.city_type, self.street, self.house, self.index
        same = self.region == city  # города федерального значения: регион не повторяем
        reg = "" if same else (f"{self.region} {self.region_type}" if self.region_type in ("обл", "край")
                               else f"{self.region_type} {self.region}")
        reg_c = f"{reg}, " if reg else ""
        if style == "std":
            return f"{ct}. {city}, {ab}. {street}, д. {h}{k}" + (f", кв. {apt}" if apt else "")
        if style == "index_region":
            return f"{idx}, {reg_c}{ct} {city}, {ab} {street}, д {h}{k}" + (f", кв {apt}" if apt else "")
        if style == "caps":
            return (f"{idx}, РОССИЯ, {reg_c.upper()}{ct.upper()} {city.upper()}, {ab.upper()} {street.upper()}, Д {h}"
                    + (f", КОРП {self.korp}" if self.korp else "") + (f", КВ {apt}" if apt else ""))
        if style == "type_after":
            return f"{city.upper()} {ct}, {street.upper()} {ab}, ДОМ {h}" + (f", кв {apt}" if apt else "")
        if style == "official":
            region = "" if same else reg_full(self.region_type, self.region) + ", "
            okrug = f"городской округ город {city}, " if not same and rng.random() < 0.5 else ""
            return (f"{region}{okrug}город {city}, {full.lower()} {street}, дом {h}{k.replace('корп.', 'корпус')}"
                    + (f", квартира {apt}" if apt else ""))
        if style == "glued":
            return (f"{idx},{reg.replace(' ', '')}{',' if reg else ''}{ct}.{city.replace(' ', '')},"
                    f"{ab}.{street.replace(' ', '')},{h.replace(' ', '')}" + (f"-{apt}" if apt else ""))
        if style == "dom_no":
            return (f"{city} ГОРОД, {street} {full.upper()}, дом № {h}" + (f", корпус {self.korp}" if self.korp else "")
                    + (f", кв.{apt}" if apt else ""))
        if style == "newline":
            return f"{idx}, {reg_c}\n{ct}. {city}, {ab}. {street}, д. {h}" + (f", кв. {apt}" if apt else "")
        if style == "descriptive":
            return (f"дом {h} по {DATIVE.get(full, full.lower())} {street}" + (f", квартира {apt}" if apt else "")
                    + f" в {ct}. {city}")
        if style == "chat":
            return f"{street} {h}" + (f" кв {apt}" if apt else "")
        raise KeyError(style)


PREP_TYPE = {"Переулок": ("в", "переулке"), "Проспект": ("на", "проспекте"), "Шоссе": ("на", "шоссе"),
             "Набережная": ("на", "набережной"), "Бульвар": ("на", "бульваре"), "Проезд": ("в", "проезде"),
             "Площадь": ("на", "площади"), "Микрорайон": ("в", "микрорайоне"), "Тупик": ("в", "тупике"),
             "Аллея": ("на", "аллее"), "Линия": ("на", "линии"), "Тракт": ("на", "тракте")}
DATIVE = {"Улица": "улице", "Переулок": "переулку", "Проспект": "проспекту", "Шоссе": "шоссе",
          "Набережная": "набережной", "Бульвар": "бульвару", "Проезд": "проезду", "Площадь": "площади",
          "Микрорайон": "микрорайону", "Тупик": "тупику", "Аллея": "аллее", "Линия": "линии", "Тракт": "тракту"}
ADDR_STYLES = ["std", "index_region", "caps", "type_after", "official", "glued", "dom_no", "newline",
               "descriptive", "chat"]


def reg_full(rtype: str, region: str) -> str:
    return {"обл": f"{region} область", "край": f"{region} край", "Респ": f"Республика {region}",
            "г": f"город {region}", "АО": f"{region} автономный округ", "Аобл": f"{region} автономная область"
            }.get(rtype, f"{rtype} {region}")


# ---------------------------------------------------------------- числа и почта словами / с шумом

ONES = ["ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
TEENS = ["десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать", "шестнадцать",
         "семнадцать", "восемнадцать", "девятнадцать"]
TENS = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
HUNDREDS = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"]


def num_words(n: int) -> str:
    """0..999 словами."""
    if n == 0:
        return "ноль"
    parts = []
    h, r = divmod(n, 100)
    if h:
        parts.append(HUNDREDS[h])
    if 10 <= r < 20:
        parts.append(TEENS[r - 10])
    else:
        t, o = divmod(r, 10)
        if t:
            parts.append(TENS[t])
        if o:
            parts.append(ONES[o])
    return " ".join(parts)


def phone2(rng: random.Random, d10: str, style: str) -> str:
    a, b, c, e = d10[:3], d10[3:6], d10[6:8], d10[8:]
    return {
        "words": f"плюс семь {num_words(int(a))} {num_words(int(b))} {num_words(int(c))} {num_words(int(e))}",
        "spaced": "+7 " + " ".join(d10),
        "ext": f"8 ({a}) {b}-{c}-{e} доб. {rng.randint(100, 9999)}",
        "nbsp": f"+7\u00a0({a})\u00a0{b}\u2011{c}\u2011{e}",
        "thin": f"+7\u2009{a}\u2009{b}\u2009{c}\u2009{e}",
        "t_dot": f"т.8({a}){b}{c}{e}",
        "plain": f"+7 ({a}) {b}-{c}-{e}",
        "eight": f"8{d10}",
    }[style]


PHONE_STYLES = ["words", "spaced", "ext", "nbsp", "thin", "t_dot", "plain", "eight"]
V_PHONE_STYLES = ("plus_paren", "eight_paren", "plus_compact", "eight_compact", "eight_dash", "plus_spaces",
                  "eight_space7")


def email2(email: str, style: str) -> str:
    user, dom = email.split("@")
    host, _, tld = dom.rpartition(".")
    return {"plain": email, "at_dot": f"{user} [at] {host} [dot] {tld}", "sobaka": f"{user} собака {dom}",
            "spaced": f"{user} @ {dom}", "caps_label": f"{user}(at){dom}"}[style]


EMAIL_STYLES = ["plain", "at_dot", "sobaka", "spaced", "caps_label"]
MONTHS_GEN = V.MONTHS_GEN
ORD_DAYS = ["первого", "второго", "третьего", "четвёртого", "пятого", "шестого", "седьмого", "восьмого", "девятого",
            "десятого", "одиннадцатого", "двенадцатого", "тринадцатого", "четырнадцатого", "пятнадцатого",
            "шестнадцатого", "семнадцатого", "восемнадцатого", "девятнадцатого", "двадцатого", "двадцать первого",
            "двадцать второго", "двадцать третьего", "двадцать четвёртого", "двадцать пятого", "двадцать шестого",
            "двадцать седьмого", "двадцать восьмого", "двадцать девятого", "тридцатого", "тридцать первого"]
ORD_YEAR = {0: "", 1: "первого", 2: "второго", 3: "третьего", 4: "четвёртого", 5: "пятого", 6: "шестого",
            7: "седьмого", 8: "восьмого", 9: "девятого"}
ORD_TENS = {2: "двадцатого", 3: "тридцатого", 4: "сорокового", 5: "пятидесятого", 6: "шестидесятого",
            7: "семидесятого", 8: "восьмидесятого", 9: "девяностого"}


def year_words(y: int) -> str:
    head = "тысяча девятьсот" if y < 2000 else "две тысячи"
    r = y % 100 if y < 2000 else y - 2000
    if r == 0:
        return "двухтысячного" if y == 2000 else "тысяча девятисотого"
    if 10 <= r < 20:
        tail = TEENS[r - 10][:-1] + "ого"
    else:
        t, o = divmod(r, 10)
        tail = (TENS[t] + " " + ORD_YEAR[o]).strip() if o else ORD_TENS.get(t, "")
    return f"{head} {tail}"


def birth2(rng: random.Random, d, style: str) -> str:
    if style == "words":
        return f"{ORD_DAYS[d.day - 1]} {MONTHS_GEN[d.month - 1]} {year_words(d.year)} года"
    if style == "table":
        return f"{d.day:02d}.{d.month:02d}.{str(d.year)[2:]}"
    return V.fmt_date(rng, d, {"text": "words"}.get(style, style))  # остальное — стили v1


BIRTH_STYLES = ["dots", "text", "iso", "words", "table", "slash"]
NOM_ONLY = ("latin", "dimin")
FORMAL = ("full", "short", "io_short", "full_caps", "short_caps", "full_nl", "full_io")
INFORMAL = ("name", "name_surn", "name_patr", "dimin", "lower_name_surn", "latin")
FIO_STYLES = ["full", "short", "io_short", "name_patr", "name_surn", "full_io", "full_caps", "short_caps",
              "full_nl", "latin", "dimin", "lower_name_surn", "name"]


# ---------------------------------------------------------------- отвлекающие не-ПДн

POSITIONS = ["Генеральный директор", "Главный бухгалтер", "Начальник отдела закупок", "Заведующий канцелярией",
             "Проректор по учебной работе", "Ведущий специалист", "Руководитель проекта", "Заместитель директора",
             "Начальник правового отдела", "Старший научный сотрудник", "Исполнительный директор",
             "Директор по безопасности", "Начальник финансово-экономического управления"]
HEADERS = ["ЛИСТ СОГЛАСОВАНИЯ", "ДОВЕРЕННОСТЬ", "ЗАЯВКА НА ПРОВЕДЕНИЕ ПРЯМОЙ ЗАКУПКИ", "СЛУЖЕБНАЯ ЗАПИСКА",
           "ТЕХНИЧЕСКОЕ ЗАДАНИЕ", "СЧЁТ НА ОПЛАТУ", "КОММЕРЧЕСКОЕ ПРЕДЛОЖЕНИЕ", "ПРИКАЗ", "АКТ СДАЧИ-ПРИЁМКИ"]
EPONYM_FAMOUS = [("М. В.", "Ломоносова"), ("А. С.", "Пушкина"), ("Н. Э.", "Баумана"), ("И. М.", "Сеченова"),
                 ("Д. И.", "Менделеева"), ("П. И.", "Чайковского"), ("Ю. А.", "Гагарина"), ("Л. Н.", "Толстого"),
                 ("И. В.", "Курчатова"), ("С. П.", "Королёва"), ("Н. И.", "Пирогова"), ("А. П.", "Чехова")]
STATIONS = ["Площадь Революции", "Пушкинская", "Чеховская", "Маяковская", "Проспект Мира", "Гагаринская",
            "Ломоносовская", "Технологический институт", "Парк Победы", "Чернышевская", "Площадь Ленина"]
HOMONYM_WORDS = {"Вера": ["вера в успех", "Вера в справедливость решения"], "Надежда": ["надежда на скорый ответ",
                 "Надежда на продление договора"], "Любовь": ["любовь к порядку"], "Роза": ["роза ветров"],
                 "Мороз": ["мороз до минус двадцати", "Мороз сорвал график работ"], "Соловей": ["соловей за окном"],
                 "Король": ["король рынка"], "Лев": ["лев на гербе"], "Сокол": ["сокол над полем"]}


# Слова с заглавной, похожие на фамилии, но не ПДн: термины-эпонимы, учреждения и бренды, города-«фамилии»,
# исторические лица в роли автора/героя. Правило «слово с заглавной вне начала предложения — фамилия» на них
# ошибается; отличить можно только по смыслу (термин, топоним, бренд) — то, что умеют NER и морфология.
MED_DX = ["болезнь Паркинсона", "болезнь Альцгеймера", "синдром Дауна", "болезнь Бехтерева", "болезнь Крона",
          "синдром Туретта", "синдром Марфана", "болезнь Иценко — Кушинга", "синдром Шегрена", "болезнь Педжета",
          "болезнь Виллебранда", "синдром Жильбера", "болезнь Шляттера", "тетрада Фалло"]
SCITERMS = ["закон Ома", "эффект Доплера", "по Фаренгейту", "метод Гаусса",
            "бином Ньютона", "по Станиславскому", "по системе Монтессори",
            "по методу Шаталова", "по Бобату", "закон Паркинсона", "таблица Менделеева", "шкала Рихтера",
            "пирамида Маслоу", "кривая Лаффера", "задача Эйнштейна", "по Ожегову", "по Далю"]
PLACE_BRANDS = ["Боткинской больнице", "НИИ Склифосовского", "Третьяковской галерее", "Мариинском театре",
                "Бакулевском центре", "центре Алмазова", "институте Сербского", "Пироговском центре",
                "Филатовской больнице", "Морозовской больнице", "Русском музее", "Щукинском училище",
                "Гнесинке", "Плехановском", "Бауманке", "Шереметьево", "Пулково", "Домодедово"]
DISHES = ["салат Оливье", "торт «Наполеон»", "бефстроганов", "котлеты по-киевски", "пирожное «Анна Павлова»",
          "конфеты «Мишка косолапый»", "печенье «Юбилейное»", "автомат Калашникова", "трактор «Кировец»"]
# города, которые совпадают с фамилиями или словами: (именительный, «в …», «из …»)
CITY_SURNAMES = [("Королёв", "в Королёве", "из Королёва"), ("Пушкин", "в Пушкине", "из Пушкина"),
                 ("Чехов", "в Чехове", "из Чехова"), ("Жуковский", "в Жуковском", "из Жуковского"),
                 ("Гагарин", "в Гагарине", "из Гагарина"), ("Ломоносов", "в Ломоносове", "из Ломоносова"),
                 ("Киров", "в Кирове", "из Кирова"), ("Орёл", "в Орле", "из Орла"), ("Ковров", "в Коврове",
                 "из Коврова"), ("Павлово", "в Павлове", "из Павлова"),
                 ("Шахты", "в Шахтах", "из Шахт"), ("Кузнецк", "в Кузнецке", "из Кузнецка"),
                 ("Белинский", "в Белинском", "из Белинского"), ("Лермонтов", "в Лермонтове", "из Лермонтова")]
FAMOUS = ["как писал Чехов", "у Достоевского в «Идиоте»", "по рецепту Похлёбкина", "песня Высоцкого",
          "картина Шишкина", "как говорил Суворов", "стихи Есенина", "памятник Минину и Пожарскому",
          "фильм Тарковского", "романс на стихи Тютчева", "как у Булгакова", "задачник Сканави",
          "учебник Перышкина", "по учебнику Мордковича", "в переводе Пастернака", "Гагарин сказал «Поехали!»"]
STREET_REFS = ["пробка на {s}", "перекрыли {s}", "на углу {s} и {s2}", "в районе {s}", "по {s} до кольца",
               "все дворы на {s} в снегу", "автобус по {s} не ходит"]
HOMONYM_LOWER = ["вера", "надежда", "любовь", "мороз", "роза ветров", "слава богу", "лев на гербе",
                 "соловей поёт", "орёл на флаге", "лилия в вазе", "марат-салон", "майя-календарь"]


def street_ref(rng: random.Random, pools) -> str:
    """Улица без дома — ориентир, не адрес: «пробка на Садовой», «на углу Мира и Лесной»."""
    def prep(name: str) -> str:
        if name.endswith("ая"):
            return name[:-2] + "ой"
        return name  # «на Мира», «на Строителей», «на Петрова» (род. падеж фамилии)
    s, s2 = rng.sample(pools.street_names, 2)
    return rng.choice(STREET_REFS).format(s=prep(s), s2=prep(s2))


def old_date(rng: random.Random) -> str:
    """Дата из «возраста рождения», но не дата рождения: постройка дома, стаж, старый договор, архив."""
    y = rng.randint(1948, 2004)
    d, m = rng.randint(1, 28), rng.randint(1, 12)
    when = rng.choice([f"{d:02d}.{m:02d}.{y}", f"{d} {V.MONTHS_GEN[m - 1]} {y} года", f"{d:02d}.{m:02d}.{str(y)[2:]}"])
    return rng.choice([f"дом построен {when}", f"стаж с {when}", f"ордер на квартиру выдан {when}",
                       f"участок приобретён {when}", f"в архиве с {when}", f"брак зарегистрирован {when}",
                       f"гараж оформлен {when}", f"на учёте с {when}", f"по договору от {when}"])


def bad_snils(rng: random.Random) -> str:
    """Формат СНИЛС с неверной контрольной суммой: номер заявки/бланка, а не СНИЛС."""
    nine = V.digits(rng, 9)
    wrong = (int(V.snils_checksum(nine)) + rng.randint(1, 98)) % 100
    return f"{nine[:3]}-{nine[3:6]}-{nine[6:]} {wrong:02d}"


def inn12_valid(s: str) -> bool:
    d = [int(c) for c in s]
    k1 = sum(w * x for w, x in zip((7, 2, 4, 10, 3, 5, 9, 4, 6, 8), d[:10], strict=True)) % 11 % 10
    k2 = sum(w * x for w, x in zip((3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8), d[:11], strict=True)) % 11 % 10
    return k1 == d[10] and k2 == d[11]


def bad_card(rng: random.Random) -> str:
    while True:
        n = rng.choice("2345") + V.digits(rng, 15)
        if not V.luhn_valid(n):
            return " ".join(n[i:i + 4] for i in range(0, 16, 4))


def distractor2(rng: random.Random, kind: str, pools) -> list[V.Piece] | None:
    if kind == "EPONYM":
        ini, sur = rng.choice(EPONYM_FAMOUS)
        return [(rng.choice([f"им. {ini} {sur}", f"имени {ini} {sur}", f"им. {sur}"]), None)]
    if kind == "POSITION":
        p = rng.choice(POSITIONS)
        return [(p.upper() if rng.random() < 0.3 else p, None)]
    if kind == "HEADER":
        return [(rng.choice(HEADERS), None)]
    if kind == "ORGFULL":  # полное наименование: организационная форма подходит к типу учреждения
        ini, sur = rng.choice(EPONYM_FAMOUS)
        form, name = rng.choice([
            ("ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ АВТОНОМНОЕ ОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ ВЫСШЕГО ОБРАЗОВАНИЯ",
             f"«НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ УНИВЕРСИТЕТ ИМЕНИ {ini} {sur.upper()}»"),
            ("ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ БЮДЖЕТНОЕ ОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ ВЫСШЕГО ОБРАЗОВАНИЯ",
             "«ГОСУДАРСТВЕННЫЙ ТЕХНОЛОГИЧЕСКИЙ УНИВЕРСИТЕТ»"),
            ("ГОСУДАРСТВЕННОЕ БЮДЖЕТНОЕ УЧРЕЖДЕНИЕ ЗДРАВООХРАНЕНИЯ",
             f"«ГОРОДСКАЯ КЛИНИЧЕСКАЯ БОЛЬНИЦА № {rng.randint(1, 80)}»"),
            ("ГОСУДАРСТВЕННОЕ БЮДЖЕТНОЕ УЧРЕЖДЕНИЕ ЗДРАВООХРАНЕНИЯ",
             f"«ГОРОДСКАЯ ПОЛИКЛИНИКА № {rng.randint(1, 220)}»"),
            ("МУНИЦИПАЛЬНОЕ АВТОНОМНОЕ ОБЩЕОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ",
             f"«ГИМНАЗИЯ № {rng.randint(1, 1600)} ИМЕНИ {ini} {sur.upper()}»"),
            ("ГОСУДАРСТВЕННОЕ БЮДЖЕТНОЕ ОБЩЕОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ",
             f"«ЦЕНТР ОБРАЗОВАНИЯ № {rng.randint(1, 2000)}»"),
            ("АКЦИОНЕРНОЕ ОБЩЕСТВО", f"«{rng.choice(pools.org_names).upper()}»"),
            ("ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ", f"«{rng.choice(pools.org_names).upper()}»"),
        ])
        return [(f"{form} {name}", "~ORG")]
    if kind == "OGRNIP":  # ОГРНИП и реквизиты ИП — нейтральная зона, как реквизиты организаций
        return [(f"3{V.digits(rng, 14)}", "~ORG")]
    if kind == "LANDMARK":
        ini, sur = rng.choice(EPONYM_FAMOUS)
        return [(rng.choice([f"ст. м. «{rng.choice(STATIONS)}»", f"в районе площади {sur}",
                             f"напротив памятника {ini} {sur}", f"сквер им. {sur}",
                             f"остановка «{rng.choice(STATIONS)}»"]), None)]
    if kind == "AUTHOR":  # цитируемые авторы, классики, учёные — не ПДн субъектов документа
        ini, sur = rng.choice(EPONYM_FAMOUS)
        return [(rng.choice([f"{ini} {sur}", f"{sur}", f"{ini}{sur}".replace(" ", "")]), None)]  # род. падеж
    if kind == "FNS":
        city = rng.choice(pools.cities)
        return [(f"Управление ФНС России по {reg_gen(city['region_type'], city['region'])}", "~ORG")]
    if kind == "BADSNILS":
        return [(bad_snils(rng), None)]
    if kind == "TRACK16":
        return [(bad_card(rng), None)]
    if kind == "BLANK":
        return [(f"{rng.randint(10, 99)} {rng.randint(10, 99)} № {rng.randint(100000, 999999)}", None)]
    if kind == "CODE12":  # 12 цифр, но не ИНН: контрольные разряды гарантированно неверные
        while True:
            code = V.digits(rng, 12)
            if not inn12_valid(code):
                return [(code, None)]
    if kind == "MEDDX":
        return [(rng.choice(MED_DX), None)]
    if kind == "SCITERM":
        return [(rng.choice(SCITERMS), None)]
    if kind == "CITYSUR":
        return [(rng.choice(CITY_SURNAMES)[0], None)]
    if kind == "OLDDAY":  # голая «старая» дата без слов о рождении
        y, d, m = rng.randint(1948, 2004), rng.randint(1, 28), rng.randint(1, 12)
        return [(rng.choice([f"{d:02d}.{m:02d}.{y}", f"{d} {V.MONTHS_GEN[m - 1]} {y} г."]), None)]
    if kind == "PLACEBRAND":
        return [(rng.choice(PLACE_BRANDS), None)]
    if kind == "DISH":
        return [(rng.choice(DISHES), None)]
    if kind == "CITYSUR_IN":
        return [(rng.choice(CITY_SURNAMES)[1], None)]
    if kind == "CITYSUR_FROM":
        return [(rng.choice(CITY_SURNAMES)[2], None)]
    if kind == "FAMOUS":
        return [(rng.choice(FAMOUS), None)]
    if kind == "STREETREF":
        return [(street_ref(rng, pools), None)]
    if kind == "OLDDATE":
        return [(old_date(rng), None)]
    if kind == "HOMONYM":
        return [(rng.choice(HOMONYM_LOWER), None)]
    if kind == "AGE":
        n = rng.randint(19, 88)
        word = "год" if n % 10 == 1 and n % 100 != 11 else "года" if n % 10 in (2, 3, 4) and n % 100 not in (
            12, 13, 14) else "лет"
        return [(f"{n} {word}", None)]
    if kind.startswith("HOMONYM_"):
        word = kind.removeprefix("HOMONYM_")
        return [(rng.choice(HOMONYM_WORDS[word]), None)]
    return None


def reg_gen(rtype: str, region: str) -> str:
    """«по Тверской области» — для обл/края склоняем прилагательное, остальное без изменений."""
    if rtype == "обл" and region.endswith("ая"):
        return f"{region[:-2]}ой области"
    if rtype == "край" and region.endswith("ий"):
        return f"{region[:-2]}ому краю"
    return reg_full(rtype, region)


# ---------------------------------------------------------------- пулы v2 и семейства форматов

def partition(items: list[str], name: str, secret: str) -> dict[str, list[str]]:
    items = list(items)
    random.Random(f"{secret}|fmt|{name}").shuffle(items)
    out = {s: [] for s in SPLITS}
    for i, it in enumerate(items):
        out[PATTERN[i % len(PATTERN)]].append(it)
    return out


class Pools2:
    """Пулы значений и разрешённые форматы одного split + хуки, которые вызывает render.py."""

    def __init__(self, base, lex: dict, secret: str, split: str):
        from .generate import partition_pool
        self.base = base  # пулы v1: организации, банки, домены почты, коды городов — для реквизитов
        for k in ("localities", "email_domains", "city_codes", "positions", "banks", "org_names", "streets",
                  "pass_issuers", "surnames", "first_m", "first_f", "patronymics"):
            setattr(self, k, getattr(base, k))
        self.lex = lex
        self.v2_surnames = partition_pool(sorted(lex["surnames"]), f"v2surnames|{VERSION}", secret, split)
        self.homonyms = [s for s in HOMONYM_SURNAMES if s in lex["surnames"]]
        keys = set(partition_pool(sorted({c["city"] for c in S.cities()}), f"v2cities|{VERSION}", secret, split))
        self.cities = [c for c in S.cities() if c["city"] in keys]
        street_src = STREET_ADJ + STREET_FIXED + [lex["surnames"][s]["m"]["gen"] for s in sorted(lex["surnames"])[::9]]
        self.street_names = partition_pool(sorted(set(street_src)), f"v2streets|{VERSION}", secret, split)
        self.common = {"m": [n for n in COMMON_M if n in lex["first"]["m"]],
                       "f": [n for n in COMMON_F if n in lex["first"]["f"]]}
        self.rare = {g: partition_pool(sorted(n for n in lex["first"][g] if not n.endswith(DIMIN_SUFFIXES)),
                                       f"v2first{g}|{VERSION}", secret, split) for g in "mf"}
        self.common_patr = [p for p in lex["patronymics"] if p[0]["nom"] in COMMON_PATR]
        self.issuers = S.passport_issuers()
        self.styles = {k: partition(v, k, secret)[split] for k, v in
                       (("addr", ADDR_STYLES), ("phone", PHONE_STYLES), ("email", EMAIL_STYLES),
                        ("birth", BIRTH_STYLES), ("fio", FIO_STYLES))}
        # базовая форма есть во всех split: иначе в public/private не было бы обычных документов
        for k, common in (("addr", "std"), ("phone", "plain"), ("email", "plain"), ("birth", "dots"),
                          ("fio", "full")):
            if common not in self.styles[k]:
                self.styles[k].append(common)

    def style(self, rng: random.Random, kind: str, requested: str | None = None) -> str:
        """Стиль split: запрошенный шаблоном, если он принадлежит split, иначе случайный стиль split.
        Так формат, отданный в public/private, не попадает в train даже через явный стиль в шаблоне."""
        if requested in self.styles[kind]:
            return requested
        return rng.choice(self.styles[kind])

    # ---- хуки render.py
    def make_person(self, rng: random.Random, _pools=None) -> V.PersonData:
        return make_person2(rng, self)

    def distractor(self, rng: random.Random, kind: str):
        return distractor2(rng, kind, self)

    def fio_format(self, rng: random.Random, fmt: str, style: str, case: str) -> str:
        if fmt in ("surname", "patr", "name"):
            return fmt
        if fmt in FIO_STYLES:
            if fmt in self.styles["fio"] and (case == "nom" or fmt not in NOM_ONLY):
                return fmt
            fmt = "formal" if fmt in FORMAL else "informal"
        allowed = [f for f in self.styles["fio"] if case == "nom" or f not in NOM_ONLY]
        group = FORMAL if fmt == "formal" else INFORMAL if fmt == "informal" or style == "chat" else None
        pool = [f for f in allowed if group is None or f in group]
        # половина упоминаний — в обычных форматах v1, чтобы трудные не вытеснили всё остальное
        if rng.random() < 0.5:
            pool = [f for f in pool if f in ("full", "short", "io_short", "name_patr", "name_surn", "name")] or pool
        return rng.choice(pool or ["full"])

    def render_phone(self, rng, p, arg, style):
        if arg in V_PHONE_STYLES:  # явный формат v1 в шаблоне v1 — общий для всех split
            return V.r_phone(rng, p.phone10, arg)
        st = self.style(rng, "phone", arg)
        text = phone2(rng, p.phone10, st)
        if st == "t_dot":  # «т.» — подпись поля, не часть номера
            return [(text[:2], None), (text[2:], "ТЕЛЕФОН")]
        return [(text, "ТЕЛЕФОН")]

    def render_email(self, rng, p, arg, style):
        return [(email2(p.email, self.style(rng, "email", arg)), "EMAIL")]

    def render_birth(self, rng, p, arg, style):
        return [(birth2(rng, p.birth, self.style(rng, "birth", arg)), "ДАТА_РОЖДЕНИЯ")]

    def render_addr(self, rng, p, arg, style):
        if not arg and style == "chat" and rng.random() < 0.5:
            arg = "chat"
        return [(p.address.render(rng, self.style(rng, "addr", arg)), "АДРЕС")]

    def perturb_placeholder(self, label: str, num: int, rng: random.Random, gold: str, canon: str
                            ) -> tuple[str, str, str]:
        """Как метки искажает LLM в ответе: (текст до, метка, текст после). Текст до/после — часть ответа."""
        kind = V.pick(rng, {"exact": 56, "nobr": 7, "lower": 7, "space": 6, "dash": 5, "suffix": 12, "md": 7})
        ph = f"[{label}_{num}]"
        if kind == "suffix" and label == "ФИО":
            # «[ФИО_1]у», «[ФИО_1]ой» — модель приписывает падежное окончание к метке
            first_g, first_c = gold.split()[0], canon.split()[0]
            k = 0
            while k < min(len(first_g), len(first_c)) and first_g[k] == first_c[k]:
                k += 1
            ending = first_g[k:]
            if ending and ending.isalpha() and len(ending) <= 3:
                return "", ph + ending, ""
        if kind == "md":
            return "**", ph, "**"
        return "", {"nobr": f"{label}_{num}", "lower": f"[{label.lower()}_{num}]",
                    "space": f"[{label.replace('_', ' ')} {num}]", "dash": f"[{label}-{num}]"}.get(kind, ph), ""

    def render_addrprose(self, rng, p, arg, style):
        """Адрес в прозе: «живу на Садовой, 14, кв. 3», «в переулке Мира, дом 5». Предлог — вне спана."""
        a = p.address
        ab, full = a.stype
        st = a.street
        if full not in PREP_TYPE or st.endswith("ая"):
            prep, name = "на", (st[:-2] + "ой" if st.endswith("ая") else st)
        else:
            prep, word = PREP_TYPE[full]
            name = f"{word} {st}"
        h, apt = a.house, a.apt
        text = rng.choice([f"{name}, {h}" + (f", кв. {apt}" if apt else ""),
                           f"{name} {h}" + (f"-{apt}" if apt else ""),
                           f"{name}, дом {h}" + (f", квартира {apt}" if apt else "")])
        return [(prep + " ", None), (text, "АДРЕС")]

    def render_passport_issue(self, rng, p, arg, style):
        date = V.fmt_date(rng, p.pass_date, "dots")
        text = rng.choice([f"выдан {p.pass_issuer} {date}, код подразделения {p.pass_code}",
                           f"выдан {date} {p.pass_issuer}, к/п {p.pass_code}",
                           f"выдан {p.pass_issuer.upper()} {date}, код подразделения {p.pass_code}"])
        return [(text, "~PASSPORT_ISSUE")]


def make_person2(rng: random.Random, pools: Pools2, gender: str | None = None) -> V.PersonData:
    base = V.make_person(rng, pools.base, gender)  # номера, даты, должность — механизм v1
    gender = base.gender
    if len(base.phone10) != 10:  # городской код из 4–5 цифр: номер всё равно 10 цифр
        code = base.phone10[:-7]
        base.phone10 = code + V.digits(rng, 10 - len(code))
    lex = pools.lex
    key = rng.choice(pools.homonyms) if rng.random() < 0.12 else rng.choice(pools.v2_surnames)
    r = rng.random()
    if r < 0.10:
        first_nom = rng.choice(HOMONYM_FIRST[gender])
    elif r < 0.75:
        first_nom = rng.choice(pools.common[gender])
    else:
        first_nom = rng.choice(pools.rare[gender])
    first = lex["first"][gender].get(first_nom) or dict.fromkeys(S.CASES, first_nom)
    pm, pf = rng.choice(pools.common_patr if rng.random() < 0.8 else lex["patronymics"])
    base.person = Person2(lex["surnames"][key][gender], first, pm if gender == "m" else pf, gender, key,
                          first_nom, "И.И." if rng.random() < 0.7 else "И. И.")
    city = rng.choice(pools.cities)
    stype = rng.choice(S.street_types()) if rng.random() < 0.35 else ("ул", "Улица")
    base.address = Address2(index=city["postal_code"], region=city["region"], region_type=city["region_type"],
                            area=city["area"], city=city["city"], city_type=city["city_type"] or "г",
                            street=rng.choice(pools.street_names), stype=stype, house=house(rng),
                            korp=str(rng.randint(1, 5)) if rng.random() < 0.15 else None,
                            apt=str(rng.randint(1, 420)) if rng.random() < 0.85 else None, pools=pools)
    fl, sl = latin(first_nom).lower(), latin(base.person.sur["nom"]).lower()
    yy = str(base.birth.year)[2:]
    user = rng.choice([f"{fl[0]}.{sl}", f"{fl}.{sl}", f"{sl}{yy}", f"{sl}.{fl[0]}{yy}", f"{fl}{sl[:3]}"])
    base.email = f"{user}@{rng.choice(pools.email_domains)}"
    base.pass_code, base.pass_issuer = rng.choice(pools.issuers)
    return base


def house(rng: random.Random) -> str:
    h = str(rng.randint(1, 180))
    r = rng.random()
    if r < 0.12:
        return h + rng.choice("АБВ")
    if r < 0.18:
        return f"{h}/{rng.randint(1, 12)}"
    if r < 0.22:
        return f"{h} стр. {rng.randint(1, 9)}"
    return h
