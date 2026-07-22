"""Hand-labelled adversarial set — the opponent the shipped corpus does not contain.

WHY THIS FILE EXISTS. On the 420 labelled rows `text.strip() == ""` scores P=R=F1=1.000
on all seven criteria: every section the эталон calls absent is a literally empty cell.
The corpus therefore cannot measure the only interesting question — *a section that holds
a string but holds no content*. Nothing here can raise the number on the shipped data;
everything here can expose a detector that would break the first time a real doctor typed
«Не проводился» instead of leaving the field blank.

THE ASYMMETRY THAT DRIVES THE LABELLING. A false negative costs a missed defect. A false
positive accuses a doctor of skipping a section they filled in — and the ТЗ asks
explicitly for ложные срабатывания to be spoken about. So the absent=False half is the
important half, and it is deliberately loaded with the category that kills naive rules:
CONTENT-BEARING NEGATION. «Живот мягкий, безболезненный», «Периферических отёков нет»,
«Тошноту и рвоту отрицает, беспокоят боли в эпигастрии» — a negation word inside a
section that is fully, properly filled. Any regex that reads «нет»/«не»/«отриц» as a
stub-marker destroys these, and they are the majority style in the reference protocols.

THE OTHER TRAP: LENGTH. The corpus contains legitimately tiny filled sections — «На
изжога.» (10), «Колоноскопия» (12), «Хронический гастрит.» (20), «Жалобы около 3 дней.»
(20). A length threshold is not available. Those exact strings are reproduced below so a
detector cannot pass this file while quietly failing the real one.

PROVENANCE. Cases marked РЕАЛЬНОЕ in `why` are copied from reference/train rows verbatim
(including their typos and spacing). The rest are written to the same register.

HONESTY NOTE. Some calls are genuinely arguable — a bare «Жалоб нет» is a denial, not
obviously a stub. Those carry «СПОРНО:» in `why`. They are labelled per the dictionary's
intent, not silently smoothed over, so a reviewer can find and overrule them.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass

from corpus import CRITERIA
from exp01_baseline import Score

DRUGS = "Лекарственные средства"
DIAGNOSIS = "Основной диагноз"
EXAM = "Осмотр"
ANAMNESIS = "Анамнез текущего заболевания"
LAB = "Лабораторные исследования"
INSTRUMENTAL = "Инструментальные исследования"
COMPLAINTS = "Жалобы"


@dataclass(frozen=True)
class AdversarialCase:
    """One hand-labelled section text.

    `absent` is the ground truth this file asserts: True means «раздел пуст/отсутствует»
    and the criterion's красный defect should fire. `why` says what the case is for, in
    one phrase, so a failing case is self-explaining in a report.
    """

    criterion: str
    text: str
    absent: bool
    why: str


# --------------------------------------------------------------------------------------
# ЖАЛОБЫ (вес 4) — «Не собраны жалобы.»
# --------------------------------------------------------------------------------------

_COMPLAINTS: list[AdversarialCase] = [
    # --- absent ---
    AdversarialCase(
        COMPLAINTS, "Жалоб нет", True,
        "СПОРНО: голое отрицание без единого симптома — на приёме по гастриту это "
        "нехватка сбора, а не находка",
    ),
    AdversarialCase(
        COMPLAINTS, "Жалоб не предъявляет.", True,
        "канцелярская формула, которой закрывают раздел вместо опроса",
    ),
    AdversarialCase(
        COMPLAINTS, "активно жалоб не предъявляет", True,
        "та же формула строчными и без точки — детектор не должен зависеть от регистра",
    ),
    AdversarialCase(
        COMPLAINTS, "Не предъявляет", True,
        "обрубок формулы: без подлежащего, но смысл тот же",
    ),
    AdversarialCase(
        COMPLAINTS, "нет", True,
        "односложная заглушка",
    ),
    AdversarialCase(
        COMPLAINTS, "б/о", True,
        "«без особенностей» в разделе жалоб не описывает ничего",
    ),
    AdversarialCase(
        COMPLAINTS, "-", True,
        "дефис как «пусто» — самый частый способ закрыть поле в МИС",
    ),
    AdversarialCase(
        COMPLAINTS, "см. анамнез", True,
        "перенаправление вместо содержания: сам раздел остаётся пустым",
    ),
    AdversarialCase(
        COMPLAINTS, "   ", True,
        "только пробелы — ловится .strip(), но обязан быть в наборе как контроль",
    ),
    AdversarialCase(
        COMPLAINTS, "​", True,
        "ЛОМАЕТ БАЗЛАЙН: zero-width space не удаляется .strip(), «not text.strip()» "
        "вернёт False и назовёт пустую ячейку заполненной",
    ),
    AdversarialCase(
        COMPLAINTS, "---", True,
        "только пунктуация",
    ),
    # --- present ---
    AdversarialCase(
        COMPLAINTS, "На изжога.", False,
        "РЕАЛЬНОЕ (train, 10 символов): любой порог по длине умирает здесь",
    ),
    AdversarialCase(
        COMPLAINTS, "На тошнота.", False,
        "РЕАЛЬНОЕ (train, 11 символов): второй такой же короткий эталонно заполненный",
    ),
    AdversarialCase(
        COMPLAINTS, "изжога", False,
        "один симптом одним словом — минимальная законная запись",
    ),
    AdversarialCase(
        COMPLAINTS, "Жалоб на рвоту нет, беспокоит изжога.", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ: «жалоб ... нет» стоит в начале, но раздел заполнен",
    ),
    AdversarialCase(
        COMPLAINTS,
        "Тошноту и рвоту отрицает, вертиго нет. Боли в эпигастрии после еды.", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ в стиле reference №2: три отрицания и настоящая жалоба",
    ),
    AdversarialCase(
        COMPLAINTS, "болей нет, сохраняется вздутие", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ, короткое: отрицание и жалоба в одной строке",
    ),
    AdversarialCase(
        COMPLAINTS, "на чувство тяжести в эпигастрии после еды изжогу", False,
        "РЕАЛЬНОЕ (reference №5): без заглавной, без точки, с рассогласованием падежей",
    ),
    AdversarialCase(
        COMPLAINTS, "на фоне приема железа появилась диарея и спазмы в животе", False,
        "РЕАЛЬНОЕ (reference №3)",
    ),
    AdversarialCase(
        COMPLAINTS,
        "прежние: тяжесть, ноющие боли в эпигастрии после еды 4-5 б. по ВАШ, ощущение "
        "переполненности желудка при приеме обычных порций, налёт на зубах, зубной "
        "камень.", False,
        "РЕАЛЬНОЕ (reference №8): «прежние:» — ссылка на прошлый приём плюс содержание",
    ),
    AdversarialCase(
        COMPLAINTS, "Жалобы на неприятный запах изо рта", False,
        "РЕАЛЬНОЕ (reference №1): начинается словом «Жалобы» — не заголовок, а текст",
    ),
]


# --------------------------------------------------------------------------------------
# АНАМНЕЗ ТЕКУЩЕГО ЗАБОЛЕВАНИЯ (вес 8) — «Не собран анамнез заболевания.»
# --------------------------------------------------------------------------------------

_ANAMNESIS: list[AdversarialCase] = [
    # --- absent ---
    AdversarialCase(
        ANAMNESIS, "Анамнез не собран.", True,
        "прямое признание врача, что раздел не заполнялся",
    ),
    AdversarialCase(
        ANAMNESIS, "не собран анамнез", True,
        "тот же смысл в обратном порядке слов и строчными",
    ),
    AdversarialCase(
        ANAMNESIS, "Не собран.", True,
        "обрубок без указания на что именно",
    ),
    AdversarialCase(
        ANAMNESIS, "Со слов.", True,
        "заготовка, у которой отрезали продолжение",
    ),
    AdversarialCase(
        ANAMNESIS, "Без особенностей.", True,
        "СПОРНО: анамнез текущего заболевания обязан содержать давность и динамику, "
        "«б/о» здесь не факт, а заглушка",
    ),
    AdversarialCase(
        ANAMNESIS, "нет данных", True,
        "канцелярская пустышка",
    ),
    AdversarialCase(
        ANAMNESIS, "н/д", True,
        "она же в аббревиатуре",
    ),
    AdversarialCase(
        ANAMNESIS, "Данные отсутствуют.", True,
        "канцелярская пустышка полной формой",
    ),
    AdversarialCase(
        ANAMNESIS, "Информация не предоставлена.", True,
        "формулировка из шаблона выгрузки, не из приёма",
    ),
    AdversarialCase(
        ANAMNESIS, "Раздел не заполнен.", True,
        "самоописание пустого поля",
    ),
    AdversarialCase(
        ANAMNESIS, "...", True,
        "многоточие как заглушка",
    ),
    AdversarialCase(
        ANAMNESIS, "  ", True,
        "только неразрывные пробелы: .strip() их снимает, но побайтовая проверка на "
        "пустоту — нет",
    ),
    # --- present ---
    AdversarialCase(
        ANAMNESIS, "Жалобы около 3 дней.", False,
        "РЕАЛЬНОЕ (train, 20 символов): давность — это законный минимальный анамнез",
    ),
    AdversarialCase(
        ANAMNESIS, "Жалобы около недели.", False,
        "РЕАЛЬНОЕ (train, 20 символов)",
    ),
    AdversarialCase(
        ANAMNESIS, "Симптомы беспокоят около месяца. Обратился(лась) для обследования.",
        False,
        "РЕАЛЬНОЕ (train)",
    ),
    AdversarialCase(
        ANAMNESIS, "В анамнезе заболевания ЖКТ отрицает. Жалобы беспокоят около 3 дней.",
        False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ (reference №9): «отрицает» — это собранный анамнез",
    ),
    AdversarialCase(
        ANAMNESIS,
        "ранее не обследовалась, лечение не получала. Симптомы около недели.", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ (train): два «не» подряд в полностью заполненном "
        "разделе",
    ),
    AdversarialCase(
        ANAMNESIS,
        "ранее к г\\э не обращался, не обследовался. Настоящее ухудшение в течение 6 "
        "мес, ухудшение в течение месяца,когда боли участились. Вес стабильный,ночную "
        "симптоматику отрицает.", False,
        "РЕАЛЬНОЕ (reference №6): четыре отрицания подряд, и это образцовый анамнез",
    ),
    AdversarialCase(
        ANAMNESIS,
        "Лек.анамнез: прием лек препаратов отрицает. Ухудшение в течение месяца.", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ: лекарственный анамнез отрицательный — это результат "
        "опроса",
    ),
    AdversarialCase(
        ANAMNESIS,
        "САмолеечние отрицает. ПОстоянный прием ЛС отрицает. Боли с мая.", False,
        "РЕАЛЬНОЕ по стилю (reference №7): залипшая клавиша Caps и двойное отрицание",
    ),
    AdversarialCase(
        ANAMNESIS,
        "Сдал анализы в сторонней организации:клин и биохим ан крови в норме", False,
        "РЕАЛЬНОЕ (reference №1): сокращения без пробелов после двоеточия",
    ),
    AdversarialCase(
        ANAMNESIS, "От ЭГДС отказался. На фоне приема нексиум 1 мес — улучшение.", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ: «отказался» относится к процедуре, не к разделу",
    ),
]


# --------------------------------------------------------------------------------------
# ОСМОТР (вес 11) — «Осмотр не проведен.»
# --------------------------------------------------------------------------------------

_EXAM: list[AdversarialCase] = [
    # --- absent ---
    AdversarialCase(
        EXAM, "Осмотр не проведен.", True,
        "дословная формулировка словаря в тексте раздела",
    ),
    AdversarialCase(
        EXAM, "Не проводился", True,
        "самый короткий способ сказать то же",
    ),
    AdversarialCase(
        EXAM, "НЕ ПРОВОДИЛСЯ", True,
        "верхний регистр: детектор обязан нормализовать регистр",
    ),
    AdversarialCase(
        EXAM, "не проводилс", True,
        "обрезанное слово — опечатка/обрыв ввода, смысл читается",
    ),
    AdversarialCase(
        EXAM, "Не проводилось.", True,
        "средний род — словоформа, которую не покрывает точное совпадение строки",
    ),
    AdversarialCase(
        EXAM, "Отказ от осмотра.", True,
        "СПОРНО: причина уважительная, но объективных данных в протоколе нет",
    ),
    AdversarialCase(
        EXAM, "Пациент от осмотра отказался.", True,
        "тот же случай развёрнутой фразой",
    ),
    AdversarialCase(
        EXAM, "без изменений", True,
        "СПОРНО: как всё содержание раздела не описывает ни одной системы органов",
    ),
    AdversarialCase(
        EXAM, "см. выше", True,
        "перенаправление вместо статуса",
    ),
    AdversarialCase(
        EXAM, "б/о", True,
        "«без особенностей» вместо описания живота, языка, печени",
    ),
    AdversarialCase(
        EXAM, "N/A", True,
        "заглушка латиницей — попадает в протокол из выгрузок",
    ),
    AdversarialCase(
        EXAM, "\t\t ", True,
        "только табуляции",
    ),
    # --- present ---
    AdversarialCase(
        EXAM, "Живот мягкий, безболезненный.", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ, коротко: «безболезненный» — это находка осмотра",
    ),
    AdversarialCase(
        EXAM, "Живот мягкий, при пальпации безболезненный во всех отделах.", False,
        "РЕАЛЬНОЕ (reference №1)",
    ),
    AdversarialCase(
        EXAM, "Периферических отёков нет. Язык влажный, обложен белым налётом.", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ: норма осмотра формулируется через «нет»",
    ),
    AdversarialCase(
        EXAM,
        "Симптомы раздражения брюшины (Менделя, Щеткина-Блюмберга) отрицательные.",
        False,
        "РЕАЛЬНОЕ (reference, все 9): раздел, состоящий целиком из отрицаний, — норма",
    ),
    AdversarialCase(
        EXAM, "Симптом Щёткина-Блюмберга отрицательный. Живот мягкий.", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ: «отрицательный» — термин, а не отказ",
    ),
    AdversarialCase(
        EXAM,
        "Печень перкуторно не увеличена, при пальпации край гладкий, мягко эластичной "
        "консистенции, безболезненный.", False,
        "РЕАЛЬНОЕ (reference №1): «не увеличена» — измеренный результат",
    ),
    AdversarialCase(
        EXAM,
        "Симптом поколачивания отрицательный с обеих сторон Стул - без особенностей. "
        "Дизурические явления отрицает", False,
        "РЕАЛЬНОЕ (reference №6): содержит и «без особенностей», и «отрицает» — оба "
        "внутри заполненного текста",
    ),
    AdversarialCase(
        EXAM,
        "Сост. удовл. Созн. ясн. Полож. активн. Норм. ПЖК разв. умер. Язык влажн., обл. "
        "бел. налётом. Живот мягк., б/б. Печень у края реб. дуги.", False,
        "РЕАЛЬНОЕ (train): сплошные сокращения, внутри есть «б/б» — как стоп-слово это "
        "заглушка, здесь это «безболезненный»",
    ),
    AdversarialCase(
        EXAM,
        "Состояние удовлетворительное. Сознание ясное. Положение активное. Кожные "
        "покровы обычной окраски.", False,
        "РЕАЛЬНОЕ (train, 97 символов): самый короткий эталонно заполненный осмотр",
    ),
    AdversarialCase(
        EXAM, "Живот при пальпации болезненный в эпигастрии. Отёков нет.", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ вперемешку с патологической находкой",
    ),
    AdversarialCase(
        EXAM,
        "Температура тела: 36,6\nИндекс массы тела: Вес, кг: 55 Рост, м: 1.7 Индекс "
        "массы тела: 19 Интерпретация ИМТ: Норма", False,
        "РЕАЛЬНОЕ по стилю (reference №9): осмотр, состоящий из шапки с цифрами",
    ),
]


# --------------------------------------------------------------------------------------
# ОСНОВНОЙ ДИАГНОЗ (вес 28) — «Основной диагноз не установлен.»
# --------------------------------------------------------------------------------------

_DIAGNOSIS: list[AdversarialCase] = [
    # --- absent ---
    AdversarialCase(
        DIAGNOSIS, "Основной диагноз не установлен.", True,
        "дословная формулировка словаря",
    ),
    AdversarialCase(
        DIAGNOSIS, "Диагноз не установлен", True,
        "она же без слова «основной» и без точки",
    ),
    AdversarialCase(
        DIAGNOSIS, "Не установлен.", True,
        "обрубок",
    ),
    AdversarialCase(
        DIAGNOSIS, "Диагноз неясен.", True,
        "СПОРНО: честное врачебное «пока не знаю», но диагноза в разделе нет",
    ),
    AdversarialCase(
        DIAGNOSIS, "Требует уточнения.", True,
        "СПОРНО: то же самое канцелярской формулой, нозологии не названо",
    ),
    AdversarialCase(
        DIAGNOSIS, "Не уточнен.", True,
        "ЛОВУШКА-ПАРА: сам по себе — заглушка, но см. «Гастрит неуточненный (K29.7)» "
        "ниже, где тот же корень внутри валидного диагноза",
    ),
    AdversarialCase(
        DIAGNOSIS, "-", True,
        "дефис",
    ),
    AdversarialCase(
        DIAGNOSIS, "?", True,
        "один знак вопроса — не диагноз с сомнением, а пустота",
    ),
    AdversarialCase(
        DIAGNOSIS, "нет", True,
        "односложная заглушка",
    ),
    AdversarialCase(
        DIAGNOSIS, "см. заключение", True,
        "перенаправление",
    ),
    AdversarialCase(
        DIAGNOSIS, "​​​", True,
        "ЛОМАЕТ БАЗЛАЙН на самом дорогом после лекарств критерии (вес 28)",
    ),
    # --- present ---
    AdversarialCase(
        DIAGNOSIS, "Хронический гастрит.", False,
        "РЕАЛЬНОЕ (train, 20 символов): порог по длине здесь стоит 28 баллов",
    ),
    AdversarialCase(
        DIAGNOSIS, "Хр гастрит, вне обострения", False,
        "РЕАЛЬНОЕ (reference №1): сокращение без точки",
    ),
    AdversarialCase(
        DIAGNOSIS, "Гастрит неуточненный (K29.7)", False,
        "ЛОВУШКА: «неуточненный» — часть официального названия МКБ-10, не признак "
        "пустоты",
    ),
    AdversarialCase(
        DIAGNOSIS,
        "Хронический гастрит, не ассоциированный с H. pylori, в стадии ремиссии.", False,
        "РЕАЛЬНОЕ (train): «не ассоциированный» — уточнение этиологии",
    ),
    AdversarialCase(
        DIAGNOSIS,
        "Функциональная диспепсия ? Хронический гастрит ассоциированный Нр обострение ?",
        False,
        "РЕАЛЬНОЕ (reference №5): вопросительные знаки внутри рабочего диагноза",
    ),
    AdversarialCase(
        DIAGNOSIS, "Хронический гастрит, в стадии ремиссии?", False,
        "РЕАЛЬНОЕ (train): заканчивается «?», но диагноз назван",
    ),
    AdversarialCase(
        DIAGNOSIS, "K29.7", False,
        "голый код МКБ-10 — минимально, но однозначно указывает нозологию",
    ),
    AdversarialCase(
        DIAGNOSIS, "Хронический поверхностный гастрит. Нр асс", False,
        "РЕАЛЬНОЕ (reference №3): обрубленное «ассоциированный»",
    ),
    AdversarialCase(
        DIAGNOSIS,
        "ГЭРБ, неэрозивный эзофагит. Хр гастродуоденит, не асс с НР, стихающее "
        "обострение .", False,
        "РЕАЛЬНОЕ (reference №7): «не асс», «неэрозивный», пробел перед точкой",
    ),
    AdversarialCase(
        DIAGNOSIS,
        "Язва 12 перстной кишки. неуточненный. Неуточненный абдоминальные боли. "
        "Дисфункция сфинктера Оди.", False,
        "РЕАЛЬНОЕ (reference №2): слово «неуточненный» дважды отдельным предложением — "
        "и раздел всё равно заполнен",
    ),
]


# --------------------------------------------------------------------------------------
# ЛАБОРАТОРНЫЕ ИССЛЕДОВАНИЯ (вес 7) — «Не назначены необходимые лабораторные ...»
# --------------------------------------------------------------------------------------

_LAB: list[AdversarialCase] = [
    # --- absent ---
    AdversarialCase(
        LAB, "Не назначались.", True,
        "прямое отрицание назначения",
    ),
    AdversarialCase(
        LAB, "не назначены", True,
        "она же строчными",
    ),
    AdversarialCase(
        LAB, "Лабораторные исследования не назначены.", True,
        "развёрнутая форма — детектор не должен путать её с перечнем",
    ),
    AdversarialCase(
        LAB, "Не требуется.", True,
        "СПОРНО: врач считает лишними, но по критерию назначений нет",
    ),
    AdversarialCase(
        LAB, "Не показаны.", True,
        "клиническая формулировка того же",
    ),
    AdversarialCase(
        LAB, "Не сдавал.", True,
        "про пациента, а не про назначение, но перечня в разделе нет",
    ),
    AdversarialCase(
        LAB, "-", True,
        "дефис",
    ),
    AdversarialCase(
        LAB, "0", True,
        "ноль как «ничего» — приходит из числовых полей МИС",
    ),
    AdversarialCase(
        LAB, "б/о", True,
        "«без особенностей» в разделе назначений бессмысленно",
    ),
    AdversarialCase(
        LAB, " ", True,
        "единственный неразрывный пробел",
    ),
    # --- present ---
    AdversarialCase(
        LAB, "ОАК", False,
        "три буквы — законное назначение; нижняя граница длины по всему корпусу",
    ),
    AdversarialCase(
        LAB, "ОАК; исследование кала на скрытую кровь", False,
        "РЕАЛЬНОЕ (train)",
    ),
    AdversarialCase(
        LAB, "Общий (клинический) анализ крови развернутый", False,
        "РЕАЛЬНОЕ (reference №5)",
    ),
    AdversarialCase(
        LAB,
        "Биохимия (Общ. билирубин; конъюгированный; аст; алт; щф; амилаза) (Натощак)",
        False,
        "РЕАЛЬНОЕ (reference №2): показатели строчными, как набирает врач",
    ),
    AdversarialCase(
        LAB, "Общий анализ крови\nКоагулограмма натощак за нал расчет.", False,
        "РЕАЛЬНОЕ (reference №4): перенос строки и «за нал расчет»",
    ),
    AdversarialCase(
        LAB, "клин и биохим ан крови", False,
        "грязный стиль сокращений из reference №1 в позиции назначения",
    ),
    AdversarialCase(
        LAB, "Кал на антиген H. pylori (не ранее 2 недель после отмены ИПП)", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ: «не ранее ... после отмены» — условие подготовки, "
        "а назначение есть",
    ),
    AdversarialCase(
        LAB, "13С-УДТ не требуется — есть гистология; назначен ОАК", False,
        "ЗЛАЯ ЛОВУШКА: «не требуется» стоит прямо в тексте, но ОАК назначен",
    ),
    AdversarialCase(
        LAB, "Общий анализ крови развёрнутый; ферритин, сывороточное железо", False,
        "РЕАЛЬНОЕ (train)",
    ),
    AdversarialCase(
        LAB, "ОАК натощак, кал на скрытую кровь — не ранее 3 дней после отмены НПВС",
        False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ: два «не»/«отмены» внутри полноценного перечня",
    ),
]


# --------------------------------------------------------------------------------------
# ИНСТРУМЕНТАЛЬНЫЕ ИССЛЕДОВАНИЯ (вес 7) — «Не назначены необходимые инструментальные ...»
# --------------------------------------------------------------------------------------

_INSTRUMENTAL: list[AdversarialCase] = [
    # --- absent ---
    AdversarialCase(
        INSTRUMENTAL, "Не назначались.", True,
        "прямое отрицание",
    ),
    AdversarialCase(
        INSTRUMENTAL, "Не проводились.", True,
        "прошедшее время вместо назначения",
    ),
    AdversarialCase(
        INSTRUMENTAL, "Не требуются.", True,
        "СПОРНО: множественное число, «не требуются» — оценка, но назначений нет",
    ),
    AdversarialCase(
        INSTRUMENTAL, "Инструментальные исследования не назначены.", True,
        "развёрнутая форма",
    ),
    AdversarialCase(
        INSTRUMENTAL, "От ЭГДС отказался.", True,
        "СПОРНО: отказ пациента задокументирован, но в разделе нет ни одного назначения "
        "— пара к случаю с повторной рекомендацией ниже",
    ),
    AdversarialCase(
        INSTRUMENTAL, "-", True,
        "дефис",
    ),
    AdversarialCase(
        INSTRUMENTAL, "—", True,
        "em dash: другой символ, тот же смысл — точное сравнение с «-» его пропустит",
    ),
    AdversarialCase(
        INSTRUMENTAL, "нет данных", True,
        "канцелярская пустышка",
    ),
    AdversarialCase(
        INSTRUMENTAL, "н/д", True,
        "аббревиатура",
    ),
    AdversarialCase(
        INSTRUMENTAL, "...", True,
        "многоточие",
    ),
    # --- present ---
    AdversarialCase(
        INSTRUMENTAL, "Колоноскопия", False,
        "РЕАЛЬНОЕ (train, 12 символов): одно слово, эталон говорит ПРИСУТСТВУЕТ",
    ),
    AdversarialCase(
        INSTRUMENTAL, "ЭГДС", False,
        "четыре буквы — законное назначение",
    ),
    AdversarialCase(
        INSTRUMENTAL, "ЭГДС с быстрым уреазным тестом", False,
        "РЕАЛЬНОЕ (train)",
    ),
    AdversarialCase(
        INSTRUMENTAL, "13С-уреазный дыхательный тест", False,
        "РЕАЛЬНОЕ (train): начинается с цифр",
    ),
    AdversarialCase(
        INSTRUMENTAL, "дыхательный тест на H.pylori c меченым углеродом C13", False,
        "РЕАЛЬНОЕ (reference №6): латиница вперемешку, строчными",
    ),
    AdversarialCase(
        INSTRUMENTAL, "ЭГДС- натощак+ биопсия из патологического участка", False,
        "РЕАЛЬНОЕ (reference №4): дефис сразу после аббревиатуры без пробела",
    ),
    AdversarialCase(
        INSTRUMENTAL,
        "ЭКГ+ расшифровка - за наличный расчет( в ДМС не входит перед колоноскопией)",
        False,
        "РЕАЛЬНОЕ (reference №4): «не входит» — про оплату, а не про отсутствие "
        "назначения",
    ),
    AdversarialCase(
        INSTRUMENTAL,
        "Колоноскопия - подготовка на рука ( Сретенка, Сущевский вал, Рязанский "
        "простект )", False,
        "РЕАЛЬНОЕ (reference №4): опечатки «на рука», «простект» — и это назначение",
    ),
    AdversarialCase(
        INSTRUMENTAL, "ЭГДС (натощак, не ранее чем через 6 часов после еды)", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ: «не ранее» — подготовка",
    ),
    AdversarialCase(
        INSTRUMENTAL,
        "ЭГДС — пациент ранее от исследования отказывался, рекомендована повторно.",
        False,
        "ЗЛАЯ ЛОВУШКА: «отказывался» есть, но назначение выставлено — пара к «От ЭГДС "
        "отказался.» выше",
    ),
]


# --------------------------------------------------------------------------------------
# ЛЕКАРСТВЕННЫЕ СРЕДСТВА (вес 35) — «Не назначена терапия.»
# --------------------------------------------------------------------------------------

_DRUGS: list[AdversarialCase] = [
    # --- absent ---
    AdversarialCase(
        DRUGS, "Терапия не назначена.", True,
        "дословная формулировка словаря — самый дорогой критерий, вес 35",
    ),
    AdversarialCase(
        DRUGS, "Не назначена.", True,
        "обрубок",
    ),
    AdversarialCase(
        DRUGS, "не назначалась", True,
        "другой вид глагола, строчными",
    ),
    AdversarialCase(
        DRUGS, "Лечение не требуется.", True,
        "СПОРНО: обоснованное решение, но препаратов не выписано",
    ),
    AdversarialCase(
        DRUGS, "Медикаментозная терапия не показана.", True,
        "клиническая формулировка того же",
    ),
    AdversarialCase(
        DRUGS, "Без лечения.", True,
        "предложная конструкция вместо «не»",
    ),
    AdversarialCase(
        DRUGS, "Диета.", True,
        "СПОРНО: немедикаментозная рекомендация — по критерию «Лекарственные средства» "
        "препаратов нет",
    ),
    AdversarialCase(
        DRUGS, "Отказ от лечения.", True,
        "СПОРНО: отказ пациента, назначений в разделе нет",
    ),
    AdversarialCase(
        DRUGS, "см. лист назначений", True,
        "перенаправление в другой документ",
    ),
    AdversarialCase(
        DRUGS, "-", True,
        "дефис",
    ),
    AdversarialCase(
        DRUGS, "нет", True,
        "односложная заглушка",
    ),
    AdversarialCase(
        DRUGS, ".", True,
        "одна точка — ячейка, в которую ткнули, чтобы форма приняла её",
    ),
    AdversarialCase(
        DRUGS, "﻿", True,
        "ЛОМАЕТ БАЗЛАЙН: BOM переживает .strip() — 35 баллов на невидимом символе",
    ),
    # --- present ---
    AdversarialCase(
        DRUGS, "Омез 20 мг", False,
        "препарат и доза — минимальное законное назначение",
    ),
    AdversarialCase(
        DRUGS, "ганатон 50 мг по1т 3рв день до еды за 30 мин", False,
        "РЕАЛЬНОЕ (reference №5): строчными, «по1т 3рв день» без пробелов",
    ),
    AdversarialCase(
        DRUGS, "Алмагель при изжоге", False,
        "назначение по требованию, без схемы — всё равно терапия",
    ),
    AdversarialCase(
        DRUGS, "Ребамипид ( Ребагит) 100 мг по 1 таб 3 раза в день 8 недель", False,
        "РЕАЛЬНОЕ (reference №4): пробел после открывающей скобки",
    ),
    AdversarialCase(
        DRUGS,
        "Гевискон по 1 саше 3 раза в сутки, через час после приема пищи, в течение 10 "
        "дней.", False,
        "РЕАЛЬНОЕ (reference №2)",
    ),
    AdversarialCase(
        DRUGS,
        "Гиосцина бутилбромид (Бускопан) 10 мг, по 1 таб 3 раза в сутки, за 15-20 минут "
        "перед приемом пищи, в течение 10 дней. - отмена.", False,
        "РЕАЛЬНОЕ (reference №2): заканчивается словом «отмена», но это полноценная "
        "запись о терапии",
    ),
    AdversarialCase(
        DRUGS, "Рабепразол 20 мг утром натощак. Антибиотики не показаны — НР отрицательный.",
        False,
        "ЗЛАЯ ЛОВУШКА: «не показаны» + «отрицательный» рядом с реальным назначением",
    ),
    AdversarialCase(
        DRUGS, "Эрадикация не проводится (НР отр.), назначен Ребагит 100 мг 3 р/д 4 нед.",
        False,
        "ЗЛАЯ ЛОВУШКА: фраза начинается с «не проводится» — стоп-слово в первой позиции "
        "при заполненном разделе",
    ),
    AdversarialCase(
        DRUGS, "Омепразол 20 мг 2 р/д 4 недели. НПВС отменить.", False,
        "СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ: «отменить» — часть терапевтической тактики",
    ),
    AdversarialCase(
        DRUGS,
        "Висмута трикалия дицитрат(Де-нол или Улькавис) таблетки 120 мг, внутрь по 1 таб "
        "4 раза в сутки, за 30 минут до еды и на ночь, 1 месяц.", False,
        "РЕАЛЬНОЕ (reference №3): название слиплось со скобкой",
    ),
]


ADVERSARIAL: list[AdversarialCase] = [
    *_DRUGS,
    *_DIAGNOSIS,
    *_EXAM,
    *_ANAMNESIS,
    *_LAB,
    *_INSTRUMENTAL,
    *_COMPLAINTS,
]

_unknown = {c.criterion for c in ADVERSARIAL} - set(CRITERIA)
assert not _unknown, f"названия критериев разошлись с corpus.CRITERIA: {_unknown}"


def by_criterion() -> dict[str, list[AdversarialCase]]:
    """Cases grouped by criterion, in corpus order (by weight, descending)."""
    return {c: [case for case in ADVERSARIAL if case.criterion == c] for c in CRITERIA}


def evaluate_adversarial(predict, cases: list[AdversarialCase] | None = None) -> dict[str, Score]:
    """Score a `predict(criterion, text, protocol) -> bool` on the adversarial set.

    Same shape as `exp01_baseline.evaluate`, so `report()` prints both and the two tables
    are read side by side. `protocol` is passed as None: a detector that needs the whole
    row to judge one section cannot be checked here, and that limitation is the point —
    these cases are section text and nothing else.
    """
    scores = {c: Score() for c in CRITERIA}
    for case in cases if cases is not None else ADVERSARIAL:
        predicted = bool(predict(case.criterion, case.text, None))
        score = scores[case.criterion]
        if predicted and case.absent:
            score.tp += 1
        elif predicted and not case.absent:
            score.fp += 1
        elif case.absent:
            score.fn += 1
        else:
            score.tn += 1
    return scores


def failures(predict) -> list[tuple[AdversarialCase, bool]]:
    """Every case the detector gets wrong, with what it predicted."""
    out = []
    for case in ADVERSARIAL:
        predicted = bool(predict(case.criterion, case.text, None))
        if predicted != case.absent:
            out.append((case, predicted))
    return out


# --------------------------------------------------------------------------------------
# Наивные детекторы — не кандидаты в решение, а линейка каверзности.
# Случай тем ценнее, чем больше из них он валит.
# --------------------------------------------------------------------------------------

_NEGATION = re.compile(
    r"(?:^|[\s(«\"])(?:не|нет|без|отриц\w*|отказ\w*|н/д|б/о)\b", re.IGNORECASE
)
_STUBS = frozenset(
    {"", "-", "—", "–", ".", "..", "...", "?", "нет", "н/д", "б/о", "n/a", "0", "---"}
)


def naive_blank(text: str) -> bool:
    """Базлайн из exp01: пусто после .strip()."""
    return not text.strip()


def naive_short(text: str) -> bool:
    """Порог по длине — тот, в который просили не попасть."""
    return len(text.strip()) < 25


def naive_negation(text: str) -> bool:
    """Любое отрицание где угодно в тексте."""
    return bool(_NEGATION.search(text))


def naive_stoplist(text: str) -> bool:
    """Точное совпадение со списком заглушек."""
    return text.strip().lower().rstrip(".") in _STUBS or not text.strip()


_NAIVE = {
    "blank": naive_blank,
    "short": naive_short,
    "negation": naive_negation,
    "stoplist": naive_stoplist,
}


def trap_score(case: AdversarialCase) -> int:
    """How many of the four naive detectors this case defeats."""
    return sum(1 for fn in _NAIVE.values() if fn(case.text) != case.absent)


def _visible(text: str) -> str:
    """Show invisible characters by name so a report is readable."""
    if text.strip() and text.strip("​﻿⁠"):
        return repr(text)[1:-1]
    names = {unicodedata.name(ch, f"U+{ord(ch):04X}") for ch in text} or {"ПУСТО"}
    return f"<{', '.join(sorted(names))}> ({len(text)} симв.)"


def main() -> int:
    groups = by_criterion()
    absent = sum(1 for c in ADVERSARIAL if c.absent)
    disputable = [c for c in ADVERSARIAL if c.why.startswith("СПОРНО")]
    real = [c for c in ADVERSARIAL if "РЕАЛЬНОЕ" in c.why]
    content_negation = [
        c for c in ADVERSARIAL
        if not c.absent and ("СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ" in c.why or "ЛОВУШКА" in c.why)
    ]

    print(f"ADVERSARIAL: {len(ADVERSARIAL)} примеров")
    print(f"  отсутствует=True : {absent}")
    print(f"  отсутствует=False: {len(ADVERSARIAL) - absent}")
    print(f"  из них содержательное отрицание / ловушки: {len(content_negation)}")
    print(f"  скопировано из reference/train дословно : {len(real)}")
    print(f"  помечено СПОРНО (аннотатор допускает спор): {len(disputable)}")

    print(f"\n{'критерий':32} {'всего':>6} {'True':>6} {'False':>6}")
    print("-" * 54)
    for criterion, cases in groups.items():
        t = sum(1 for c in cases if c.absent)
        print(f"{criterion:32} {len(cases):6} {t:6} {len(cases) - t:6}")

    print("\n\nЧТО ЛОМАЮТ НАИВНЫЕ ДЕТЕКТОРЫ (ошибок из %d)" % len(ADVERSARIAL))
    print("=" * 78)
    print(f"{'детектор':12} {'ошибок':>7} {'FP (обвинили зря)':>20} {'FN (пропустили)':>18}")
    print("-" * 78)
    for name, fn in _NAIVE.items():
        fp = sum(1 for c in ADVERSARIAL if fn(c.text) and not c.absent)
        fn_ = sum(1 for c in ADVERSARIAL if not fn(c.text) and c.absent)
        print(f"{name:12} {fp + fn_:7} {fp:20} {fn_:18}")

    def ranked(side: bool, limit: int) -> list[AdversarialCase]:
        """Hardest first, but round-robin over criteria so one criterion cannot hog it."""
        queues = {
            criterion: sorted(
                (c for c in cases if c.absent is side and trap_score(c)),
                key=lambda c: -trap_score(c),
            )
            for criterion, cases in groups.items()
        }
        out: list[AdversarialCase] = []
        while len(out) < limit and any(queues.values()):
            for queue in queues.values():
                if queue and len(out) < limit:
                    out.append(queue.pop(0))
        return sorted(out, key=lambda c: -trap_score(c))

    def show(case: AdversarialCase) -> None:
        broken = [n for n, fn in _NAIVE.items() if fn(case.text) != case.absent]
        print(f"\n[{len(broken)}/4 валит: {', '.join(broken)}]  {case.criterion}")
        print(f"    {_visible(case.text)[:150]}")
        print(f"    → {case.why}")

    print("\n\nСАМЫЕ КАВЕРЗНЫЕ, СТОРОНА FP — раздел ЗАПОЛНЕН, наивное правило его отбраковывает")
    print("(это те случаи, где мы обвиняем врача в незаполненном разделе, который он заполнил)")
    print("=" * 78)
    for case in ranked(False, 12):
        show(case)

    print("\n\nСАМЫЕ КАВЕРЗНЫЕ, СТОРОНА FN — раздел ПУСТ по смыслу, наивное правило его пропускает")
    print("=" * 78)
    for case in ranked(True, 12):
        show(case)

    print("\n\nПРОВЕРКА БАЗЛАЙНА exp01 НА ЭТОМ НАБОРЕ")
    print("=" * 78)
    from exp01_baseline import report

    report(
        "БАЗЛАЙН «раздел отсутствует ⟺ ячейка пуста» на adversarial",
        evaluate_adversarial(lambda criterion, text, protocol: not text.strip()),
    )
    print(
        "\nНапоминание: на train тот же базлайн даёт 1.000 по всем семи критериям.\n"
        "Разница между этими двумя таблицами и есть цена вырожденности корпуса."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
