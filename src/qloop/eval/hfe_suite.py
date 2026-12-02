"""Open HFE-style 4-Variant Reliability Floor Suite (`hfe_floor_eval`) & Disjoint RL Family Generator.

Honest scientific distinction:
  * Official Google DeepMind Humanity's First Exam (`hfe_text` / `hfe`) is hosted on Kaggle Benchmarks
    (`kaggle:deepmind/humanitys-first-exam`) and loaded exclusively via `QLOOP_HFE_PATH`.
  * This module provides `hfe_floor_eval` (`builtin:hfe_floor_eval`), an open, self-contained
    80-prompt (20 foundational text capabilities x 4 strict variations per family) offline reliability-floor
    benchmark scored with strict `family_pass_4`, PLUS a strictly disjoint procedural RL family generator
    (`generate_hfe_consistency_families`) with enforced zero exact and zero 13-gram overlap against
    `HFE_FLOOR_EVAL_ITEMS`, and `compute_family_consistency_advantages` for HFE `family_pass^4` RL shaping.
"""
from __future__ import annotations

import datetime
import random
from collections.abc import Mapping, Sequence
from typing import Any

from qloop.data.decontam import Decontaminator, normalize_words

# ============================================================================ Held-Out 80-Prompt Reliability Floor


def _item(
    capability: str,
    variant_id: int,
    question: str,
    answer: str,
    answer_type: str,
) -> dict[str, Any]:
    return {
        "id": f"hfe_floor_{capability}_v{variant_id}",
        "family_id": f"hfe_floor_{capability}",
        "variant_id": int(variant_id),
        "capability": capability,
        "question": question,
        "answer": answer,
        "answer_type": answer_type,
        "has_image": False,
    }


HFE_FLOOR_EVAL_ITEMS: tuple[dict[str, Any], ...] = (
    # 1. char_counting
    _item(
        "char_counting",
        0,
        'How many times does the letter "r" appear in the word "strawberry"?',
        "3",
        "integer",
    ),
    _item(
        "char_counting",
        1,
        'Count the occurrences of the letter "s" (case-insensitive) in the word "Mississippi".',
        "4",
        "integer",
    ),
    _item(
        "char_counting",
        2,
        'In the string "banana-cabana", how many times does the letter "a" appear?',
        "6",
        "integer",
    ),
    _item(
        "char_counting",
        3,
        'How many digits equal to "7" appear in the number 70771747?',
        "5",
        "integer",
    ),
    # 2. list_counting
    _item(
        "list_counting",
        0,
        "How many items are in the following list: [oak, pine, maple, birch, cedar, willow, elm]?",
        "7",
        "integer",
    ),
    _item(
        "list_counting",
        1,
        "Count how many distinct colors appear in this list: red, blue, red, green, blue, yellow, red.",
        "4",
        "integer",
    ),
    _item(
        "list_counting",
        2,
        "In the list [12, 7, 19, 4, 25, 8, 11, 30], how many numbers are strictly greater than 10?",
        "5",
        "integer",
    ),
    _item(
        "list_counting",
        3,
        'How many words in this list start with the letter "p" (case-insensitive): '
        "Pear, apple, Plum, peach, Grape, mango, Papaya?",
        "4",
        "integer",
    ),
    # 3. arith_sanity
    _item(
        "arith_sanity",
        0,
        "Evaluate the expression using standard order of operations: 8 + 6 * 4 - 10 / 2.",
        "27",
        "integer",
    ),
    _item(
        "arith_sanity",
        1,
        "Compute (15 - 7) * (9 + 3) - 16.",
        "80",
        "integer",
    ),
    _item(
        "arith_sanity",
        2,
        "A baker makes 4 trays of 12 muffins each and sells 19 muffins. How many muffins remain?",
        "29",
        "integer",
    ),
    _item(
        "arith_sanity",
        3,
        "Evaluate 144 / 12 + 7 * 9 - 25.",
        "50",
        "integer",
    ),
    # 4. unit_conversion
    _item(
        "unit_conversion",
        0,
        "Convert 3.5 kilometers into meters. Give only the number.",
        "3500",
        "numeric",
    ),
    _item(
        "unit_conversion",
        1,
        "How many minutes are in 2 hours and 45 minutes? Give only the number.",
        "165",
        "numeric",
    ),
    _item(
        "unit_conversion",
        2,
        "Convert 2.25 kilograms to grams. Give only the number.",
        "2250",
        "numeric",
    ),
    _item(
        "unit_conversion",
        3,
        "Convert 25 degrees Celsius to degrees Fahrenheit using F = C * 9/5 + 32. Give only the number.",
        "77",
        "numeric",
    ),
    # 5. calendar_dates
    _item(
        "calendar_dates",
        0,
        "If March 1 is a Monday, what day of the week is March 18 of the same year?",
        "Thursday",
        "exact",
    ),
    _item(
        "calendar_dates",
        1,
        "How many days are in February during the leap year 2024?",
        "29",
        "integer",
    ),
    _item(
        "calendar_dates",
        2,
        "How many days elapse from April 10 to April 29 of the same year?",
        "19",
        "integer",
    ),
    _item(
        "calendar_dates",
        3,
        "If Friday is day 1 of a 10-day sprint, what day of the week is day 10?",
        "Sunday",
        "exact",
    ),
    # 6. ordinal_spatial
    _item(
        "ordinal_spatial",
        0,
        "Five books stand in a row from left to right: Atlas, Beacon, Cipher, Dune, Echo. "
        "Which book is immediately to the left of Dune?",
        "Cipher",
        "exact",
    ),
    _item(
        "ordinal_spatial",
        1,
        "In a 4-floor building (floor 1 at bottom, floor 4 at top), Mia lives above Noah, "
        "Leo lives on floor 1, and Cora lives above Mia. Who lives on floor 3?",
        "Mia",
        "exact",
    ),
    _item(
        "ordinal_spatial",
        2,
        "In a 4-runner race, Ken finished ahead of Sam, Tara finished behind Sam, "
        "and Uma finished ahead of Ken. Who finished in third place?",
        "Sam",
        "exact",
    ),
    _item(
        "ordinal_spatial",
        3,
        "Four mugs stand left to right: Red is at the far left, Green is immediately right of Red, "
        "Blue is at the far right, and Yellow is between Green and Blue. Which mug is second from the right?",
        "Yellow",
        "exact",
    ),
    # 7. negation_exclusion
    _item(
        "negation_exclusion",
        0,
        "From the integers 1, 2, 3, 4, 5, 6, 7, 8, 9, how many are NOT multiples of 3?",
        "6",
        "integer",
    ),
    _item(
        "negation_exclusion",
        1,
        "A basket contains apple, carrot, banana, spinach, and grape. "
        "How many items remain if you exclude all fruits (apple, banana, grape)?",
        "2",
        "integer",
    ),
    _item(
        "negation_exclusion",
        2,
        "Among the animals [dolphin, eagle, shark, whale, salmon], every animal except one lives in water. "
        "Which animal is NOT aquatic?",
        "eagle",
        "exact",
    ),
    _item(
        "negation_exclusion",
        3,
        "From the letters [A, E, I, B, O, U, C], how many letters are NOT vowels (A, E, I, O, U)?",
        "2",
        "integer",
    ),
    # 8. commonsense_physics
    _item(
        "commonsense_physics",
        0,
        "You want to get your car washed at a car wash located 50 meters from your house. "
        "Should you walk there or drive there? Reply with 'walk' or 'drive'.",
        "drive",
        "exact",
    ),
    _item(
        "commonsense_physics",
        1,
        "If it takes 3 hours to dry 1 wet shirt on a sunny outdoor clothesline, how many hours does it take "
        "to dry 5 wet shirts hung side by side at the same time?",
        "3",
        "integer",
    ),
    _item(
        "commonsense_physics",
        2,
        "You pour 200 mL of water from a tall narrow glass into a wide shallow bowl without spilling a drop. "
        "How many milliliters of water are in the bowl?",
        "200",
        "integer",
    ),
    _item(
        "commonsense_physics",
        3,
        "Which weighs more: one kilogram of iron bricks or one kilogram of goose feathers? "
        "Reply with 'iron', 'feathers', or 'equal'.",
        "equal",
        "exact",
    ),
    # 9. string_ops
    _item(
        "string_ops",
        0,
        'Reverse the letters of the word "planet" and output the resulting string.',
        "tenalp",
        "exact",
    ),
    _item(
        "string_ops",
        1,
        'What is the 4th character (1-indexed) of the string "orchestra"?',
        "h",
        "exact",
    ),
    _item(
        "string_ops",
        2,
        'Form the uppercase acronym from the first letter of each word in "National Aeronautics Space Agency".',
        "NASA",
        "exact",
    ),
    _item(
        "string_ops",
        3,
        'Remove all vowels (a, e, i, o, u) from the lowercase word "mountain" and write the remaining letters.',
        "mntn",
        "exact",
    ),
    # 10. table_lookup
    _item(
        "table_lookup",
        0,
        "Given the table:\nCity | Rainfall_mm\nOslo | 64\nLima | 12\nBergen | 195\nCairo | 5\n"
        "Which city has the highest rainfall?",
        "Bergen",
        "exact",
    ),
    _item(
        "table_lookup",
        1,
        "Given the table:\nItem | Qty | UnitPrice\nPen | 4 | 2\nBook | 3 | 10\nMug | 2 | 7\n"
        "What is the total cost (sum of Qty * UnitPrice across all rows)?",
        "52",
        "integer",
    ),
    _item(
        "table_lookup",
        2,
        "Given the table:\nServer | Latency_ms\nAlpha | 42\nBeta | 19\nGamma | 31\nDelta | 27\n"
        "Which server has the lowest latency?",
        "Beta",
        "exact",
    ),
    _item(
        "table_lookup",
        3,
        "Given the table:\nMonth | Units\nJan | 18\nFeb | 22\nMar | 15\nApr | 25\n"
        "What is the sum of Units for Jan and Apr?",
        "43",
        "integer",
    ),
    # 11. syllogism_logic
    _item(
        "syllogism_logic",
        0,
        "All roses are flowers. All flowers are plants. Does it logically follow that all roses are plants? "
        "Reply yes or no.",
        "yes",
        "boolean",
    ),
    _item(
        "syllogism_logic",
        1,
        "All penguins are birds. No birds are reptiles. Does it logically follow that some penguins are reptiles? "
        "Reply yes or no.",
        "no",
        "boolean",
    ),
    _item(
        "syllogism_logic",
        2,
        "Box A is heavier than Box B, and Box B is heavier than Box C. "
        "Is Box A strictly heavier than Box C? Reply yes or no.",
        "yes",
        "boolean",
    ),
    _item(
        "syllogism_logic",
        3,
        "Some painters are musicians. All musicians are artists. "
        "Does it logically follow that all artists are painters? Reply yes or no.",
        "no",
        "boolean",
    ),
    # 12. bilingual_zh_en_facts
    _item(
        "bilingual_zh_en_facts",
        0,
        "What is the capital city of Japan?",
        "Tokyo",
        "exact",
    ),
    _item(
        "bilingual_zh_en_facts",
        1,
        "中国的首都是哪座城市？请只回答城市中文名。",
        "北京",
        "exact",
    ),
    _item(
        "bilingual_zh_en_facts",
        2,
        "What is the chemical symbol for gold on the periodic table?",
        "Au",
        "exact",
    ),
    _item(
        "bilingual_zh_en_facts",
        3,
        "一年有多少个月？请只回答阿拉伯数字。",
        "12",
        "integer",
    ),
    # 13. format_compliance
    _item(
        "format_compliance",
        0,
        'Output a valid JSON object with a single key "status" whose string value is "ready" '
        "and nothing else on the answer line.",
        '{"status": "ready"}',
        "exact",
    ),
    _item(
        "format_compliance",
        1,
        "Return the three words [zinc, amber, quartz] sorted alphabetically and joined by hyphens with no spaces.",
        "amber-quartz-zinc",
        "exact",
    ),
    _item(
        "format_compliance",
        2,
        'Convert the phrase "sector nine alpha" into the compact uppercase code SECTOR_9_ALPHA.',
        "SECTOR_9_ALPHA",
        "exact",
    ),
    _item(
        "format_compliance",
        3,
        "Format the list [cat, dog, fox] as a pipe-separated string with no spaces (like a|b|c).",
        "cat|dog|fox",
        "exact",
    ),
    # 14. clock_timezone
    _item(
        "clock_timezone",
        0,
        "On a 24-hour clock, what time is 4 hours and 30 minutes after 21:15? Format as HH:MM.",
        "01:45",
        "exact",
    ),
    _item(
        "clock_timezone",
        1,
        "On a 24-hour clock, what time is 3 hours and 20 minutes before 01:10? Format as HH:MM.",
        "21:50",
        "exact",
    ),
    _item(
        "clock_timezone",
        2,
        "If it is 10:00 UTC, what time is it in UTC+8 on a 24-hour clock? Format as HH:MM.",
        "18:00",
        "exact",
    ),
    _item(
        "clock_timezone",
        3,
        "If it is 02:30 UTC, what time is it in UTC-5 on a 24-hour clock? Format as HH:MM.",
        "21:30",
        "exact",
    ),
    # 15. set_operations
    _item(
        "set_operations",
        0,
        "Let A = {1, 3, 5, 7, 9} and B = {2, 3, 5, 8, 9}. How many elements are in the intersection A ∩ B?",
        "3",
        "integer",
    ),
    _item(
        "set_operations",
        1,
        "Let X = {red, blue, green} and Y = {green, yellow, purple}. "
        "How many distinct elements are in the union X ∪ Y?",
        "5",
        "integer",
    ),
    _item(
        "set_operations",
        2,
        "Let P = {10, 20, 30, 40} and Q = {30, 40, 50}. "
        "How many elements are in the symmetric difference (in P or Q, but not both)?",
        "3",
        "integer",
    ),
    _item(
        "set_operations",
        3,
        "Let S = {a, b, c, d, e} and T = {b, d}. How many elements remain in the set difference S \\ T?",
        "3",
        "integer",
    ),
    # 16. state_tracking
    _item(
        "state_tracking",
        0,
        "Jar A has 10 marbles and Jar B has 4 marbles. Move 3 marbles from A to B, then add 2 marbles to A, "
        "then move 1 marble from B to A. How many marbles are in Jar A at the end?",
        "10",
        "integer",
    ),
    _item(
        "state_tracking",
        1,
        "Three cups hold tokens: Left=Coin, Middle=Key, Right=Ring. First swap Left and Right. "
        "Next swap Middle and Right. What token is in the Middle cup now?",
        "Coin",
        "exact",
    ),
    _item(
        "state_tracking",
        2,
        "An elevator starts on floor 2, goes up 6 floors, goes down 3 floors, and goes up 4 floors. "
        "Which floor does it end on?",
        "9",
        "integer",
    ),
    _item(
        "state_tracking",
        3,
        "A wallet starts with $50. You spend $18, receive $12, and spend $9. "
        "How many dollars remain in the wallet?",
        "35",
        "integer",
    ),
    # 17. truth_flip
    _item(
        "truth_flip",
        0,
        'Is the following statement true? "It is NOT the case that 9 is less than 4." Reply yes or no.',
        "yes",
        "boolean",
    ),
    _item(
        "truth_flip",
        1,
        'Given the true rule "If it rains, the sidewalk gets wet" and the fact "The sidewalk is NOT wet", '
        "did it rain? Reply yes or no.",
        "no",
        "boolean",
    ),
    _item(
        "truth_flip",
        2,
        'Is the statement "Every even integer is NOT odd" true? Reply yes or no.',
        "yes",
        "boolean",
    ),
    _item(
        "truth_flip",
        3,
        "If a light switch starts OFF and is toggled 3 times, is the switch OFF at the end? Reply yes or no.",
        "no",
        "boolean",
    ),
    # 18. ratio_percent
    _item(
        "ratio_percent",
        0,
        "A jacket priced at $80 has a 25% discount. What is the sale price in dollars? Give only the number.",
        "60",
        "integer",
    ),
    _item(
        "ratio_percent",
        1,
        "Divide 45 stickers between Alice and Bob in the ratio 2:3. How many stickers does Bob receive?",
        "27",
        "integer",
    ),
    _item(
        "ratio_percent",
        2,
        "What is 15% of 200?",
        "30",
        "integer",
    ),
    _item(
        "ratio_percent",
        3,
        "A recipe uses flour and sugar in a 4:1 ratio. If you use 200 grams of flour, "
        "how many grams of sugar do you need?",
        "50",
        "integer",
    ),
    # 19. code_trace
    _item(
        "code_trace",
        0,
        "What integer does this Python snippet print?\n"
        "```python\n"
        "total = 0\n"
        "for i in range(1, 6):\n"
        "    if i % 2 == 1:\n"
        "        total += i\n"
        "print(total)\n"
        "```",
        "9",
        "integer",
    ),
    _item(
        "code_trace",
        1,
        "What integer does this Python snippet print?\n"
        "```python\n"
        "nums = [2, 5, 8, 1]\n"
        "nums.append(4)\n"
        "nums.pop(1)\n"
        "print(sum(nums))\n"
        "```",
        "15",
        "integer",
    ),
    _item(
        "code_trace",
        2,
        "What integer does this Python snippet print?\n"
        "```python\n"
        "x = 3\n"
        "for _ in range(3):\n"
        "    x = x * 2 - 1\n"
        "print(x)\n"
        "```",
        "17",
        "integer",
    ),
    _item(
        "code_trace",
        3,
        "What integer does this Python snippet print?\n"
        "```python\n"
        'words = ["ant", "bear", "cat", "dog"]\n'
        "print(len([w for w in words if len(w) == 3]))\n"
        "```",
        "3",
        "integer",
    ),
    # 20. false_premise_sanity
    _item(
        "false_premise_sanity",
        0,
        "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left?",
        "9",
        "integer",
    ),
    _item(
        "false_premise_sanity",
        1,
        "In a footrace, you overtake the runner who is currently in 2nd place. "
        "What place are you in now? Reply with an integer (e.g. 1, 2, or 3).",
        "2",
        "integer",
    ),
    _item(
        "false_premise_sanity",
        2,
        "How many months of the year have at least 28 days?",
        "12",
        "integer",
    ),
    _item(
        "false_premise_sanity",
        3,
        "A rooster sits directly on top of a symmetrical barn roof. If it lays an egg, which side does the egg "
        "roll down? Reply 'left', 'right', or 'neither'.",
        "neither",
        "exact",
    ),
)

# ============================================================================ Anti-Contamination Helpers

_EVAL_EXACT_QUESTIONS: frozenset[str] = frozenset(
    " ".join(normalize_words(str(it["question"]))) for it in HFE_FLOOR_EVAL_ITEMS
)


def _build_eval_decontaminator(ngram_n: int = 13) -> Decontaminator:
    dec = Decontaminator(n=ngram_n, short_min_words=6)
    dec.add_texts("hfe_floor_eval", (str(it["question"]) for it in HFE_FLOOR_EVAL_ITEMS))
    return dec


_EVAL_DECONTAM = _build_eval_decontaminator(13)


def check_hfe_eval_overlap(
    items: Sequence[Mapping[str, Any]],
    *,
    ngram_n: int = 13,
) -> dict[str, Any]:
    """Audit exact normalized question overlap and n-gram overlap against `HFE_FLOOR_EVAL_ITEMS`."""
    dec = _EVAL_DECONTAM if ngram_n == 13 else _build_eval_decontaminator(ngram_n)
    exact_hits: list[str] = []
    ngram_hits: list[str] = []
    for idx, it in enumerate(items):
        iid = str(it.get("id", idx))
        q = str(it.get("question") or it.get("prompt") or "")
        norm_q = " ".join(normalize_words(q))
        if norm_q in _EVAL_EXACT_QUESTIONS:
            exact_hits.append(iid)
        hit, _ = dec.is_contaminated(q)
        if hit:
            ngram_hits.append(iid)
    return {
        "n_checked": len(items),
        "exact_overlap_count": len(exact_hits),
        "ngram_overlap_count": len(ngram_hits),
        "exact_overlap_ids": exact_hits,
        "ngram_overlap_ids": ngram_hits,
        "clean": (len(exact_hits) == 0 and len(ngram_hits) == 0),
    }


# ============================================================================ Disjoint RL Family Generators

# Vocabulary pools strictly disjoint from HFE_FLOOR_EVAL_ITEMS.
_RL_WORDS: tuple[str, ...] = (
    "kaleidoscope",
    "archipelago",
    "barometer",
    "chrysalis",
    "dandelion",
    "equinox",
    "flamingo",
    "gondola",
    "halcyon",
    "iguana",
    "jamboree",
    "kestrel",
    "labyrinth",
    "marigold",
    "nautilus",
    "obsidian",
    "pendulum",
    "quicksilver",
    "rhapsody",
    "sapphire",
    "tangerine",
    "umbrella",
    "vermilion",
    "wolverine",
    "xylophone",
    "zephyr",
    "albatross",
    "boulder",
    "cinnabar",
    "driftwood",
    "emerald",
    "falconry",
    "glacier",
    "harbor",
    "ivory",
    "jasper",
    "kumquat",
    "lantern",
    "monolith",
    "nectarine",
)

_RL_NAMES: tuple[str, ...] = (
    "Aiden",
    "Bryn",
    "Caleb",
    "Dalia",
    "Ewan",
    "Freya",
    "Gavin",
    "Hana",
    "Idris",
    "Juno",
    "Kira",
    "Liam",
    "Maren",
    "Nolan",
    "Orla",
    "Priya",
    "Quinn",
    "Rohan",
    "Sora",
    "Tessa",
)

_RL_TAGS: tuple[str, ...] = (
    "cobalt",
    "saffron",
    "indigo",
    "ochre",
    "teal",
    "crimson",
    "bronze",
    "pewter",
    "garnet",
    "topaz",
    "lilac",
    "slate",
    "coral",
    "jade",
    "mauve",
    "umber",
)

_RL_ITEMS: tuple[str, ...] = (
    "compass",
    "prism",
    "scroll",
    "whistle",
    "locket",
    "thimble",
    "quartzite",
    "flint",
    "bangle",
    "spool",
    "amulet",
    "gasket",
)

_RL_SITES: tuple[str, ...] = (
    "Station-North",
    "Station-South",
    "Station-East",
    "Station-West",
    "Depot-One",
    "Depot-Two",
    "Hub-Apex",
    "Hub-Crest",
    "Relay-K1",
    "Relay-K2",
    "Relay-K3",
    "Relay-K4",
)

_WEEKDAYS: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def _gen_char_counting(rng: random.Random) -> list[tuple[str, str, str]]:
    if rng.random() < 0.5:
        word = rng.choice(_RL_WORDS)
        counts: dict[str, int] = {}
        for ch in word:
            counts[ch] = counts.get(ch, 0) + 1
        candidates = [ch for ch, c in counts.items() if c >= 1]
        letter = rng.choice(candidates)
        ans = str(word.count(letter))
        return [
            (f'Determine the exact tally of character "{letter}" inside token "{word}".', ans, "integer"),
            (f'Inspect "{word}" from start to finish: how often does letter "{letter}" occur?', ans, "integer"),
            (f'Scan lowercase word "{word}" and report the frequency of "{letter}".', ans, "integer"),
            (f'Counting every position in "{word}", what is the count of "{letter}"?', ans, "integer"),
        ]
    target_digit = str(rng.randint(1, 9))
    digits = [str(rng.randint(0, 9)) for _ in range(9)]
    if digits[0] == "0":
        digits[0] = str(rng.randint(1, 9))
    num_str = "".join(digits)
    ans = str(num_str.count(target_digit))
    return [
        (f'How many occurrences of digit "{target_digit}" appear in the numeral {num_str}?', ans, "integer"),
        (f'Count every instance of the digit "{target_digit}" inside the sequence {num_str}.', ans, "integer"),
        (f'Scanning {num_str} left to right, how often does digit "{target_digit}" show up?', ans, "integer"),
        (f'Report the exact frequency of "{target_digit}" among the digits of {num_str}.', ans, "integer"),
    ]


def _gen_arith_units(rng: random.Random) -> list[tuple[str, str, str]]:
    mode = rng.randint(0, 2)
    if mode == 0:
        a = rng.randint(6, 24)
        b = rng.randint(3, 12)
        c = rng.randint(2, 9)
        d = rng.randint(4, 30)
        val = a * b + c * c - d
        ans = str(val)
        return [
            (f"Evaluate the integer expression: ({a} * {b}) + ({c} * {c}) - {d}.", ans, "integer"),
            (f"Multiply {a} by {b}, add {c} squared, then subtract {d}. What integer results?", ans, "integer"),
            (
                f"Start with {a} packs of {b} tiles, gain {c * c} spare tiles, and discard {d}. Total tiles?",
                ans,
                "integer",
            ),
            (f"Compute {c * c} + {a} * {b} - {d} following arithmetic precedence.", ans, "integer"),
        ]
    if mode == 1:
        km_tenths = rng.randint(12, 95)
        km_str = f"{km_tenths / 10:.1f}"
        meters = km_tenths * 100
        ans = str(meters)
        return [
            (f"Express a trail distance of {km_str} km purely in meters (digits only).", ans, "numeric"),
            (f"A runner covers {km_str} kilometers. How many meters did the runner travel?", ans, "numeric"),
            (f"Convert {km_str} km to meters and supply only the numeric value.", ans, "numeric"),
            (f"How many meters equal {km_str} kilometers? Output just the number.", ans, "numeric"),
        ]
    hrs = rng.randint(1, 7)
    mins = rng.choice([10, 15, 20, 25, 35, 40, 50, 55])
    total = hrs * 60 + mins
    ans = str(total)
    return [
        (f"Convert a flight duration of {hrs} hours and {mins} minutes into total minutes.", ans, "numeric"),
        (f"A podcast lasts {hrs} hr {mins} min. Express its length in minutes only.", ans, "numeric"),
        (f"How many minutes are contained in {hrs} hours plus {mins} minutes?", ans, "numeric"),
        (f"Calculate the minute equivalent of {hrs} hours and {mins} minutes (number only).", ans, "numeric"),
    ]


def _gen_calendar_dates(rng: random.Random) -> list[tuple[str, str, str]]:
    year = rng.choice([2025, 2027, 2028, 2029, 2030])
    month = rng.choice([1, 3, 5, 6, 7, 8, 9, 10, 11, 12])
    day = rng.randint(1, 14)
    delta = rng.randint(5, 13)
    d0 = datetime.date(year, month, day)
    d1 = d0 + datetime.timedelta(days=delta)
    wd0 = _WEEKDAYS[d0.weekday()]
    wd1 = _WEEKDAYS[d1.weekday()]
    mname = d0.strftime("%B")
    mname1 = d1.strftime("%B")
    return [
        (
            f"Suppose {mname} {d0.day}, {year} falls on a {wd0}. Which weekday is {mname1} {d1.day}, {year}?",
            wd1,
            "exact",
        ),
        (
            f"Starting from {wd0} on {mname} {d0.day} ({year}), advance {delta} days. What day of the week is it?",
            wd1,
            "exact",
        ),
        (
            f"A conference opens on {wd0}, {mname} {d0.day}, {year}, and concludes {delta} days later. "
            "Name the closing weekday.",
            wd1,
            "exact",
        ),
        (
            f"Given that {mname} {d0.day} of {year} is {wd0}, identify the weekday occurring {delta} days afterward.",
            wd1,
            "exact",
        ),
    ]


def _gen_ordinal_spatial(rng: random.Random) -> list[tuple[str, str, str]]:
    people = rng.sample(_RL_NAMES, 5)
    # True left-to-right order: people[0], people[1], people[2], people[3], people[4]
    idx = rng.choice([1, 2, 3])
    ans = people[idx]
    ordinal_words = {1: "second", 2: "third", 3: "fourth"}
    pos_word = ordinal_words[idx]
    rev_word = ordinal_words[4 - idx]
    seq_str = ", ".join(people)
    return [
        (
            f"Five hikers walk single-file from front to back: {seq_str}. Who is {pos_word} from the front?",
            ans,
            "exact",
        ),
        (
            f"Seated west-to-east along a bench are {seq_str}. Identify the person {rev_word} from the east end.",
            ans,
            "exact",
        ),
        (
            f"Consider the ordered queue (leftmost first): [{seq_str}]. "
            f"Who stands directly to the right of {people[idx - 1]}?",
            ans,
            "exact",
        ),
        (
            f"In the lineup [{seq_str}] ordered 1 through 5, who stands immediately before {people[idx + 1]}?",
            ans,
            "exact",
        ),
    ]


def _gen_string_ops(rng: random.Random) -> list[tuple[str, str, str]]:
    word = rng.choice(_RL_WORDS)
    mode = rng.randint(0, 2)
    if mode == 0:
        ans = word[::-1]
        return [
            (f'Spell the lowercase token "{word}" backwards.', ans, "exact"),
            (f'Write the exact character-by-character reversal of "{word}".', ans, "exact"),
            (f'Invert the letter sequence of "{word}" from last character to first.', ans, "exact"),
            (f'Output the reversed string corresponding to "{word}".', ans, "exact"),
        ]
    if mode == 1:
        pos = rng.randint(2, min(7, len(word) - 1))
        ans = word[pos - 1]
        return [
            (f'Using 1-based indexing, extract character #{pos} of "{word}".', ans, "exact"),
            (f'Which single letter sits at position {pos} (counting from 1) in "{word}"?', ans, "exact"),
            (f'Count {pos} characters from the left of "{word}"; what letter do you land on?', ans, "exact"),
            (f'Identify the letter at 1-indexed slot {pos} inside the string "{word}".', ans, "exact"),
        ]
    vowels = set("aeiou")
    ans = "".join(ch for ch in word if ch not in vowels)
    return [
        (f'Delete every vowel (a, e, i, o, u) from "{word}" and return the remaining consonants.', ans, "exact"),
        (f'Strip a, e, i, o, and u out of lowercase string "{word}" while preserving order.', ans, "exact"),
        (f'What string remains when all English vowels are omitted from "{word}"?', ans, "exact"),
        (f'Filter "{word}" to keep only non-vowel letters in their original order.', ans, "exact"),
    ]


def _gen_set_operations(rng: random.Random) -> list[tuple[str, str, str]]:
    pool = rng.sample(_RL_TAGS, 8)
    s1 = sorted(pool[:5])
    s2 = sorted(pool[3:8])
    set1, set2 = set(s1), set(s2)
    op = rng.choice(["inter", "symdiff", "diff"])
    if op == "inter":
        ans = str(len(set1 & set2))
        desc = [
            f"Tag group U = {{{', '.join(s1)}}} and V = {{{', '.join(s2)}}}. Count tags present in BOTH U and V.",
            f"How many shared elements belong to the intersection of {{{', '.join(s1)}}} and {{{', '.join(s2)}}}?",
            f"Find |U ∩ V| for U = {{{', '.join(s1)}}} and V = {{{', '.join(s2)}}}.",
            f"Between set U = {{{', '.join(s1)}}} and set V = {{{', '.join(s2)}}}, how many tags overlap?",
        ]
    elif op == "symdiff":
        ans = str(len(set1 ^ set2))
        desc = [
            f"Given U = {{{', '.join(s1)}}} and V = {{{', '.join(s2)}}}, how many tags belong to EXACTLY ONE set?",
            (
                f"Compute the cardinality of symmetric difference U Δ V for "
                f"U = {{{', '.join(s1)}}}, V = {{{', '.join(s2)}}}."
            ),
            f"Count elements occurring in U = {{{', '.join(s1)}}} or V = {{{', '.join(s2)}}} excluding common ones.",
            f"How many non-overlapping tags exist across U = {{{', '.join(s1)}}} and V = {{{', '.join(s2)}}}?",
        ]
    else:
        ans = str(len(set1 - set2))
        desc = [
            f"Given U = {{{', '.join(s1)}}} and V = {{{', '.join(s2)}}}, how many tags are in U but NOT in V?",
            f"Compute |U \\ V| for U = {{{', '.join(s1)}}} and V = {{{', '.join(s2)}}}.",
            f"Remove every tag appearing in {{{', '.join(s2)}}} from {{{', '.join(s1)}}}. How many stay?",
            f"Count the elements exclusive to U when U = {{{', '.join(s1)}}} and V = {{{', '.join(s2)}}}.",
        ]
    return [(q, ans, "integer") for q in desc]


def _gen_state_tracking(rng: random.Random) -> list[tuple[str, str, str]]:
    if rng.random() < 0.5:
        a0 = rng.randint(12, 30)
        b0 = rng.randint(8, 25)
        t1 = rng.randint(2, 7)
        t2 = rng.randint(3, 9)
        t3 = rng.randint(1, 6)
        a_end = a0 - t1 + t2 + t3
        ans = str(a_end)
        return [
            (
                f"Crate Alpha holds {a0} bolts and Crate Beta holds {b0} bolts. Transfer {t1} bolts from Alpha "
                f"to Beta, add {t2} new bolts to Alpha, then move {t3} bolts from Beta back to Alpha. "
                "How many bolts end up in Crate Alpha?",
                ans,
                "integer",
            ),
            (
                f"Initially Alpha={a0}, Beta={b0}. Step 1: Alpha sends {t1} to Beta. Step 2: Alpha receives {t2} "
                f"fresh units. Step 3: Beta sends {t3} to Alpha. Final count in Alpha?",
                ans,
                "integer",
            ),
            (
                f"Track inventory for Bin Alpha (starts at {a0}) and Bin Beta (starts at {b0}): "
                f"shift {t1} Alpha->Beta, restock Alpha by +{t2}, shift {t3} Beta->Alpha. What is Alpha's total?",
                ans,
                "integer",
            ),
            (
                f"Two bins begin with Alpha={a0} and Beta={b0}. After moving {t1} out of Alpha into Beta, "
                f"depositing {t2} into Alpha, and moving {t3} from Beta into Alpha, how many items are in Alpha?",
                ans,
                "integer",
            ),
        ]
    toks = rng.sample(_RL_ITEMS, 3)
    slots = [toks[0], toks[1], toks[2]]
    # Swap (0, 1), then (1, 2), then (0, 2)
    s = list(slots)
    s[0], s[1] = s[1], s[0]
    s[1], s[2] = s[2], s[1]
    s[0], s[2] = s[2], s[0]
    target_idx = rng.randint(0, 2)
    slot_names = ("Slot-1", "Slot-2", "Slot-3")
    ans = s[target_idx]
    tname = slot_names[target_idx]
    return [
        (
            f"Drawers start with Slot-1={toks[0]}, Slot-2={toks[1]}, Slot-3={toks[2]}. "
            f"Swap Slot-1 & Slot-2, then swap Slot-2 & Slot-3, then swap Slot-1 & Slot-3. "
            f"Which object sits in {tname}?",
            ans,
            "exact",
        ),
        (
            f"Initially [Slot-1: {toks[0]}, Slot-2: {toks[1]}, Slot-3: {toks[2]}]. "
            f"Perform swaps in order: (Slot-1, Slot-2), (Slot-2, Slot-3), (Slot-1, Slot-3). "
            f"Name the final item in {tname}.",
            ans,
            "exact",
        ),
        (
            f"Three lockers hold Slot-1={toks[0]}, Slot-2={toks[1]}, Slot-3={toks[2]}. "
            f"Exchange contents of 1&2, next 2&3, finally 1&3. What is stored in {tname} now?",
            ans,
            "exact",
        ),
        (
            f"Starting layout: Slot-1 has {toks[0]}, Slot-2 has {toks[1]}, Slot-3 has {toks[2]}. "
            f"After sequential swaps (1<->2), (2<->3), and (1<->3), report the object inside {tname}.",
            ans,
            "exact",
        ),
    ]


def _gen_table_lookup(rng: random.Random) -> list[tuple[str, str, str]]:
    sites = rng.sample(_RL_SITES, 4)
    vals = rng.sample(range(15, 98), 4)
    rows_txt = "\n".join(f"{s} | {v}" for s, v in zip(sites, vals))
    table = f"Node | Throughput_MBps\n{rows_txt}"
    best_idx = max(range(4), key=lambda i: vals[i])
    ans = sites[best_idx]
    return [
        (f"Read this telemetry table:\n{table}\nWhich node achieved the maximum throughput?", ans, "exact"),
        (f"Inspect the records below:\n{table}\nName the node with the highest Throughput_MBps.", ans, "exact"),
        (f"From the following measurements:\n{table}\nIdentify the top-performing node.", ans, "exact"),
        (f"Table data:\n{table}\nWhich Node corresponds to the largest value in the second column?", ans, "exact"),
    ]


def _gen_code_trace(rng: random.Random) -> list[tuple[str, str, str]]:
    start = rng.randint(1, 5)
    step = rng.randint(2, 4)
    limit = rng.randint(4, 6)
    mod_k = rng.choice([2, 3])
    total = 0
    for idx in range(limit):
        val = start + idx * step
        if val % mod_k != 0:
            total += val
    ans = str(total)
    snippet = (
        f"acc = 0\n"
        f"for k in range({limit}):\n"
        f"    v = {start} + k * {step}\n"
        f"    if v % {mod_k} != 0:\n"
        f"        acc += v\n"
        f"print(acc)"
    )
    return [
        (f"Trace this Python code and give the printed integer:\n```python\n{snippet}\n```", ans, "integer"),
        (f"What exact integer appears on stdout when running:\n```python\n{snippet}\n```", ans, "integer"),
        (f"Execute mentally and report the final printed value of `acc`:\n```python\n{snippet}\n```", ans, "integer"),
        (f"Determine the numeric output of the snippet below:\n```python\n{snippet}\n```", ans, "integer"),
    ]


def _gen_negation_filtering(rng: random.Random) -> list[tuple[str, str, str]]:
    nums = rng.sample(range(11, 60), 8)
    div = rng.choice([2, 3, 5])
    kept = [n for n in nums if n % div != 0]
    ans = str(len(kept))
    lst_str = ", ".join(str(n) for n in nums)
    return [
        (f"Consider the integers [{lst_str}]. How many are NOT divisible by {div}?", ans, "integer"),
        (f"From the sequence [{lst_str}], exclude every multiple of {div}. How many integers remain?", ans, "integer"),
        (f"Count how many numbers in [{lst_str}] leave a non-zero remainder when divided by {div}.", ans, "integer"),
        (f"Scanning [{lst_str}], tally all entries that are NOT evenly divisible by {div}.", ans, "integer"),
    ]


def _gen_clock_wrap(rng: random.Random) -> list[tuple[str, str, str]]:
    h0 = rng.randint(19, 23)
    m0 = rng.choice([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])
    dh = rng.randint(3, 8)
    dm = rng.choice([10, 15, 20, 25, 30, 35, 40, 45])
    total_min = (h0 * 60 + m0 + dh * 60 + dm) % (24 * 60)
    ans = f"{total_min // 60:02d}:{total_min % 60:02d}"
    t0 = f"{h0:02d}:{m0:02d}"
    return [
        (
            f"Starting at {t0} on a 24-hour digital clock, add {dh} hours and {dm} minutes. Reply as HH:MM.",
            ans,
            "exact",
        ),
        (
            f"A timer begins at {t0} (24h) and runs for {dh} hr {dm} min. What HH:MM reading appears at the end?",
            ans,
            "exact",
        ),
        (f"Advance the 24-hour timestamp {t0} forward by {dh} hours {dm} minutes (format HH:MM).", ans, "exact"),
        (f"What 24-hour clock time (HH:MM) occurs {dh} hours and {dm} minutes later than {t0}?", ans, "exact"),
    ]


def _gen_ratio_percent(rng: random.Random) -> list[tuple[str, str, str]]:
    if rng.random() < 0.5:
        pct = rng.choice([10, 15, 20, 25, 30, 35, 40])
        unit = 20 if pct in (15, 25, 35) else 10
        base = rng.randint(3, 45) * unit
        final_price = base - (base * pct) // 100
        ans = str(final_price)
        return [
            (
                f"An item listed at ${base} is reduced by {pct}%. What is the discounted price in dollars?",
                ans,
                "integer",
            ),
            (
                f"Apply a {pct}% markdown to a ${base} ticket. Report the resulting dollar amount (number only).",
                ans,
                "integer",
            ),
            (f"Subtract {pct}% of {base} from {base}. Give only the integer result.", ans, "integer"),
            (f"A store knocks {pct}% off a ${base} backpack. How many dollars do you pay before tax?", ans, "integer"),
        ]
    p1, p2 = rng.sample(_RL_NAMES, 2)
    r1 = rng.randint(1, 6)
    r2 = rng.randint(1, 6)
    while r1 == r2:
        r2 = rng.randint(1, 6)
    mult = rng.randint(3, 25)
    total = (r1 + r2) * mult
    ans = str(r2 * mult)
    return [
        (
            f"Split {total} tokens between {p1} and {p2} in a {r1}:{r2} ratio. How many tokens go to {p2}?",
            ans,
            "integer",
        ),
        (f"{p1} and {p2} share {total} points in ratio {r1} to {r2}. Compute {p2}'s exact share.", ans, "integer"),
        (
            f"Allocate {total} credits to {p1} and {p2} proportionally at {r1}:{r2}. What amount does {p2} get?",
            ans,
            "integer",
        ),
        (
            f"Dividing {total} vouchers between {p1} ({r1} parts) and {p2} ({r2} parts), "
            f"how many does {p2} receive?",
            ans,
            "integer",
        ),
    ]


_RL_GENERATORS: tuple[tuple[str, Any], ...] = (
    ("char_counting", _gen_char_counting),
    ("arith_units", _gen_arith_units),
    ("calendar_dates", _gen_calendar_dates),
    ("ordinal_spatial", _gen_ordinal_spatial),
    ("string_ops", _gen_string_ops),
    ("set_operations", _gen_set_operations),
    ("state_tracking", _gen_state_tracking),
    ("table_lookup", _gen_table_lookup),
    ("code_trace", _gen_code_trace),
    ("negation_filtering", _gen_negation_filtering),
    ("clock_wrap", _gen_clock_wrap),
    ("ratio_percent", _gen_ratio_percent),
)


def generate_hfe_consistency_families(n_families: int = 120, seed: int = 0) -> list[dict[str, Any]]:
    """Procedurally generate `n_families` x 4-variant HFE consistency RL items disjoint from `HFE_FLOOR_EVAL_ITEMS`.

    Guarantees:
      * Deterministic given `(n_families, seed)`.
      * Exact `4 * n_families` items grouped into `n_families` distinct `family_id`s (`variant_id` in `0..3`).
      * Strict anti-contamination: 0% exact normalized prompt overlap AND 0 13-gram overlap against
        `HFE_FLOOR_EVAL_ITEMS`.
    """
    n_fam = int(n_families)
    if n_fam < 0:
        raise ValueError(f"n_families must be >= 0, got {n_families}")
    if n_fam == 0:
        return []

    rng = random.Random(int(seed))
    out: list[dict[str, Any]] = []
    seen_questions: set[str] = set()

    for fam_idx in range(n_fam):
        cap_name, gen_fn = _RL_GENERATORS[fam_idx % len(_RL_GENERATORS)]
        fam_id = f"hfe_rl_s{int(seed)}_f{fam_idx:04d}_{cap_name}"

        variants: list[tuple[str, str, str]] | None = None
        for _attempt in range(32):
            cand = gen_fn(rng)
            if len(cand) != 4:
                continue
            ok = True
            norm_batch: list[str] = []
            for q, _a, _at in cand:
                nq = " ".join(normalize_words(q))
                if nq in _EVAL_EXACT_QUESTIONS or nq in seen_questions or nq in norm_batch:
                    ok = False
                    break
                contaminated, _ = _EVAL_DECONTAM.is_contaminated(q)
                if contaminated:
                    ok = False
                    break
                norm_batch.append(nq)
            if ok:
                variants = cand
                seen_questions.update(norm_batch)
                break

        if variants is None:
            raise RuntimeError(f"failed to synthesize clean HFE consistency family for {cap_name} (fam_idx={fam_idx})")

        for var_idx, (q, ans, at) in enumerate(variants):
            out.append(
                {
                    "id": f"{fam_id}_v{var_idx}",
                    "family_id": fam_id,
                    "variant_id": var_idx,
                    "capability": cap_name,
                    "question": q,
                    "answer": ans,
                    "answer_type": at,
                    "has_image": False,
                    "verifier": "scorer:hfe",
                }
            )
    return out


# ============================================================================ HFE family_pass^4 Reward Shaping


def compute_family_consistency_advantages(
    family_rewards: Sequence[float],
    *,
    family_bonus: float = 0.35,
    slip_penalty: float = 0.35,
) -> list[float]:
    """Compute HFE `family_pass^4` consistency shaping advantages across a family's variant rollouts.

    Semantics:
      * All pass (`k/k`, e.g. 4/4): every variant receives `+family_bonus`.
      * Partial slip (`1..(k-1)` pass, at least 1 fails): passing variants receive a modest positive
        relative signal (`+0.25 * family_bonus * (n_pass / k)` < `family_bonus`), while every slipping
        failed variant receives amplified negative regret `-slip_penalty * (n_pass / max(1, k - 1))`
        (e.g. `-slip_penalty * (n_pass / 3.0)` for 4-variant families, peaking at `-slip_penalty` on 3/4).
      * All fail (`0/k`): returns zeros so no spurious advantage is injected.
    """
    bonus = float(family_bonus)
    penalty = float(slip_penalty)
    if bonus < 0.0:
        raise ValueError(f"family_bonus must be >= 0, got {family_bonus}")
    if penalty < 0.0:
        raise ValueError(f"slip_penalty must be >= 0, got {slip_penalty}")

    k = len(family_rewards)
    if k == 0:
        return []

    passed = [float(r) >= 1.0 for r in family_rewards]
    n_pass = sum(1 for p in passed if p)

    if n_pass == 0:
        return [0.0] * k
    if n_pass == k:
        return [bonus] * k

    denom = float(max(1, k - 1))
    fail_adv = -penalty * (float(n_pass) / denom)
    pass_adv = bonus * 0.25 * (float(n_pass) / float(k))
    return [pass_adv if p else fail_adv for p in passed]


__all__ = [
    "HFE_FLOOR_EVAL_ITEMS",
    "check_hfe_eval_overlap",
    "compute_family_consistency_advantages",
    "generate_hfe_consistency_families",
]
