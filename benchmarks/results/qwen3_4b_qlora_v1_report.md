# Benchmark Scoreboard: `ko_webnovel_stress_v1`

- **Source Language:** `ko`
- **Genre:** fantasy_murim_xianxia
- **Segments:** 24

## Track Comparison

| Track | Evaluated | chrF++ | Glossary | Hanja Leaks | Literal SFX | Dangling Conj | Untranslated CJK |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mtl` | 24/24 | 42.60 | 5/20 (25.0%) | 3/3 | 2 | 3 | 2 |
| `candidate` | 24/24 | 44.64 | 19/20 (95.0%) | 3/3 | 0 | 0 | 3 |

## Score Breakdown by Error Tag

| Error Tag | Segments | `mtl` chrF++ | `candidate` chrF++ |
| --- | --- | --- | --- |
| `formatting_sfx` | 6 | 46.17 | 44.34 |
| `glossary_consistency` | 11 | 42.55 | 46.76 |
| `idiom_literal` | 5 | 36.30 | 40.02 |
| `omission_hallucination` | 2 | 39.85 | 50.00 |
| `pronoun_subject` | 3 | 49.11 | 51.68 |
| `prose_stiffness` | 8 | 36.59 | 37.82 |
| `speech_level` | 3 | 51.73 | 55.59 |

## Missed Glossary Terms

- **`mtl`** segment 0: `선협` expected `xianxia`
- **`mtl`** segment 1: `표국` expected `escort agency`
- **`mtl`** segment 2: `괴인` expected `eccentric`
- **`mtl`** segment 6: `내공` expected `internal energy`
- **`mtl`** segment 7: `무림맹` expected `Murim Alliance`
- **`mtl`** segment 9: `영역` expected `Spirit Zone`
- **`mtl`** segment 10: `상태창` expected `Status Window`
- **`mtl`** segment 14: `표국` expected `escort agency`
- **`mtl`** segment 20: `괴인` expected `eccentric`
- **`mtl`** segment 20: `마탑` expected `Magic Tower`
- **`mtl`** segment 20: `회귀` expected `regression`
- **`mtl`** segment 21: `영역` expected `Spirit Zone`
- **`mtl`** segment 21: `내공` expected `internal energy`
- **`mtl`** segment 22: `도객` expected `saber master`
- **`mtl`** segment 23: `선협` expected `xianxia`
- **`candidate`** segment 1: `마탑` expected `Magic Tower`

## Training & General Benchmark

- **Base Model:** `Qwen/Qwen3-4B` (LoRA r=16, alpha=32, epochs=2.0)
- **HF Dataset:** `lemon-mint/korean_parallel_sentences_v1.1` | **Train Examples:** 403 | **Train Time:** 898.7s | **Train Loss:** 0.4993305825270139
- **OPUS-100 (`test[:50]`):** `31.25` chrF++

## Stress Spotlight

### Segment 0

- **Raw:** 한도진은 선협 이야기를 꿈꿨지만, 현실이 이토록 가혹할 줄은 몰랐다.
- **MTL:** Han Do-jin dreamed of a martial arts story, not imagining reality would be this harsh.
- **Human:** Han Do-jin had dreamed of stepping into a xianxia tale, never expecting the reality to be so brutal.
- **QLoRA:** Han Do-jin had dreamed of a xianxia tale, but he had never imagined that reality would be so brutal.

### Segment 2

- **Raw:** 북쪽 능선 너머로 검을 탄 채 구름을 가르는 괴인이 나타났다는 소문이 돌았다.
- **MTL:** Rumor said a monster appeared over the northern hill, wielding a sword and flying in the clouds.
- **Human:** Rumors claimed an eccentric had been glimpsed beyond the northern ridge, riding a flying sword across the clouds.
- **QLoRA:** A rumor spread that an eccentric master had appeared on the northern ridge, brandishing his sword and cutting through the clouds.

### Segment 3

- **Raw:** "어머, 서 할아버지. 아침부터 벌써 약재를 달이셨어요?"
- **MTL:** "Oh dear, Mr. Seo. Did you already boil medicine in the morning?"
- **Human:** "Oh my, Grandfather Seo. Did you already brew the tonic this morning?"
- **QLoRA:** "Oh, Grandfather Seo. Have you been boiling herbs all morning?"

### Segment 4

- **Raw:** "아이고, 두야…. 새벽부터 결계가 왜 또 난리람?"
- **MTL:** "Oh my, Du-ya... Why did the barrier go wild again at dawn?"
- **Human:** "Ugh, my head... Why did the barrier flare up again at dawn?"
- **QLoRA:** "Oh no, two-ya… why is the barrier up again so early?"

### Segment 5

- **Raw:** 이것이 정말 노인들이 전설로만 속삭이던 회귀(回歸)란 말인가?
- **MTL:** Could this be the return (regression) that old elders whispered in legends?
- **Human:** Could this really be the regression the old elders whispered about in legends?
- **QLoRA:** Was this really the regression (回歸) that the old men spoke of in whispers as legends?

### Segment 9

- **Raw:** 차분히 눈을 감은 채, 영역을 펼쳐 안마당을 훑어보았다.
- **MTL:** He closed his eyes calmly and swept the yard with his domain.
- **Human:** Closing her eyes calmly, she swept the courtyard with her Spirit Zone.
- **QLoRA:** Calmly closing her eyes, she expanded her spirit zone to scan the courtyard.

### Segment 11

- **Raw:** 오싹! 고요하던 안마당에 순식간에 음산한 한기가 스며들었다.
- **MTL:** Shiver! The quiet yard suddenly became dark and cold.
- **Human:** A sudden chill ran down his spine as the silent courtyard darkened.
- **QLoRA:** Oh no! A cold wave of silence swept through the courtyard, making it feel eerily still.
