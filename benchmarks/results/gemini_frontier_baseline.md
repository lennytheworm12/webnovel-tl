# Gemini Frontier Baseline (Google GenAI Interactions API)

- **API:** `google-genai` Interactions API (`store=False`, active glossary, 3-paragraph rolling tail)
- **Benchmarks:** `ko_webnovel_stress_v1` (24 segments) + `Helsinki-NLP/opus-100` `en-ko` (`test[:50]`)

## Frontier Summary

| Model | Stress chrF++ | Glossary | Hanja Leaks | Literal SFX | Dangling Conj | Untranslated CJK | Rep Loops | OPUS-100 chrF++ | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mtl` (reference baseline) | 42.60 | 5/20 (25.0%) | 3/3 | 2 | 3 | 2 | 0 | n/a | n/a |
| `gemini-4-hydrogen` | 60.01 | 20/20 (100.0%) | 0/3 | 0 | 0 | 0 | 0 | 35.28 | 78.7 |
| `gemini-4-neon` | 60.94 | 20/20 (100.0%) | 0/3 | 0 | 0 | 0 | 0 | 34.21 | 148.5 |

## Stress chrF++ by Error Tag

| Error Tag | Segments | `mtl` | `gemini-4-hydrogen` | `gemini-4-neon` |
| --- | --- | --- | --- | --- |
| `formatting_sfx` | 6 | 46.17 | 59.51 | 60.56 |
| `glossary_consistency` | 11 | 42.55 | 63.35 | 59.82 |
| `idiom_literal` | 5 | 36.30 | 46.61 | 51.99 |
| `omission_hallucination` | 2 | 39.85 | 73.16 | 68.32 |
| `pronoun_subject` | 3 | 49.11 | 51.28 | 53.54 |
| `prose_stiffness` | 8 | 36.59 | 56.55 | 58.67 |
| `speech_level` | 3 | 51.73 | 76.35 | 75.93 |

## Qualitative Spotlight

### Segment 0

- **Raw:** 한도진은 선협 이야기를 꿈꿨지만, 현실이 이토록 가혹할 줄은 몰랐다.
- **MTL:** Han Do-jin dreamed of a martial arts story, not imagining reality would be this harsh.
- **Human:** Han Do-jin had dreamed of stepping into a xianxia tale, never expecting the reality to be so brutal.
- **`gemini-4-hydrogen`:** Han Do-jin had dreamed of xianxia tales, yet he had never imagined reality would be this harsh.
- **`gemini-4-neon`:** Han Do-jin had dreamed of xianxia tales, yet he never imagined reality could be so harsh.

### Segment 2

- **Raw:** 북쪽 능선 너머로 검을 탄 채 구름을 가르는 괴인이 나타났다는 소문이 돌았다.
- **MTL:** Rumor said a monster appeared over the northern hill, wielding a sword and flying in the clouds.
- **Human:** Rumors claimed an eccentric had been glimpsed beyond the northern ridge, riding a flying sword across the clouds.
- **`gemini-4-hydrogen`:** Rumors circulated that an eccentric riding a sword and parting the clouds had appeared beyond the northern ridge.
- **`gemini-4-neon`:** Rumors spread that an eccentric had appeared beyond the northern ridge, riding a sword and parting the clouds.

### Segment 3

- **Raw:** "어머, 서 할아버지. 아침부터 벌써 약재를 달이셨어요?"
- **MTL:** "Oh dear, Mr. Seo. Did you already boil medicine in the morning?"
- **Human:** "Oh my, Grandfather Seo. Did you already brew the tonic this morning?"
- **`gemini-4-hydrogen`:** "Oh my, Grandfather Seo. Are you already brewing medicinal herbs so early in the morning?"
- **`gemini-4-neon`:** "Oh my, Grandfather Seo. Have you already been brewing medicinal herbs this early in the morning?"

### Segment 4

- **Raw:** "아이고, 두야…. 새벽부터 결계가 왜 또 난리람?"
- **MTL:** "Oh my, Du-ya... Why did the barrier go wild again at dawn?"
- **Human:** "Ugh, my head... Why did the barrier flare up again at dawn?"
- **`gemini-4-hydrogen`:** "Oh, my aching head…. Why is the barrier acting up again at the crack of dawn?"
- **`gemini-4-neon`:** "Oh, my aching head… Why has the barrier been acting up again since dawn?"

### Segment 5

- **Raw:** 이것이 정말 노인들이 전설로만 속삭이던 회귀(回歸)란 말인가?
- **MTL:** Could this be the return (regression) that old elders whispered in legends?
- **Human:** Could this really be the regression the old elders whispered about in legends?
- **`gemini-4-hydrogen`:** Could this really be the regression the elders had only whispered about in legends?
- **`gemini-4-neon`:** Could this truly be the regression that the elders only ever whispered of in legends?

### Segment 9

- **Raw:** 차분히 눈을 감은 채, 영역을 펼쳐 안마당을 훑어보았다.
- **MTL:** He closed his eyes calmly and swept the yard with his domain.
- **Human:** Closing her eyes calmly, she swept the courtyard with her Spirit Zone.
- **`gemini-4-hydrogen`:** Calmly closing his eyes, he unfurled his Spirit Zone and swept it across the inner courtyard.
- **`gemini-4-neon`:** Calmly closing his eyes, he unfurled his Spirit Zone and swept it across the inner courtyard.

### Segment 11

- **Raw:** 오싹! 고요하던 안마당에 순식간에 음산한 한기가 스며들었다.
- **MTL:** Shiver! The quiet yard suddenly became dark and cold.
- **Human:** A sudden chill ran down his spine as the silent courtyard darkened.
- **`gemini-4-hydrogen`:** A sudden, spine-tingling chill struck him as an eerie cold seeped into the once-quiet inner courtyard in an instant.
- **`gemini-4-neon`:** A sudden shudder ran down his spine as an eerie chill permeated the quiet courtyard in an instant.
