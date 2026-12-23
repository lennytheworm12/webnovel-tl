# Qwen3 4-bit Baseline Sweep (NVIDIA L4)

- **GPU:** NVIDIA L4
- **CUDA / PyTorch / Transformers:** `13.0` / `2.14.1+cu130` / `5.27.1`
- **Quantization & Decoding:** 4-bit NF4 (`bfloat16` compute), `enable_thinking=False`, greedy (`do_sample=False`, `repetition_penalty=1.08`)
- **Benchmarks:** `ko_webnovel_stress_v1` (24 segments) + `Helsinki-NLP/opus-100` `en-ko` (`test[:50]`)

## Scaling Summary

| Model | Stress chrF++ | Glossary | Hanja Leaks | Literal SFX | Dangling Conj | Untranslated CJK | OPUS-100 chrF++ | Decode tok/s | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mtl` (reference baseline) | 42.60 | 5/20 (25.0%) | 3/3 | 2 | 3 | 2 | n/a | n/a | n/a |
| `Qwen/Qwen3-14B` | 51.28 | 20/20 (100.0%) | 0/3 | 0 | 0 | 0 | 31.62 | 10.1 | 289.4 |

## Stress chrF++ by Error Tag

| Error Tag | Segments | `mtl` | `Qwen/Qwen3-14B` |
| --- | --- | --- | --- |
| `formatting_sfx` | 6 | 46.17 | 46.40 |
| `glossary_consistency` | 11 | 42.55 | 54.24 |
| `idiom_literal` | 5 | 36.30 | 43.86 |
| `omission_hallucination` | 2 | 39.85 | 57.53 |
| `pronoun_subject` | 3 | 49.11 | 46.19 |
| `prose_stiffness` | 8 | 36.59 | 53.22 |
| `speech_level` | 3 | 51.73 | 59.07 |

## Qualitative Spotlight

### Segment 0

- **Raw:** 한도진은 선협 이야기를 꿈꿨지만, 현실이 이토록 가혹할 줄은 몰랐다.
- **MTL:** Han Do-jin dreamed of a martial arts story, not imagining reality would be this harsh.
- **Human:** Han Do-jin had dreamed of stepping into a xianxia tale, never expecting the reality to be so brutal.
- **`Qwen/Qwen3-14B`:** Han Do-jin had dreamed of tales from the xianxia world, but he never imagined reality could be so cruel.

### Segment 2

- **Raw:** 북쪽 능선 너머로 검을 탄 채 구름을 가르는 괴인이 나타났다는 소문이 돌았다.
- **MTL:** Rumor said a monster appeared over the northern hill, wielding a sword and flying in the clouds.
- **Human:** Rumors claimed an eccentric had been glimpsed beyond the northern ridge, riding a flying sword across the clouds.
- **`Qwen/Qwen3-14B`:** Rumors spread that an eccentric figure had appeared beyond the northern ridge, slicing through clouds as if riding a blade.

### Segment 3

- **Raw:** "어머, 서 할아버지. 아침부터 벌써 약재를 달이셨어요?"
- **MTL:** "Oh dear, Mr. Seo. Did you already boil medicine in the morning?"
- **Human:** "Oh my, Grandfather Seo. Did you already brew the tonic this morning?"
- **`Qwen/Qwen3-14B`:** "Oh, Uncle Seo—have you already brewed your herbs since dawn?"

### Segment 4

- **Raw:** "아이고, 두야…. 새벽부터 결계가 왜 또 난리람?"
- **MTL:** "Oh my, Du-ya... Why did the barrier go wild again at dawn?"
- **Human:** "Ugh, my head... Why did the barrier flare up again at dawn?"
- **`Qwen/Qwen3-14B`:** "Ah, this is troubling… why did the formation break down again so early in the morning?"

### Segment 5

- **Raw:** 이것이 정말 노인들이 전설로만 속삭이던 회귀(回歸)란 말인가?
- **MTL:** Could this be the return (regression) that old elders whispered in legends?
- **Human:** Could this really be the regression the old elders whispered about in legends?
- **`Qwen/Qwen3-14B`:** Was this truly the regression—the word whispered only as legend by old men?

### Segment 9

- **Raw:** 차분히 눈을 감은 채, 영역을 펼쳐 안마당을 훑어보았다.
- **MTL:** He closed his eyes calmly and swept the yard with his domain.
- **Human:** Closing her eyes calmly, she swept the courtyard with her Spirit Zone.
- **`Qwen/Qwen3-14B`:** Closing his eyes calmly, he expanded his Spirit Zone to scan the courtyard.

### Segment 11

- **Raw:** 오싹! 고요하던 안마당에 순식간에 음산한 한기가 스며들었다.
- **MTL:** Shiver! The quiet yard suddenly became dark and cold.
- **Human:** A sudden chill ran down his spine as the silent courtyard darkened.
- **`Qwen/Qwen3-14B`:** A chill! In an instant, an eerie coldness seeped into the previously quiet courtyard.
