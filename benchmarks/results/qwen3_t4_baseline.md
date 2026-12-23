# Qwen3 4-bit Baseline Sweep (Colab T4)

- **GPU:** Tesla T4
- **CUDA / PyTorch / Transformers:** `13.0` / `2.14.1+cu130` / `5.27.1`
- **Quantization & Decoding:** 4-bit NF4 (`float16` compute), `enable_thinking=False`, greedy (`do_sample=False`)
- **Benchmarks:** `ko_webnovel_stress_v1` (24 segments) + `Helsinki-NLP/opus-100` `en-ko` (`test[:50]`)

## Scaling Summary

| Model | Stress chrF++ | Glossary | Hanja Leaks | Literal SFX | Dangling Conj | Untranslated CJK | OPUS-100 chrF++ | Decode tok/s | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mtl` (reference baseline) | 42.60 | 5/20 (25.0%) | 3/3 | 2 | 3 | 2 | n/a | n/a | n/a |
| `Qwen/Qwen3-1.7B` | 36.76 | 18/20 (90.0%) | 3/3 | 0 | 0 | 0 | 26.53 | 10.7 | 238.1 |
| `Qwen/Qwen3-4B` | 45.33 | 18/20 (90.0%) | 0/3 | 0 | 0 | 2 | 30.76 | 8.4 | 520.5 |
| `Qwen/Qwen3-8B` | 50.06 | 20/20 (100.0%) | 0/3 | 0 | 0 | 0 | 29.75 | 8.4 | 594.0 |

## Stress chrF++ by Error Tag

| Error Tag | Segments | `mtl` | `Qwen/Qwen3-1.7B` | `Qwen/Qwen3-4B` | `Qwen/Qwen3-8B` |
| --- | --- | --- | --- | --- | --- |
| `formatting_sfx` | 6 | 46.17 | 39.46 | 44.90 | 44.43 |
| `glossary_consistency` | 11 | 42.55 | 39.36 | 48.47 | 50.34 |
| `idiom_literal` | 5 | 36.30 | 31.08 | 37.21 | 39.94 |
| `omission_hallucination` | 2 | 39.85 | 37.30 | 56.07 | 56.22 |
| `pronoun_subject` | 3 | 49.11 | 30.19 | 44.64 | 46.26 |
| `prose_stiffness` | 8 | 36.59 | 33.54 | 45.23 | 50.20 |
| `speech_level` | 3 | 51.73 | 48.61 | 45.30 | 66.54 |

## Qualitative Spotlight

### Segment 0

- **Raw:** 한도진은 선협 이야기를 꿈꿨지만, 현실이 이토록 가혹할 줄은 몰랐다.
- **MTL:** Han Do-jin dreamed of a martial arts story, not imagining reality would be this harsh.
- **Human:** Han Do-jin had dreamed of stepping into a xianxia tale, never expecting the reality to be so brutal.
- **`Qwen/Qwen3-1.7B`:** 1] Han Do-jin dreamed of the story of the xianxia, but the reality was far more harsh than he had imagined.
- **`Qwen/Qwen3-4B`:** Han Do-jin had dreamed of the world of xianxia, but he had no idea how harsh reality could be.
- **`Qwen/Qwen3-8B`:** Han Do-jin had dreamed of xianxia tales, but he had no idea reality could be so cruel.

### Segment 2

- **Raw:** 북쪽 능선 너머로 검을 탄 채 구름을 가르는 괴인이 나타났다는 소문이 돌았다.
- **MTL:** Rumor said a monster appeared over the northern hill, wielding a sword and flying in the clouds.
- **Human:** Rumors claimed an eccentric had been glimpsed beyond the northern ridge, riding a flying sword across the clouds.
- **`Qwen/Qwen3-1.7B`:** 3] Whispers spread that an eccentric recluse master with a sword was cutting through the clouds from the northern slopes.
- **`Qwen/Qwen3-4B`:** A rumor spread that an eccentric figure, riding a sword through the clouds, had appeared beyond the northern mountain range.
- **`Qwen/Qwen3-8B`:** Rumors spread that an eccentric swordsman riding a cloud had appeared beyond the northern ridgeline.

### Segment 3

- **Raw:** "어머, 서 할아버지. 아침부터 벌써 약재를 달이셨어요?"
- **MTL:** "Oh dear, Mr. Seo. Did you already boil medicine in the morning?"
- **Human:** "Oh my, Grandfather Seo. Did you already brew the tonic this morning?"
- **`Qwen/Qwen3-1.7B`:** 4] "Oh, Master Seo. You've already been giving the herbs all morning?"
- **`Qwen/Qwen3-4B`:** "Oh, Master Seo. You’ve already prepared the herbal remedies by morning?"
- **`Qwen/Qwen3-8B`:** "Oh, Grandfather Seo. You've already been grinding herbs since morning?"

### Segment 4

- **Raw:** "아이고, 두야…. 새벽부터 결계가 왜 또 난리람?"
- **MTL:** "Oh my, Du-ya... Why did the barrier go wild again at dawn?"
- **Human:** "Ugh, my head... Why did the barrier flare up again at dawn?"
- **`Qwen/Qwen3-1.7B`:** 5] "Oh no, twoya... why is the protection ritual again at night?"
- **`Qwen/Qwen3-4B`:** "Ugh, and you… why is the barrier still active this early?"
- **`Qwen/Qwen3-8B`:** "Oh dear, two of you… Why did the barriers break again so early this morning?"

### Segment 5

- **Raw:** 이것이 정말 노인들이 전설로만 속삭이던 회귀(回歸)란 말인가?
- **MTL:** Could this be the return (regression) that old elders whispered in legends?
- **Human:** Could this really be the regression the old elders whispered about in legends?
- **`Qwen/Qwen3-1.7B`:** 6] Was this really the return (regression) that the elders had whispered about?
- **`Qwen/Qwen3-4B`:** Could this really be the legend of regression, a term the elders only whispered about as a myth?
- **`Qwen/Qwen3-8B`:** Was this truly the regression—the legend whispered about by old folks—that had returned?

### Segment 9

- **Raw:** 차분히 눈을 감은 채, 영역을 펼쳐 안마당을 훑어보았다.
- **MTL:** He closed his eyes calmly and swept the yard with his domain.
- **Human:** Closing her eyes calmly, she swept the courtyard with her Spirit Zone.
- **`Qwen/Qwen3-1.7B`:** 4] With her eyes closed, she spread her spirit zone and scanned the training hall.
- **`Qwen/Qwen3-4B`:** Calmly closing his eyes, he expanded his spirit zone to scan the courtyard.
- **`Qwen/Qwen3-8B`:** With calm eyes closed, he spread out his Spirit Zone, sweeping through the courtyard.

### Segment 11

- **Raw:** 오싹! 고요하던 안마당에 순식간에 음산한 한기가 스며들었다.
- **MTL:** Shiver! The quiet yard suddenly became dark and cold.
- **Human:** A sudden chill ran down his spine as the silent courtyard darkened.
- **`Qwen/Qwen3-1.7B`:** 6] Oh no! The still quiet training hall was already filled with a sinister chill.
- **`Qwen/Qwen3-4B`:** Oh! A sudden chill swept through the still courtyard, instantly thickening the air with an eerie atmosphere.
- **`Qwen/Qwen3-8B`:** A chill shiver ran down her spine! A dark, eerie chill had suddenly seeped into the quiet courtyard.
