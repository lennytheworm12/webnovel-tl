# Benchmark Scoreboard: `ko_webnovel_stress_v1`

- **Source Language:** `ko`
- **Genre:** fantasy_murim_xianxia
- **Segments:** 24

## Track Comparison

| Track | Evaluated | chrF++ | Glossary | Hanja Leaks | Literal SFX | Dangling Conj | Untranslated CJK |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mtl` | 24/24 | 42.60 | 5/20 (25.0%) | 3/3 | 2 | 2 | 2 |
| `candidate` | 24/24 | 47.90 | 18/20 (90.0%) | 0/3 | 0 | 0 | 0 |

## Score Breakdown by Error Tag

| Error Tag | Segments | `mtl` chrF++ | `candidate` chrF++ |
| --- | --- | --- | --- |
| `formatting_sfx` | 6 | 46.17 | 42.19 |
| `glossary_consistency` | 11 | 42.55 | 49.07 |
| `idiom_literal` | 5 | 36.30 | 42.27 |
| `omission_hallucination` | 2 | 39.85 | 69.29 |
| `pronoun_subject` | 3 | 49.11 | 45.28 |
| `prose_stiffness` | 8 | 36.59 | 42.97 |
| `speech_level` | 3 | 51.73 | 61.76 |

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
- **`candidate`** segment 14: `표국` expected `escort agency`
- **`candidate`** segment 21: `내공` expected `internal energy`

## Training & General Benchmark

- **Base Model:** `Qwen/Qwen3-4B` (LoRA r=16, alpha=32, epochs=2.0, lr=5e-05, rep_penalty=1.08)
- **HF Dataset:** `literary_continuity_v5:Bryan35406/fable-novel-eightsday:487x1,Bryan35406/the-voice:76x1,Bryan35406/agi-trilogy:40x1,Bryan35406/nykh:63x1,Bryan35406/buoys:27x1,Bryan35406/high-water-mark:10x1,kenantang/IdiomTranslate30[creatively]:200,traintogpb/aihub-koen-translation-integrated-small-100k[71382]:200` | **Train Examples:** 1748 | **Train Time:** 6613.1s | **Train Loss:** 1.0949371121146463
- **OPUS-100 (`test[:50]`):** `30.99` chrF++ | **Stress Repetition Loops:** 0

## Stress Spotlight

### Segment 0

- **Raw:** 한도진은 선협 이야기를 꿈꿨지만, 현실이 이토록 가혹할 줄은 몰랐다.
- **MTL:** Han Do-jin dreamed of a martial arts story, not imagining reality would be this harsh.
- **Human:** Han Do-jin had dreamed of stepping into a xianxia tale, never expecting the reality to be so brutal.
- **QLoRA:** Han Do-jin dreamed of xianxia, yet he had never imagined reality would be so cruel.

### Segment 2

- **Raw:** 북쪽 능선 너머로 검을 탄 채 구름을 가르는 괴인이 나타났다는 소문이 돌았다.
- **MTL:** Rumor said a monster appeared over the northern hill, wielding a sword and flying in the clouds.
- **Human:** Rumors claimed an eccentric had been glimpsed beyond the northern ridge, riding a flying sword across the clouds.
- **QLoRA:** A rumor spread that an eccentric man, riding a blade across the northern ridge, was carving clouds.

### Segment 3

- **Raw:** "어머, 서 할아버지. 아침부터 벌써 약재를 달이셨어요?"
- **MTL:** "Oh dear, Mr. Seo. Did you already boil medicine in the morning?"
- **Human:** "Oh my, Grandfather Seo. Did you already brew the tonic this morning?"
- **QLoRA:** "Oh, Master Seo. You've already brewed herbs this morning?"

### Segment 4

- **Raw:** "아이고, 두야…. 새벽부터 결계가 왜 또 난리람?"
- **MTL:** "Oh my, Du-ya... Why did the barrier go wild again at dawn?"
- **Human:** "Ugh, my head... Why did the barrier flare up again at dawn?"
- **QLoRA:** "Ugh... two days... why is the barrier still causing trouble?"

### Segment 5

- **Raw:** 이것이 정말 노인들이 전설로만 속삭이던 회귀(回歸)란 말인가?
- **MTL:** Could this be the return (regression) that old elders whispered in legends?
- **Human:** Could this really be the regression the old elders whispered about in legends?
- **QLoRA:** Is this truly what the old people whispered about as a legend — regression?

### Segment 9

- **Raw:** 차분히 눈을 감은 채, 영역을 펼쳐 안마당을 훑어보았다.
- **MTL:** He closed his eyes calmly and swept the yard with his domain.
- **Human:** Closing her eyes calmly, she swept the courtyard with her Spirit Zone.
- **QLoRA:** Closing her eyes calmly, she spread out her spirit zone to scan the courtyard.

### Segment 11

- **Raw:** 오싹! 고요하던 안마당에 순식간에 음산한 한기가 스며들었다.
- **MTL:** Shiver! The quiet yard suddenly became dark and cold.
- **Human:** A sudden chill ran down his spine as the silent courtyard darkened.
- **QLoRA:** A chill ran down her spine! The once-silent courtyard was suddenly filled with a heavy, frosty air.
