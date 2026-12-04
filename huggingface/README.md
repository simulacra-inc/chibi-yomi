---
license: apache-2.0
language:
- ja
pipeline_tag: token-classification
library_name: chibi-yomi
tags:
- g2p
- pitch-accent
- transformer
- ctc
- browser
datasets:
- wikimedia/wikipedia
metrics:
- accuracy
---

# chibi-yomi

A small model that gives Japanese text its kana readings and pitch accents, 10.3M parameters, for chibi-tts to speak.
It writes the reading with where the pitch falls and where the phrases break, and from these layer 1 for chibi-tts:
phonemes, each with a pitch value from 0 to 3. The code and the training are in
[simulacra-inc/chibi-yomi](https://github.com/simulacra-inc/chibi-yomi).

## Files

| File | What it is |
|---|---|
| `model.safetensors`, `config.json` | The checkpoint, float32, for the `chibi_yomi` Python package (41.1 MB) |
| `words.tsv` | The English word dictionary, 8,819 words and 65 phrases and their kana, the same file as the package's `chibi_yomi.WORDS` (0.2 MB) |
| `chibi-runtime/chibi-yomi-int8.gguf` | For [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) in the browser, int8 weights (11.2 MB) |
| `chibi-runtime/chibi-yomi-int4.gguf` | The same with int4 weights (6.8 MB) |

The GGUF files run only with chibi-runtime.

## Use

In Python, with the package of the GitHub repository:

```sh
pip install git+https://github.com/simulacra-inc/chibi-yomi
hf download simulacra-inc/chibi-yomi model.safetensors config.json --local-dir chibi-yomi
```

```python
import chibi_yomi

reader = chibi_yomi.load("chibi-yomi")
reader.set_dictionary(chibi_yomi.WORDS)   # English words such as push, and phrases, are read in kana
r = reader.read("変更をpushしました！")
print(r.tokens)    # ヘンコウヲ/プ'ッシュシマシタ: ' after the mora the pitch falls after, / between accent phrases
print(r.symbols)   # layer 1 for chibi-tts: ['<bos>', 'h', 'e', 'N', 'k', 'o', 'o', 'o', '<sp>', 'p', 'u', ...]
print(r.pitch)     # a pitch value from 0 to 3 for each symbol
```

In the browser, with the npm package [chibi-runtime](https://www.npmjs.com/package/chibi-runtime), which fetches the
int4 file and `words.tsv` from this repository and keeps them in the browser's cache:

```js
import { load } from "chibi-runtime/yomi";

const reader = await load("chibi-yomi");
console.log(JSON.parse(reader.read("今日はいい天気ですね。")).tokens);
```

## Benchmarks

Accuracy with the English word dictionary, against [Haqumei](https://github.com/o24s/haqumei), a front end built on a
dictionary and rules. [JSUT](https://github.com/sarulab-speech/jsut-label) has readings and accents written by people
and [JKYB](https://github.com/Parakeet-Inc/Joyo-Kanji-Yomi-Benchmark-Parakeet-Edition) the accepted readings of its
kanji; the numbers and English words are held-out sentences of the fine-tuning data, scored against its readings, which
favors chibi-yomi. Where English words can be read more than one way, an LLM listed the readings in use, and any of
them counts.

| Evaluation set | chibi-yomi | Haqumei 0.12.4 |
|---|---:|---:|
| Sentence readings, JSUT (1,000 sentences) | 83.4% | 85.3% |
| Accent types, JSUT phrases | 85.5% | 85.6% |
| Kanji readings, JKYB (13,536 sentences) | 97.5% | 99.3% |
| Numbers (335 sentences) | 82.4% | 57.0% |
| English words (316 sentences) | 69.3% | 57.3% |

The GitHub repository has the speed in the browser and the rest of the benchmarks.

## Training data

- Pretraining: sentences of Japanese Wikipedia ([wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia),
  20231101.ja, CC BY-SA 4.0), with readings and accents from [Haqumei](https://github.com/o24s/haqumei) 0.12.4
  (Apache-2.0).
- Fine-tuning: synthetic data an LLM wrote (sentences and their readings, not public), with Wikipedia sentences mixed in
  and the accents from Haqumei.
- `words.tsv`: English words common in the Wikipedia sentences or found in the fine-tuning sentences, read as the
  fine-tuning sentences read them or else by Haqumei, and corrected where a reading was wrong; and phrases such as thank
  you that the fine-tuning sentences read otherwise than word by word.

## License

The weights, the code and `words.tsv` are under the Apache License 2.0.
