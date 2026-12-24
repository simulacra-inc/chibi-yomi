<p align="center"><img src="assets/banner.png" alt="chibi-yomi" width="768"></p>

<p align="center">A small model that gives Japanese text its kana readings and pitch accents, for chibi-tts to speak.</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#training">Training</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="assets/badges/license.svg"></a>
  <img alt="Parameters: 10.3M" src="assets/badges/parameters.svg">
  <img alt="Weights: 6.8 MB int4" src="assets/badges/weights.svg">
  <a href="https://github.com/simulacra-inc/chibi-runtime"><img alt="Runs in the browser with chibi-runtime" src="assets/badges/browser.svg"></a>
  <img alt="Python 3.11" src="assets/badges/python.svg">
</p>

The weights are at [simulacra-inc/chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi) on Hugging Face.

## Benchmarks

Accuracy with the English word dictionary, against Haqumei, a front end built on a dictionary and rules, and speed with
chibi-runtime in Chrome on an Apple M5, on one thread. JSUT has readings and accents written by people, and JKYB the
accepted readings of its kanji.

<table><tr>
<td><img src="assets/benchmarks-accuracy.png" alt="Accuracy of chibi-yomi and Haqumei" width="420"></td>
<td><img src="assets/benchmarks-speed.png" alt="Time per sentence in the browser" width="420"></td>
</tr></table>

| Evaluation set | chibi-yomi | Haqumei 0.12.4 |
|---|---:|---:|
| Sentence readings, JSUT (1,000 sentences) | 83.5% | 85.3% |
| Accent types, JSUT phrases | 85.6% | 85.7% |
| Kanji readings, JKYB (13,536 sentences) | 97.4% | 99.3% |
| Numbers, synthetic (335 sentences) | 85.4% | 57.0% |
| English words, synthetic (316 sentences) | 83.5% | 57.3% |

The synthetic sets are held-out sentences of the synthetic data an LLM wrote, scored against its readings, which favors
chibi-yomi; where English words can be read more than one way, an LLM listed the readings in use, and any of them
counts. In the browser, a sentence takes 4.4 ms with relaxed SIMD and 14.2 ms with SIMD, with the 6.8 MB int4 file
and 11.1 MB of WebAssembly memory.

## Architecture

<p align="center"><img src="assets/architecture.png" alt="The network of chibi-yomi" width="900"></p>

A Transformer encoder reads the characters of a sentence. The reading head widens each character into six slots and
gives each slot a kana or a blank (CTC); the accent head, a Transformer decoder that reads the moras of that reading and
attends to the characters, tells after which mora the pitch falls, where phrases and pauses break, and which vowels are
said long. From these, chibi-yomi writes layer 1 for chibi-tts: phonemes, each with a pitch value from 0 to 3.

## Requirements

- Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Reading needs PyTorch, NumPy and safetensors, and runs on a
  CPU.
- Making the data and training also need Haqumei 0.12.4, pyarrow and huggingface-hub (the `data` extra) and a
  [Modal](https://modal.com) account (the `modal` extra).

## Install

```sh
git clone https://github.com/simulacra-inc/chibi-yomi.git
cd chibi-yomi
uv sync
```

## Quick start

A checkpoint is a folder with `model.safetensors` and `config.json`. The package holds the English word dictionary as
`chibi_yomi.WORDS`; with it, English words such as push and phrases such as thank you are read in kana. Some units
written in letters, such as the kV of 12kV, are read as units right after a number, with or without the dictionary.
The released checkpoint is downloaded with the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```sh
hf download simulacra-inc/chibi-yomi model.safetensors config.json --local-dir runs/base
```

```python
import chibi_yomi

reader = chibi_yomi.load("runs/base")
reader.set_dictionary(chibi_yomi.WORDS)
r = reader.read("変更をpushしました！")
print(r.tokens)    # ヘンコウヲ/プ'ッシュシマシタ: ' after the mora the pitch falls after, / between accent phrases
print(r.symbols)   # layer 1 for chibi-tts: ['<bos>', 'h', 'e', 'N', 'k', 'o', 'o', 'o', '<sp>', 'p', 'u', ...]
print(r.pitch)     # a pitch value from 0 to 3 for each symbol
```

A sentence with nothing to read raises `chibi_yomi.NothingToRead`.

### Your own words

```python
reader.add_word("深津", "フカ'ツ")                          # one word
reader.add_dictionary("my-words.tsv")                    # a file of them
reader.read("東雲さんです。", words=[("東雲", "シノ'ノメ")])   # for these sentences alone, before the dictionary's
```

A reading is katakana, with long vowels as ー. `'` comes after the mora the pitch falls after: `フカ'ツ`, `サクラ'` (after
the word) or `'サクラ` (it does not fall). Without `'` the model decides, unlike in `tokens`, where a phrase without it is
flat. A dictionary file has the line `chibi-yomi-words 3`, then a word, a tab and its reading a line.

The longest word at each place is taken. A word is found wherever it is written, so 京都 is also found in 東京都: add 東京都
too. English words of four or more letters and phrases are found in any case; shorter ones and those with digits, such as
GPT and iPhone15, as they are written and not inside a longer run.

## Command line

```sh
uv run chibi-yomi read runs/base "今日はいい天気ですね。" --dictionary src/chibi_yomi/words.tsv
```

The command also has `prepare <step>`, `train`, `evaluate` and `checkpoint`; `uv run chibi-yomi --help` lists them.

## Training

Training has two stages on Modal. The model first learns from 31 million sentences of Japanese Wikipedia with readings
and accents from Haqumei (2.6 hours on one H100), and then from synthetic data an LLM wrote, with Wikipedia sentences
mixed in and the synthetic sentences with English words shown twice (9 minutes). The synthetic data, `dataset.jsonl`
below, is not public.

```sh
uv sync --extra data --extra modal
uv run modal run src/chibi_yomi/modal/app.py::upload --dataset dataset.jsonl --jsut-label jsut-label/ \
    --jkyb common_kanji_source.jsonl --cv test.jsonl --ita ita-corpus/
uv run modal run --detach src/chibi_yomi/modal/app.py::prepare   # evaluation sets, training data, dictionary
uv run modal run --detach src/chibi_yomi/modal/app.py::recipe    # pretraining, fine-tuning, checkpoint
uv run modal volume get chibi-yomi-data /runs/base runs/
uv run modal volume get --force chibi-yomi-data /data/words.tsv src/chibi_yomi/words.tsv
```

To run a model you trained in the browser, convert it and load it with
[chibi-runtime](https://github.com/simulacra-inc/chibi-runtime#your-own-model).

## Acknowledgements

- Pretraining uses sentences of Japanese Wikipedia ([wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia),
  20231101.ja, CC BY-SA 4.0).
- [Haqumei](https://github.com/o24s/haqumei) (Apache-2.0) gives the readings and accents of pretraining, the accents of
  fine-tuning and the baseline of the benchmarks.
- The benchmarks use [jsut-label](https://github.com/sarulab-speech/jsut-label),
  [JKYB-Parakeet](https://github.com/Parakeet-Inc/Joyo-Kanji-Yomi-Benchmark-Parakeet-Edition) (MIT),
  [common-voice-ja-accepted-spellings](https://huggingface.co/datasets/sakasegawa/common-voice-ja-accepted-spellings)
  (CC0) and the [ITA corpus](https://github.com/mmorise/ita-corpus).

## License

The code and the weights are under the Apache License 2.0 ([LICENSE](LICENSE)).
