# AGENTS.md

chibi-yomi is the readings and pitch accents of Japanese text, which chibi-tts reads. It trains the model and gives
simulacra-inc/chibi-runtime checkpoints and the Python package that is the reference for what the model computes;
chibi-runtime converts the checkpoints to GGUF and runs them in the browser. Nothing of GGUF, wasm or the browser
belongs here.

## Layout

- `src/chibi_yomi/`: `config.py` the checkpoint's settings and reading and writing a checkpoint folder, `model.py` the
  network, `infer.py` `load(folder)` and the computation stage by stage, which chibi-runtime dumps as its reference,
  `text.py` the model's text processing (kana, layer 1), `words.py` the lookup in a dictionary, `words.tsv` the English
  word dictionary (`chibi_yomi.WORDS`), `data.py` the training data as `train.py` reads it, `prepare/` one module per
  source or step that makes data (Haqumei's labels, Wikipedia, the synthetic data, the character table, the dictionary
  and `checked-readings.tsv`, its corrected readings, the evaluation sets), `train.py`, `evaluate.py`, `cli.py` (the one
  command `chibi-yomi`: read, prepare <step>, train, evaluate, checkpoint) and `modal/app.py` for runs on Modal.
- `tests/`: shared fixtures in `conftest.py` and one `test_<module>.py` per module. Data and runs stay out of Git.
- `assets/`: the README's images and the icon for the repository's social image. The benchmark figures are drawn by
  a script shared with the other chibi repositories, outside them.
- `huggingface/README.md`: the card of the Hugging Face repository.

## Checkpoints

- A checkpoint is a folder: `model.safetensors`, float32 under the names `model.py` gives, and `config.json` with
  `format`, `model`, `name`, `version`, `license`, `source` (this repository and the commit), `data` (the credits of the
  training data) and every constant the computation uses. Nothing is filled in from a default.
- A change of a parameter's name or shape, or of a key's meaning, raises `format`.
- A dictionary is not part of a checkpoint. The standard one is made on Modal and kept in Git, with English words alone
  (first line `chibi-yomi-words 2`); a user's has any words, with accents (`chibi-yomi-words 3`).

## Code

- Comments are English, few, and say only what the code cannot: a quirk and the failure it causes, a measured value with
  its condition and date, a constraint, or why the simpler way was rejected.
- A file approaching 500 lines calls for a review of its responsibilities; split it along a coherent part.
- No fallback: fail loudly rather than degrade silently. One path: no options the released recipe does not use.
- A failing test points to a defect; no test fails on a deliberate change of wording, a name or a configured value.
- Training longer than about 15 minutes runs on Modal.

## Publishing

- The Hugging Face repository simulacra-inc/chibi-yomi holds the released checkpoint and the English word dictionary
  `words.tsv` at its top with `huggingface/README.md` as its card. chibi-runtime adds its GGUF files under
  `chibi-runtime/`; speech.cpp's files go to a repository of their own, simulacra-inc/chibi-yomi-GGUF, since its catalog
  takes only GGUF files at a repository's top.
- A release is the version of `pyproject.toml`, tagged `v<version>` here and on Hugging Face when its files are uploaded:

  ```sh
  hf upload simulacra-inc/chibi-yomi runs/base . --include model.safetensors --include config.json
  hf upload simulacra-inc/chibi-yomi src/chibi_yomi/words.tsv words.tsv
  hf upload simulacra-inc/chibi-yomi huggingface/README.md README.md
  hf repos tag create simulacra-inc/chibi-yomi v0.1.0
  git tag v0.1.0 && git push origin v0.1.0
  ```

## Workflow

- `uv run pytest` before committing. Commit to main as the work goes, with one English sentence in the imperative and a
  body that says what and why.
- No docs/: this file and a short README.md are the documentation.
- The released checkpoint was converted once from an earlier version of this code; no code here reads its forms.
