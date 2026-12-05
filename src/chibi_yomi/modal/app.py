"""Every step on Modal: the data, the training and the evaluation. Files live in the Volume "chibi-yomi-data":

    /sources/      what you upload: the synthetic data and the evaluation sources (upload)
    /evalsets/     the evaluation sets
    /wikipedia/    wikimedia/wikipedia 20231101.ja and the sentences cut from it
    /data/         training data (npz), the character table and the English word dictionary (words.tsv)
    /runs/<run>/   a training run's best.pt, last.pt and log, and /runs/<name>/ the recipe's checkpoint folder

Usage (from the repository):

    modal run src/chibi_yomi/modal/app.py::upload --dataset dataset.jsonl --jsut-label jsut-label/ \
        --jkyb common_kanji_source.jsonl --cv test.jsonl --ita ita-corpus/ [--accepted accepted.jsonl]
    modal run --detach src/chibi_yomi/modal/app.py::prepare             # data: about an hour
    modal run src/chibi_yomi/modal/app.py::words                        # the English word dictionary alone
    modal run src/chibi_yomi/modal/app.py::evalsets                     # the evaluation sets alone
    modal run --detach src/chibi_yomi/modal/app.py::recipe              # pretraining, fine-tuning, the checkpoint
    modal run src/chibi_yomi/modal/app.py::evaluate --models "base=/vol/runs/base" --haqumei
    modal volume get chibi-yomi-data /runs/base runs/
    modal volume get --force chibi-yomi-data /data/words.tsv src/chibi_yomi/words.tsv     # then commit it

``prepare`` and ``recipe`` run as one function in the cloud that calls the others, so they go on with --detach
after this computer disconnects. A training run that stops (a preempted machine) starts again and continues from
its last.pt.
"""
import shlex
from pathlib import Path

import modal

app = modal.App("chibi-yomi")
volume = modal.Volume.from_name("chibi-yomi-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.10.0", "numpy<3", "safetensors>=0.4", "pyarrow>=15", "huggingface-hub>=0.34,<2",
                 "haqumei==0.12.4")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_python_source("chibi_yomi", ignore=[])     # the default takes only .py, not prepare/*.tsv
)
V = Path("/vol")
SOURCES, EVALSETS, WIKI, DATA, RUNS = V / "sources", V / "evalsets", V / "wikipedia", V / "data", V / "runs"
ACCEPTED = SOURCES / "synthetic-accepted.jsonl"     # the accepted readings of the synthetic sentences, if uploaded
WIKI_FILES = 15

# The recipe: pretraining on all of Wikipedia, then fine-tuning on the synthetic data with three of the sixteen
# shards of the last Wikipedia file mixed in, and with the synthetic sentences that have Latin letters shown twice.
PRETRAIN = ("--steps 120000 --batch 512 --lr 1e-3 --warmup 2000 --eval-every 5000 "
            "--valid /vol/data/wiki-valid.npz --valid /vol/data/synthetic-valid.npz")
FINETUNE = ("--data /vol/data/synthetic-train.npz --data /vol/data/wiki-14.npz@0,1,2 "
            "--data /vol/data/synthetic-english.npz "
            "--valid /vol/data/wiki-valid.npz --valid /vol/data/synthetic-valid.npz "
            "--steps 12000 --batch 128 --lr 3e-4 --warmup 400 --eval-every 1000")


# --- Data -----------------------------------------------------------------------------------------------------

def build_evalsets():
    from chibi_yomi.prepare.evalsets import build
    print(build(EVALSETS, SOURCES / "jsut-label", SOURCES / "jkyb.jsonl", SOURCES / "cv-test.jsonl", SOURCES / "ita",
                SOURCES / "dataset.jsonl", ACCEPTED if ACCEPTED.exists() else None))


@app.function(image=image, volumes={"/vol": volume}, timeout=3600, cpu=2, memory=8192)
def evalsets():
    """The evaluation sets alone."""
    volume.reload()
    build_evalsets()
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, timeout=3 * 3600, cpu=4, memory=8192)
def sources():
    """The evaluation sets, which Wikipedia's sentences are kept apart from, and Wikipedia."""
    from huggingface_hub import snapshot_download

    build_evalsets()
    snapshot_download("wikimedia/wikipedia", repo_type="dataset", allow_patterns=["20231101.ja/*"],
                      local_dir=WIKI / "raw")
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, timeout=3 * 3600, cpu=2, memory=8192, max_containers=15)
def extract(k: int):
    from chibi_yomi.prepare import wikipedia as W
    volume.reload()
    files = sorted((WIKI / "raw/20231101.ja").glob("train-*.parquet"))
    excluded = W.Excluded((EVALSETS / "exclude.txt").read_text(encoding="utf-8").splitlines())
    (WIKI / "sentences").mkdir(parents=True, exist_ok=True)
    counts = W.extract(files[k], WIKI / f"sentences/part-{k:02d}.txt.gz", excluded)
    volume.commit()
    return files[k].name, counts


@app.function(image=image, volumes={"/vol": volume}, timeout=3600, cpu=4, memory=32768)
def dedupe():
    from chibi_yomi.prepare import wikipedia as W
    volume.reload()
    before, after = W.dedupe(sorted((WIKI / "sentences").glob("part-*.txt.gz")))
    volume.commit()
    return before, after


@app.function(image=image, volumes={"/vol": volume}, timeout=6 * 3600, cpu=16, memory=32768, max_containers=15)
def label(k: int):
    from chibi_yomi.prepare import wikipedia as W
    volume.reload()
    DATA.mkdir(parents=True, exist_ok=True)
    counts, valid = W.label_part(WIKI / f"sentences/part-{k:02d}.txt.gz", DATA / f"wiki-{k:02d}.npz", workers=16)
    volume.commit()
    return counts, valid


@app.function(image=image, volumes={"/vol": volume}, timeout=6 * 3600, cpu=16, memory=32768)
def finish(valid: list):
    """Wikipedia's validation sentences, the synthetic data and the character table."""
    from chibi_yomi import data
    from chibi_yomi.prepare import synthetic, vocab
    volume.reload()
    print("wiki-valid", data.save(DATA / "wiki-valid.npz", [tuple(r) for r in valid]))
    print(synthetic.write(SOURCES / "dataset.jsonl", DATA, workers=16))
    print(vocab.vocab([DATA / f"wiki-{k:02d}.npz" for k in range(WIKI_FILES)], [DATA / "synthetic-train.npz"],
                      DATA / "chars.json"), "characters")
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, timeout=6 * 3600, cpu=16, memory=32768)
def words():
    """The English word dictionary, from Wikipedia's sentences and the synthetic data."""
    from chibi_yomi.prepare import english
    volume.reload()
    DATA.mkdir(parents=True, exist_ok=True)
    print(english.build(sorted((WIKI / "sentences").glob("part-*.txt.gz")), SOURCES / "dataset.jsonl",
                        DATA / "words.tsv", workers=16))
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, timeout=24 * 3600)
def prepare_all():
    """Every data step in order."""
    sources.remote()
    for name, counts in extract.map(range(WIKI_FILES)):
        print(name, counts)
    print("sentences (before and after removing repeats):", dedupe.remote())
    valid = []
    for k, (counts, rows) in enumerate(label.map(range(WIKI_FILES))):
        print(f"wiki-{k:02d}", counts)
        valid += rows
    finish.remote(valid)
    words.remote()


# --- Training and evaluation ----------------------------------------------------------------------------------

@app.function(image=image, gpu=["H100", "A100-80GB"], volumes={"/vol": volume}, timeout=24 * 3600, memory=65536, cpu=8,
              retries=modal.Retries(max_retries=3, initial_delay=10.0))
def train(run: str, args: str):
    """chibi-yomi train with --out /vol/runs/<run>. The Volume is committed every five minutes, so that a restarted run
    finds its last.pt."""
    import threading

    from chibi_yomi.train import main
    volume.reload()
    stop = threading.Event()

    def commit_often():
        while not stop.wait(300):
            volume.commit()

    threading.Thread(target=commit_often, daemon=True).start()
    try:
        main(["--out", str(RUNS / run), *shlex.split(args)])
    finally:
        stop.set()
        volume.commit()
    return (RUNS / run / "train.log").read_text().splitlines()[-1]


@app.function(image=image, volumes={"/vol": volume}, timeout=3600)
def keep(run: str, name: str, version: str):
    """The run's best.pt as the checkpoint folder /vol/runs/<name>."""
    from chibi_yomi.train import checkpoint
    volume.reload()
    checkpoint(RUNS / run / "best.pt", RUNS / name, f"chibi-yomi-{name}", version)
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, timeout=24 * 3600)
def recipe_all(name: str, commit: str, version: str):
    pretrain, finetune = f"{name}-pretrain", f"{name}-finetune"
    data = " ".join(f"--data /vol/data/wiki-{k:02d}.npz" for k in range(WIKI_FILES))
    print(pretrain, train.remote(pretrain, f"--commit {commit} --chars /vol/data/chars.json {data} {PRETRAIN}"))
    print(finetune, train.remote(finetune, f"--commit {commit} --init /vol/runs/{pretrain}/last.pt {FINETUNE}"))
    keep.remote(finetune, name, version)


@app.function(image=image, volumes={"/vol": volume}, timeout=6 * 3600, cpu=8, memory=16384)
def evaluate_models(models: str, haqumei: bool):
    """Every model reads with the dictionary in /vol/data/words.tsv."""
    from chibi_yomi.cli import main
    volume.reload()
    out = RUNS / "evaluations"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{abs(hash(models)) % 10**8}.md"
    main(["evaluate", *models.split(), "--sets", str(EVALSETS), "--dictionary", str(DATA / "words.tsv"),
          "--out", str(path)] + (["--haqumei"] if haqumei else []))
    volume.commit()
    return path.read_text(encoding="utf-8")


# --- Entry points (run on this computer) -----------------------------------------------------------------------

@app.local_entrypoint()
def upload(dataset: str, jsut_label: str, jkyb: str, cv: str, ita: str, accepted: str = ""):
    with volume.batch_upload(force=True) as batch:
        batch.put_file(dataset, "/sources/dataset.jsonl")
        if accepted:
            batch.put_file(accepted, "/sources/synthetic-accepted.jsonl")
        for name in ("text_kana/basic5000.yaml", "e2e_symbol/phoneme.yaml"):
            batch.put_file(Path(jsut_label) / name, f"/sources/jsut-label/{name}")
        batch.put_file(jkyb, "/sources/jkyb.jsonl")
        batch.put_file(cv, "/sources/cv-test.jsonl")
        for name in ("emotion_transcript_ruby_utf8.txt", "recitation_transcript_ruby_utf8.txt"):
            batch.put_file(Path(ita) / name, f"/sources/ita/{name}")
    print("uploaded")


@app.local_entrypoint()
def prepare():
    prepare_all.remote()


@app.local_entrypoint()
def recipe(name: str = "base"):
    import datetime

    from chibi_yomi.config import commit
    recipe_all.remote(name, commit(), datetime.date.today().isoformat())


@app.local_entrypoint()
def evaluate(models: str, haqumei: bool = False):
    print(evaluate_models.remote(models, haqumei))
