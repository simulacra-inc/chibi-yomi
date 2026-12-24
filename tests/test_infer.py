import pytest
import torch

import chibi_yomi
from chibi_yomi.text import layer1


@pytest.fixture(scope="module")
def reader(untrained_folder):
    return chibi_yomi.load(untrained_folder)


def test_a_batch_reads_as_each_sentence_alone(reader, sentences):
    together = reader.read_tokens(sentences, batch=3)
    alone = [reader.read_tokens([s])[0] for s in sentences]
    assert [t[1:] for t in together] == [t[1:] for t in alone]


def test_dictionary_words_replace_english_in_any_case_and_can_be_added(reader, tmp_path):
    assert reader.prepare("変更をpushした") == ("変更をpushした", [])
    path = tmp_path / "words.tsv"
    path.write_text("chibi-yomi-words 2\npush\tプッシュ\n", encoding="utf-8")
    assert reader.set_dictionary(path) == 1
    reader.add_word("Review", "レビュー")
    assert reader.prepare("PUSHとreviewとITとpushed")[0] == "プッシュとレビューとITとpushed"
    assert reader.add_dictionary(path) == 2
    assert reader.set_dictionary(path) == 1
    assert reader.prepare("review")[0] == "review"


def test_the_stages_called_one_by_one_give_what_read_gives(reader):
    text, spans = reader.prepare("変更をしました🙂", [("変更", "ヘ'ンコー")])
    with torch.no_grad():
        ids, mask = reader.char_ids([text])
        memory = reader.encode(ids, mask)
        kana, places = reader.decode_kana(*reader.kana_log_probs(memory, mask), [spans])[0]
        mora_ids, mora_mask, moras = reader.mora_ids([kana])
        heads = reader.accent(mora_ids, mora_mask, memory, mask)
    tokens, long = reader.tokens(moras[0], spans, places, *(head[0] for head in heads))
    assert reader.read_tokens([text], words=[("変更", "ヘ'ンコー")])[0] == (text, tokens, kana, long)
    assert tokens.startswith("ヘ'ンコー")


def test_words_given_with_a_sentence_are_for_it_alone_and_come_before_the_dictionary(reader):
    reader.add_word("東京", "ヒガ'シ")
    given = reader.read_tokens(["東京へ行こう!"], words=[("東京", "'ニシ")])[0]
    assert given[1].startswith("ニシ") and given[0] == "東京へ行こう!"
    assert reader.read_tokens(["東京へ行こう!"])[0][1].startswith("ヒガ'シ")


def test_read_gives_layer1_of_its_reading(reader, sentences):
    for s in sentences:
        try:
            r = reader.read(s)
        except ValueError:            # an untrained model may read nothing, or kana layer 1 has no phonemes for
            continue
        assert (r.symbols, r.pitch) == layer1(r.text, r.tokens, r.long)
        assert r.symbols[0] == "<bos>" and r.symbols[-1] == "<eos>" and len(r.symbols) == len(r.pitch)


def test_a_sentence_longer_than_the_model_is_refused(reader):
    with pytest.raises(ValueError):
        reader.read_tokens(["あ" * (reader.config["max_chars"] + 1)])
