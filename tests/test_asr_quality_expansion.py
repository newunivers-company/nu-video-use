from pathlib import Path

import asr_quality_expansion as expansion


def row(index: int, gender: str) -> expansion.FleursRow:
    return expansion.FleursRow(
        prompt_id=str(index),
        filename=f"{index}.wav",
        raw_text=f"raw {index}",
        text=f"text {index}",
        num_samples=16000,
        gender=gender,
    )


def test_select_rows_is_unique_and_gender_balanced():
    rows = [row(index, "MALE" if index % 2 else "FEMALE") for index in range(80)]

    singles, males, females = expansion.select_rows(rows)

    assert len(singles) == 25
    assert len(males) == len(females) == 10
    assert all(item.gender == "MALE" for item in males)
    assert all(item.gender == "FEMALE" for item in females)
    assert len({item.prompt_id for item in [*singles, *males, *females]}) == 45


def test_fleurs_urls_are_pinned_to_immutable_revision():
    tsv, archive = expansion._fleurs_urls("ja_jp")

    assert expansion.FLEURS_REVISION in tsv
    assert expansion.FLEURS_REVISION in archive
    assert tsv.endswith("test.tsv?download=true")
    assert archive.endswith("audio/test.tar.gz?download=true")


def test_read_fleurs_rows_parses_official_tsv_shape(tmp_path: Path):
    tsv = tmp_path / "test.tsv"
    tsv.write_text(
        "42\tclip.wav\traw text\tnormalized text\tchars\t32000\tFEMALE\n",
        encoding="utf-8",
    )

    rows = expansion.read_fleurs_rows(tsv)

    assert rows == [expansion.FleursRow(
        prompt_id="42",
        filename="clip.wav",
        raw_text="raw text",
        text="normalized text",
        num_samples=32000,
        gender="FEMALE",
    )]


def test_parenthetical_latin_gloss_becomes_a_source_grounded_text_variant():
    item = expansion.FleursRow(
        prompt_id="1",
        filename="one.wav",
        raw_text="卡帕内多（Carpanedo）参加了比赛。",
        text="卡 帕 内 多 carpanedo 参 加 了 比 赛",
        num_samples=16000,
        gender="FEMALE",
    )

    assert expansion.text_variants(item) == [
        "卡 帕 内 多 carpanedo 参 加 了 比 赛",
        "卡 帕 内 多 参 加 了 比 赛",
    ]


def test_non_parenthetical_acronym_is_not_silently_removed():
    item = expansion.FleursRow(
        prompt_id="2",
        filename="two.wav",
        raw_text="UN 부대가 도착했다.",
        text="un 부대가 도착했다",
        num_samples=16000,
        gender="MALE",
    )

    assert expansion.text_variants(item) == ["un 부대가 도착했다"]


def test_overlap_variants_include_both_orders_and_latin_gloss_omission():
    first = expansion.FleursRow(
        "1", "a.wav", "카파네도(Carpanedo)", "카파네도 carpanedo", 1, "MALE"
    )
    second = expansion.FleursRow(
        "2", "b.wav", "둘째 문장", "둘째 문장", 1, "FEMALE"
    )

    fields = expansion.combined_text_fields(
        [first, second], allow_reverse_order=True
    )

    assert fields["text"] == "카파네도 carpanedo 둘째 문장"
    assert set(fields["text_alternatives"]) == {
        "카파네도 둘째 문장",
        "둘째 문장 카파네도 carpanedo",
        "둘째 문장 카파네도",
    }
