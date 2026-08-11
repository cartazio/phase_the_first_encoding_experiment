from __future__ import annotations

import regex

from phase_the_first.grapheme_packets import (
    LexicalClass,
    decode_packets,
    iter_grapheme_runs,
    iter_graphemes,
    pack_grapheme_runs,
)


def test_ascii_fast_path_matches_full_grapheme_engine() -> None:
    text = "alpha\r\nβe\u0301 👩🏽‍💻!\nZ"
    data = text.encode()
    fast = [item.text for item in iter_graphemes(data)]
    reference = regex.findall(r"\X", text)
    assert fast == reference
    assert b"".join(item.payload for item in iter_graphemes(data)) == data


def test_lexical_runs_are_grapheme_aware() -> None:
    data = "abé\u0301 12\n🙂!".encode()
    runs = list(iter_grapheme_runs(data))
    assert [run.lexical_class for run in runs] == [
        LexicalClass.LETTER,
        LexicalClass.WHITESPACE,
        LexicalClass.NUMBER,
        LexicalClass.NEWLINE,
        LexicalClass.SYMBOL,
        LexicalClass.PUNCTUATION,
    ]
    assert [len(run.graphemes) for run in runs] == [3, 1, 2, 1, 1, 1]
    assert b"".join(run.payload for run in runs) == data


def test_malformed_utf8_round_trips_as_typed_graphemes() -> None:
    data = b"ok\xff\x80done"
    graphemes = list(iter_graphemes(data))
    assert b"".join(item.payload for item in graphemes) == data
    invalid = [
        item
        for item in graphemes
        if item.lexical_class == LexicalClass.INVALID_UTF8
    ]
    assert [item.payload for item in invalid] == [b"\xff", b"\x80"]


def test_same_class_packets_never_cut_ordinary_graphemes() -> None:
    data = "abé\u0301cd 123".encode()
    packets = list(pack_grapheme_runs(data, byte_capacity=6, maximum_runs=1))
    assert decode_packets(iter(packets)) == data
    assert all(len(packet.segments) == 1 for packet in packets)
    assert all(not packet.contains_overflow_fragment for packet in packets)
    assert [packet.segments[0].lexical_class for packet in packets] == [
        LexicalClass.LETTER,
        LexicalClass.LETTER,
        LexicalClass.WHITESPACE,
        LexicalClass.NUMBER,
    ]


def test_unbounded_grapheme_uses_typed_overflow_fragments() -> None:
    data = ("a" + "\u0301" * 12).encode()
    packets = list(pack_grapheme_runs(data, byte_capacity=8, maximum_runs=4))
    assert decode_packets(iter(packets)) == data
    assert len(packets) > 1
    assert all(packet.contains_overflow_fragment for packet in packets)
    segments = [packet.segments[0] for packet in packets]
    assert segments[0].starts_on_grapheme_boundary
    assert not segments[0].ends_on_grapheme_boundary
    assert not segments[-1].starts_on_grapheme_boundary
    assert segments[-1].ends_on_grapheme_boundary
    assert segments[0].begins_run
    assert segments[-1].ends_run


def test_product_packet_packs_adjacent_lexical_runs() -> None:
    data = b"abc 12! xyz"
    same_class = list(
        pack_grapheme_runs(data, byte_capacity=16, maximum_runs=1)
    )
    product = list(pack_grapheme_runs(data, byte_capacity=16, maximum_runs=8))
    assert decode_packets(iter(product)) == data
    assert len(product) < len(same_class)
    assert len(product) == 1
    assert [segment.lexical_class for segment in product[0].segments] == [
        LexicalClass.LETTER,
        LexicalClass.WHITESPACE,
        LexicalClass.NUMBER,
        LexicalClass.PUNCTUATION,
        LexicalClass.WHITESPACE,
        LexicalClass.LETTER,
    ]


def test_ascii_island_fast_path_matches_reference_at_boundary_cases() -> None:
    samples = [
        "AβB",
        "\r\nβ\r\n",
        "a\u0301b",
        "x\u0600A y",
        "A👩‍💻B",
        "ab🇺🇸cd",
        "1\ufe0f\u20e3!",
    ]
    for text in samples:
        assert [item.text for item in iter_graphemes(text.encode())] == regex.findall(
            r"\X", text
        )


def test_oversized_first_grapheme_keeps_run_begin_after_prior_packet() -> None:
    data = (" " + "a" + "\u0301" * 12).encode()
    packets = list(pack_grapheme_runs(data, byte_capacity=8, maximum_runs=4))
    assert decode_packets(iter(packets)) == data
    overflow = [packet for packet in packets if packet.contains_overflow_fragment]
    assert overflow
    assert overflow[0].segments[0].begins_run
