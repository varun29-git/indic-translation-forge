#!/usr/bin/env python3
"""CPU-only regression checks for lossless literal protection."""

from __future__ import annotations

from literal_protection import (
    LiteralIntegrityError,
    find_literal_spans,
    is_equation_line,
    protect_literals,
    restore_literals,
)
from indictrans2_ct2_pipeline import chunk_document


def round_trip(source: str) -> None:
    protected, replacements = protect_literals(source, source_index=7)
    assert replacements, f"Expected a protected literal: {source!r}"
    restored = restore_literals(protected, replacements)
    assert restored == source, (source, protected, restored)


def main() -> None:
    tick = chr(96)
    code_fence = tick * 3
    document = (
        "Before the example.\n"
        f"{code_fence}python\nx = 1\n{code_fence}\n"
        r"y = \frac{a}{b}" "\n"
        "After the example.\n"
    )
    chunks = list(chunk_document(document, limit=720))
    assert f"{code_fence}python\nx = 1\n{code_fence}\n" in chunks
    assert r"y = \frac{a}{b}" "\n" in chunks

    round_trip(
        "Solve $x^2 + 2x + 1 = 0$ and report the result in Hindi. "
        "The price changed from $5 to $10."
    )
    round_trip(
        "The following holds:\n"
        r"\[ E = mc^2 \]" "\n"
        "This equation relates mass and energy."
    )
    round_trip(
        "Use the identity:\n"
        r"\begin{align} f(x) &= x^2 \\ g(x) &= \sqrt{x} \end{align}"
    )
    round_trip(
        "Compute this expression:\n"
        r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}" "\n"
        "Then select the positive root."
    )
    round_trip("Explain $x^2 = 4$ and then use \\frac{a}{b}.")
    round_trip(
        f"Run {tick}python train.py --lr 3e-4{tick} after reading:\n"
        f"{tick}{tick}{tick}python\nprint('do not translate')\n{tick}{tick}{tick}"
    )
    round_trip(
        f"Use this configuration exactly: {tick}{tick}{tick}json\n"
        f'{{"batch_tokens": 65536, "beam_size": 1}}\n{tick}{tick}{tick} Then restart.'
    )
    round_trip(
        "Verify SHA-256 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef, "
        "record UUID 550e8400-e29b-41d4-a716-446655440000, and read "
        "https://example.com/release?id=42 before emailing ops@example.com."
    )
    url_with_equation_like_query = "Read https://example.com/run?id=42 before continuing."
    url_spans = find_literal_spans(url_with_equation_like_query)
    assert [(url_with_equation_like_query[span.start : span.end], span.kind) for span in url_spans] == [
        ("https://example.com/run?id=42", "url")
    ]
    assert is_equation_line(r"E = mc^2")
    assert not is_equation_line(r"The derivative is \frac{dy}{dx} for this curve.")
    tex_source = r"The derivative is \frac{dy}{dx} for this curve."
    tex_spans = find_literal_spans(tex_source)
    assert [(tex_source[span.start : span.end], span.kind) for span in tex_spans] == [
        (r"\frac{dy}{dx}", "math")
    ]
    foreign_source = "The building is called 楼, a word shown in the original source."
    foreign_spans = find_literal_spans(foreign_source, protect_foreign_scripts=True)
    assert [(foreign_source[span.start : span.end], span.kind) for span in foreign_spans] == [
        ("楼", "entity")
    ]
    assert not find_literal_spans("हिंदी अनुवाद सामान्य गद्य है।")
    round_trip(foreign_source)
    prose_dash = 'And voila! There you have it - a brand new handmade candle!'
    protected_dash, dash_replacements = protect_literals(prose_dash, source_index=10)
    assert protected_dash == prose_dash and not dash_replacements
    round_trip("Keep the compact formula x - y unchanged.")
    currency = "The price changed from $5 to $10."
    protected_currency, currency_replacements = protect_literals(currency, source_index=9)
    assert protected_currency == currency and not currency_replacements


    source = "The value is $x + 1$."
    protected, replacements = protect_literals(source, source_index=8)
    proxy = next(iter(replacements))
    try:
        restore_literals(protected.replace(proxy, ""), replacements)
    except LiteralIntegrityError:
        pass
    else:
        raise AssertionError("Missing proxy must fail closed")

    try:
        restore_literals(f"{protected} {proxy}", replacements)
    except LiteralIntegrityError:
        pass
    else:
        raise AssertionError("Duplicated proxy must fail closed")

    print("literal protection checks passed")


if __name__ == "__main__":
    main()
