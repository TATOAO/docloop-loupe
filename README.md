# docloop-loupe

Comparator for DOCX and PDF: finds page-by-page and content differences and locates them down to the character.

docloop-loupe is the comparator of [DocLoop](https://github.com/TATOAO/docloop-spec), a set of open-source projects that build a DOCX editor and renderer and improve it in a loop against Microsoft Word as the reference:

| Repository | Role |
|---|---|
| [docloop-spec](https://github.com/TATOAO/docloop-spec) | Interface specification, Word reference implementation, conformance suite |
| [docloop-press](https://github.com/TATOAO/docloop-press) | DOCX editor and renderer for people and agents |
| [docloop-loupe](https://github.com/TATOAO/docloop-loupe) | Comparator: page-by-page and content differences, down to the character |
| [docloop-ratchet](https://github.com/TATOAO/docloop-ratchet) | Iteration loop: improves implementations against Word, one gated change at a time |

Every implementation talks to the others only through the interfaces defined in [docloop-spec](https://github.com/TATOAO/docloop-spec). Several competing approaches may live here side by side, each with its own implementation ID.

## Status

Pre-alpha. Nothing is implemented yet.

## License

Apache License 2.0. See [LICENSE](LICENSE).

If you redistribute this software or a work derived from it, including in a commercial product, Apache-2.0 section 4(d) requires you to include the attribution in [NOTICE](NOTICE) in your documentation or wherever your third-party notices appear. If you use it in research or a publication, please cite it using [CITATION.cff](CITATION.cff).
