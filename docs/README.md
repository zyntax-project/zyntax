# Zyntax Documentation

This directory contains architectural and educational documentation for the Zyntax compiler project.

## Documentation Structure

### Core Architecture
- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Overall compiler architecture and design
- **[BYTECODE_FORMAT_SPEC.md](BYTECODE_FORMAT_SPEC.md)** - Bytecode format specification
- **[ASYNC_EFFECTS_FIBERS.md](ASYNC_EFFECTS_FIBERS.md)** - Async, effects and fibers: architecture and implementation
- **[PLUGIN_ARCHITECTURE.md](PLUGIN_ARCHITECTURE.md)** - Plugin system architecture
- **[tiered-compilation.md](tiered-compilation.md)** - Tiered compilation strategy
- **[EMBEDDING_SDK.md](EMBEDDING_SDK.md)** - Embedding Zyntax in Rust applications (zyntax_embed)
- **[SNAPSHOT_API.md](SNAPSHOT_API.md)** - Snapshot artifacts, installation and validated project caching

### Implementation Guides
- **[HIR_BUILDER_EXAMPLE.md](HIR_BUILDER_EXAMPLE.md)** - HIR (High-level Intermediate Representation) builder examples
- **[PATTERN_MATCHING.md](PATTERN_MATCHING.md)** - Pattern matching implementation and architecture
- **[STRINGS.md](STRINGS.md)** - ZynML strings and characters: positions, length, character literals and conversions
- **[SEQUENCES.md](SEQUENCES.md)** - ZynML lists, `for` loops, iterators and slices: what a loop goes over, what every iterator can do, positions and their errors
- **[REFERENCE_TYPES.md](REFERENCE_TYPES.md)** - Value-type vs `@reference` class semantics, the bi-modal memory model, and lowering

### Benchmarks
- **[ci-benchmark-machines.md](ci-benchmark-machines.md)** - The GitHub-hosted runners the benchmark pages run on, what GitHub documents about them, what each result records, and how to read the per-machine tabs

### Language Integrations
Located in [language-integrations/](language-integrations/) directory:
- **Zyn Parser** - Zig language parser implementation
- **[TypeScript](language-integrations/typescript/architecture.md)** - Native frontend architecture, [compatibility](language-integrations/typescript/compatibility.md) and [testing](language-integrations/typescript/testing.md)
- **[Cross-language imports](language-integrations/cross-language-imports.md)** - Language selection, type boundaries and symbol identity

## Other Documentation

### Project Root
- **[../README.md](../README.md)** - Main project README
- **Issues** - tracked in git-bug under `refs/bugs/*`: `git-bug pull`, then `git-bug bug --status open`

### Session Archives
Session-specific documentation is archived in `session-archive/` (untracked by git).
These documents capture implementation progress and decisions from specific development sessions
but are not intended as permanent reference material.

## Contributing to Documentation

When adding new documentation:
- **Architecture/Design docs**: Place in `docs/` root
- **Language integration docs**: Place in `docs/language-integrations/`
- **Session-specific status**: Place in `docs/session-archive/` (will not be committed)
- **Examples/Tutorials**: Place in `docs/` with descriptive names

Keep documentation:
- **Educational**: Focus on "why" not just "what"
- **Current**: Update when designs change
- **Accessible**: Use clear language and examples
- **Organized**: Follow the structure above
