"""Нарезка markdown-документов на куски по разделам (заголовки ##)."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    """Кусок документа: единица индексации и поиска.

    id:      уникальный и стабильный между запусками ключ,
             например "03_deposits.md::Досрочное расторжение".
    text:    текст раздела, который уйдёт в эмбеддинг и в промпт.
    doc:     имя файла документа, например "03_deposits.md".
    section: заголовок раздела без "## ".
    """

    id: str
    text: str
    doc: str
    section: str


def load_documents(docs_dir: Path) -> dict[str, str]:
    """Прочитать все *.md из docs_dir в utf-8 и вернуть {имя файла: текст}."""
    paths = sorted(docs_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"В папке {docs_dir} нет файлов .md")
    return {path.name: path.read_text(encoding="utf-8") for path in paths}


def split_by_sections(doc_name: str, text: str) -> list[Chunk]:
    parts = text.split("\n## ")
    title = parts[0].splitlines()[0].removeprefix("# ").strip()
    chunks = []
    for part in parts[1:]:
        section, _, body = part.partition("\n")
        section = section.strip()
        body = body.strip()
        if not body:
            continue
        chunks.append(
            Chunk(
                id=f"{doc_name}::{section}",
                text=f"{title}\n{section}\n{body}",
                doc=doc_name,
                section=section,
            )
        )
    return chunks


def chunk_documents(docs_dir: Path) -> list[Chunk]:
    chunks = []
    for doc_name, text in load_documents(docs_dir).items():
        chunks.extend(split_by_sections(doc_name, text))
    ids = [chunk.id for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Найдены дубли id кусков")
    return chunks
