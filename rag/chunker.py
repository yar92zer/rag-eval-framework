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
    """Прочитать все *.md из docs_dir.

    Вернуть словарь {имя файла: текст}, отсортированный по имени,
    чтобы результат был одинаковым при каждом запуске.
    Читать строго в utf-8: на Windows кодировка по умолчанию cp1251.
    Пустая папка — ошибка (FileNotFoundError или ValueError), а не пустой dict.
    """
    # TODO: реализовать
    raise NotImplementedError


def split_by_sections(doc_name: str, text: str) -> list[Chunk]:
    """Разбить один документ на куски по заголовкам "## ".

    - Каждый раздел "## ..." даёт один Chunk с doc=doc_name и section=заголовок.
    - Заголовок "# ..." и вступление до первого "##": решить и объяснить,
      отдельный ли это кусок (например, section="Введение") или он отбрасывается.
    - В text стоит добавить название документа и раздела: короткий раздел
      без контекста плохо находится по эмбеддингу.
    - Пустые разделы пропускать.

    Вернуть список Chunk в порядке появления разделов.
    """
    # TODO: реализовать
    raise NotImplementedError


def chunk_documents(docs_dir: Path) -> list[Chunk]:
    """Загрузить все документы и нарезать их на куски.

    Вернуть плоский список Chunk по всем документам.
    Проверить, что все id уникальны; при дубле упасть с ValueError,
    иначе Chroma молча перезапишет кусок.
    """
    # TODO: реализовать
    raise NotImplementedError
