"""
Document Loader for FoodieHelp AI
Extracts plain text and structured metadata from JSON article KBs, TXT, PDF, and DOCX files.
Never indexes instructions, regression tests, prompts, or raw reference notes as customer-facing text.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Dict, Any
import pypdf
import docx


LEGACY_CONFLICT_METADATA: Dict[str, Dict[str, Any]] = {
    "delivery_policy.txt": {
        "source_id": "D_LEGACY_DEMO",
        "conflict_flagged": True,
        "superseded_by": "DEL01,DEL02",
        "priority": "legacy_demo",
        "conflict_note": "Legacy 25-45 min ETA and INR 100 late coupon conflict with DEL01/DEL02.",
    },
    "missing_item_policy.txt": {
        "source_id": "D_LEGACY_DEMO",
        "conflict_flagged": True,
        "superseded_by": "MIS01",
        "priority": "legacy_demo",
        "conflict_note": "Legacy 24-hour missing item cutoff conflicts with MIS01.",
    },
    "refund_policy.txt": {
        "source_id": "D_LEGACY_DEMO",
        "conflict_flagged": True,
        "superseded_by": "MIS01,CAN01,REF01,REF02,QLT01",
        "priority": "legacy_demo",
        "conflict_note": "Legacy 24h/4h/50%/100% limits reflect synthetic demo transactions only.",
    },
    "wrong_item_policy.txt": {
        "source_id": "D_LEGACY_DEMO",
        "conflict_flagged": True,
        "superseded_by": "QLT01,DIET01",
        "priority": "legacy_demo",
        "conflict_note": "Legacy 24h cutoff and auto-100% guarantee conflict with QLT01/DIET01.",
    },
    "cancellation_policy.txt": {
        "source_id": "D_LEGACY_DEMO",
        "conflict_flagged": True,
        "superseded_by": "CAN01,CAN02",
        "priority": "legacy_demo",
        "conflict_note": "Legacy 100%/50% tiers reflect FoodieHelp demo order transactions only.",
    },
    "customer_support_faq.txt": {
        "source_id": "D_LEGACY_DEMO",
        "conflict_flagged": True,
        "superseded_by": "DEL01,CAN01,MIS01,REF01,DIET01,HELP01",
        "priority": "legacy_demo",
        "conflict_note": "FAQ Q1-Q6 superseded by canonical articles; payment/address info non-conflicting.",
    },
    "packaging_and_hygiene_standards.docx": {
        "source_id": "D_LEGACY_DEMO",
        "conflict_flagged": True,
        "superseded_by": "SAFE01,QLT01",
        "priority": "legacy_demo",
        "conflict_note": "Tamper seal instant refund promise superseded by SAFE01; thermal segregation retained.",
    },
    "rider_safety_and_delivery_terms.pdf": {
        "source_id": "D",
        "conflict_flagged": False,
        "superseded_by": "",
        "priority": "unrelated_retained",
        "conflict_note": "",
    },
}


class LoadedDocument:
    """Holds extracted text and associated metadata for a document segment."""
    def __init__(self, text: str, metadata: Dict[str, Any]):
        self.text = text.strip()
        self.metadata = metadata

    def __repr__(self) -> str:
        source = self.metadata.get("source", "Unknown")
        page = self.metadata.get("page", 1)
        return f"<LoadedDocument source='{source}' page={page} length={len(self.text)}>"


class DocumentLoader:
    """Extracts text and metadata across JSON, TXT, PDF, and DOCX formats."""

    @staticmethod
    def _legacy_meta_for(file_name: str) -> Dict[str, Any]:
        return dict(
            LEGACY_CONFLICT_METADATA.get(
                file_name,
                {
                    "source_id": "D",
                    "conflict_flagged": False,
                    "superseded_by": "",
                    "priority": "unrelated_retained",
                    "conflict_note": "",
                },
            )
        )

    @staticmethod
    def load_json(file_path: Path) -> List[LoadedDocument]:
        """
        Load canonical one-article-per-topic JSON knowledge base.
        Indexes ONLY articles (title, aliases, answer); strictly excludes instructions,
        regression_tests, prompts, and raw external brand/reference strings from text.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        articles = payload.get("articles") if isinstance(payload, dict) else None
        if not isinstance(articles, list):
            return []

        docs: List[LoadedDocument] = []
        total = len(articles)
        for idx, art in enumerate(articles, start=1):
            if not isinstance(art, dict):
                continue
            art_id = str(art.get("id", f"ART{idx:02d}")).strip()
            title = str(art.get("title", "")).strip()
            answer = str(art.get("answer", "")).strip()
            aliases_list = [str(a).strip() for a in (art.get("aliases") or []) if str(a).strip()]
            if not title or not answer:
                continue

            # Keep combined text compact (<= 450 chars) so TextChunker preserves 1 article = 1 chunk
            aliases_str = ", ".join(aliases_list)
            searchable_text = f"{title}\n{aliases_str}\n{answer}" if aliases_str else f"{title}\n{answer}"

            metadata: Dict[str, Any] = {
                "source": file_path.name,
                "file_type": "json",
                "file_path": str(file_path),
                "page": idx,
                "total_pages": total,
                "article_id": art_id,
                "title": title,
                "aliases": " | ".join(aliases_list),
                "source_id": str(art.get("source", "D")).strip(),
                "section": str(art.get("section", "")).strip(),
                "related": str(art.get("related", "")).strip(),
                "reference": str(art.get("reference", "")).strip(),
                "canonical_answer": answer,
                "is_article": True,
                "conflict_flagged": False,
                "priority": "canonical",
            }
            docs.append(LoadedDocument(text=searchable_text, metadata=metadata))
        return docs

    @staticmethod
    def load_txt(file_path: Path) -> List[LoadedDocument]:
        """Load text from a .txt file."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError:
            with open(file_path, "r", encoding="latin-1") as f:
                content = f.read()

        if not content.strip():
            return []

        metadata = {
            "source": file_path.name,
            "file_type": "txt",
            "file_path": str(file_path),
            "page": 1,
            "total_pages": 1,
            **DocumentLoader._legacy_meta_for(file_path.name),
        }
        return [LoadedDocument(text=content, metadata=metadata)]

    @staticmethod
    def load_pdf(file_path: Path) -> List[LoadedDocument]:
        """Load text from a .pdf file, capturing per-page metadata."""
        docs: List[LoadedDocument] = []
        reader = pypdf.PdfReader(str(file_path))
        total_pages = len(reader.pages)

        for page_idx, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            if page_text.strip():
                metadata = {
                    "source": file_path.name,
                    "file_type": "pdf",
                    "file_path": str(file_path),
                    "page": page_idx + 1,
                    "total_pages": total_pages,
                    **DocumentLoader._legacy_meta_for(file_path.name),
                }
                docs.append(LoadedDocument(text=page_text, metadata=metadata))
        return docs

    @staticmethod
    def load_docx(file_path: Path) -> List[LoadedDocument]:
        """Load text from a .docx file."""
        doc = docx.Document(str(file_path))
        full_text: List[str] = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text.strip())

        joined_text = "\n\n".join(full_text)
        if not joined_text.strip():
            return []

        metadata = {
            "source": file_path.name,
            "file_type": "docx",
            "file_path": str(file_path),
            "page": 1,
            "total_pages": 1,
            **DocumentLoader._legacy_meta_for(file_path.name),
        }
        return [LoadedDocument(text=joined_text, metadata=metadata)]

    @classmethod
    def load_file(cls, file_path: Path) -> List[LoadedDocument]:
        """Dispatch document loading based on file extension."""
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext == ".json":
            return cls.load_json(path)
        elif ext == ".txt":
            return cls.load_txt(path)
        elif ext == ".pdf":
            return cls.load_pdf(path)
        elif ext == ".docx":
            return cls.load_docx(path)
        else:
            raise ValueError(f"Unsupported file format: {ext}. FoodieHelp supports .json, .txt, .pdf, and .docx.")

    @classmethod
    def load_directory(cls, directory_path: Path) -> List[LoadedDocument]:
        """Load all supported documents from a directory."""
        dir_path = Path(directory_path)
        all_docs: List[LoadedDocument] = []

        if not dir_path.exists():
            return all_docs

        for item in sorted(dir_path.iterdir()):
            if item.is_file() and item.suffix.lower() in [".json", ".txt", ".pdf", ".docx"]:
                try:
                    all_docs.extend(cls.load_file(item))
                except Exception as e:
                    print(f"Warning: Failed to load {item.name}: {e}")

        return all_docs

