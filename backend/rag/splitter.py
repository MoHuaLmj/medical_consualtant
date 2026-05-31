# backend/rag/splitter.py
from dataclasses import dataclass, field
from typing import List, Tuple, Dict
import re


@dataclass
class ParentChunk:
    content: str
    metadata: Dict[str, str] = field(default_factory=dict)

    def split_children(self, max_tokens: int, overlap_sentences: int) -> List[str]:
        sentences = re.split(r'(?<=[。！？.!?])\s*', self.content)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return [self.content]

        children = []
        i = 0
        while i < len(sentences):
            chunk = ""
            token_count = 0
            j = i
            while j < len(sentences) and token_count < max_tokens:
                sentence_tokens = len(sentences[j]) // 2
                if token_count + sentence_tokens > max_tokens and chunk:
                    break
                chunk += sentences[j]
                token_count += sentence_tokens
                j += 1
            children.append(chunk)
            next_i = max(i + 1, j - overlap_sentences)
            if next_i <= i:
                next_i = j
            i = next_i
            if j >= len(sentences):
                break

        return children


class MedicalSectionSplitter:
    DRUG_PATTERN = re.compile(
        r'(?:阿司匹林|布洛芬|对乙酰氨基酚|依那普利|氨氯地平|'
        r'硝苯地平|美托洛尔|氢氯噻嗪|二甲双胍|胰岛素|阿卡波糖|'
        r'头孢[曲松克洛氨苄呋辛]|阿莫西林|左氧氟沙星|甲硝唑|'
        r'奥美拉唑|雷贝拉唑|ACEI|ARB|CCB)'
    )
    DISEASE_PATTERN = re.compile(
        r'(?:高血压|糖尿病|冠心病|脑卒中|肺炎|支气管炎|'
        r'胃炎|胃溃疡|肝炎|肾炎|贫血|甲亢|甲减|'
        r'心梗|脑膜炎|胆管炎|颅内高压)'
    )

    def split(self, text: str) -> List[Tuple[ParentChunk, List[str]]]:
        if not text.strip():
            return []

        sections = self._parse_sections(text)
        results = []
        for section_text, metadata in sections:
            parent = ParentChunk(
                content=section_text.strip(),
                metadata=self._enrich_metadata(section_text, metadata),
            )
            children = parent.split_children(max_tokens=200, overlap_sentences=2)
            results.append((parent, children))
        return results

    def _parse_sections(self, text: str) -> List[Tuple[str, Dict]]:
        lines = text.split("\n")
        sections = []
        current_lines = []
        current_meta = {"section_number": "", "section_title": "", "chapter": ""}
        chapter = ""

        def _flush_section():
            nonlocal current_lines
            content = "\n".join(current_lines).strip()
            if content:
                sections.append((content, dict(current_meta)))
            current_lines = []

        for line in lines:
            if line.startswith("# ") and not line.startswith("## "):
                _flush_section()
                chapter = line.replace("# ", "").strip()
                continue

            if line.startswith("## ") and not line.startswith("### "):
                _flush_section()
                section_title = line.replace("## ", "").strip()
                current_meta = {
                    "section_number": section_title.split(" ")[0],
                    "section_title": section_title,
                    "chapter": chapter,
                }
                continue

            if line.startswith("### "):
                _flush_section()
                subsection = line.replace("### ", "").strip()
                current_meta = {
                    "section_number": subsection.split(" ")[0],
                    "section_title": subsection,
                    "chapter": chapter,
                }
                continue

            current_lines.append(line)

        _flush_section()

        return sections

    def _enrich_metadata(self, text: str, base_meta: Dict) -> Dict:
        meta = dict(base_meta)
        drugs = self.DRUG_PATTERN.findall(text)
        diseases = self.DISEASE_PATTERN.findall(text)
        if drugs:
            meta["drugs"] = list(set(drugs))
        if diseases:
            meta["diseases"] = list(set(diseases))
        return meta
