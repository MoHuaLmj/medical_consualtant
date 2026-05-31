# tests/test_rag_splitter.py
import pytest
from backend.rag.splitter import MedicalSectionSplitter, ParentChunk


SAMPLE_GUIDELINE = """# 第一章 高血压诊疗指南

## 1.1 定义与分类

高血压定义为诊室收缩压>=140mmHg和/或舒张压>=90mmHg。

## 1.2 药物治疗

### 1.2.1 一线用药

ACEI类药物如依那普利，起始剂量5mg每日一次。

禁忌症：双侧肾动脉狭窄患者禁用ACEI类药物。

### 1.2.2 联合用药

对于单药控制不佳者，可联合CCB类药物如氨氯地平。
"""


class TestParentChunk:
    def test_parent_chunk_has_content_and_metadata(self):
        chunk = ParentChunk(
            content="高血压定义",
            metadata={"chapter": "第一章", "section": "1.1"}
        )
        assert chunk.content == "高血压定义"
        assert chunk.metadata["chapter"] == "第一章"

    def test_split_children_returns_smaller_chunks(self):
        content = "第一句话。第二句话。第三句话。第四句话。第五句话。第六句话。"
        chunk = ParentChunk(content=content, metadata={})
        children = chunk.split_children(max_tokens=10, overlap_sentences=1)
        assert len(children) > 1
        for child in children:
            assert len(child) < len(content)


class TestMedicalSectionSplitter:
    def test_parses_heading_structure(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split(SAMPLE_GUIDELINE)
        assert len(results) >= 3

    def test_each_result_has_parent_and_children(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split(SAMPLE_GUIDELINE)
        for parent, children in results:
            assert isinstance(parent, ParentChunk)
            assert len(children) >= 1
            assert parent.content != ""

    def test_preserves_section_hierarchy_in_metadata(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split(SAMPLE_GUIDELINE)
        parents = [p for p, _ in results]
        acei_section = [p for p in parents if "ACEI" in p.content]
        assert len(acei_section) == 1
        assert "1.2.1" in acei_section[0].metadata.get("section_number", "")

    def test_drug_contraindication_in_same_parent(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split(SAMPLE_GUIDELINE)
        parents = [p for p, _ in results]
        acei_parent = [p for p in parents if "ACEI" in p.content and "禁忌" in p.content]
        assert len(acei_parent) == 1, "ACEI and its contraindication must be in the same parent chunk"

    def test_empty_text_returns_empty_list(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split("")
        assert results == []

    def test_extracts_drug_names_as_metadata(self):
        splitter = MedicalSectionSplitter()
        results = splitter.split(SAMPLE_GUIDELINE)
        parents = [p for p, _ in results]
        acei_parent = [p for p in parents if "ACEI" in p.content][0]
        assert "drugs" in acei_parent.metadata or "依那普利" in str(acei_parent.metadata)
