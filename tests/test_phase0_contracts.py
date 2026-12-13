"""阶段 0 契约测试。

跑法（控制台代码页为 GBK，中文输出需要 UTF-8）：

    $env:PYTHONIOENCODING='utf-8'
    C:\\Python313\\python.exe -m unittest discover -s tests -v

依赖：PyYAML（仅 C:\\Python313 有）与 numpy（校验器的阶段 0 已知答案检验用到）。
"""

from __future__ import annotations

import importlib.util
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASE0 = ROOT / "scripts" / "phase0"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, f"无法加载 {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # 让 dataclass/typing 能取到模块
    spec.loader.exec_module(module)
    return module


class TestConfigs(unittest.TestCase):
    def test_configs_validate(self):
        module = load_module("validate_configs", PHASE0 / "validate_configs.py")
        code = module.main([])
        self.assertEqual(code, 0, "配置校验失败，详见脚本输出")


class TestEstimands(unittest.TestCase):
    def test_known_answer(self):
        module = load_module("check_estimands", PHASE0 / "check_estimands.py")
        code = module.main()
        self.assertEqual(code, 0, "对比量已知答案检验失败")


class TestPower(unittest.TestCase):
    def test_sample_size_monotone(self):
        module = load_module("power_analysis", PHASE0 / "power_analysis.py")
        # 效应越小、SD 越大，所需样本越多
        self.assertLess(module.n_test(0.02, 0.03), module.n_test(0.02, 0.02))
        self.assertLess(module.n_test(0.02, 0.01), module.n_test(0.03, 0.01))
        # TOST 的等价检验比显著性检验需要更多样本（δ_eq < δ_min）
        self.assertGreater(module.n_tost(0.02, 0.01), module.n_test(0.02, 0.02))


class TestDocLinks(unittest.TestCase):
    """文档间引用必须可解析——阶段 0 的产物是文档，断链就是缺陷。"""

    LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")

    def test_local_links_resolve(self):
        md_files = sorted(ROOT.glob("*.md")) + sorted((ROOT / "docs").rglob("*.md"))
        self.assertTrue(md_files, "没有找到任何 markdown 文档")
        missing: list[str] = []
        for md in md_files:
            text = md.read_text(encoding="utf-8")
            for target in self.LINK.findall(text):
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                path_part = target.split("#", 1)[0]
                if not path_part:
                    continue  # 纯锚点
                resolved = (md.parent / path_part).resolve()
                if not resolved.exists():
                    missing.append(f"{md.relative_to(ROOT)} -> {target}")
        self.assertEqual(missing, [], "存在无法解析的文档引用:\n" + "\n".join(missing))


if __name__ == "__main__":
    unittest.main(verbosity=2)
